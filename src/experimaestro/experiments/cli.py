__lazy_modules__ = [  # PEP 810 (Python 3.15+)
    "yaml",
    "experimaestro.launcherfinder.registry",
    "experimaestro.utils.config",
]

import datetime
import importlib
import inspect
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import attr
import click
from rich_click import RichCommand
import yaml
from termcolor import cprint

from experimaestro.exceptions import HandledException
from experimaestro.experiments.specification import ExperimentSpecification
from experimaestro.launcherfinder.registry import LauncherRegistry
from experimaestro.run_mode import RunMode
from experimaestro.settings import find_workspace
from experimaestro.utils.config import deep_merge, from_dotlist, validate_attrs
from experimaestro.utils.logging import setup_logging

if TYPE_CHECKING:
    from experimaestro.scheduler.experiment import experiment as Experiment

logger = logging.getLogger("xpm.experiments.cli")


def _raise_if_failed(xp: "Experiment") -> None:
    """Raise FailedExperiment if jobs of the (finished) experiment failed

    The experiment itself only logs its failed jobs (so that a script can go on
    after them); the command line exits with a non-zero code.
    """
    if xp.failed:
        from experimaestro.scheduler.experiment import FailedExperiment

        raise FailedExperiment(f"Experiment failed: {xp.failure_summary()}")


class ExperimentHelper:
    """Helper for experiments"""

    xp: "Experiment"
    """The experiment object"""

    #: Run function
    callable: "ExperimentCallable"

    def __init__(self, callable: "ExperimentCallable"):
        self.callable = callable

    """Handles extra arguments"""

    def run(self, args: list[str], spec: ExperimentSpecification):
        assert len(args) == 0
        self.callable(self, spec)

    @classmethod
    def decorator(cls, *args, **kwargs):
        """Decorator for the run(helper, spec) method"""
        if len(args) == 1 and len(kwargs) == 0 and inspect.isfunction(args[0]):
            return cls(args[0])

        def wrapper(callable):
            return cls(callable)

        return wrapper


class ExperimentCallable(Protocol):
    """Protocol for the run function

    The second argument is a specification, or the resolved plan for
    ``run(helper, plan: Plan[Spec])``.
    """

    def __call__(self, helper: ExperimentHelper, spec: Any, /): ...


class SpecificationLoader:
    def __init__(self):
        self.yamls = []
        self.python_path = set()
        self.yaml_module_file: None | Path = None

    def load(self, yaml_file: Path):
        """Loads a YAML file, and parents one if they exist"""
        if not yaml_file.exists() and yaml_file.suffix != ".yaml":
            yaml_file = yaml_file.with_suffix(".yaml")

        with yaml_file.open("rt") as fp:
            _data = yaml.full_load(fp)

        if "file" in _data:
            path = Path(_data["file"])
            if not path.is_absolute():
                _data["file"] = str((yaml_file.parent / path).resolve())

        if "pre_experiment" in _data:
            pre_exp = _data["pre_experiment"]
            # Only treat as file path if it contains path separators or ends with .py
            # Otherwise treat as a module name (e.g., "mypackage.pre_experiment")
            if "/" in pre_exp or "\\" in pre_exp or pre_exp.endswith(".py"):
                path = Path(pre_exp)
                if not path.is_absolute():
                    _data["pre_experiment"] = str((yaml_file.parent / path).resolve())

        if "module" in _data:
            # Keeps track of the YAML file where the module was defined
            self.yaml_module_file = yaml_file

        parent = _data.get("parent", None)
        imports = _data.get("imports", None)

        if parent and imports:
            raise click.ClickException(
                f"{yaml_file}: 'parent' and 'imports' cannot both be specified. "
                "Use 'imports' only."
            )

        if parent:
            import warnings

            warnings.warn(
                f"{yaml_file}: 'parent' is deprecated, use 'imports' instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            imports = [parent]

        if imports:
            for imp in imports:
                self.load(yaml_file.parent / imp)

        self.yamls.append(_data)

        for path in _data.get("pythonpath", []):
            path = Path(path)
            if path.is_absolute():
                self.python_path.add(path.resolve())
            else:
                self.python_path.add((yaml_file.parent / path).resolve())


def load_experiment_file(module_name: str, path: Path):
    """Loads an experiment file as the module `module_name`

    The module is registered in `sys.modules`, which is needed by the
    configurations and tasks that the file defines.
    """
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    mod = importlib.util.module_from_spec(spec)

    previous = sys.modules.get(module_name)
    previous_file = previous and vars(previous).get("__file__")
    if previous and not (previous_file and Path(previous_file) == path):
        # Replacing it could break the code using it
        logger.warning(
            "The experiment file %s has the name of another module (%s): "
            "rename it if it defines configurations or tasks",
            path,
            previous_file or "built-in",
        )
        spec.loader.exec_module(mod)
        return mod

    sys.modules[module_name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        # As for import: a module that failed is not kept
        if previous:
            sys.modules[module_name] = previous
        else:
            sys.modules.pop(module_name, None)
        raise
    return mod


def run_pre_experiment(pre_experiment: str | None):
    """Executes the pre-experiment script (a file path or a module name)"""
    if pre_experiment:
        pre_exp_path = Path(pre_experiment)
        if pre_exp_path.exists():
            # It's a file path
            logger.info("Executing pre-experiment script: %s", pre_exp_path)
            try:
                spec = importlib.util.spec_from_file_location(
                    "pre_experiment", str(pre_exp_path.absolute())
                )
                pre_mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(pre_mod)
            except Exception as e:
                raise click.ClickException(
                    f"Failed to execute pre-experiment script '{pre_exp_path}': {e}"
                )
        else:
            # Try to import as a module name
            logger.info("Importing pre-experiment module: %s", pre_experiment)
            try:
                importlib.import_module(pre_experiment)
            except ModuleNotFoundError as e:
                raise click.ClickException(
                    f"Pre-experiment '{pre_experiment}' not found as file or module: {e}"
                )
            except Exception as e:
                raise click.ClickException(
                    f"Failed to import pre-experiment module '{pre_experiment}': {e}"
                )


@attr.define(kw_only=True)
class LoadedExperiment:
    """An experiment loaded from a YAML file or a plan module"""

    #: The run function (None for a definition not prepared yet)
    helper: "ExperimentHelper | None" = None
    #: What the run function receives: a specification, or the resolved plan
    spec: Any = None
    #: The experiment's metadata (id, tags, ...): the specification of a
    #: YAML file, or built from the definition
    metadata: ExperimentSpecification | None = None
    #: A definition (plan modules, and YAML files of a definition or of a
    #: run function taking the plan)
    definition: Any = None
    #: True if the definition comes from a YAML file
    from_yaml: bool = True
    #: The definition as ``module:name`` (to export a patch as a YAML file)
    reference: str | None = None
    python_path: list[Path] = attr.Factory(list)
    module: Any = None
    xp_file: Path | None = None
    #: Written as plan.json in the run folder (for a definition)
    plan_record: dict | None = None


def write_plan_record(xp: "Experiment", record: dict | None, spec: Any = None):
    """Writes plan.json in the run folder

    With a plan holding searches (``spec``), the searches update it as they
    run (key ``searches``).
    """
    from experimaestro.experiments.plan.scope import Scope
    from experimaestro.utils.atomic import atomic_write_json

    if record is None or xp.workdir is None or not Path(xp.workdir).is_dir():
        return
    path = Path(xp.workdir) / "plan.json"
    atomic_write_json(path, record, indent=2)
    if isinstance(spec, Scope) and spec._context is not None:
        spec._context.attach(path, record)


def merge_yaml(
    yaml_file: str,
    pre_yaml: list[str],
    post_yaml: list[str],
    extra_conf: list[str],
) -> tuple[dict, "SpecificationLoader"]:
    """Loads and merges the YAML file(s) of an experiment, with ``-c`` values"""
    conf_loader = SpecificationLoader()
    for y in pre_yaml:
        conf_loader.load(Path(y))
    conf_loader.load(Path(yaml_file))
    for y in post_yaml:
        conf_loader.load(Path(y))

    configuration = {}
    for yaml_dict in conf_loader.yamls:
        deep_merge(configuration, yaml_dict)

    if extra_conf:
        deep_merge(configuration, from_dotlist(extra_conf))
    return configuration, conf_loader


def load_yaml_experiment(  # noqa: C901
    yaml_file: str,
    pre_yaml: list[str],
    post_yaml: list[str],
    extra_conf: list[str],
    module_name: str | None,
    xp_file: Path | None,
) -> "LoadedExperiment":
    """Loads an experiment from its YAML file(s)"""
    configuration, conf_loader = merge_yaml(yaml_file, pre_yaml, post_yaml, extra_conf)

    # --- A single configuration of an experiment (experiment: module:name)
    python_path = list(conf_loader.python_path)
    reference = configuration.get("experiment")
    if isinstance(reference, str) and ":" in reference:
        if module_name or xp_file or "module" in configuration:
            raise click.UsageError(
                "experiment: cannot be used with module: or --module-name/--file"
            )
        del configuration["experiment"]
        configuration.pop("file", None)
        for path in python_path:
            sys.path.append(str(path))
        run_pre_experiment(configuration.get("pre_experiment", None))

        from experimaestro.experiments.plan.runner import yaml_experiment

        return LoadedExperiment(
            definition=yaml_experiment(reference, configuration),
            python_path=python_path,
            reference=reference,
        )

    # --- Get the XP file
    if module_name is None:
        module_name = configuration.get("module", None)

    if xp_file is None:
        xp_file = configuration.get("file", None)
        if xp_file:
            assert not module_name, (
                "Module name and experiment file are mutually exclusive options"
            )
            xp_file = Path(xp_file)
            if not python_path:
                python_path.append(xp_file.parent.absolute())
            logger.info("Using python path: %s", ", ".join(str(s) for s in python_path))

    assert module_name or xp_file, (
        "Either the module name or experiment file should be given"
    )

    # --- Set some options

    # --- Finds the "run" function

    # Modifies the Python path
    for path in python_path:
        sys.path.append(str(path))

    # --- Execute pre-experiment script if specified (file path or module name)
    run_pre_experiment(configuration.get("pre_experiment", None))

    # --- Adds automatically the experiment module if not found
    if module_name and conf_loader.yaml_module_file:
        try:
            importlib.import_module(module_name)
        except ModuleNotFoundError:
            # Try to setup a path
            path = conf_loader.yaml_module_file.resolve()
            for _ in range(len(module_name.split("."))):
                path = path.parent

            logger.info("Appending %s to python path", path)
            sys.path.append(str(path))
            python_path.append(path)

    if xp_file:
        if not xp_file.exists() and xp_file.suffix != ".py":
            xp_file = xp_file.with_suffix(".py")
        xp_file: Path = Path(yaml_file).parent / xp_file
        module_name = xp_file.with_suffix("").name
        mod = load_experiment_file(module_name, xp_file.absolute())
    else:
        # Module
        try:
            mod = importlib.import_module(module_name)
        except ModuleNotFoundError as e:
            logger.error("Module not found: %s with python path %s", e, sys.path)
            raise

    helper = getattr(mod, "run", None)

    # --- ... and runs it
    if helper is None:
        raise click.ClickException(
            f"Could not find run function in {xp_file if xp_file else module_name}"
        )

    from experimaestro.experiments.plan.definition import takes_plan

    if takes_plan(helper):
        # run(helper, plan: Plan[Spec]): a plan of one patch
        from experimaestro.experiments.plan.runner import yaml_run_function

        return LoadedExperiment(
            definition=yaml_run_function(helper, configuration),
            python_path=python_path,
            module=mod,
            xp_file=xp_file,
        )

    if not isinstance(helper, ExperimentHelper):
        helper = ExperimentHelper(helper)

    parameters = inspect.signature(helper.callable).parameters
    list_parameters = list(parameters.values())
    if len(list_parameters) != 2:
        raise click.ClickException(
            f"run in {xp_file if xp_file else module_name} function should only "
            f"have two arguments (got {len(list_parameters)}), "
        )

    schema = list_parameters[1].annotation
    if isinstance(schema, str):
        # Get the schema from the module
        schema = getattr(mod.__dict__, schema, None)
        assert schema is not None, (
            f"Could not find schema {list_parameters[1].annotation} "
            f"in module {module_name}"
        )

    # Move to an object container
    try:
        xp_spec: ExperimentSpecification = validate_attrs(schema, configuration)
    except Exception as e:
        cprint(f"Error in the experiment specification:\n\n{e}", "red", file=sys.stderr)
        raise click.ClickException("Error in the experiment specification")

    # The docstring of run gives the title and description the YAML omits
    from experimaestro.experiments.plan.definition import fill_doc_metadata

    fill_doc_metadata(xp_spec, helper)

    return LoadedExperiment(
        helper=helper,
        spec=xp_spec,
        metadata=xp_spec,
        python_path=python_path,
        module=mod,
        xp_file=xp_file,
    )


TARGET_METAVAR = "YAML_FILE|FILE.py[:NAME]|MODULE[:NAME]"


def target_options(command: click.Command) -> click.Command:
    """The experiment and its values (``run``, ``plan list`` and ``plan show``)

    Applied to a command (the options are appended to its parameters), so that
    the target is its first argument.
    """
    decorators = [
        click.argument("yaml_file", metavar=TARGET_METAVAR, type=str),
        click.option(
            "--file",
            "xp_file",
            type=Path,
            help="The file containing the main experimental code",
        ),
        click.option(
            "--module-name",
            "module_name",
            help="Module containing the experimental code",
        ),
        click.option(
            "--conf",
            "-c",
            "extra_conf",
            type=str,
            multiple=True,
            help="Sets a field (path=value); with a plan, a last patch",
        ),
        click.option(
            "--patch",
            "patch_ids",
            type=str,
            multiple=True,
            help="Only this patch of the plan (an id given by `plan list`)",
        ),
        click.option(
            "--pre-yaml",
            type=str,
            multiple=True,
            help="Add a YAML file before the main one",
        ),
        click.option(
            "--post-yaml",
            type=str,
            multiple=True,
            help="Add a YAML file after the main one",
        ),
    ]
    for decorator in decorators:
        command = decorator(command)
    return command


def load_target(
    yaml_file: str,
    xp_file: Path | None,
    module_name: str | None,
    extra_conf: list[str],
    patch_ids: list[str],
    pre_yaml: list[str],
    post_yaml: list[str],
) -> LoadedExperiment:
    """Loads the experiment given on the command line (see target_options)

    Gives a definition (``loaded.definition``, a plan to resolve) or, for a YAML
    file of a run function taking one specification, the experiment itself.
    """
    from experimaestro.experiments.plan.runner import load_definitions, plan_target

    if (target := plan_target(yaml_file)) is not None:
        if pre_yaml or post_yaml or module_name or xp_file:
            raise click.UsageError(
                "--pre-yaml, --post-yaml, --module-name and --file are only"
                " valid with a YAML file"
            )
        return load_definitions(target)

    loaded = load_yaml_experiment(
        yaml_file, pre_yaml, post_yaml, extra_conf, module_name, xp_file
    )
    # A single configuration: one patch, "default"
    if loaded.definition is None and (
        unknown := [i for i in patch_ids if i != "default"]
    ):
        raise click.UsageError(
            f"unknown patch {', '.join(unknown)}; the patches are:\ndefault"
        )
    return loaded


@click.option("--debug", is_flag=True, help="Print debug information")
@click.option(
    "--watcher",
    type=click.Choice(["auto", "polling", "inotify", "fsevents", "kqueue", "windows"]),
    default="auto",
    help="Filesystem watcher type (auto=platform default, polling=network mounts)",
)
@click.option(
    "--polling-interval",
    type=float,
    default=1.0,
    help="Polling interval in seconds (only for --watcher=polling)",
)
@click.option(
    "--env",
    help="Define one environment variable",
    type=(str, str),
    multiple=True,
)
@click.option(
    "--run-mode",
    type=click.Choice(RunMode, case_sensitive=False),
    default=RunMode.NORMAL,
    help="Sets the run mode",
)
@click.option(
    "--xpm-config-dir",
    type=Path,
    default=None,
    help="Path for the experimaestro config directory (if not specified, use $HOME/.config/experimaestro)",
)
@click.option(
    "--web",
    is_flag=True,
    help="Start web server for monitoring (use settings.yaml for host/port config)",
)
@click.option(
    "--console",
    is_flag=True,
    help="Launch the terminal (Textual) UI for monitoring with logs",
)
@click.option(
    "--events-viewer",
    is_flag=True,
    help="Stream events to console (for log aggregation)",
)
@click.option(
    "--events-format",
    type=click.Choice(["text", "json"]),
    default="text",
    help="Event output format (default: text, use json for tooling)",
)
@click.option(
    "--no-progress",
    is_flag=True,
    help="Hide progress events in events viewer (reduces noise)",
)
@click.option(
    "--workspace",
    type=str,
    default=None,
    help="Workspace ID (reads from settings.yaml in experimaestro config)",
)
@click.option(
    "--workdir",
    type=str,
    default=None,
    help="Working environment",
)
@click.option(
    "--trials",
    type=click.IntRange(min=1),
    default=None,
    help="Number of trials per search (overrides the definition's tuning)",
)
@click.option(
    "--parallel",
    type=click.IntRange(min=1),
    default=None,
    help="Trials running at once per search (overrides the definition's tuning)",
)
@click.argument("args", nargs=-1, type=click.UNPROCESSED)
@target_options
@click.command(cls=RichCommand)
def experiments_cli(  # noqa: C901
    yaml_file: str,
    xp_file: str,
    web: bool,
    console: bool,
    events_viewer: bool,
    events_format: str,
    no_progress: bool,
    xpm_config_dir: Path,
    workdir: Path | None,
    workspace: str | None,
    env: list[tuple[str, str]],
    run_mode: RunMode,
    extra_conf: list[str],
    pre_yaml: list[str],
    post_yaml: list[str],
    module_name: str | None,
    args: list[str],
    patch_ids: list[str],
    watcher: str,
    polling_interval: float,
    debug: bool,
    trials: int | None,
    parallel: int | None,
):
    """Run an experiment"""

    # --- Set the logger with colors if outputting to terminal
    setup_logging(debug=debug)

    # --- Configure filesystem watcher type
    from experimaestro.filewatcher import FileWatcherService, WatcherType

    if watcher != "auto":
        FileWatcherService.configure(WatcherType(watcher), polling_interval)
    elif polling_interval != 1.0:
        # If polling interval is specified but watcher is auto, use polling
        FileWatcherService.configure(WatcherType.POLLING, polling_interval)

    if xpm_config_dir is not None:
        assert xpm_config_dir.is_dir()
        LauncherRegistry.set_config_dir(xpm_config_dir)

    # --- Loads the experiment: a plan module (module:name) or a YAML file
    loaded = load_target(
        yaml_file, xp_file, module_name, extra_conf, patch_ids, pre_yaml, post_yaml
    )
    if loaded.definition is not None:
        from experimaestro.experiments.plan.runner import (
            prepare_definition,
            resolve_plan,
        )

        resolved = resolve_plan(loaded, extra_conf, patch_ids, trials, parallel)
        loaded = prepare_definition(loaded, resolved, list(sys.argv))
    helper, xp_spec, xp_meta = loaded.helper, loaded.spec, loaded.metadata
    python_path, mod, xp_file = loaded.python_path, loaded.module, loaded.xp_file

    # --- Sets up the experiment ID
    if xp_meta.add_timestamp:
        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M")
        experiment_id = f"""{xp_meta.id}-{timestamp}"""
    else:
        experiment_id = xp_meta.id

    # Define the workspace (may auto-select based on experiment_id triggers);
    # defaults to the one given to the root command (`experimaestro -w ID run`)
    if workdir is None and workspace is None:
        from experimaestro.cli import RunConfig

        root = click.get_current_context().find_root().obj
        if isinstance(root, RunConfig):
            workdir, workspace = root.workdir, root.workspace_id
    ws_env = find_workspace(
        workdir=workdir, workspace=workspace, experiment_id=experiment_id
    )
    if ws_env.is_remote:
        raise click.UsageError(
            f"Experiments cannot be run on a remote workspace ({ws_env.id})"
        )

    workdir = ws_env.path

    logger.info(
        "Running experiment %s working directory %s",
        experiment_id,
        str(workdir.resolve()),
    )

    # Determine project path for git info
    project_paths = []
    if xp_file:
        project_paths.append(xp_file.resolve().parent)
    elif hasattr(mod, "__file__") and mod.__file__:
        project_paths.append(Path(mod.__file__).resolve().parent)

    # Define the experiment execution function
    def run_experiment_code(
        xp_holder=None, xp_ready_event=None, register_signals=True, in_thread=False
    ):
        """Run the experiment code - optionally storing xp in xp_holder"""
        try:
            from experimaestro.scheduler.experiment import experiment
            from experimaestro.settings import get_settings

            with experiment(
                ws_env,
                experiment_id,
                run_mode=run_mode,
                register_signals=register_signals,
                project_paths=project_paths,
                dirty_git=xp_meta.dirty_git,
                tags=xp_meta.tags,
            ) as xp:
                if xp_holder is not None:
                    xp_holder["xp"] = xp

                # Start web server if requested. wait_for_quit=True keeps the
                # server (and the experiment context) alive after the jobs
                # finish, until the user stops it from the UI — mirroring the TUI.
                if web and run_mode == RunMode.NORMAL:
                    settings = get_settings()
                    xp.scheduler.start_server(
                        settings.server,
                        wait_for_quit=True,
                    )
                    logger.info(
                        "Web server started at http://%s:%d",
                        settings.server.host or "localhost",
                        settings.server.port or 12345,
                    )

                # Start events viewer if requested
                event_viewer_instance = None
                if events_viewer and run_mode == RunMode.NORMAL:
                    from experimaestro.scheduler.event_viewer import EventStreamViewer

                    event_viewer_instance = EventStreamViewer(
                        format=events_format,
                        show_progress=not no_progress,
                    )
                    xp.scheduler.add_listener(event_viewer_instance)
                    logger.info(
                        "Events viewer started (%s format)",
                        events_format,
                    )

                if xp_ready_event is not None:
                    xp_ready_event.set()  # Signal that xp is ready

                # Test logging from experiment thread
                logger.info("Experiment started in background thread")

                # Set up the environment
                for key, value in env:
                    xp.setenv(key, value)

                # Sets the python path
                xp.workspace.python_path.extend(python_path)

                # Run the experiment
                write_plan_record(xp, loaded.plan_record, xp_spec)
                helper.xp = xp
                helper.run(list(args), xp_spec)

                # ... and wait for the jobs to finish
                xp.wait()

                # Keep the web server up until the user stops it (like the TUI),
                # so results can still be inspected after the jobs complete.
                # Ctrl+C triggers the signal handler (xp.stop -> scheduler.exitmode),
                # which the predicate below uses to release the wait.
                if web and run_mode == RunMode.NORMAL:
                    logger.info(
                        "Experiment finished; web server still running. "
                        "Stop it from the UI or press Ctrl+C to exit."
                    )
                    xp.scheduler.wait_for_server_quit(
                        should_stop=lambda: getattr(xp.scheduler, "exitmode", False)
                    )

            _raise_if_failed(xp)

        except HandledException as e:
            from experimaestro.scheduler.experiment import FailedExperiment

            if in_thread:
                # Re-raise to preserve exception info for the main thread
                raise
            if isinstance(e, FailedExperiment):
                # Nothing to add: the failed jobs and the summary were logged
                # by the experiment, in this terminal
                pass
            else:
                # Show a concise error with the location from the original cause
                import traceback

                cause = e.__cause__ or e.__context__
                if cause is not None:
                    # Format the last frame of the original cause's traceback
                    tb = traceback.extract_tb(cause.__traceback__)
                    if tb:
                        last = tb[-1]
                        cprint(
                            f"{last.filename}:{last.lineno} in {last.name}",
                            "yellow",
                            file=sys.stderr,
                        )
                    cprint(
                        f"Experiment failed: {type(cause).__name__}: {cause}",
                        "red",
                        file=sys.stderr,
                    )
                else:
                    cprint(f"Experiment failed: {e}", "red", file=sys.stderr)
            sys.exit(1)

    # Console mode is only available in NORMAL run mode
    use_console = console and run_mode == RunMode.NORMAL
    if console and not use_console:
        logger.warning("--console is ignored when run_mode is not NORMAL")

    # Events viewer is incompatible with console mode
    if events_viewer and use_console:
        logger.warning("--events-viewer is ignored when --console is used")
        events_viewer = False

    if use_console:
        # Start TUI first, then run experiment in background thread
        # This ensures all logs (including startup) are captured
        import threading
        from experimaestro.tui import ExperimaestroUI

        # Initialize multiprocessing resource tracker before Textual takes over
        # terminal file descriptors. This prevents "bad value(s) in fds_to_keep"
        # errors when code in the background thread (e.g., tqdm in torchvision)
        # tries to use multiprocessing.
        try:
            from multiprocessing import resource_tracker

            resource_tracker.ensure_running()
        except Exception:
            pass  # Best effort - may not be needed on all systems

        xp_holder = {"xp": None}
        exception_holder = {"exception": None}

        # Create TUI first in deferred mode (no state_provider yet)
        # This allows capturing all logs from experiment startup
        tui_app = ExperimaestroUI(show_logs=True)

        def run_experiment_in_thread():
            """Run experiment and connect state provider to TUI when ready"""
            try:
                from experimaestro.scheduler.experiment import experiment as exp_context
                from experimaestro.settings import get_settings

                with exp_context(
                    ws_env,
                    experiment_id,
                    run_mode=run_mode,
                    register_signals=False,  # TUI handles signals
                    project_paths=project_paths,
                    dirty_git=xp_meta.dirty_git,
                    tags=xp_meta.tags,
                ) as xp:
                    xp_holder["xp"] = xp

                    # Connect TUI to the experiment's scheduler
                    tui_app.call_from_thread(tui_app.set_state_provider, xp.scheduler)

                    # Start web server if requested
                    if web:
                        settings = get_settings()
                        xp.scheduler.start_server(
                            settings.server,
                            wait_for_quit=False,
                        )
                        logger.info(
                            "Web server started at http://%s:%d",
                            settings.server.host or "localhost",
                            settings.server.port or 12345,
                        )

                    logger.info("Experiment started")

                    # Set up the environment
                    for key, value in env:
                        xp.setenv(key, value)

                    # Sets the python path
                    xp.workspace.python_path.extend(python_path)

                    # Run the experiment
                    write_plan_record(xp, loaded.plan_record, xp_spec)
                    helper.xp = xp

                    helper.run(list(args), xp_spec)

                    # ... and wait
                    xp.wait()

                logger.info("Experiment thread completed")
                _raise_if_failed(xp)

            except BaseException as e:
                # Use BaseException to also catch SystemExit from sys.exit()
                from experimaestro.scheduler.experiment import FailedExperiment

                if isinstance(e, FailedExperiment):
                    # For failed experiments, log the message (details already logged)
                    logger.error("%s", e)

                exception_holder["exception"] = e

        # Start experiment in background thread
        exp_thread = threading.Thread(target=run_experiment_in_thread, daemon=True)
        exp_thread.start()

        try:
            # Run TUI in main thread (handles signals via Textual)
            # Textual automatically captures stdout/stderr via Print events
            tui_app.run()
        finally:
            # TUI exited (user pressed q or Ctrl+C) - stop the experiment
            if xp_holder["xp"]:
                xp_holder["xp"].stop()

            # Wait for experiment thread to finish
            exp_thread.join(timeout=5.0)

        # Handle exceptions
        if exception_holder["exception"]:
            from experimaestro.scheduler.experiment import FailedExperiment

            exc = exception_holder["exception"]
            if isinstance(exc, FailedExperiment):
                # For failed experiments, just print the message (already logged in TUI)
                cprint(str(exc), "red", file=sys.stderr)
                sys.exit(1)
            else:
                raise exc

    else:
        # Normal mode without TUI - run directly
        run_experiment_code()
