# flake8: noqa: T201
"""The ``experimaestro`` command line

Commands are grouped by what they act on (``experiments``, ``jobs``,
``workspace``) plus ``tools`` for development helpers; ``run`` and ``monitor``
are the two everyday entry points. The workspace is chosen once, with the root
``--workspace``/``--workdir``/``--ssh`` options, and read by the subcommands
through :class:`RunConfig`. A remote workspace is reached through its state
provider, or by running the command remotely (see :mod:`.remote`).

The old command names were removed in 3.0.
``rpyc-server`` and ``experiments --workdir X monitor-server`` are called by
other experimaestro processes, possibly of another version over SSH: they are
hidden but must never be renamed.
"""

import copy
import sys
import click
from rich_click import RichCommand, RichGroup, RichHelpConfiguration

import logging
from functools import cached_property, update_wrapper
from pathlib import Path
from typing import TYPE_CHECKING
from termcolor import cprint
from importlib.metadata import entry_points

from experimaestro.experiments.cli import experiments_cli
from experimaestro.settings import WorkspaceSettings, find_workspace, get_workspace

from .project import (
    RemoteProject,
    forwarded_args,
    output_name,
    remote_options,
    run_options,
)
from .remote import RAW_ARGS, RemoteWorkspace, SSHOptions, ssh_options

if TYPE_CHECKING:
    from experimaestro.scheduler.state_provider import StateProvider

# --- Command line main options
# Only configure logging if not running under pytest (pytest has its own config)
if not hasattr(sys, "_called_from_test"):
    logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)


def check_xp_path(ctx, self, path: Path):
    if not (path / ".__experimaestro__").is_file():
        cprint(f"{path} is not an experimaestro working directory", "red")
        for path in path.parents:
            if (path / ".__experimaestro__").is_file():
                cprint(f"{path} could be the folder you want", "green")
                if click.confirm("Do you want to use this folder?"):
                    return path
        sys.exit(1)

    return path


class RunConfig:
    """Options of the root command, shared by all the subcommands"""

    def __init__(self):
        self.traceback = False
        self.workdir: Path | None = None
        self.workspace_id: str | None = None
        self._workspace: WorkspaceSettings | None = None

        #: SSH options (a remote workspace given with ``--ssh``, overrides)
        self.ssh = SSHOptions()

        #: The project on a remote host (``--remote`` or ``--sync``)
        self.project: RemoteProject | None = None

        #: Root options passed along to the remote commands
        self.root_args: list[str] = []

        self._provider: "StateProvider | None" = None

    def set_workspace(self, workdir: Path | None, workspace: str | None):
        """Overrides the workspace (if any is given)"""
        if workdir is not None or workspace:
            self.workdir = workdir
            self.workspace_id = workspace or None
            self._workspace = None
            self._provider = None

    def set_project(
        self, remote: str | None, sync: str | None, *, dry_run: bool = False
    ):
        """Sets the remote project (if any is given)"""
        self._load_project(remote, sync)
        if dry_run:
            if self.project is None:
                raise click.UsageError(
                    "--dry-run needs --remote or --sync (to check an experiment, "
                    "use run --run-mode dry_run)"
                )
            self.project.dry_run = True

    def _load_project(self, remote: str | None, sync: str | None):
        if remote is None and sync is None:
            return
        if (remote is not None and sync is not None) or self.project is not None:
            raise click.UsageError("--remote and --sync can only be given once")
        if self.ssh.is_set:
            raise click.UsageError("--ssh cannot be used with --remote or --sync")
        name = sync if remote is None else remote
        self.project = RemoteProject.load(name, sync=sync is not None)
        self._provider = None

    @property
    def workspace_spec(self) -> str | None:
        """The workspace as given on the command line (ID or path), if any"""
        if self.workspace_id:
            return self.workspace_id
        return str(self.workdir) if self.workdir is not None else None

    @property
    def remote(self) -> RemoteWorkspace | None:
        """The selected workspace, if it is remote"""
        if self.project is not None:
            if self.workspace_id:
                raise click.UsageError(
                    "--workspace cannot be used with --remote or --sync "
                    "(the workspace is given in remote.yaml)"
                )
            workdir = None if self.workdir is None else str(self.workdir)
            return self.project.workspace(self.ssh, workdir)

        settings = None
        if self.workspace_id and self.workdir is None:
            settings = get_workspace(self.workspace_id, include_remote=True)
        if self.ssh.is_set or (settings is not None and settings.is_remote):
            return RemoteWorkspace.resolve(self.ssh, settings)
        return None

    @property
    def workspace(self) -> WorkspaceSettings:
        """The selected (local) workspace, resolved on first use"""
        if self._workspace is None:
            if (remote := self.remote) is not None:
                command = click.get_current_context().command_path
                raise click.UsageError(
                    f"`{command}` does not work with a remote workspace ({remote})"
                )
            ws = find_workspace(workdir=self.workdir, workspace=self.workspace_id)
            path = check_xp_path(None, None, ws.path)
            if path != ws.path:
                ws = find_workspace(workdir=path)
            self._workspace = ws
        return self._workspace

    def state_provider(self) -> "StateProvider":
        """The state provider of the selected workspace (local or remote)

        It is closed when the command line ends.
        """
        if self._provider is None:
            if (remote := self.remote) is not None:
                provider = remote.connect()
            else:
                from experimaestro.scheduler.workspace_state_provider import (
                    WorkspaceStateProvider,
                )

                provider = WorkspaceStateProvider.get_instance(self.workspace.path)
            click.get_current_context().find_root().call_on_close(provider.close)
            self._provider = provider
        return self._provider


def root_config() -> RunConfig:
    return click.get_current_context().find_root().obj


def pass_workdir(f):
    """Pass the path of the selected workspace as first argument"""

    @click.pass_context
    def new_func(ctx, *args, **kwargs):
        return ctx.invoke(f, root_config().workspace.path, *args, **kwargs)

    return update_wrapper(new_func, f)


def hidden_alias(command: click.Command) -> click.Command:
    """A copy of ``command`` that is not shown in the help"""
    alias = copy.copy(command)
    alias.hidden = True
    return alias


# --- Help: the commands, grouped in panels (rich-click; markup off, so that
# the help strings are shown verbatim, and no colours when piped)

EXPERIMENTS = "Experiments"
WORKSPACE = "Workspace & jobs"
PLUGINS = "Plugins"
DEVELOPER = "Developer"

HELP_CONFIG = RichHelpConfiguration(
    text_markup=None,
    text_paragraph_linebreaks="\n\n",
    command_groups={
        "cli": [
            {
                "name": EXPERIMENTS,
                "commands": ["run", "plan", "experiments", "monitor"],
            },
            {"name": WORKSPACE, "commands": ["workspace", "jobs"]},
            {"name": PLUGINS, "commands": ["launchers", "connectors", "tokens"]},
            {"name": DEVELOPER, "commands": ["tools", "version"]},
        ]
    },
)


class RootGroup(RichGroup):
    """Rich help, but Click's error messages (on one line: no panel)"""

    main = click.Group.main


@click.group(cls=RootGroup, context_settings={"rich_help_config": HELP_CONFIG})
@click.option("--quiet", is_flag=True, help="Be quiet")
@click.option("--debug", is_flag=True, help="Be even more verbose (implies traceback)")
@click.option(
    "--logging",
    "log_levels",
    help="Set logging levels (e.g., --logging xpm.state=DEBUG,xpm.webui=INFO)",
)
@click.option(
    "--traceback", is_flag=True, help="Display traceback if an exception occurs"
)
@click.option(
    "--workspace",
    "-w",
    type=str,
    default=None,
    help="Workspace ID (from settings.yaml; default: the first one)",
)
@click.option(
    "--workdir",
    type=Path,
    default=None,
    help="Workspace directory (instead of a workspace ID)",
)
@click.option(
    "--ssh",
    "ssh_target",
    metavar="HOST:PATH",
    default=None,
    help="Remote workspace PATH on HOST, reached through SSH (e.g. user@server:/path)",
)
@remote_options
@ssh_options
@click.pass_context
def cli(
    ctx,
    quiet,
    debug,
    log_levels: str | None,
    traceback,
    workspace: str | None,
    workdir: Path | None,
    ssh_target: str | None,
    remote: str | None,
    sync: str | None,
    **ssh_kwargs,
):
    if quiet:
        logging.getLogger().setLevel(logging.WARN)
    elif debug:
        # Set DEBUG level for all xpm.* loggers
        logging.getLogger("xpm").setLevel(logging.DEBUG)

    # Parse and apply custom log levels (e.g., "xpm.workspace_state=DEBUG,xpm.webui=INFO")
    if log_levels:
        for item in log_levels.split(","):
            item = item.strip()
            if "=" in item:
                logger_name, level_str = item.split("=", 1)
                level = getattr(logging, level_str.upper(), None)
                if level is not None:
                    logging.getLogger(logger_name.strip()).setLevel(level)
                else:
                    click.echo(f"Warning: Unknown log level '{level_str}'", err=True)

    if ssh_target is not None and workdir is not None:
        raise click.UsageError("--ssh and --workdir cannot be used together")

    ctx.obj = RunConfig()
    ctx.obj.traceback = traceback
    ctx.obj.set_workspace(workdir, workspace)
    ctx.obj.ssh.set_target(ssh_target)
    ctx.obj.ssh.update(**ssh_kwargs)
    ctx.obj.set_project(remote, sync)
    ctx.obj.root_args = [
        *(["--quiet"] if quiet else []),
        *(["--debug"] if debug else []),
        *(["--logging", log_levels] if log_levels else []),
        *(["--traceback"] if traceback else []),
    ]


@cli.command(help="Get version")
def version():
    # Not through ``experimaestro``, which imports the whole framework
    try:
        from experimaestro.version import __version__
    except ImportError:
        __version__ = "0.0.0"
    print(__version__)


# --- Run an experiment


class RunCommand(RichCommand):
    """Keeps the arguments, to run the same command on a remote host"""

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        ctx.meta[RAW_ARGS] = list(args)
        return super().parse_args(ctx, args)


def _run_project(project: RemoteProject, detach: bool, name: str | None, kwargs):
    """Run an experiment in the project folder of a remote host"""
    from experimaestro.run_mode import RunMode

    if kwargs["web"]:
        raise click.UsageError(
            "run --web does not work with --remote or --sync: use "
            f"`experimaestro monitor --remote {project.name} --web`"
        )
    ctx = click.get_current_context()
    cfg = root_config()

    # The workspace is chosen on the remote host, unless given
    args = list(cfg.root_args)
    if cfg.workspace_id:
        args.extend(["--workspace", cfg.workspace_id])
    if cfg.workdir is not None:
        args.extend(["--workdir", str(cfg.workdir)])
    args.extend(["run", *project.config.run_args])
    args.extend(forwarded_args(ctx.meta[RAW_ARGS]))

    if kwargs["console"] or kwargs["run_mode"] != RunMode.NORMAL:
        ctx.exit(project.run_attached(args))
    name = name or output_name(kwargs["yaml_file"])
    ctx.exit(project.run(args, name, detach=detach))


def _run(remote, sync, dry_run, detach, output_name, **kwargs):
    cfg = root_config()
    cfg.set_project(remote, sync, dry_run=dry_run)
    if cfg.project is not None:
        return _run_project(cfg.project, detach, output_name, kwargs)
    if detach or output_name:
        raise click.UsageError("--detach and --output-name need --remote or --sync")
    if (workspace := cfg.remote) is not None:
        raise click.UsageError(
            f"Experiments cannot be run on a remote workspace ({workspace})"
        )
    from experimaestro.utils import run_events

    run_events.install()
    return experiments_cli.callback(**kwargs)


run = run_options(
    RunCommand(
        "run",
        callback=_run,
        params=list(experiments_cli.params),
        help=experiments_cli.help,
    )
)
cli.add_command(run, "run")


@click.option(
    "--clean", is_flag=True, help="Remove the socket file and its enclosing directory"
)
@click.argument("unix-path", type=Path)
@cli.command(hidden=True)
def rpyc_server(unix_path, clean):
    """Start an rPyC server (used by the SSH connector)"""
    from experimaestro.rpyc import start_server

    start_server(unix_path, clean=clean)


class Launchers(RichGroup):
    """Dynamic command group for entry point discovery.

    Loads subcommands from entry points in the `experimaestro.{name}` group.
    Each entry point should have a `get_cli()` static method that returns
    a click Command or Group.
    """

    @cached_property
    def _ep_commands(self):
        """Load commands from entry points (cached)."""
        cmds = {}
        for ep in entry_points(group=f"experimaestro.{self.name}"):
            if get_cli := getattr(ep.load(), "get_cli", None):
                cmds[ep.name] = get_cli()
        return cmds

    def list_commands(self, ctx):
        return list(self._ep_commands.keys())

    def get_command(self, ctx, name):
        return self._ep_commands.get(name)


cli.add_command(Launchers("launchers", help="Launcher specific commands"))
cli.add_command(Launchers("connectors", help="Connector specific commands"))
cli.add_command(Launchers("tokens", help="Token specific commands"))


# --- Command groups (imported last: they use the helpers above)

from .monitor import monitor  # noqa: E402
from .experiments import experiments  # noqa: E402
from .jobs import jobs  # noqa: E402
from .workspace import workspace  # noqa: E402
from .tools import tools  # noqa: E402

cli.add_command(monitor)
cli.add_command(experiments)
cli.add_command(jobs)
cli.add_command(workspace)
cli.add_command(tools)

# Short names
cli.add_command(hidden_alias(experiments), "xp")
cli.add_command(hidden_alias(workspace), "ws")
cli.add_command(hidden_alias(jobs.commands["inspect"]), "inspect")
cli.add_command(hidden_alias(experiments.commands["dag"]), "dag")

# Shown next to run (not hidden)
cli.add_command(experiments.commands["plan"], "plan")
