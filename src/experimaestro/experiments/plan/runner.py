"""Running and inspecting definitions from the command line (``run``, ``plan``)"""

import dataclasses
import importlib
import json
import logging
import re
import sys
from enum import Enum
from pathlib import Path
from typing import Any, cast

import attr
import click
from rich.text import Text

from experimaestro.experiments.cli import (
    ExperimentHelper,
    LoadedExperiment,
)

from .definition import ExperimentDefinition
from .paths import (
    InvalidValue,
    default_instance,
    UnknownField,
    convert,
    get_value,
    path_names,
    path_type,
    string_path,
)
from .plan import Assignment, Patch, PlanExpr, PlanConflict
from .render import module_names, render
from .resolve import PlanError, ResolvedPatch, _format_value
from .scope import Plan

logger = logging.getLogger("xpm.plan")

_MODULE_RE = re.compile(r"^[A-Za-z_][\w]*(\.[A-Za-z_][\w]*)*$")


@attr.define
class PlanTarget:
    #: The module (None: imported from ``file``)
    module: str | None
    #: Names of the definitions (None: the module's only one, or list them)
    names: list[str] | None
    #: A Python file (``path/to/xp.py``)
    file: Path | None = None


@attr.define
class ResolvedTarget:
    """The resolved plan of a definition given on the command line"""

    definition: ExperimentDefinition
    plan: Plan
    #: The plan's expression (None for a YAML file)
    expression: str | None


class SeveralDefinitions(click.UsageError):
    """A module with several definitions, none of them named"""

    def __init__(
        self,
        where: str,
        module: Any,
        definitions: dict[str, ExperimentDefinition],
    ):
        self.module = module
        self.definitions = definitions
        super().__init__(
            f"{where} defines several experiments ({', '.join(definitions)}):"
            f" give one as {where}:NAME (see `experimaestro plan list {where}`)"
        )


def _names(names: str) -> list[str] | None:
    result = [n.strip() for n in names.split(",") if n.strip()]
    return result or None


def plan_target(argument: str) -> PlanTarget | None:
    """The definitions named on the command line

    ``path/to/xp.py[:NAME]`` (a Python file) or ``module[:NAME]``; None if
    the argument is a YAML file.
    """
    file, sep, names = argument.rpartition(":")
    if sep and file.endswith(".py"):
        return PlanTarget(None, _names(names), Path(file))
    path = Path(argument)
    if path.suffix == ".py":
        return PlanTarget(None, None, path)
    if (
        path.suffix in (".yaml", ".yml")
        or path.is_file()
        or Path(f"{argument}.yaml").is_file()
    ):
        return None
    module, _, names = argument.partition(":")
    if not _MODULE_RE.match(module):
        if path.is_dir():
            raise click.UsageError(
                f"{argument} is a folder: give a YAML file, a Python file or a"
                f" module (`experimaestro plan search -i {argument}` finds the"
                " experiments of a folder)"
            )
        return None
    return PlanTarget(module, _names(names))


def module_definitions(module: Any) -> dict[str, ExperimentDefinition]:
    """The definitions of a module, with their default ids

    The definitions imported from another module are ignored. Without an
    explicit id, the only definition of a module gets the module's last name
    component, and each one of several ``<module>.<variable>``.
    """
    found = {
        name: value
        for name, value in vars(module).items()
        if isinstance(value, ExperimentDefinition)
        and value.origin in (None, module.__name__)
    }
    result: dict[str, ExperimentDefinition] = {}
    ids: dict[str, str] = {}
    for name, value in found.items():
        if value.id is not None:
            xp_id = value.id
        elif len(found) == 1:
            xp_id = module.__name__.rpartition(".")[2]
        else:
            xp_id = f"{module.__name__}.{name}"
        if value.id is None:
            value = dataclasses.replace(value, id=xp_id)
        if (other := ids.get(xp_id)) is not None:
            raise click.ClickException(
                f"{module.__name__}: the definitions {other} and {name} have"
                f" the same id {xp_id!r}"
            )
        ids[xp_id] = name
        result[name] = value
    return result


def _add_cwd_to_path():
    if "" not in sys.path and str(Path.cwd()) not in sys.path:
        sys.path.insert(0, str(Path.cwd()))


def _import_module(name: str):
    """Imports a module (the current directory is in the Python path)"""
    _add_cwd_to_path()
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as e:
        raise click.ClickException(f"{name} is neither a YAML file nor a module: {e}")


def file_module_name(path: Path) -> tuple[str, Path]:
    """The module name of a Python file, and the folder to import it from

    In a package (folders with ``__init__.py``), the name starts at the top
    package; otherwise, under the current directory, the path relative to it
    (``myproject/xps/xp.py`` is ``myproject.xps.xp``); otherwise the file name
    (imported from its folder).
    """
    path = path.resolve()
    root = path.parent
    parts = [path.stem]
    while (root / "__init__.py").is_file():
        parts.insert(0, root.name)
        root = root.parent
    if len(parts) == 1:
        try:
            relative = path.with_suffix("").relative_to(Path.cwd().resolve())
        except ValueError:
            relative = None
        if relative is not None and all(part.isidentifier() for part in relative.parts):
            return ".".join(relative.parts), Path.cwd().resolve()
    return ".".join(parts), root


def _import_file(path: Path):
    """Imports a Python file as a module (see :func:`file_module_name`)"""
    if not path.is_file():
        raise click.ClickException(f"{path}: no such file")
    name, root = file_module_name(path)
    _add_cwd_to_path()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    module = importlib.import_module(name)
    if Path(module.__file__ or "").resolve() != path.resolve():
        raise click.ClickException(
            f"{path}: importing it as {name} gives another file ({module.__file__})"
        )
    return module


def load_definitions(target: PlanTarget):
    """Imports the module, and gives the definition to run"""
    if target.file is not None:
        module = _import_file(target.file)
    else:
        assert target.module is not None
        module = _import_module(target.module)
    definitions = module_definitions(module)
    where = str(target.file) if target.file is not None else module.__name__
    if not definitions:
        hint = (
            f" (`experimaestro plan search -i {where}` finds those of its modules)"
            if hasattr(module, "__path__")
            else ""
        )
        raise click.ClickException(f"{where} defines no ExperimentDefinition{hint}")

    names = target.names
    if names is None:
        # The abstract definitions are groups: one of the others is run
        concrete = [n for n, d in definitions.items() if not d.abstract]
        if len(concrete) != 1:
            raise SeveralDefinitions(where, module, definitions)
        names = concrete

    if len(names) > 1:
        raise click.UsageError(
            "running several definitions in one process is not supported yet:"
            " run them one by one"
        )
    # A path in the hierarchy (a/b/name) ends with the name
    path = tuple(names[0].split("/"))
    name = path[-1]
    if name not in definitions:
        known = ", ".join(definitions)
        raise click.ClickException(
            f"{where} has no definition {name!r} (definitions: {known})"
        )
    definition = definitions[name]
    if len(path) > 1:
        from .catalog import Catalog, check_path

        catalog = Catalog()
        entry = next(e for e in catalog.add_module(module) if e.name == name)
        if not check_path(catalog, entry, path):
            raise click.ClickException(
                f"{where}:{names[0]}: the path of {name} is"
                f" {'/'.join(catalog.path(entry))}"
            )
    return LoadedExperiment(
        definition=definition,
        from_yaml=False,
        reference=f"{module.__name__}:{name}",
        python_path=[p.resolve() for p in definition.pythonpath],
        module=module,
    )


# --- Command line patch


def command_line_patch(cls: type, items: list[str]) -> Patch | None:
    """The patch of the ``-c path=value`` options"""
    if not items:
        return None
    assignments = []
    for item in items:
        if "=" not in item:
            raise click.UsageError(f"-c {item}: expected path=value")
        key, value = item.split("=", 1)
        try:
            path = string_path(cls, key.strip())
            value = convert(path_type(path), value, from_string=True)
        except (UnknownField, InvalidValue) as e:
            raise click.UsageError(f"-c {item}: {e}")
        assignments.append(Assignment(path_names(path), value))
    return Patch(cls, assignments)


def _check_not_varied(resolved: Plan, extra: Patch):
    for a in extra.assignments:
        values = []
        for p in resolved.patches:
            value = get_value(p.spec, a.names)
            if value not in values:
                values.append(value)
        if len(values) > 1:
            raise click.UsageError(
                f"-c {a.path}: {a.path} varies in the plan ({len(values)}"
                " values): use --patch to run some of the patches"
            )


# --- Output


def _jsonable(value: Any) -> Any:
    if attr.has(type(value)):
        return {
            f.name: _jsonable(getattr(value, f.name)) for f in attr.fields(type(value))
        }
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Enum):
        return _jsonable(value.value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def shared_fields(specs: list[Any]) -> dict[str, Any]:
    """The fields with the same value in all the specifications"""
    first = specs[0]
    result = {}
    for f in attr.fields(type(first)):
        values = [getattr(s, f.name) for s in specs]
        if all(v == values[0] for v in values[1:]):
            result[f.name] = _jsonable(values[0])
        elif all(v is not None and attr.has(type(v)) for v in values) and (
            len({type(v) for v in values}) == 1
        ):
            if sub := shared_fields(values):
                result[f.name] = sub
    return result


def varying_fields(specs: list[Any], spec: Any, prefix: str = "") -> dict[str, Any]:
    """The values of ``spec`` at the fields that vary among ``specs``"""
    result = {}
    for f in attr.fields(type(spec)):
        values = [getattr(s, f.name) for s in specs]
        if all(v == values[0] for v in values[1:]):
            continue
        name = f"{prefix}{f.name}"
        value = getattr(spec, f.name)
        if all(v is not None and attr.has(type(v)) for v in values) and (
            len({type(v) for v in values}) == 1
        ):
            result.update(varying_fields(values, value, f"{name}."))
        else:
            result[name] = _jsonable(value)
    return result


def _tags_line(patch: ResolvedPatch) -> str:
    in_id = set(patch.id.split(","))
    line = " ".join(
        text
        for k, v in patch.tags.items()
        if (text := f"{k}={_format_value(v)}") not in in_id
    )
    if patch.open is not None:
        tuned = ", ".join(
            f"{patch.open.names[f.path]} ~ {f.distribution}" for f in patch.open.fields
        )
        line = f"{line}  tuned: {tuned}" if line else f"tuned: {tuned}"
    return line


def _expression_line(expression: str | None) -> list[str]:
    return [] if expression is None else [f"# {expression}"]


def styled_patches(resolved: Plan, expression: str | None = None) -> Text:
    """The ids and tags of the patches (after the expression of the plan)"""
    patches = resolved.patches
    width = max(len(p.id) for p in patches)
    text = Text()
    if expression is not None:
        text.append(f"# {expression}", style="dim italic")
    for p in patches:
        if text:
            text.append("\n")
        text.append(p.id, style="bold")
        if tags := _tags_line(p):
            text.append(" " * (width - len(p.id) + 2))
            text.append(tags, style="cyan")
    if resolved._context is not None:
        text.append("\n")
        text.append(resolved._context.tuning.describe(), style="dim")
    return text


def format_patches(resolved: Plan, expression: str | None = None) -> str:
    """The ids and tags of the patches, as plain text"""
    return styled_patches(resolved, expression).plain


def format_show(resolved: Plan, expression: str | None = None) -> str:
    import yaml

    specs = [p.spec for p in resolved.patches]
    out = _expression_line(expression) + [
        "# Shared by all the patches",
        yaml.safe_dump(shared_fields(specs), sort_keys=False).rstrip(),
    ]
    if len(specs) > 1:
        out.append("\n# Patches")
        for p in resolved.patches:
            out.append(f"{p.id}:")
            for key, value in varying_fields(specs, p.spec).items():
                out.append(f"  {key}: {json.dumps(value)}")
    return "\n".join(out)


#: Fields of the YAML files that are not given to the experiment
_LOADER_FIELDS = ("file", "module", "parent", "imports", "grid_search")


def format_yaml_file(
    reference: str, patch: ResolvedPatch, expression: str | None = None
) -> str:
    """A YAML file running this patch alone (``experiment: module:name``)"""
    import yaml

    from experimaestro.experiments.specification import ExperimentSpecification

    defaults = _jsonable(default_instance(type(patch.spec)))
    # The metadata fields are only written when they are not the default
    # (null is also not a valid value of some of them in a YAML file)
    metadata = (
        {f.name for f in attr.fields(cast(Any, ExperimentSpecification))}
        if isinstance(patch.spec, ExperimentSpecification)
        else set()
    )
    values = {
        key: value
        for key, value in _jsonable(patch.spec).items()
        if key not in _LOADER_FIELDS
        and not ((key in metadata or value is None) and value == defaults[key])
    }
    if values.get("id") and patch.id != "default":
        # Another experiment: a run of the same one would become its latest run
        suffix = re.sub(r"[^\w.-]+", "_", patch.id)
        values["id"] = f"{values['id']}.{suffix}"
    return "\n".join(
        _expression_line(expression)
        + [
            f"# Patch {patch.id} of {reference}",
            yaml.safe_dump({"experiment": reference}, sort_keys=False).rstrip(),
            yaml.safe_dump(values, sort_keys=False).rstrip(),
        ]
    )


def plan_expression(
    definition: ExperimentDefinition, module: Any, extra: PlanExpr | None = None
) -> str:
    """The expression of the plan of a definition (``-c`` patch included)

    The plans held in the variables of the definition's module (and of the
    modules it imports) are written with their names (see
    :func:`render.module_names`), except the definition's plan itself.
    """
    names = module_names(module) if module is not None else {}
    names.pop(id(definition.plan), None)
    names.pop(id(definition.full_plan), None)
    full_plan = definition.full_plan
    plan = full_plan if extra is None else full_plan >> extra
    return render(plan, names)


def plan_record(
    definition: ExperimentDefinition,
    resolved: Plan,
    argv: list[str],
    expression: str | None = None,
) -> dict:
    """What is written in the run folder (plan.json)"""
    specs = [p.spec for p in resolved.patches]
    shared = shared_fields(specs)
    # The specification's values if it holds them (a YAML file may set them)
    metadata = {
        key: shared.get(key, default)
        for key, default in (
            ("title", definition.effective_title),
            ("description", definition.effective_description),
        )
    }
    return {
        "definition": definition.id,
        **({} if expression is None else {"expression": expression}),
        **{key: value for key, value in metadata.items() if value},
        "shared": shared,
        "patches": [
            {
                "id": p.id,
                "tags": _jsonable(p.tags),
                "assignments": [[k, _jsonable(v)] for k, v in p.assignments],
            }
            for p in resolved.patches
        ],
        "command_line": argv,
    }


# --- Running


def _import_experiment(definition: ExperimentDefinition) -> ExperimentDefinition:
    """Imports an experiment given as ``module:name``"""
    experiment = definition.experiment
    if not isinstance(experiment, str):
        return definition
    module, _, name = experiment.partition(":")
    value = getattr(importlib.import_module(module), name)
    return dataclasses.replace(definition, experiment=value)


def resolve_plan(
    loaded: LoadedExperiment,
    extra_conf: list[str],
    patches: list[str],
    trials: int | None = None,
    parallel: int | None = None,
) -> ResolvedTarget:
    """Resolves the plan of a definition, keeping only the given patches

    ``extra_conf`` (the ``-c`` values) is a last patch, except for a YAML file
    (where it was merged in the configuration).
    """
    definition: ExperimentDefinition = loaded.definition
    for path in loaded.python_path:
        if str(path) not in sys.path:
            sys.path.append(str(path))
    definition = _import_experiment(definition)
    cls = definition._spec_class()
    if trials is not None or parallel is not None:
        if definition.tuning is None:
            raise click.UsageError(
                f"{definition.id}: --trials and --parallel need a definition"
                " with tuning=Tuning(...)"
            )
        changes = {"trials": trials, "parallel": parallel}
        definition = definition.replace(
            tuning=definition.tuning.replace(
                **{k: v for k, v in changes.items() if v is not None}
            )
        )

    try:
        extra = None if loaded.from_yaml else command_line_patch(cls, extra_conf)
        resolved = definition.resolve()
        if extra is not None:
            _check_not_varied(resolved, extra)
            resolved = definition.resolve(extra)
    except ExceptionGroup:
        raise
    except (PlanError, PlanConflict, InvalidValue, UnknownField, TypeError) as e:
        raise click.ClickException(f"{definition.id}: {e}")
    # The plan of a YAML file is its values (no expression)
    expression = (
        None if loaded.from_yaml else plan_expression(definition, loaded.module, extra)
    )

    if patches:
        by_id = {p.id: p for p in resolved.patches}
        unknown = [i for i in patches if i not in by_id]
        if unknown:
            raise click.UsageError(
                f"unknown patch {', '.join(unknown)}; the patches are:\n"
                + format_patches(resolved, expression)
            )
        resolved = Plan(cls, [by_id[i] for i in patches], context=resolved._context)
    return ResolvedTarget(definition, resolved, expression)


def show_plan(loaded: LoadedExperiment, resolved: ResolvedTarget) -> str:
    """What ``plan show`` prints for a definition"""
    plan, expression = resolved.plan, resolved.expression
    if len(plan) == 1 and loaded.reference is not None:
        return format_yaml_file(loaded.reference, plan.patches[0], expression)
    return format_show(plan, expression)


def prepare_definition(
    loaded: LoadedExperiment, resolved: ResolvedTarget, argv: list[str]
) -> LoadedExperiment:
    """Gives the run function of a resolved definition, and what it receives"""
    definition, plan = resolved.definition, resolved.plan
    if definition.abstract:
        raise click.ClickException(
            f"{definition.id} is abstract (a group of experiments): run one of"
            " its children (see `experimaestro plan search`)"
        )
    record = plan_record(definition, plan, argv, resolved.expression)
    first = plan.patches[0].spec
    experiment = definition.experiment
    assert not isinstance(experiment, str)
    if definition.takes_plan:
        argument: Any = plan
    elif any(p.open is not None for p in plan.patches):
        raise click.ClickException(
            f"{definition.id}: the plan has tuned fields, and run(helper, spec)"
            " takes one specification: use run(helper, plan: Plan[Spec])"
        )
    elif len(plan) > 1:
        raise click.ClickException(
            f"{definition.id}: the plan has {len(plan)} patches, and"
            " run(helper, spec) takes one specification: use"
            " run(helper, plan: Plan[Spec]) (or --patch ID)"
        )
    else:
        argument = first
    helper = (
        experiment
        if isinstance(experiment, ExperimentHelper)
        else ExperimentHelper(cast(Any, experiment))
    )
    return LoadedExperiment(
        helper=helper,
        spec=argument,
        metadata=_metadata(definition, first),
        python_path=loaded.python_path,
        module=loaded.module,
        xp_file=loaded.xp_file,
        plan_record=record,
    )


def _metadata(definition: ExperimentDefinition, spec: Any):
    """The experiment's metadata (the specification if it holds them)"""
    from experimaestro.experiments.specification import ExperimentSpecification

    if isinstance(spec, ExperimentSpecification):
        return spec
    return ExperimentSpecification(
        id=definition.id or "",
        title=definition.effective_title,
        description=definition.effective_description,
        tags=list(definition.tags) or None,
    )


# --- YAML files: a single configuration


def single_configuration(
    definition: ExperimentDefinition, configuration: dict, where: str
) -> ExperimentDefinition:
    """The definition whose plan is the configuration of a YAML file

    The values of the file make the only patch of the plan (the definition's
    plan is replaced, its metadata kept).
    """
    from experimaestro.experiments.grid import discover_grid_params, finalize_config
    from experimaestro.utils.config import validate_attrs

    cls = definition._spec_class()
    try:
        spec: Any = validate_attrs(cls, configuration)
    except Exception as e:
        raise click.ClickException(f"Error in the experiment specification:\n\n{e}")
    if discover_grid_params(spec) or getattr(spec, "grid_search", None):
        raise click.ClickException(
            f"{where}: a YAML file gives a single configuration: write the runs"
            " to compare as a plan (an ExperimentDefinition), and their experiment as"
            " run(helper, plan: Plan[Spec])"
        )
    finalize_config(spec)
    names = {f.name for f in attr.fields(cls)}
    patch: Patch = Patch(
        cls,
        [
            Assignment((key,), getattr(spec, key))
            for key in configuration
            if key in names
        ],
    )
    return definition.replace(plan=patch)


def yaml_run_function(run: Any, configuration: dict) -> ExperimentDefinition:
    """The definition of a YAML file (``module:`` or ``file:``) whose ``run``
    function takes the plan: a plan of one patch"""
    definition = ExperimentDefinition(
        experiment=run, id=configuration.get("id") or None
    )
    return single_configuration(definition, configuration, "run(helper, plan)")


def yaml_experiment(reference: str, configuration: dict) -> ExperimentDefinition:
    """The definition of a YAML file with an ``experiment: module:name`` key

    The file gives a single configuration: its values make the only patch of
    the plan. ``name`` is a definition (its plan is replaced, its metadata
    kept) or a run function.
    """
    module_name, _, name = reference.partition(":")
    if not _MODULE_RE.match(module_name) or not name:
        raise click.ClickException(
            f"experiment: {reference!r} is not of the form module:name"
        )
    module = _import_module(module_name)
    if not hasattr(module, name):
        raise click.ClickException(f"experiment: {module_name} has no {name!r}")
    value = getattr(module, name)
    try:
        if isinstance(value, ExperimentDefinition):
            definitions = module_definitions(module)
            if name not in definitions:
                raise click.ClickException(
                    f"experiment: {reference}: the definition is imported from"
                    f" {value.origin}: name it there"
                )
            definition = definitions[name]
        else:
            definition = ExperimentDefinition(
                experiment=value, id=f"{module_name}.{name}"
            )
        definition = _import_experiment(definition)
        definition._spec_class()
    except TypeError as e:
        raise click.ClickException(f"experiment: {reference}: {e}")
    return single_configuration(definition, configuration, reference)
