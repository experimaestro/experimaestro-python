"""Running definitions from the command line (``experimaestro run``)"""

import copy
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

from experimaestro.experiments.cli import (
    ExperimentHelper,
    LoadedExperiment,
    run_pre_experiment,
)

from .definition import ExperimentDef, fill_doc_metadata, is_study, study_class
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
from .plan import Assignment, Patch, Plan, PlanConflict, Product, Variants
from .resolve import PlanError, ResolvedPatch, _format_value
from .scope import ResolvedPlan

logger = logging.getLogger("xpm.plan")

_MODULE_RE = re.compile(r"^[A-Za-z_][\w]*(\.[A-Za-z_][\w]*)*$")


@attr.define
class PlanTarget:
    module: str
    #: Names of the definitions (None: list them)
    names: list[str] | None


@attr.define(kw_only=True)
class PlanOptions:
    list_patches: bool = False
    patches: list[str] = attr.Factory(list)
    show: bool = False
    extra_conf: list[str] = attr.Factory(list)
    argv: list[str] = attr.Factory(list)


def plan_target(argument: str) -> PlanTarget | None:
    """The plan module and definitions named on the command line

    None if the argument is a YAML file.
    """
    path = Path(argument)
    if (
        path.suffix in (".yaml", ".yml")
        or path.exists()
        or path.with_suffix(".yaml").exists()
    ):
        return None
    module, _, names = argument.partition(":")
    if not _MODULE_RE.match(module):
        return None
    if not names:
        return PlanTarget(module, None)
    return PlanTarget(module, [n.strip() for n in names.split(",") if n.strip()])


def module_definitions(module: Any) -> dict[str, ExperimentDef]:
    """The definitions of a module, with their default ids"""
    result: dict[str, ExperimentDef] = {}
    ids: dict[str, str] = {}
    for name, value in vars(module).items():
        if not isinstance(value, ExperimentDef):
            continue
        xp_id = value.id or f"{module.__name__}.{name}"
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


def _import_module(name: str):
    """Imports a plan module (the current directory is in the Python path)"""
    if "" not in sys.path and str(Path.cwd()) not in sys.path:
        sys.path.insert(0, str(Path.cwd()))
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as e:
        raise click.ClickException(f"{name} is neither a YAML file nor a module: {e}")


def load_definitions(target: PlanTarget):
    """Imports the plan module, and gives the definition to run"""
    module = _import_module(target.module)
    definitions = module_definitions(module)

    if target.names is None:
        if not definitions:
            raise click.ClickException(f"{target.module} defines no ExperimentDef")
        width = max(len(name) for name in definitions)
        for name, definition in definitions.items():
            title = definition.effective_title
            title = f"  {title}" if title else ""
            print(f"{name:<{width}}  {definition.id}{title}")  # noqa: T201
        sys.exit(0)

    if len(target.names) > 1:
        raise click.UsageError(
            "running several definitions in one process is not supported yet:"
            " run them one by one"
        )
    name = target.names[0]
    if name not in definitions:
        known = ", ".join(definitions) or "none"
        raise click.ClickException(
            f"{target.module} has no definition {name!r} (definitions: {known})"
        )
    definition = definitions[name]
    return LoadedExperiment(
        definition=definition,
        from_yaml=False,
        reference=f"{target.module}:{name}",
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


def _check_not_varied(resolved: ResolvedPlan, extra: Patch):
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
    return " ".join(
        text
        for k, v in patch.tags.items()
        if (text := f"{k}={_format_value(v)}") not in in_id
    )


def format_patches(resolved: ResolvedPlan) -> str:
    patches = resolved.patches
    width = max(len(p.id) for p in patches)
    lines = []
    for p in patches:
        tags = _tags_line(p)
        lines.append(f"{p.id:<{width}}  {tags}".rstrip() if tags else p.id)
    return "\n".join(lines)


def format_show(resolved: ResolvedPlan) -> str:
    import yaml

    specs = [p.spec for p in resolved.patches]
    out = [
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


def format_yaml_file(reference: str, patch: ResolvedPatch) -> str:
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
        [
            f"# Patch {patch.id} of {reference}",
            yaml.safe_dump({"experiment": reference}, sort_keys=False).rstrip(),
            yaml.safe_dump(values, sort_keys=False).rstrip(),
        ]
    )


def plan_record(
    definition: ExperimentDef, resolved: ResolvedPlan, argv: list[str]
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


def _import_experiment(definition: ExperimentDef) -> ExperimentDef:
    """Imports an experiment given as ``module:name``"""
    experiment = definition.experiment
    if not isinstance(experiment, str):
        return definition
    module, _, name = experiment.partition(":")
    value = getattr(importlib.import_module(module), name)
    return dataclasses.replace(definition, experiment=value)


def prepare_definition(loaded, options: PlanOptions):
    """Resolves the plan of a definition, and gives the helper running it"""
    definition: ExperimentDef = loaded.definition
    for path in loaded.python_path:
        if str(path) not in sys.path:
            sys.path.append(str(path))
    if not loaded.from_yaml:
        run_pre_experiment(definition.pre_experiment)
    definition = _import_experiment(definition)
    cls = definition._spec_class()

    try:
        extra = command_line_patch(cls, options.extra_conf)
        resolved = definition.resolve()
        if extra is not None:
            _check_not_varied(resolved, extra)
            resolved = definition.resolve(extra)
    except ExceptionGroup:
        raise
    except (PlanError, PlanConflict, InvalidValue, UnknownField, TypeError) as e:
        raise click.ClickException(f"{definition.id}: {e}")

    if options.patches:
        by_id = {p.id: p for p in resolved.patches}
        unknown = [i for i in options.patches if i not in by_id]
        if unknown:
            raise click.UsageError(
                f"unknown patch {', '.join(unknown)}; the patches are:\n"
                + format_patches(resolved)
            )
        resolved = ResolvedPlan(cls, [by_id[i] for i in options.patches])

    if options.list_patches:
        print(format_patches(resolved))  # noqa: T201
        sys.exit(0)
    if options.show:
        if len(resolved) == 1 and loaded.reference is not None:
            print(format_yaml_file(loaded.reference, resolved.patches[0]))  # noqa: T201
        else:
            print(format_show(resolved))  # noqa: T201
        sys.exit(0)

    record = plan_record(definition, resolved, options.argv)
    first = resolved.patches[0].spec
    helper: ExperimentHelper
    if isinstance(definition.experiment, type) and is_study(definition.experiment):
        helper = PlanHelper(definition.experiment, resolved, record)
    else:
        if len(resolved) > 1:
            raise click.ClickException(
                f"{definition.id}: the plan has {len(resolved)} patches, and"
                " run(helper, spec) takes one specification: use a Study (or"
                " --patch ID)"
            )
        experiment = definition.experiment
        assert not isinstance(experiment, str)
        helper = (
            experiment
            if isinstance(experiment, ExperimentHelper)
            else ExperimentHelper(cast(Any, experiment))
        )
    return LoadedExperiment(
        helper=helper,
        spec=first,
        metadata=_metadata(definition, first),
        python_path=loaded.python_path,
        module=loaded.module,
        xp_file=loaded.xp_file,
    )


def _metadata(definition: ExperimentDef, spec: Any):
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


class PlanHelper(ExperimentHelper):
    """Runs a study with the resolved plan"""

    def __init__(self, study: type, resolved: ResolvedPlan, record: dict):
        super().__init__(self._run_study)
        self.study = study
        self.resolved = resolved
        self.record = record

    def _run_study(self, helper, spec):
        raise AssertionError("not called")

    def run(self, args: list[str], spec):
        if args:
            raise click.UsageError(f"unexpected arguments: {' '.join(args)}")
        workdir = getattr(self.xp, "workdir", None)
        if workdir is not None and Path(workdir).is_dir():
            (Path(workdir) / "plan.json").write_text(json.dumps(self.record, indent=2))
        self.study().run(self, self.resolved)


# --- YAML files of a study


def yaml_definition(study: type, configuration: dict) -> ExperimentDef:
    """The definition of a YAML file whose experiment is a study

    Field values (and imports) give a patch ``base``, the grid search (the
    ``grid_search:`` block and ``GridSearch[T]`` values, deprecated) a plan
    ``axes``, and the plan is ``base >> axes``.
    """
    from experimaestro.experiments.grid import (
        GenericParams,
        discover_grid_params,
        finalize_config,
        set_nested_attr,
    )
    from experimaestro.utils.config import validate_attrs

    from .builders import grid

    cls = study_class(study)
    assert cls is not None
    try:
        spec: Any = validate_attrs(cls, configuration)
    except Exception as e:
        raise click.ClickException(f"Error in the experiment specification:\n\n{e}")

    axes: dict[str, list[Any]] = {
        path: gp.as_list() for path, gp in discover_grid_params(spec).items()
    }
    config_dicts = None
    if getattr(spec, "grid_search", None):
        explicit = dict(spec.grid_search)
        config_dicts = explicit.pop("config_dicts", None)
        for path, value in explicit.items():
            gp = (
                value
                if isinstance(value, GenericParams)
                else GenericParams.from_any(value)
            )
            axes[path] = gp.as_list()

    if config_dicts or any(len(values) > 1 for values in axes.values()):
        from experimaestro.experiments.grid import warn_grid_deprecated

        warn_grid_deprecated("the grid search of a YAML file", stacklevel=2)

    base_spec = copy.deepcopy(spec)
    for path, values in axes.items():
        set_nested_attr(base_spec, path, values[0])
    if hasattr(base_spec, "grid_search"):
        base_spec.grid_search = None
    fill_doc_metadata(base_spec, study)
    finalize_config(base_spec)
    base: Patch = Patch(
        cls,
        [Assignment((f.name,), getattr(base_spec, f.name)) for f in attr.fields(cls)],
    )

    plans: list[Plan] = []
    try:
        for path, values in axes.items():
            if len(values) > 1:
                plans.append(grid(string_path(cls, path), values))
        if config_dicts:
            if isinstance(config_dicts, GenericParams):
                config_dicts = config_dicts.values_list
            entries: list[Plan] = []
            for entry in config_dicts or []:
                entries.append(
                    Patch(
                        cls,
                        [
                            Assignment(
                                path_names(p := string_path(cls, key)),
                                convert(path_type(p), value),
                                tag=True,
                            )
                            for key, value in entry.items()
                        ],
                    )
                )
            plans.append(Variants(entries))
    except (UnknownField, InvalidValue) as e:
        raise click.ClickException(f"grid search: {e}")

    plan: Plan = base
    if plans:
        axes_plan = plans[0]
        for other in plans[1:]:
            axes_plan = Product(axes_plan, other, strict=True)
        plan = Product(base, axes_plan, strict=False)
    return ExperimentDef(
        experiment=study, plan=plan, id=getattr(spec, "id", None) or None
    )


def yaml_experiment(reference: str, configuration: dict) -> ExperimentDef:
    """The definition of a YAML file with an ``experiment: module:name`` key

    The file gives a single configuration: its values make the only patch of
    the plan. ``name`` is a definition (its plan is replaced, its metadata
    kept), a :class:`Study` or a ``run(helper, spec)`` function.
    """
    from experimaestro.experiments.grid import discover_grid_params, finalize_config
    from experimaestro.utils.config import validate_attrs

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
        if isinstance(value, ExperimentDef):
            definition = module_definitions(module)[name]
        else:
            definition = ExperimentDef(experiment=value, id=f"{module_name}.{name}")
        definition = _import_experiment(definition)
        cls = definition._spec_class()
    except TypeError as e:
        raise click.ClickException(f"experiment: {reference}: {e}")

    try:
        spec: Any = validate_attrs(cls, configuration)
    except Exception as e:
        raise click.ClickException(f"Error in the experiment specification:\n\n{e}")
    if discover_grid_params(spec) or getattr(spec, "grid_search", None):
        raise click.ClickException(
            "a YAML file with experiment: gives a single configuration:"
            f" write the grid search in the plan ({reference})"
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
