"""Conversion of YAML experiment files into Python experiment definitions

Each YAML file gives one Python module, with a ``base`` patch holding its
values and, if it can be run, an ``xp`` definition. The ``imports:`` of the YAML
files are kept: the ``base`` patch extends those of the imported files.

Used by ``experimaestro tools refactor yaml-to-plan``.
"""

import importlib.util
import json
import keyword
import logging
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Iterator
from enum import Enum
from pathlib import Path
from pprint import pformat
from typing import Any

import attr
import yaml

from experimaestro.experiments.cli import (
    LoadedExperiment,
    SpecificationLoader,
    load_yaml_experiment,
)
from experimaestro.experiments.grid import GenericParams, generate_grid
from experimaestro.utils.config import deep_merge

from .builders import geometric
from .definition import experiment_class, takes_plan
from .paths import (
    _field_types,
    _strip_grid,
    convert,
    field_type,
    path_types,
    spec_class_of,
)
from .runner import _add_cwd_to_path, file_module_name

logger = logging.getLogger("xpm.plan")

Names = tuple[str, ...]

#: First line of the generated modules
HEADER = '"""Converted from '

#: Fields that are arguments of the definition
METADATA = ("title", "subtitle", "description", "paper", "tags")

#: Fields of YAML files that are not values of the specification
YAML_ONLY = (
    *("id", "file", "module", "experiment", "pythonpath", "parent", "imports"),
    *("pre_experiment", "grid_search"),
)

#: Names used by the generated modules
RESERVED = {
    *("ExperimentDefinition", "Path", "base", "fields", "geometric", "grid"),
    *("p", "patch", "run", "s", "xp"),
}

SKIPPED_FOLDERS = {"__pycache__", "venv", "node_modules"}


class ConversionError(Exception):
    """A YAML file that cannot be converted"""


# --- YAML files


@attr.define(eq=False)
class YamlFile:
    path: Path
    data: dict
    imports: "list[YamlFile]" = attr.Factory(list)
    #: Comments above each key, and at the end of its line
    comments: dict[Names, tuple[list[str], str]] = attr.Factory(dict)

    #: The experiment (None for a file that only holds shared values)
    experiment: "Experiment | None" = None
    #: The specification classes of the experiments using the file
    users: list[type] = attr.Factory(list)

    #: The class of the base patch
    cls: type | None = None
    #: The base patch does not extend those of the imported files
    inline: bool = False
    target: Path | None = None
    module: str = ""

    def chain(self) -> "Iterator[YamlFile]":
        """The files merged, in order (this one is the last)"""
        for imported in self.imports:
            yield from imported.chain()
        yield self

    def merged(self) -> dict:
        result: dict = {}
        for file in self.chain():
            deep_merge(result, yaml.full_load(file.path.read_text()))
        return result


@attr.define(eq=False)
class Experiment:
    configuration: dict
    cls: type
    module: str
    takes_plan: bool
    python_path: list[Path]
    pre_experiment: str | None
    #: The specifications of the YAML file
    specs: list[Any]


def _comments(text: str) -> dict[Names, tuple[list[str], str]]:
    """The comments of the keys of a YAML file"""
    lines = text.splitlines()
    result: dict[Names, tuple[list[str], str]] = {}

    def inline(line: int, column: int) -> str:
        rest = lines[line][column:] if line < len(lines) else ""
        match = re.fullmatch(r"\s*#\s?(.*)", rest) if column > 0 else None
        return match[1].rstrip() if match else ""

    def visit(node: yaml.Node | None, prefix: Names):
        if not isinstance(node, yaml.MappingNode):
            return
        for key, value in node.value:
            path = (*prefix, *str(key.value).split("."))
            above: list[str] = []
            ix = key.start_mark.line - 1
            while ix >= 0 and (not lines[ix].strip() or lines[ix].lstrip()[0] == "#"):
                if comment := lines[ix].strip().lstrip("#").strip():
                    above.insert(0, comment)
                ix -= 1
            if isinstance(value, yaml.ScalarNode) or value.flow_style:
                end = inline(value.end_mark.line, value.end_mark.column)
            else:
                end = inline(key.end_mark.line, key.end_mark.column + 1)
            result[path] = (above, end)
            visit(value, path)

    visit(yaml.compose(text, yaml.FullLoader), ())
    return result


def _import_path(file: Path, imported: str) -> Path:
    path = file.parent / imported
    if not path.exists() and path.suffix != ".yaml":
        path = path.with_suffix(".yaml")
    return path.resolve()


def find_yaml_files(paths: Iterable[Path]) -> list[Path]:
    """The YAML files of a list of files and folders"""
    result: dict[Path, None] = {}
    for path in paths:
        if path.is_dir():
            for file in sorted([*path.rglob("*.yaml"), *path.rglob("*.yml")]):
                parents = file.relative_to(path).parts[:-1]
                if not any(
                    part.startswith(".") or part in SKIPPED_FOLDERS for part in parents
                ):
                    result[file.resolve()] = None
        else:
            result[path.resolve()] = None
    return list(result)


# --- Values


def _is_grid_type(type_: Any) -> bool:
    return _strip_grid(type_) is not type_


def _is_prefix(prefix: Names, path: Names) -> bool:
    return path[: len(prefix)] == prefix


def _walk(cls: type, data: dict, prefix: Names = ()) -> Iterator[tuple[Names, Any]]:
    """The values set by a YAML file (path, value), metadata excepted"""
    for key, value in data.items():
        if not prefix and key in (*YAML_ONLY, *METADATA):
            continue
        nested = spec_class_of(_field_types(cls).get(key))
        path = (*prefix, str(key))
        if nested is not None and isinstance(value, dict):
            yield from _walk(nested, value, path)
        else:
            yield path, value


def _known(cls: type, path: Names) -> bool:
    try:
        path_types(cls, path)
        return True
    except AttributeError:
        return False


def _raw_type(cls: type, path: Names) -> Any:
    """The type of a field (GridSearch included)"""
    owner = cls
    if len(path) > 1:
        nested = spec_class_of(path_types(cls, path[:-1])[-1])
        assert nested is not None
        owner = nested
    return _field_types(owner)[path[-1]]


def _values(cls: type, data: dict) -> dict[Names, Any]:
    """The values set by a YAML file, those of a grid search excepted"""
    result: dict[Names, Any] = {}
    for path, value in _walk(cls, data):
        if not _known(cls, path):
            continue
        if _is_grid_type(_raw_type(cls, path)) and isinstance(value, (list, dict)):
            options = GenericParams.from_any(value).as_list()
            if len(options) > 1:
                continue
            value = options[0]
        _assign(result, path, value)
    return result


def _assign(values: dict[Names, Any], path: Names, value: Any):
    """Assigns a value, as a patch does"""
    for other in list(values):
        if _is_prefix(path, other):
            del values[other]
    values[path] = value


def _literal(value: Any) -> bool:
    match value:
        case None | bool() | int() | str() if not isinstance(value, Enum):
            return True
        case float():
            return value == value and abs(value) != float("inf")
        case list():
            return all(_literal(v) for v in value)
        case dict():
            return all(_literal(k) and _literal(v) for k, v in value.items())
    return False


def _python(cls: type, path: Names, value: Any) -> str:
    """The Python code of a value"""
    try:
        converted = convert(path_types(cls, path)[-1], value)
    except ValueError as e:
        raise ConversionError(f"{'.'.join(path)}: {e}")
    # Otherwise (enum, path, specification...), converted by the patch
    return _code(converted if _literal(converted) else value, ".".join(path))


def _code(value: Any, where: str) -> str:
    if isinstance(value, float) and not _literal(value):
        return f'float("{value}")'
    if not _literal(value):
        raise ConversionError(f"{where}: {value!r} has no Python equivalent")
    if isinstance(value, str):
        # json.dumps: a Python literal, with double quotes
        return json.dumps(value, ensure_ascii=False)
    return pformat(value, width=72, sort_dicts=False)


# --- Grid search


def _path_code(path: Names) -> str:
    return ".".join(("p", *path))


def _grid_axes(cls: type, data: dict) -> dict[Names, GenericParams]:
    """The axes of the grid search of a (merged) YAML file"""
    axes = {
        path: GenericParams.from_any(value)
        for path, value in _walk(cls, data)
        if _known(cls, path)
        and _is_grid_type(_raw_type(cls, path))
        and isinstance(value, (list, dict))
    }
    axes = {path: axis for path, axis in axes.items() if axis.is_grid}
    for key, value in (data.get("grid_search") or {}).items():
        if key != "config_dicts":
            axes[tuple(key.split("."))] = GenericParams.from_any(value)
    return axes


def _grid_code(cls: type, data: dict) -> tuple[str, set[str]]:
    """The code of the grid search of a YAML file, and the names it uses"""
    factors, names = [], set()

    codes = {}
    for path, axis in _grid_axes(cls, data).items():
        if axis.values_range and not axis.values_list:
            codes[path] = f"range{tuple(axis.values_range)}"
            continue
        value_type = path_types(cls, path)[-1]
        values = [convert(value_type, value) for value in axis.as_list()]
        if axis.values_mult and not axis.values_list:
            start, n, factor = (float(x) for x in axis.values_mult)
            if list(geometric(start, int(n), factor)) == values:
                names.add("geometric")
                codes[path] = f"geometric({start!r}, {int(n)}, {factor!r})"
                continue
        unique = []
        for value, raw in zip(values, axis.as_list()):
            if (code := _python(cls, path, raw)) not in unique:
                unique.append(code)
        codes[path] = f"[{', '.join(unique)}]"
    if codes:
        names.add("grid")
        items = [f"{_path_code(path)}: {code}" for path, code in codes.items()]
        if len(codes) == 1:
            ((path, code),) = codes.items()
            factors.append(f"grid({_path_code(path)}, {code})")
        else:
            factors.append("grid({\n        " + ",\n        ".join(items) + ",\n    })")

    if dicts := (data.get("grid_search") or {}).get("config_dicts"):
        names.add("patch")
        patches = []
        for entry in dicts:
            paths = [tuple(key.split(".")) for key in entry]
            items = [
                f"{_path_code(path)}: {_python(cls, path, value)}"
                for path, value in zip(paths, entry.values())
            ]
            patches.append("{" + ", ".join(items) + "}")
        patches = list(dict.fromkeys(patches))
        patches[0] = f"patch({patches[0]})"
        code = "\n        + ".join(patches)
        factors.append(f"({code})" if factors and len(patches) > 1 else code)
    return "\n    * ".join(factors), names


# --- Loading


def _first(values: GenericParams) -> Any:
    return values.as_list()[0]


def _single_values(spec: Any):
    """GridSearch fields with a single value → this value

    It is converted to the type of the field, which YAML files do not do (the
    ``1e-3`` of a ``GridSearch[float]`` is a string).
    """
    for f in attr.fields(type(spec)):
        value = getattr(spec, f.name)
        if isinstance(value, GenericParams):
            if not value.is_grid:
                value_type = field_type(type(spec), f.name)
                setattr(spec, f.name, convert(value_type, _first(value)))
        elif attr.has(type(value)):
            _single_values(value)


def _load_experiment(file: YamlFile, modules: dict[type, str]) -> Experiment:
    """Loads the experiment of a YAML file (its module is imported)"""
    initial_path = [Path(p or ".").resolve() for p in sys.path]
    loaded: LoadedExperiment = load_yaml_experiment(
        str(file.path), [], [], [], None, None, False
    )
    run = loaded.helper
    if loaded.definition is not None:
        run = loaded.definition.experiment
    cls = experiment_class(run)
    if cls is None:
        raise ConversionError(
            "the second parameter of run must be annotated with a specification class"
        )

    # Several imports of a same file give different classes
    merged = file.merged()
    mod = loaded.module
    python_path = {p.resolve() for p in loaded.python_path}
    if loaded.xp_file is not None:
        module, root = file_module_name(loaded.xp_file)
    else:
        module = merged["module"]
        source = Path(mod.__file__).resolve()
        depth = module.count(".") + (source.name == "__init__.py")
        root = source.parents[depth]
    if root not in initial_path:
        python_path.add(root)

    for base in cls.__mro__:
        if attr.has(base):
            is_local = base.__module__ == mod.__name__
            modules.setdefault(base, module if is_local else base.__module__)
    key = (modules[cls], cls.__qualname__)
    for other in modules:
        if (modules[other], other.__qualname__) == key:
            cls = other
            break

    if loaded.definition is not None:
        specs = [p.spec for p in loaded.definition.resolve().patches]
    else:
        _single_values(loaded.spec)
        specs = generate_grid(loaded.spec)[0]

    # As read from the YAML files (files: as absolute paths)
    loader = SpecificationLoader()
    loader.load(file.path)
    configuration: dict = {}
    for data in loader.yamls:
        deep_merge(configuration, data)
    return Experiment(
        configuration=configuration,
        cls=cls,
        module=module,
        takes_plan=takes_plan(run),
        python_path=sorted(python_path),
        pre_experiment=_pre_experiment_module(configuration.get("pre_experiment")),
        specs=specs,
    )


def _pre_experiment_module(pre_experiment: str | None) -> str | None:
    if not pre_experiment:
        return None
    path = Path(pre_experiment)
    return file_module_name(path)[0] if path.exists() else pre_experiment


# --- Conversion


@attr.define
class Result:
    #: The generated modules (path → code)
    modules: dict[Path, str] = attr.Factory(dict)
    #: The experiments (generated module → the YAML file)
    experiments: dict[Path, YamlFile] = attr.Factory(dict)
    #: The files that were not converted (path → reason)
    errors: dict[Path, str] = attr.Factory(dict)
    skipped: dict[Path, str] = attr.Factory(dict)
    notes: list[str] = attr.Factory(list)


def _identifier(name: str) -> str:
    name = re.sub(r"\W", "_", name)
    if name[:1].isdigit():
        name = f"_{name}"
    return f"{name}_" if keyword.iskeyword(name) else name


class Converter:
    def __init__(self, output: Path | None = None):
        self.output = output.resolve() if output else None
        self.files: dict[Path, YamlFile] = {}
        #: The module to import each class from
        self.class_modules: dict[type, str] = {}
        self.result = Result()

    def convert(self, paths: Iterable[Path]) -> Result:
        """Converts YAML files (nothing is written)"""
        _add_cwd_to_path()
        for path in find_yaml_files(paths):
            try:
                self.read(path, ())
            except Exception as e:
                self.result.errors[path] = str(e)
        for file in self.files.values():
            self.load(file)

        needed = [file for file in self.files.values() if file.users]
        for file in self.files.values():
            if not file.users and file.path not in self.result.errors:
                self.result.skipped.setdefault(
                    file.path, "not an experiment, nor imported by one"
                )
        for file in needed:
            file.cls = self.patch_class(file)
        self.set_targets(needed)
        for file in needed:
            file.inline = self.must_inline(file)
        # The experiments, and the files whose patch they extend
        used: dict[YamlFile, None] = {}
        stack = [file for file in needed if file.experiment is not None]
        while stack:
            file = stack.pop()
            used[file] = None
            if not file.inline:
                stack.extend(f for f in file.imports if f not in used)
        for file in (f for f in needed if f in used):
            assert file.target is not None
            try:
                self.result.modules[file.target] = self.generate(file)
            except Exception as e:
                self.result.errors[file.path] = str(e)
                continue
            if file.experiment is not None:
                self.result.experiments[file.target] = file
        self.drop_broken(needed)
        return self.result

    def drop_broken(self, files: list[YamlFile]):
        """A file importing one that was not converted is not either"""
        changed = True
        while changed:
            changed = False
            for file in files:
                if file.inline or file.target not in self.result.modules:
                    continue
                for imported in file.imports:
                    if imported.target not in self.result.modules:
                        self.result.errors[file.path] = (
                            f"it imports {_relative(imported.path)}, not converted"
                        )
                        del self.result.modules[file.target]
                        self.result.experiments.pop(file.target, None)
                        changed = True
                        break

    def read(self, path: Path, parents: tuple[Path, ...]) -> YamlFile | None:
        """Reads a YAML file and those it imports"""
        if path in parents:
            raise ConversionError("it imports itself")
        if path in self.files:
            return self.files[path]
        text = path.read_text()
        data = yaml.full_load(text)
        if not isinstance(data, dict):
            self.result.skipped[path] = "not an experiment"
            return None
        imports = data.get("imports") or (
            [data["parent"]] if data.get("parent") else []
        )
        file = YamlFile(path, data, comments=_comments(text))
        if not isinstance(imports, list):
            raise ConversionError("imports: is not a list")
        for name in imports:
            imported = self.read(_import_path(path, name), (*parents, path))
            if imported is not None:
                file.imports.append(imported)
        self.files[path] = file
        return file

    def load(self, file: YamlFile):
        """Loads the experiment of a file that can be run"""
        merged = file.merged()
        if isinstance(merged.get("experiment"), str) and ":" in merged["experiment"]:
            self.result.skipped[file.path] = (
                "already a configuration of a Python experiment"
            )
            return
        if not merged.get("id") or not (merged.get("module") or merged.get("file")):
            return
        try:
            file.experiment = _load_experiment(file, self.class_modules)
        except (Exception, SystemExit) as e:
            message = getattr(e, "message", None) or f"{type(e).__name__}: {e}"
            self.result.errors[file.path] = f"cannot be loaded: {message}"
            return
        for used in file.chain():
            if file.experiment.cls not in used.users:
                used.users.append(file.experiment.cls)

    def patch_class(self, file: YamlFile) -> type | None:
        """The class of the base patch of a file: all its users must be
        subclasses, and it must have all the fields the file sets"""
        paths = {
            path
            for cls in file.users
            for path, _ in _walk(cls, file.data)
            if _known(cls, path)
        }
        for cls in file.users[0].__mro__:
            if (
                attr.has(cls)
                and cls in self.class_modules
                and all(issubclass(user, cls) for user in file.users)
                and all(_known(cls, path) for path in paths)
            ):
                return cls
        return None

    def must_inline(self, file: YamlFile) -> bool:
        """Whether extending the patches of the imported files is not possible
        (no class is suitable), or does not give the values of the merged YAML
        files (e.g. the dictionaries are merged)"""
        # Files with an experiment always have their class
        if file.cls is None:
            file.cls = file.experiment.cls if file.experiment else None
            return True
        for imported in file.imports:
            if (
                imported.cls is None
                or self.patch_class(imported) is None
                or not issubclass(file.cls, imported.cls)
            ):
                return True
        values: dict[Names, Any] = {}
        for used in file.chain():
            for path, value in _values(file.cls, used.data).items():
                _assign(values, path, value)
        grid = set(_grid_axes(file.cls, file.merged()))
        expected = _values(file.cls, file.merged())
        return {k: v for k, v in values.items() if k not in grid} != {
            k: v for k, v in expected.items() if k not in grid
        }

    def set_targets(self, files: list[YamlFile]):
        """The Python module of each file"""
        if not files:
            return
        top = Path(os.path.commonpath([file.path.parent for file in files]))
        cwd = Path.cwd().resolve()
        used: set[Path] = set()
        for file in files:
            if self.output is not None:
                root, relative = self.output, file.path.parent.relative_to(top)
            elif file.path.is_relative_to(cwd):
                root, relative = cwd, file.path.parent.relative_to(cwd)
            else:
                root, relative = file.path.parent, Path()
            folder = root.joinpath(*(_identifier(part) for part in relative.parts))
            name = stem = _identifier(file.path.stem)
            ix = 1
            while (target := folder / f"{name}.py") in used or _is_foreign(
                target, file
            ):
                ix += 1
                name = f"{stem}_xp" if ix == 2 else f"{stem}_xp{ix - 1}"
            used.add(target)
            file.target = target
            file.module = file_module_name(target)[0]

    # --- Code

    def generate(self, file: YamlFile) -> str:
        """The code of a module"""
        cls, experiment = file.cls, file.experiment
        assert cls is not None
        merged = file.merged()
        imports: dict[str, set[str]] = {}
        plan_names: set[str] = set()

        # The patch of the values of this file
        data = merged if file.inline else file.data
        values = _values(cls, data)
        comments = dict(file.comments)
        if file.inline:
            for used in file.chain():
                comments.update(used.comments)
        parents = [] if file.inline else file.imports
        aliases = self.aliases(parents, cls)
        has_base = bool(values or parents)

        body = []
        commented: set[Names] = set()
        if values:
            plan_names.add("patch")
            imports.setdefault(self.class_modules[cls], set()).add(cls.__name__)
            extends = " >> ".join(aliases.values())
            body.append(f"@patch(extends={extends})" if extends else "@patch")
            body.append(f"def base(s: {cls.__name__}):")
            for path, value in values.items():
                for n in range(1, len(path) + 1):
                    if path[:n] in comments and path[:n] not in commented:
                        commented.add(path[:n])
                        above, end = comments[path[:n]]
                        lines = [*above, *([end] if end and n < len(path) else [])]
                        body.extend(f"    # {line}" for line in lines)
                code = _python(cls, path, value).replace("\n", "\n    ")
                end = comments.get(path, ([], ""))[1]
                body.append(
                    f"    s.{'.'.join(path)} = {code}" + (f"  # {end}" if end else "")
                )
        elif parents:
            body.append(f"base = {' >> '.join(aliases.values())}")

        # The comments of the other keys (metadata, grid search)
        notes = [
            line
            for path, (above, end) in file.comments.items()
            if not any(_is_prefix(v, path) or _is_prefix(path, v) for v in values)
            for line in (*above, *([f"{'.'.join(path)}: {end}"] if end else []))
        ]

        definition: list[str] = []
        uses_fields = False
        if experiment is not None:
            plan_names.add("ExperimentDefinition")
            imports.setdefault(experiment.module, set()).add("run")
            grid_code, grid_names = _grid_code(experiment.cls, merged)
            plan_names |= grid_names
            uses_fields = bool(grid_code)
            if uses_fields:
                plan_names.add("fields")
                module = self.class_modules[experiment.cls]
                imports.setdefault(module, set()).add(experiment.cls.__name__)
            plan = " >> ".join(
                (["base"] if has_base else []) + ([grid_code] * uses_fields)
            )
            definition = self.definition(file, experiment, plan)

        # Assembles the module
        lines = [_header(file), ""]
        if experiment is not None and experiment.pre_experiment:
            lines += [
                f"import {experiment.pre_experiment}  # noqa: F401  # isort: skip"
                " (must come first)",
                "",
            ]
        if any("Path(" in line for line in definition):
            lines += ["from pathlib import Path", ""]
        if plan_names:
            lines += [
                "from experimaestro.experiments.plan import "
                + _import_names(sorted(plan_names)),
                "",
            ]
        for module in sorted(imports):
            lines.append(
                f"from {module} import {_import_names(sorted(imports[module]))}"
            )
        for parent, alias in aliases.items():
            lines.append(f"from {parent.module} import base as {alias}")
        lines += [""] + [f"# {note}" for note in notes] + ([""] if notes else [])
        if uses_fields:
            assert experiment is not None
            lines += [f"p = fields({experiment.cls.__name__})", ""]
        if body:
            lines += ["", *body, "", ""]
        elif experiment is None:
            # Imported, but holds no value
            lines += ["from experimaestro.experiments.plan import patch", ""]
            lines += ["base = patch({})"]
        lines += definition
        self.report(file)
        code = re.sub(r"\n{4,}", "\n\n\n", "\n".join(lines)).rstrip() + "\n"
        compile(code, str(file.target), "exec")
        return code

    def definition(
        self, file: YamlFile, experiment: Experiment, plan: str
    ) -> list[str]:
        assert file.target is not None
        configuration = experiment.configuration
        lines = ["xp = ExperimentDefinition("]
        lines.append(f"    id={_code(configuration['id'], 'id')},")
        for name in METADATA:
            if value := configuration.get(name):
                if name == "tags":
                    code = f"({', '.join(_code(tag, name) for tag in value)},)"
                else:
                    code = _code(value, name)
                lines.append(f"    {name}={code},")
        if experiment.python_path:
            paths = [
                f'Path(__file__).parent / "{relative}"'
                if (
                    relative := Path(
                        os.path.relpath(path, file.target.parent)
                    ).as_posix()
                )
                != "."
                else "Path(__file__).parent"
                for path in experiment.python_path
            ]
            lines.append(f"    pythonpath=({', '.join(paths)},),")
        lines.append("    experiment=run,")
        if plan:
            lines.append(f"    plan={plan},")
        return [*lines, ")"]

    def aliases(self, parents: list[YamlFile], cls: type) -> dict[YamlFile, str]:
        """The names of the patches of the imported files"""
        result: dict[YamlFile, str] = {}
        taken = {*RESERVED, cls.__name__}
        for parent in parents:
            stem = _identifier(parent.path.stem).strip("_") or "shared"
            name, ix = f"{stem}_base", 1
            while name in taken:
                ix += 1
                name = f"{stem}_base{ix}"
            taken.add(name)
            result[parent] = _identifier(name)
        return result

    def report(self, file: YamlFile):
        """Notes about the conversion of a file"""
        name = _relative(file.path)
        experiment = file.experiment
        if file.inline and file.imports:
            self.result.notes.append(
                f"{name}: the values of the files it imports are copied"
            )
        unknown = {
            ".".join(path)
            for path, _ in _walk(file.users[0], file.data)
            if not any(_known(cls, path) for cls in file.users)
        }
        if unknown:
            self.result.notes.append(
                f"{name}: unknown fields are dropped ({', '.join(sorted(unknown))})"
            )
        if experiment and len(experiment.specs) > 1 and not experiment.takes_plan:
            note = (
                f"{experiment.module}: run(helper, spec) must become"
                f" run(helper, plan: Plan[{experiment.cls.__name__}]) (grid search)"
            )
            if note not in self.result.notes:
                self.result.notes.append(note)


def _import_names(names: list[str]) -> str:
    code = ", ".join(names)
    return code if len(code) < 45 else f"(\n    {', '.join(names)},\n)"


def _relative(path: Path) -> str:
    try:
        return path.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _header(file: YamlFile) -> str:
    return f'{HEADER}{_relative(file.path)}"""'


def _is_foreign(target: Path, file: YamlFile) -> bool:
    """Whether a file exists, and does not come from the conversion of ``file``"""
    return target.exists() and target.read_text().split("\n")[0] != _header(file)


# --- Removing the YAML files


def _imported_files(path: Path) -> set[Path]:
    """The files imported by a YAML file (if it can be read)"""
    try:
        data = yaml.full_load(path.read_text())
        imports = data.get("imports") or [data.get("parent")]
        return {_import_path(path, name) for name in imports if name}
    except Exception:
        return set()


def removable(
    converter: Converter, paths: Iterable[Path], failures: Iterable[Path] = ()
) -> list[Path]:
    """The YAML files that are not needed any more

    Those of ``paths`` that were converted (without ``failures``), and that are
    not imported by a YAML file that remains (in their git repository, or in the
    current folder).
    """
    result = converter.result
    failed = {result.experiments[target].path for target in failures}
    candidates = {
        path
        for path in find_yaml_files(paths)
        if (file := converter.files.get(path)) is not None
        and file.users
        and path not in result.errors
        and path not in failed
    }
    roots = {Path.cwd().resolve(), *(path.parent for path in candidates)}
    roots |= {root for path in candidates if (root := git_root(path)) is not None}
    imports = {path: _imported_files(path) for path in find_yaml_files(roots)}
    imports |= {path: _imported_files(path) for path in converter.files}

    changed = True
    while changed:
        remaining = set().union(
            *(files for path, files in imports.items() if path not in candidates)
        )
        changed = bool(candidates & remaining)
        candidates -= remaining
    return sorted(candidates)


def _git(path: Path, *args: str) -> str | None:
    """The output of a git command, in the folder of a file (None if it fails)"""
    try:
        process = subprocess.run(
            ["git", "-C", str(path.parent), *args], capture_output=True, text=True
        )
    except OSError:
        return None  # No git
    return process.stdout if process.returncode == 0 else None


def git_root(path: Path) -> Path | None:
    root = _git(path, "rev-parse", "--show-toplevel")
    return Path(root.rstrip("\n")).resolve() if root else None


def not_in_git(path: Path) -> str | None:
    """Why a file could not be restored with git (None if it could be)"""
    if git_root(path) is None:
        return "not in a git repository"
    if _git(path, "ls-files", "--error-unmatch", "--", path.name) is None:
        return "not tracked by git"
    if _git(path, "diff", "--quiet", "HEAD", "--", path.name) is None:
        return "not committed"
    return None


# --- Verification


def _normalized(value: Any, root: bool = False) -> Any:
    """A specification as JSON"""
    if isinstance(value, GenericParams):
        return _normalized(_first(value))
    if isinstance(value, Enum):
        return value.value
    if attr.has(type(value)):
        return {
            f.name: _normalized(getattr(value, f.name))
            for f in attr.fields(type(value))
            if not (root and f.name in YAML_ONLY and f.name != "id")
        }
    if isinstance(value, dict):
        return {str(k): _normalized(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalized(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(json.dumps(_normalized(v)) for v in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value) if isinstance(value, Path) else repr(value)


def _check(output: str, files: list[str]):
    """Writes the specifications of Python experiments (run as a process)"""
    from .runner import PlanTarget, load_definitions

    result: dict[str, Any] = {}
    for file in files:
        try:
            definition = load_definitions(
                PlanTarget(None, ["xp"], Path(file))
            ).definition
            patches = definition.resolve().patches
            result[file] = [_normalized(p.spec, root=True) for p in patches]
        except BaseException as e:
            result[file] = getattr(e, "message", None) or f"{type(e).__name__}: {e}"
    Path(output).write_text(json.dumps(result))


def _differences(expected: Any, found: Any, path: str = "") -> Iterator[str]:
    if isinstance(expected, dict) and isinstance(found, dict):
        for key in {**expected, **found}:
            name = f"{path}.{key}" if path else key
            yield from _differences(expected.get(key), found.get(key), name)
    elif expected != found:
        yield f"{path}: {expected!r} in the YAML file, {found!r} in Python"


def verify(result: Result) -> dict[Path, str]:
    """Checks that the modules (already written) give the specifications of
    the YAML files; returns the errors"""
    if not result.experiments:
        return {}
    # A module changed less than a second ago might be read from its cache
    for path in result.modules:
        Path(importlib.util.cache_from_source(str(path))).unlink(missing_ok=True)

    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / "specs.json"
        process = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from experimaestro.experiments.plan.from_yaml import"
                " _check; _check(sys.argv[1], sys.argv[2:])",
                str(output),
                *(str(path) for path in result.experiments),
            ],
            capture_output=True,
            text=True,
        )
        if not output.exists():
            error = (process.stderr.strip().splitlines() or ["unknown error"])[-1]
            return {path: error for path in result.experiments}
        found = json.loads(output.read_text())

    errors = {}
    for path, file in result.experiments.items():
        assert file.experiment is not None
        specs = found[str(path)]
        if isinstance(specs, str):
            errors[path] = specs
            continue
        # Through JSON, as the others
        expected = json.loads(
            json.dumps([_normalized(s, root=True) for s in file.experiment.specs])
        )
        missing = [s for s in expected if s not in specs]
        extra = [s for s in specs if s not in expected]
        if len(expected) != len(specs):
            errors[path] = (
                f"{len(expected)} specifications in the YAML file,"
                f" {len(specs)} in Python"
            )
        elif missing:
            errors[path] = "; ".join(list(_differences(missing[0], extra[0]))[:5])
    return errors
