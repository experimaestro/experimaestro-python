"""Plan expressions as text: ``base >> penalties + checks``

Each plan records how it was written (its *source*: an operator and its
operands, a method call, a ``grid``, ...); :func:`render` writes it back as a
Python expression, with parentheses only where Python precedence needs them.
Plans held in variables are written with the variable name when a mapping
``id(plan) → name`` is given (see :func:`module_names`).
"""

import json
import sys
from collections.abc import Callable, Iterable, Mapping
from enum import Enum
from pathlib import Path
from types import ModuleType
from typing import Any

import attr

#: A grid with more values is abbreviated
MAX_VALUES = 6

#: Precedence of the operators (Python's), and of atoms
PRECEDENCE = {">>": 1, "+": 2, "*": 3}
ATOM = 4


# --- Sources: how a plan was written

#: An argument: rendered text, or a plan (rendered when needed)
Argument = Any


@attr.frozen(eq=False)
class Leaf:
    """Text standing for the plan (``base``, ``grid(lr, [0.1, 0.2])``)"""

    text: str


@attr.frozen(eq=False)
class BinOp:
    """``left op right``"""

    op: str
    left: Any
    right: Any


@attr.frozen(eq=False)
class Call:
    """``name(arguments)``"""

    name: str
    arguments: tuple[Argument, ...]


@attr.frozen(eq=False)
class Method:
    """``inner.name(arguments)``"""

    inner: Any
    name: str
    arguments: tuple[Argument, ...]


@attr.frozen(eq=False)
class Dict:
    """``{path: value, ...}`` (a value may be a plan)"""

    items: tuple[tuple[str, Argument], ...]


@attr.frozen(eq=False)
class FromRecorder:
    """The patch of a recorder (``q = patch(S); q.lr = 0.1``)"""

    recorder: Any


Source = Leaf | BinOp | Call | Method | Dict | FromRecorder


# --- Text of the leaves


def value_text(value: Any) -> str:
    """A value as written in a patch"""
    if isinstance(value, Enum):
        return f"{type(value).__name__}.{value.name}"
    return repr(value)


def values_text(values: Iterable[Any]) -> str:
    """A list of values (more than MAX_VALUES: the first ones and the last)"""
    values = list(values)
    texts = [value_text(v) for v in values]
    if len(texts) > MAX_VALUES:
        hidden = len(texts) - 4
        texts = texts[:3] + [f"<{hidden} more>"] + texts[-1:]
    return f"[{', '.join(texts)}]"


def path_text(path: Any) -> str:
    """A typed path (``encoder.features``) or a group"""
    from .paths import Group

    if isinstance(path, Group):
        return repr(path)
    return str(path)


def function_text(fn: Callable) -> str:
    """The name of a function (``lambda`` for a lambda)"""
    name = getattr(fn, "__name__", None) or type(fn).__name__
    return "lambda" if name == "<lambda>" else name


# --- Rendering


class _Renderer:
    def __init__(self, names: Mapping[int, str]):
        self.names = names

    def argument(self, value: Argument) -> str:
        if isinstance(value, str):
            return value
        return self.node(value)[0]

    def arguments(self, values: tuple[Argument, ...]) -> str:
        return ", ".join(self.argument(v) for v in values)

    def node(self, obj: Any, root: bool = False) -> tuple[str, int]:
        """The text of a plan (or recorder), and its precedence"""
        from .patch import Recorder
        from .plan import Patch

        if not root and (name := self.names.get(id(obj))) is not None:
            return name, ATOM
        if isinstance(obj, Recorder):
            return self.patch(obj._sink.patch()), ATOM

        match obj.source:
            case Leaf(text):
                return text, ATOM
            case BinOp(op, left, right):
                precedence = PRECEDENCE[op]
                left_text, left_precedence = self.node(left)
                right_text, right_precedence = self.node(right)
                # Left-associative: a right operand of the same precedence
                # needs parentheses
                if left_precedence < precedence:
                    left_text = f"({left_text})"
                if right_precedence <= precedence:
                    right_text = f"({right_text})"
                return f"{left_text} {op} {right_text}", precedence
            case Call(name, arguments):
                return f"{name}({self.arguments(arguments)})", ATOM
            case Method(inner, name, arguments):
                inner_text, inner_precedence = self.node(inner)
                if inner_precedence < ATOM:
                    inner_text = f"({inner_text})"
                return f"{inner_text}.{name}({self.arguments(arguments)})", ATOM
            case Dict(items):
                body = ", ".join(f"{k}: {self.argument(v)}" for k, v in items)
                return f"{{{body}}}", ATOM
            case FromRecorder(recorder):
                # Its name, or its assignments
                return self.node(recorder, root=root)
            case None if isinstance(obj, Patch):
                return self.patch(obj), ATOM
        return repr(obj), ATOM

    def patch(self, q: Any) -> str:
        """A patch written without its source: its assignments"""
        body = ", ".join(f"{a.path}: {value_text(a.value)}" for a in q.assignments)
        if q.pending:
            body += ", ..." if body else "..."
        text = f"{{{body}}}"
        if q.names:
            text = f"named({json.dumps('-'.join(q.names))}, {text})"
        return text


def render(plan: Any, names: Mapping[int, str] | None = None) -> str:
    """The expression of a plan

    ``names`` maps ``id(obj)`` to a variable name: a plan (or recorder) found
    there is written with this name, except the plan rendered itself.
    """
    return _Renderer(names or {}).node(plan, root=True)[0]


def _labels(values: Mapping[str, Any], prefix: str = "") -> dict[int, str]:
    from .definition import ExperimentDefinition
    from .patch import Recorder
    from .plan import PlanExpr

    result: dict[int, str] = {}
    for name, value in values.items():
        if name.startswith("_"):
            continue
        if isinstance(value, (PlanExpr, Recorder)):
            result.setdefault(id(value), f"{prefix}{name}")
        elif isinstance(value, ExperimentDefinition):
            result.setdefault(id(value.plan), f"{prefix}{name}.plan")
    return result


def _library_paths() -> list[Path]:
    """The folders of the installed packages (and of the standard library)"""
    prefixes = {sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix}
    return [Path(p).resolve() for p in prefixes]


def same_project(module: ModuleType, other: ModuleType) -> bool:
    """True if ``other`` belongs to the project of ``module``

    In a package (``myproject.xps.penalties_seeds``), the modules of the same
    top-level package (``myproject``, ``myproject.*``). A top-level module
    (a file imported from its folder) has no package: the modules whose file
    is under its folder, except the installed packages (a virtual environment
    in the folder).
    """
    name = module.__name__
    if "." in name or "__path__" in vars(module):
        top = name.split(".", 1)[0]
        return other.__name__ == top or other.__name__.startswith(f"{top}.")
    if not module.__file__ or not other.__file__:
        return False
    folder = Path(module.__file__).resolve().parent
    path = Path(other.__file__).resolve()
    if not path.is_relative_to(folder):
        return False
    if {"site-packages", "dist-packages"} & set(path.parts):
        return False
    return not any(
        path.is_relative_to(prefix) and not folder.is_relative_to(prefix)
        for prefix in _library_paths()
    )


def module_names(module: ModuleType) -> dict[int, str]:
    """The names of the plans of a module, for :func:`render`

    The module's variables holding a plan, a patch or a recorder give their
    name, those holding a definition ``name.plan``; through the modules it
    imports (``import myproject.xps.penalties as penalties``), the variables
    of these modules give ``penalties.base``, ``penalties.xp.plan``, ... Only
    the modules of the same project are used (see :func:`same_project`): the
    plans of a library are not given names. The module's own variables come
    first.
    """
    variables = vars(module)
    result = _labels(variables)
    for name, value in variables.items():
        if (
            isinstance(value, ModuleType)
            and not name.startswith("_")
            and same_project(module, value)
        ):
            for key, label in _labels(vars(value), f"{name}.").items():
                result.setdefault(key, label)
    return result
