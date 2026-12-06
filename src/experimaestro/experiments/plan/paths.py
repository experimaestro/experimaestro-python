"""Typed paths into a specification, and the conversion of their values"""

import copy
import functools
import logging
from enum import Enum
from typing import Annotated, Any, Generic, TypeVar, cast, get_args, get_origin

import attr

from experimaestro.experiments.specification import MISSING
from experimaestro.typingutils import get_optional, get_union

logger = logging.getLogger("xpm.plan")

S = TypeVar("S")
T = TypeVar("T")


class UnknownField(AttributeError):
    """A path names a field that does not exist in the specification"""


class InvalidValue(ValueError):
    """A value does not have the type of its field"""


class UnresolvedField(LookupError):
    """A field is read before its value is known (in a patch)"""


# --- Field types


@functools.cache
def _field_types(cls: type) -> dict[str, Any]:
    """The (resolved) types of the attrs fields of a class"""
    try:
        attr.resolve_types(cls)
    except Exception as e:
        logger.debug("Could not resolve the types of %s: %s", cls, e)
    return {f.name: (Any if f.type is None else f.type) for f in attr.fields(cls)}


def _strip_grid(field_type: Any) -> Any:
    """The value type of a field, without the GridSearch wrapper"""
    from experimaestro.experiments.grid import GenericParams

    if get_origin(field_type) is Annotated:
        inner = get_args(field_type)[0]
        if (members := get_union(inner)) is not None and GenericParams in members:
            members = tuple(m for m in members if m is not GenericParams)
            inner = members[0]
            for member in members[1:]:
                inner = inner | member
            return inner
    return field_type


def spec_class_of(field_type: Any) -> type | None:
    """The specification class of a nested field (None for a value field)

    A field is nested when its type is an attrs class, possibly optional.
    """
    field_type = _strip_grid(field_type)
    if (optional := get_optional(field_type)) is not None:
        field_type = optional
    if isinstance(field_type, type) and attr.has(field_type):
        return field_type
    return None


def field_type(cls: type, name: str) -> Any:
    """The type of a field of a specification class (UnknownField if none)"""
    types = _field_types(cls)
    if name not in types:
        raise UnknownField(f"{cls.__qualname__} has no field {name!r}")
    return _strip_grid(types[name])


def path_types(cls: type, names: tuple[str, ...]) -> list[Any]:
    """The types along a path (one per name)"""
    result = []
    current: type | None = cls
    for ix, name in enumerate(names):
        if current is None:
            raise UnknownField(
                f"{'.'.join(names[:ix])} is not a specification:"
                f" it has no field {name!r}"
            )
        try:
            t = field_type(current, name)
        except UnknownField:
            prefix = ".".join(names[:ix])
            raise UnknownField(
                f"{current.__qualname__}"
                f"{f' (at {prefix})' if prefix else ''} has no field {name!r}"
            ) from None
        result.append(t)
        current = spec_class_of(t)
    return result


# --- Values


def default_instance(cls: type) -> Any:
    """An instance of a specification class with its default values

    Required fields (without default) are set to MISSING.
    """
    kwargs = {
        f.name: MISSING
        for f in attr.fields(cls)
        if f.default is attr.NOTHING and f.init
    }
    # Deep copy: defaults may be shared instances (``sub: Sub = Sub()``)
    return copy.deepcopy(cls(**kwargs))


@functools.cache
def _adapter(value_type: Any):
    from pydantic import TypeAdapter

    from experimaestro.utils.config import pydantic_type

    return TypeAdapter(
        pydantic_type(value_type), config={"arbitrary_types_allowed": True}
    )


def convert(value_type: Any, value: Any, *, from_string: bool = False) -> Any:
    """Converts and validates a value for a field type (InvalidValue if not)

    With ``from_string``, the value is a string from the command line: when it
    does not convert as is, it is read as YAML (lists, dictionaries).
    """
    if value_type is Any:
        return value
    value = _python_scalar(value)

    nested = spec_class_of(value_type)
    if nested is not None and isinstance(value, nested):
        return value
    if nested is not None and isinstance(value, dict):
        from experimaestro.utils.config import validate_attrs

        try:
            return validate_attrs(nested, value)
        except Exception as e:
            raise InvalidValue(f"{value!r} is not a valid {nested.__name__}: {e}")

    try:
        return _adapter(value_type).validate_python(value)
    except Exception as e:
        if from_string and isinstance(value, str):
            import yaml

            try:
                parsed = yaml.safe_load(value)
            except yaml.YAMLError:
                parsed = value
            if parsed is not value and not isinstance(parsed, str):
                return convert(value_type, parsed)
        name = getattr(value_type, "__name__", None) or repr(value_type)
        raise InvalidValue(f"{value!r} is not a valid {name}: {_first_line(e)}")


def _first_line(e: Exception) -> str:
    lines = [line for line in str(e).splitlines() if line.strip()]
    return lines[-1].strip() if lines else type(e).__name__


def _python_scalar(value: Any) -> Any:
    """numpy (and similar) scalars as Python values"""
    if (
        not isinstance(value, (str, bytes, int, float, bool, Enum))
        and hasattr(value, "item")
        and getattr(value, "shape", None) == ()
    ):
        return value.item()
    return value


def get_value(obj: Any, names: tuple[str, ...]) -> Any:
    """The value at a path (None if an intermediate object is None)"""
    for name in names:
        if obj is None or obj is MISSING:
            return None
        obj = getattr(obj, name)
    return obj


def set_value(root: Any, root_cls: type, names: tuple[str, ...], value: Any):
    """Sets the value at a path, creating the missing intermediate objects"""
    obj, cls = root, root_cls
    for name in names[:-1]:
        child = getattr(obj, name)
        child_cls = spec_class_of(field_type(cls, name))
        if child is None or child is MISSING:
            assert child_cls is not None
            child = default_instance(child_cls)
            setattr(obj, name, child)
        obj, cls = child, (child_cls or type(child))
    setattr(obj, names[-1], copy.deepcopy(value))


# --- Paths


class FieldPath(Generic[T]):
    """A typed path into a specification, e.g. ``p.learner.optimization.lr``

    Created by :func:`fields`; each attribute access checks that the field
    exists. Paths are the keys of dict patches and the axes of
    :func:`~experimaestro.experiments.plan.grid` and ``each``.
    """

    __slots__ = ("_root", "_names", "_type")

    _root: type
    _names: tuple[str, ...]
    _type: Any

    def __init__(self, root: type, names: tuple[str, ...] = (), type_: Any = None):
        object.__setattr__(self, "_root", root)
        object.__setattr__(self, "_names", names)
        object.__setattr__(self, "_type", root if type_ is None else type_)

    def __getattr__(self, name: str) -> "FieldPath":
        if name.startswith("__"):
            raise AttributeError(name)
        names = self._names + (name,)
        types = path_types(self._root, names)
        return FieldPath(self._root, names, types[-1])

    def __setattr__(self, name, value):
        raise AttributeError(
            "Paths are read-only: use a dict patch or a @patch function to"
            " assign values"
        )

    def __eq__(self, other):
        return (
            isinstance(other, FieldPath)
            and self._root is other._root
            and self._names == other._names
        )

    def __hash__(self):
        return hash((self._root, self._names))

    def __repr__(self):
        return f"FieldPath({self._root.__name__}:{'.'.join(self._names)})"

    def __str__(self):
        return ".".join(self._names)

    def __iter__(self):
        # Prevents iterating with __getattr__ (__iter__ is a dunder anyway)
        raise TypeError("a FieldPath is not iterable")


def path_root(path: FieldPath) -> type:
    return path._root


def path_names(path: FieldPath) -> tuple[str, ...]:
    return path._names


def path_type(path: FieldPath) -> Any:
    return path._type


def string_path(cls: type, path: str) -> FieldPath:
    """A path from its dotted form (``learner.optimization.lr``)"""
    names = tuple(path.split("."))
    types = path_types(cls, names)
    return FieldPath(cls, names, types[-1])


def fields(cls: type[S]) -> S:
    """The typed paths of a specification class

    ``p = fields(S)`` gives a proxy: ``p.learner.lr`` is a
    :class:`FieldPath` (typed as the field for type checkers). An unknown
    field raises :class:`UnknownField` when the path is created.
    """
    if not attr.has(cls):
        raise TypeError(f"{cls!r} is not a specification class")
    return cast(S, FieldPath(cls))


class Group:
    """Fields iterated together (see :func:`group`)"""

    def __init__(self, paths: tuple[FieldPath, ...]):
        self.paths = paths

    def __repr__(self):
        return f"group({', '.join(str(p) for p in self.paths)})"


def group(*paths: Any) -> Group:
    """Names a set of fields iterated together by ``each``

    The fields are not moved in the specification. Groups can be nested.
    """
    flat: list[FieldPath] = []
    for path in paths:
        if isinstance(path, Group):
            flat.extend(path.paths)
        elif isinstance(path, FieldPath):
            flat.append(path)
        else:
            raise TypeError(f"group() takes paths, not {path!r}")
    if not flat:
        raise ValueError("group() needs at least one path")
    return Group(tuple(flat))


def as_paths(items: tuple[Any, ...]) -> list[FieldPath]:
    """Paths of a list of paths and groups"""
    result: list[FieldPath] = []
    for item in items:
        if isinstance(item, Group):
            result.extend(item.paths)
        elif isinstance(item, FieldPath):
            result.append(item)
        else:
            raise TypeError(f"expected a path or a group, got {item!r}")
    return result


def leaf_paths(cls: type, names: tuple[str, ...]) -> list[tuple[str, ...]]:
    """The value (non nested) fields at or below a path"""
    t = path_types(cls, names)[-1] if names else cls
    nested = cls if not names else spec_class_of(t)
    if nested is None:
        return [names]
    result = []
    for name in _field_types(nested):
        result.extend(leaf_paths(cls, names + (name,)))
    return result
