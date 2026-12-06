"""Scoped iteration over a resolved plan"""

import copy
from collections.abc import Iterator
from typing import Any, Generic, TypeVar

import attr

from .paths import (
    FieldPath,
    as_paths,
    get_value,
    path_names,
    path_root,
    path_type,
    spec_class_of,
)
from .resolve import ResolvedPatch

S = TypeVar("S")


class VaryingField(Exception):
    """A field read in a scope has different values among its patches

    Not an AttributeError, so that ``getattr(spec, name, default)`` does not
    hide it.
    """


class SpecView:
    """Read-only view of the specifications of a scope

    A field with the same value in all the patches gives that value (a copy);
    a nested specification whose value differs gives a view; any other field
    whose value differs raises :class:`VaryingField`.
    """

    def __init__(self, values: list[Any], path: tuple[str, ...], hint: str):
        object.__setattr__(self, "_values", values)
        object.__setattr__(self, "_path", path)
        object.__setattr__(self, "_hint", hint)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        values = [getattr(v, name) for v in self._values]
        return _view(values, self._path + (name,), self._hint)

    def __setattr__(self, name, value):
        raise AttributeError("the specification of a scope is read-only")

    def __repr__(self):
        return f"SpecView({'.'.join(self._path) or 'root'})"


def _all_equal(values: list[Any]) -> bool:
    return all(v == values[0] for v in values[1:])


def _view(values: list[Any], path: tuple[str, ...], hint: str) -> Any:
    if _all_equal(values):
        return copy.deepcopy(values[0])
    if all(v is not None and attr.has(type(v)) for v in values) and (
        len({type(v) for v in values}) == 1
    ):
        return SpecView(values, path, hint)
    distinct = []
    for v in values:
        if v not in distinct:
            distinct.append(v)
    dotted = ".".join(path)
    parent = ".".join(path[:-1])
    raise VaryingField(
        f"{dotted} has {len(distinct)} values in this scope{hint}:"
        f" iterate over {('p.' + parent) if parent else 'the patches'}"
        f" (or a group with p.{dotted}) with each()"
    )


class Scope(Generic[S]):
    """A set of resolved patches (the root scope is the resolved plan)

    ``each`` gives the sub-scopes, ``spec`` a read-only view of the
    specification (reading a field that varies raises :class:`VaryingField`).
    """

    def __init__(
        self,
        cls: type,
        patches: list[ResolvedPatch],
        prefix: tuple[str, ...] = (),
        fixed: dict[str, Any] | None = None,
    ):
        self.cls = cls
        self._patches = patches
        self._prefix = prefix
        self._fixed = fixed or {}

    # --- Content

    @property
    def patches(self) -> list[ResolvedPatch]:
        """The resolved patches of this scope"""
        return list(self._patches)

    def __len__(self) -> int:
        return len(self._patches)

    def _specs(self) -> list[Any]:
        return [get_value(p.spec, self._prefix) for p in self._patches]

    @property
    def spec(self) -> S:
        """Read-only view of the specification (see :class:`SpecView`)"""
        specs = self._specs()
        if _all_equal(specs):
            return copy.deepcopy(specs[0])
        return SpecView(specs, self._prefix, "")  # type: ignore[return-value]

    @property
    def tags(self) -> dict[str, Any]:
        """Tags: those of the patch for a single patch, else the shared ones"""
        if len(self._patches) == 1:
            return dict(self._patches[0].tags)
        first = self._patches[0].tags
        return {
            k: v
            for k, v in first.items()
            if all(k in p.tags and p.tags[k] == v for p in self._patches[1:])
        }

    @property
    def id(self) -> str:
        """The patch id for a single patch, else built from the shared tags"""
        if len(self._patches) == 1:
            return self._patches[0].id
        from .resolve import _format_value

        return ",".join(f"{k}={_format_value(v)}" for k, v in self.tags.items())

    # --- Iteration

    def _names(self, path: FieldPath) -> tuple[str, ...]:
        root = path_root(path)
        if not (issubclass(self.cls, root) or issubclass(root, self.cls)):
            raise TypeError(
                f"{path} is a path of {root.__qualname__}, not of"
                f" {self.cls.__qualname__}"
            )
        return self._prefix + path_names(path)

    def each(self, *paths: Any) -> Iterator["Scope[S]"]:
        """One sub-scope per distinct value of the paths (or groups)

        The paths are typed as their field (``fields(S)`` is typed as ``S``).

        Without argument, one sub-scope per patch. Patches where a nested
        specification path is None are skipped.
        """
        if not paths:
            for p in self._patches:
                yield self._sub([p], {})
            return

        flat = as_paths(paths)
        names = [self._names(p) for p in flat]
        nested = [spec_class_of(path_type(p)) is not None for p in flat]
        keys: list[tuple] = []
        groups: list[list[ResolvedPatch]] = []
        for patch in self._patches:
            key = tuple(get_value(patch.spec, n) for n in names)
            if any(k is None and is_nested for k, is_nested in zip(key, nested)):
                continue
            for ix, other in enumerate(keys):
                if other == key:
                    groups[ix].append(patch)
                    break
            else:
                keys.append(key)
                groups.append([patch])
        for key, patches in zip(keys, groups):
            fixed = {".".join(n): v for n, v in zip(names, key)}
            yield self._sub(patches, fixed)

    def _sub(self, patches, fixed) -> "Scope[S]":
        return Scope(self.cls, patches, self._prefix, {**self._fixed, **fixed})

    def __iter__(self) -> Iterator["Scope[S]"]:
        return self.each()

    def at(self, path: Any) -> "Scope":
        """The scope as seen from a nested specification field

        Keeps the patches where the field is set; ``spec`` is then the
        sub-specification and ``each`` takes the paths of its class.
        """
        names = self._names(path)
        nested = spec_class_of(path_type(path))
        if nested is None:
            raise TypeError(f"{path} is not a nested specification field")
        patches = [p for p in self._patches if get_value(p.spec, names) is not None]
        return Scope(nested, patches, names, dict(self._fixed))

    def __repr__(self):
        return f"Scope({self.id or 'root'}, {len(self._patches)} patches)"


class ResolvedPlan(Scope[S]):
    """The resolved plan given to ``run(helper, plan: Plan[S])``: the root scope"""
