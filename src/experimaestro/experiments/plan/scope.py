"""Scoped iteration over a resolved plan"""

import copy
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, Generic, TypeVar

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
from .plan import overlaps
from .resolve import PlanError, ResolvedPatch

if TYPE_CHECKING:
    from .tuning import Search, Trial, TuningContext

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

    def __init__(
        self,
        values: list[Any],
        path: tuple[str, ...],
        hint: str,
        tuned: frozenset[tuple[str, ...]] = frozenset(),
    ):
        object.__setattr__(self, "_values", values)
        object.__setattr__(self, "_path", path)
        object.__setattr__(self, "_hint", hint)
        object.__setattr__(self, "_tuned", tuned)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        values = [getattr(v, name) for v in self._values]
        path = self._path + (name,)
        if self._tuned:
            if any(path[: len(t)] == t for t in self._tuned):
                raise VaryingField(
                    f"{'.'.join(path)} is tuned in this scope: read it from"
                    " the trials (iterate with each())"
                )
            if any(t[: len(path)] == path for t in self._tuned):
                return SpecView(values, path, self._hint, self._tuned)
        return _view(values, path, self._hint)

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
        context: "TuningContext | None" = None,
    ):
        self.cls = cls
        self._patches = patches
        self._prefix = prefix
        self._fixed = fixed or {}
        self._context = context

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
        tuned = self._tuned()
        if tuned:
            return SpecView(specs, self._prefix, "", tuned)  # type: ignore[return-value]
        if _all_equal(specs):
            return copy.deepcopy(specs[0])
        return SpecView(specs, self._prefix, "")  # type: ignore[return-value]

    def _tuned(self) -> frozenset[tuple[str, ...]]:
        """The tuned fields of the scope's open patches"""
        return frozenset(
            f.names for p in self._patches if p.open is not None for f in p.open.fields
        )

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
                if p.open is not None:
                    yield from self._search(p).run(self)
                else:
                    yield self._sub([p], {})
            return

        flat = as_paths(paths)
        names = [self._names(p) for p in flat]
        tuned = self._tuned()
        for n in names:
            if any(overlaps(n, t) for t in tuned):
                raise VaryingField(
                    f"{'.'.join(n)} is tuned: its values are only known in the"
                    " trials (iterate with each())"
                )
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
        return Scope(
            self.cls, patches, self._prefix, {**self._fixed, **fixed}, self._context
        )

    # --- Tuning

    def _search(self, patch: ResolvedPatch) -> "Search":
        if self._context is None:
            raise PlanError(
                f"{patch.id} has tuned fields, but the definition has no"
                " tuning=Tuning(...)"
            )
        return self._context.search(patch)

    def report(self, task: Any, metric: Any) -> None:
        """Reports the task measuring a trial (see :class:`~.tuning.Trial`)"""
        raise PlanError(
            "only the trials of a search are reported (the patches of a"
            " tunable plan, iterated with each())"
        )

    def trials(self) -> "list[Trial]":
        """The trials of the searches below this scope (so far)"""
        return [
            t
            for p in self._patches
            if p.open is not None
            for t in self._search(p).trials
        ]

    def best(self, k: int | None = None) -> "Trial | list[Trial]":
        """The best trial of the searches below this scope

        Only the trials with a result are ranked (after the loop over the
        trials, all of them). With ``k``, the ``k`` best ones, best first.
        """
        trials = self.trials()
        if not trials:
            raise PlanError("no search in this scope (or not iterated yet)")
        search = trials[0].search
        ranked = sorted(
            (t for t in trials if t.value is not None),
            key=lambda t: t.value,  # type: ignore[arg-type,return-value]
            reverse=search.tuning.maximize,
        )
        if k is not None:
            return ranked[:k]
        if not ranked:
            raise PlanError("no trial has a result")
        return ranked[0]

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
        return Scope(nested, patches, names, dict(self._fixed), self._context)

    def __repr__(self):
        return f"Scope({self.id or 'root'}, {len(self._patches)} patches)"


class Plan(Scope[S]):
    """The resolved plan given to ``run(helper, plan: Plan[S])``: the root scope"""
