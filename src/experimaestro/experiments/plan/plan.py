"""Patches and plans: values combined with operators, evaluated at resolution

A plan is an expression (a tree of nodes) evaluated when the plan is
resolved: each node takes the patch built so far (an :class:`Item`, the
assignments of the expression to its left) and returns the patches it
extends it to. This is what makes ``map``, ``where`` and ``expand`` see the
specification built so far, at their place in the expression.
"""

import copy
from collections.abc import Callable, Iterable
from functools import cached_property
from typing import Any, Generic, TypeVar

import attr

from .paths import (
    FieldPath,
    Group,
    as_paths,
    convert,
    default_instance,
    field_type,
    path_names,
    path_root,
    path_type,
    path_types,
    set_value,
    spec_class_of,
)
from .render import (
    BinOp,
    Dict,
    Method,
    Source,
    function_text,
    path_text,
    value_text,
)

S = TypeVar("S")
P = TypeVar("P", bound="PlanExpr")


def written(plan: P, source: Source) -> P:
    """Records how a (new) plan was written, for :func:`render.render`"""
    plan.source = source
    return plan


def _paths_arguments(paths, named: dict | None = None) -> tuple[str, ...]:
    return tuple(path_text(p) for p in paths) + tuple(
        f"{label}={path_text(p)}" for label, p in (named or {}).items()
    )


class PlanConflict(ValueError):
    """Two patches combined with ``*`` assign the same field"""


@attr.frozen
class Assignment:
    """``path ← value`` in a patch"""

    names: tuple[str, ...]
    value: Any
    #: Set by a patch listed by ``+`` (or a grid value): the path is a tag
    tag: bool = False
    #: Comes from a named patch (its name stands for it in the id)
    named: bool = False

    @property
    def path(self) -> str:
        return ".".join(self.names)

    def prefixed(self, prefix: tuple[str, ...]) -> "Assignment":
        return attr.evolve(self, names=prefix + self.names)


@attr.frozen
class Mark:
    """A path marked by ``tag`` (or ``untag``)"""

    names: tuple[str, ...]
    untag: bool = False
    label: str | None = None

    def prefixed(self, prefix: tuple[str, ...]) -> "Mark":
        return attr.evolve(self, names=prefix + self.names)


def _below(names: tuple[str, ...], prefix: tuple[str, ...]) -> bool:
    """True if names is prefix or below it"""
    return names[: len(prefix)] == prefix


def overlaps(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    """Same path, or one is a prefix of the other"""
    return _below(a, b) or _below(b, a)


def record(assignments: list[Assignment], new: Assignment):
    """Appends an assignment, replacing the earlier ones at or below its path"""
    assignments[:] = [a for a in assignments if not _below(a.names, new.names)]
    assignments.append(new)


def join_classes(a: type | None, b: type | None) -> type | None:
    """The class of a combination: the most specific one"""
    if a is None:
        return b
    if b is None or a is b:
        return a
    if issubclass(a, b):
        return a
    if issubclass(b, a):
        return b
    raise TypeError(
        f"cannot combine a patch of {a.__qualname__} with a patch of {b.__qualname__}"
    )


def check_conflicts(left: Iterable[Assignment], right: Iterable[Assignment]):
    right = list(right)
    for a in left:
        for b in right:
            if overlaps(a.names, b.names):
                what = a.path if a.names == b.names else f"{a.path} and {b.path}"
                raise PlanConflict(
                    f"both sides of * assign {what}: use >> (the right side"
                    " wins) or .unset() on the left side"
                )


# --- Items: patches being built during the resolution


class Item:
    """A patch being built: the assignments of the expression so far"""

    def __init__(
        self,
        cls: type,
        assignments: tuple[Assignment, ...] = (),
        names: tuple[str, ...] = (),
        marks: tuple[Mark, ...] = (),
        prefix: tuple[str, ...] = (),
        space: tuple[Any, ...] = (),
    ):
        self.cls = cls
        self.assignments = assignments
        self.names = names
        self.marks = marks
        self.prefix = prefix
        #: The tuned fields (:class:`~.tuning.TunedField`): an open patch
        self.space = space

    def evolve(
        self,
        *,
        assignments: tuple[Assignment, ...] | None = None,
        marks: tuple[Mark, ...] | None = None,
        prefix: tuple[str, ...] | None = None,
        space: tuple[Any, ...] | None = None,
    ) -> "Item":
        return Item(
            self.cls,
            self.assignments if assignments is None else assignments,
            self.names,
            self.marks if marks is None else marks,
            self.prefix if prefix is None else prefix,
            self.space if space is None else space,
        )

    @property
    def prefix_class(self) -> type:
        if not self.prefix:
            return self.cls
        nested = spec_class_of(path_types(self.cls, self.prefix)[-1])
        assert nested is not None
        return nested

    def extend(self, patch: "Patch") -> "Item":
        """Applies a patch (its pending functions are called now)"""
        if patch.cls is not None and not issubclass(self.prefix_class, patch.cls):
            raise TypeError(
                f"a patch of {patch.cls.__qualname__} cannot be applied to"
                f" {self.prefix_class.__qualname__}"
            )
        item = Item(
            self.cls,
            self.assignments,
            self.names + patch.names,
            self.marks + tuple(m.prefixed(self.prefix) for m in patch.marks),
            self.prefix,
            self.space,
        )
        return apply_steps(item, patch.steps)

    @cached_property
    def spec(self) -> Any:
        """The specification with all the assignments applied"""
        spec = default_instance(self.cls)
        for a in self.assignments:
            set_value(spec, self.cls, a.names, a.value)
        return spec

    def view(self) -> Any:
        """The (copy of the) specification at the prefix"""
        spec = copy.deepcopy(self.spec)
        obj, cls = spec, self.cls
        for name in self.prefix:
            child = getattr(obj, name)
            child_cls = spec_class_of(field_type(cls, name))
            assert child_cls is not None
            if child is None:
                child = default_instance(child_cls)
                setattr(obj, name, child)
            obj, cls = child, child_cls
        return obj


# --- Steps of a patch: assignments, and functions called at resolution


@attr.frozen
class MapStep:
    """``q.map(fn)``: combines the patch with ``fn(spec)``, right side winning"""

    fn: Callable[[Any], Any]
    #: The assignments of fn(spec) come from a named patch
    named: bool = False


@attr.frozen
class JoinStep:
    """``a * b`` when a side has pending functions: checked at resolution"""

    left: tuple["Step", ...]
    right: tuple["Step", ...]


@attr.frozen
class UnsetStep:
    """``q.unset(...)`` when q has pending functions"""

    steps: tuple["Step", ...]
    names: tuple[tuple[str, ...], ...]


@attr.frozen
class AtStep:
    """``q.at(path)`` when q has pending functions"""

    steps: tuple["Step", ...]
    names: tuple[str, ...]


Step = Assignment | MapStep | JoinStep | UnsetStep | AtStep


def apply_steps(item: Item, steps: Iterable[Step]) -> Item:
    """Applies the steps of a patch to an item"""
    for step in steps:
        match step:
            case Assignment():
                item = item.evolve(
                    assignments=item.assignments + (step.prefixed(item.prefix),)
                )
            case MapStep():
                refuse_tuned(item, "map")
                q = to_patch(step.fn(item.view()))
                if step.named:
                    q = Patch(q.cls, flag_steps(q.steps, named=True), q.names, q.marks)
                item = item.extend(q)
            case JoinStep():
                x = apply_steps(item, step.left)
                y = apply_steps(x, step.right)
                check_conflicts(
                    x.assignments[len(item.assignments) :],
                    y.assignments[len(x.assignments) :],
                )
                item = y
            case UnsetStep():
                x = apply_steps(item, step.steps)
                names = [item.prefix + n for n in step.names]
                kept = tuple(
                    a
                    for a in x.assignments[len(item.assignments) :]
                    if not any(_below(a.names, n) for n in names)
                )
                item = x.evolve(assignments=item.assignments + kept)
            case AtStep():
                x = apply_steps(
                    item.evolve(prefix=item.prefix + step.names), step.steps
                )
                item = x.evolve(prefix=item.prefix)
    return item


def refuse_tuned(item: Item, method: str):
    """map, where and expand do not apply to the trials of a search (yet)"""
    if item.space:
        from .resolve import PlanError

        raise PlanError(
            f"{method}() cannot be applied to a tunable plan yet: apply it"
            " before combining with tunable(...)"
        )


def static_assignments(steps: Iterable[Step]) -> list[Assignment]:
    """The assignments known before resolution (not those of pending functions)"""
    result: list[Assignment] = []
    for step in steps:
        match step:
            case Assignment():
                result.append(step)
            case JoinStep():
                result.extend(static_assignments(step.left))
                result.extend(static_assignments(step.right))
            case UnsetStep():
                result.extend(
                    a
                    for a in static_assignments(step.steps)
                    if not any(_below(a.names, n) for n in step.names)
                )
            case AtStep():
                result.extend(
                    a.prefixed(step.names) for a in static_assignments(step.steps)
                )
    return result


def is_pending(steps: Iterable[Step]) -> bool:
    return any(not isinstance(step, Assignment) for step in steps)


def flag_steps(
    steps: Iterable[Step],
    *,
    tag: bool | None = None,
    named: bool | None = None,
) -> tuple[Step, ...]:
    """Sets the tag (assignments only) or named flags of the steps"""

    def flag(step: Step) -> Step:
        match step:
            case Assignment():
                if tag is not None:
                    step = attr.evolve(step, tag=tag)
                if named is not None:
                    step = attr.evolve(step, named=named)
                return step
            case MapStep():
                return step if named is None else attr.evolve(step, named=named)
            case JoinStep():
                return JoinStep(
                    tuple(flag(s) for s in step.left),
                    tuple(flag(s) for s in step.right),
                )
            case UnsetStep() | AtStep():
                return attr.evolve(step, steps=tuple(flag(s) for s in step.steps))
        raise TypeError(step)

    return tuple(flag(step) for step in steps)


# --- Plans


def to_plan(value: Any) -> "PlanExpr":
    """A plan from a plan, a patch, a dict or a recorder"""
    if isinstance(value, PlanExpr):
        return value
    if isinstance(value, dict):
        return dict_patch(value)
    from .patch import Recorder, recorder_patch

    if isinstance(value, Recorder):
        return recorder_patch(value)
    raise TypeError(f"expected a patch or a plan, got {type(value).__name__}")


def to_patch(value: Any) -> "Patch":
    plan = to_plan(value)
    if not isinstance(plan, Patch):
        raise TypeError(f"expected a patch, got a plan ({plan!r})")
    return plan


class PlanExpr(Generic[S]):
    """A plan expression: an ordered, finite sequence of patches

    Resolved into a :class:`~experimaestro.experiments.plan.scope.Plan`, the
    plan given to ``run(helper, plan: Plan[S])``. Plan expressions are
    combined with ``*`` (product), ``>>`` (product, the right side
    wins) and ``+`` (alternatives: concatenation, the patches it lists are
    tagged), and transformed by the methods below. They are immutable:
    ``plan += q`` binds ``plan`` to ``plan + q``.
    """

    cls: type | None = None
    #: How the plan was written (None: see :func:`render.render`)
    source: Source | None = None

    def evaluate(self, ctx: Item) -> list[Item]:
        raise NotImplementedError()

    def __str__(self):
        """The expression of the plan (see :func:`render.render`)"""
        from .render import render

        return render(self)

    # --- Operators

    def __mul__(self, other) -> "PlanExpr[S]":
        other = to_plan(other)
        return written(Product(self, other, strict=True), BinOp("*", self, other))

    def __rmul__(self, other) -> "PlanExpr[S]":
        other = to_plan(other)
        return written(Product(other, self, strict=True), BinOp("*", other, self))

    def __rshift__(self, other) -> "PlanExpr[S]":
        other = to_plan(other)
        return written(Product(self, other, strict=False), BinOp(">>", self, other))

    def __rrshift__(self, other) -> "PlanExpr[S]":
        other = to_plan(other)
        return written(Product(other, self, strict=False), BinOp(">>", other, self))

    def __add__(self, other) -> "PlanExpr[S]":
        other = to_plan(other)
        return written(Concat((self, other)), BinOp("+", self, other))

    def __radd__(self, other) -> "PlanExpr[S]":
        other = to_plan(other)
        return written(Concat((other, self)), BinOp("+", other, self))

    # --- Methods

    def unset(self, *paths) -> "PlanExpr[S]":
        """Removes the assignments to these paths (and below them)"""
        return written(
            Unset(self, tuple(path_names(p) for p in as_paths(paths))),
            Method(self, "unset", _paths_arguments(paths)),
        )

    def where(self, pred: Callable[[Any], bool]) -> "PlanExpr[S]":
        """Keeps the patches whose specification satisfies ``pred(spec)``"""
        return written(Where(self, pred), Method(self, "where", (function_text(pred),)))

    def map(self, fn: Callable[[Any], Any]) -> "PlanExpr[S]":
        """Combines each patch with ``fn(spec)`` (a patch), right side winning"""
        return written(Map(self, fn), Method(self, "map", (function_text(fn),)))

    def expand(self, fn: Callable[[Any], Any]) -> "PlanExpr[S]":
        """Combines each patch with every patch of the plan ``fn(spec)``"""
        return written(Expand(self, fn), Method(self, "expand", (function_text(fn),)))

    def tag(self, *paths, **named) -> "PlanExpr[S]":
        """Tags these paths wherever their value differs from the default"""
        return written(
            Tagged(self, _marks(paths, named, untag=False)),
            Method(self, "tag", _paths_arguments(paths, named)),
        )

    def untag(self, *paths) -> "PlanExpr[S]":
        """Never tags these paths"""
        return written(
            Tagged(self, _marks(paths, {}, untag=True)),
            Method(self, "untag", _paths_arguments(paths)),
        )

    def at(self, path) -> "PlanExpr":
        """Moves this plan under a nested specification field"""
        return written(
            At(self, _at_path(self.cls, path)),
            Method(self, "at", (path_text(path),)),
        )


def _marks(paths, named: dict, untag: bool) -> tuple[Mark, ...]:
    marks = [Mark(path_names(p), untag=untag) for p in as_paths(paths)]
    for label, item in named.items():
        for p in as_paths((item,)):
            marks.append(Mark(path_names(p), untag=untag, label=label))
    return tuple(marks)


def _at_path(cls: type | None, path) -> FieldPath:
    if not isinstance(path, FieldPath):
        raise TypeError(f"at() takes a path, not {path!r}")
    nested = spec_class_of(path_type(path))
    if nested is None:
        raise TypeError(f"{path} is not a nested specification field")
    if cls is not None and not (issubclass(nested, cls) or issubclass(cls, nested)):
        raise TypeError(
            f"a plan of {cls.__qualname__} cannot be moved under {path}"
            f" ({nested.__qualname__})"
        )
    return path


class Patch(PlanExpr[S]):
    """An ordered list of assignments ``path ← value``, optionally named

    A patch is a plan of one patch. Fields it does not set keep their value
    from what it is combined with, or the specification's defaults.

    ``q.map(fn)`` is still a patch: ``fn`` is called when the plan is
    resolved, at its place among the assignments (a *pending* function).
    """

    def __init__(
        self,
        cls: type | None,
        steps: Iterable[Step] = (),
        names: tuple[str, ...] = (),
        marks: tuple[Mark, ...] = (),
    ):
        self.cls = cls
        self.steps: tuple[Step, ...] = tuple(steps)
        self.names = names
        self.marks = marks

    @property
    def pending(self) -> bool:
        """True if the patch has functions called at resolution"""
        return is_pending(self.steps)

    @property
    def assignments(self) -> tuple[Assignment, ...]:
        """The assignments known before resolution (in order)"""
        return tuple(static_assignments(self.steps))

    def __repr__(self):
        name = f"{'-'.join(self.names)}: " if self.names else ""
        body = ", ".join(f"{a.path}={a.value!r}" for a in self.assignments)
        if self.pending:
            body += ", ..." if body else "..."
        return f"Patch({name}{body})"

    def __len__(self):
        return len(self.assignments)

    def evaluate(self, ctx: Item) -> list[Item]:
        return [ctx.extend(self)]

    def _combine(self, other: "Patch", strict: bool) -> "Patch":
        if strict:
            # What is known now is checked now, the rest at resolution
            check_conflicts(self.assignments, other.assignments)
        if strict and (self.pending or other.pending):
            steps: tuple[Step, ...] = (JoinStep(self.steps, other.steps),)
        else:
            steps = self.steps + other.steps
        return Patch(
            join_classes(self.cls, other.cls),
            steps,
            self.names + other.names,
            self.marks + other.marks,
        )

    def __mul__(self, other):
        other = to_plan(other)
        if isinstance(other, Patch):
            return written(self._combine(other, strict=True), BinOp("*", self, other))
        return super().__mul__(other)

    def __rmul__(self, other):
        other = to_plan(other)
        if isinstance(other, Patch):
            return written(other._combine(self, strict=True), BinOp("*", other, self))
        return super().__rmul__(other)

    def __rshift__(self, other):
        other = to_plan(other)
        if isinstance(other, Patch):
            return written(self._combine(other, strict=False), BinOp(">>", self, other))
        return super().__rshift__(other)

    def __rrshift__(self, other):
        other = to_plan(other)
        if isinstance(other, Patch):
            return written(other._combine(self, strict=False), BinOp(">>", other, self))
        return super().__rrshift__(other)

    def map(self, fn: Callable[[Any], Any]) -> "Patch[S]":
        """Combines the patch with ``fn(spec)`` (a patch), right side winning

        ``fn`` is called when the plan is resolved, with the specification
        built so far.
        """
        return written(
            Patch(self.cls, self.steps + (MapStep(fn),), self.names, self.marks),
            Method(self, "map", (function_text(fn),)),
        )

    def unset(self, *paths) -> "Patch[S]":
        names = tuple(path_names(p) for p in as_paths(paths))
        if self.pending:
            steps: tuple[Step, ...] = (UnsetStep(self.steps, names),)
        else:
            steps = tuple(
                a
                for a in self.assignments
                if not any(_below(a.names, n) for n in names)
            )
        return written(
            Patch(self.cls, steps, self.names, self.marks),
            Method(self, "unset", _paths_arguments(paths)),
        )

    def tag(self, *paths, **named) -> "Patch[S]":
        return written(
            Patch(
                self.cls,
                self.steps,
                self.names,
                self.marks + _marks(paths, named, untag=False),
            ),
            Method(self, "tag", _paths_arguments(paths, named)),
        )

    def untag(self, *paths) -> "Patch[S]":
        return written(
            Patch(
                self.cls,
                self.steps,
                self.names,
                self.marks + _marks(paths, {}, untag=True),
            ),
            Method(self, "untag", _paths_arguments(paths)),
        )

    def at(self, path) -> "Patch":
        path = _at_path(self.cls, path)
        prefix = path_names(path)
        if self.pending:
            steps: tuple[Step, ...] = (AtStep(self.steps, prefix),)
        else:
            steps = tuple(a.prefixed(prefix) for a in self.assignments)
        return written(
            Patch(
                path_root(path),
                steps,
                self.names,
                tuple(m.prefixed(prefix) for m in self.marks),
            ),
            Method(self, "at", (path_text(path),)),
        )

    def extend(self):
        """A recorder pre-filled with the assignments of this patch"""
        from .patch import Recorder

        if self.cls is None:
            raise TypeError("the empty patch has no class: use patch(S)")
        return Recorder.create(self.cls, self, collect=False)

    def as_alternative(self) -> "Patch[S]":
        """The patch as an operand of ``+`` (its assignments are tags)

        The assignments of pending functions are not tags.
        """
        result: Patch[S] = Patch(
            self.cls, flag_steps(self.steps, tag=True), self.names, self.marks
        )
        result.source = self.source
        return result


def dict_patch(values: dict) -> PlanExpr:
    """The patch of a dict ``{path: value}`` (assigned in order)

    A value that is a patch or a plan under a nested specification field is
    moved there (``{p.eval: q}`` is ``q.at(p.eval)``).
    """
    result: PlanExpr = Patch(None)
    items: list[tuple[str, Any]] = []
    for key, value in values.items():
        if not isinstance(key, FieldPath):
            raise TypeError(
                f"the keys of a dict patch are paths (fields(S).x), not {key!r}"
            )
        if isinstance(value, PlanExpr) and spec_class_of(path_type(key)) is not None:
            piece: PlanExpr = value.at(key)
        else:
            piece = Patch(
                path_root(key),
                [Assignment(path_names(key), convert(path_type(key), value))],
            )
        result = result >> piece
        items.append(
            (
                path_text(key),
                value if isinstance(value, PlanExpr) else value_text(value),
            )
        )
    return written(result, Dict(tuple(items)))


# --- Nodes


class Product(PlanExpr):
    """``a * b`` (strict) and ``a >> b``"""

    def __init__(self, left: PlanExpr, right: PlanExpr, strict: bool):
        self.left, self.right, self.strict = left, right, strict
        self.cls = join_classes(left.cls, right.cls)

    def __repr__(self):
        return f"({self.left!r} {'*' if self.strict else '>>'} {self.right!r})"

    def evaluate(self, ctx: Item) -> list[Item]:
        result = []
        for x in self.left.evaluate(ctx):
            for y in self.right.evaluate(x):
                if self.strict:
                    check_conflicts(
                        x.assignments[len(ctx.assignments) :],
                        y.assignments[len(x.assignments) :],
                    )
                result.append(y)
        return result


class Concat(PlanExpr):
    """``a + b``: the patches of a, then those of b

    The assignments of an operand that is a patch are tags (they tell the
    alternatives apart); an operand that is a plan of several patches (a
    grid, a sum, a product, ...) keeps its own tags.
    """

    parts: tuple[PlanExpr, ...]

    def __init__(self, parts: Iterable[PlanExpr]):
        flat: list[PlanExpr] = []
        for part in parts:
            if isinstance(part, Concat):
                flat.extend(part.parts)
            elif isinstance(part, Patch):
                flat.append(part.as_alternative())
            else:
                flat.append(part)
        self.parts = tuple(flat)
        cls = None
        for part in self.parts:
            cls = join_classes(cls, part.cls)
        self.cls = cls

    def __repr__(self):
        return " + ".join(repr(p) for p in self.parts)

    def evaluate(self, ctx: Item) -> list[Item]:
        return [y for part in self.parts for y in part.evaluate(ctx)]


class _Unary(PlanExpr):
    def __init__(self, inner: PlanExpr):
        self.inner = inner
        self.cls = inner.cls


class Unset(_Unary):
    def __init__(self, inner: PlanExpr, names: tuple[tuple[str, ...], ...]):
        super().__init__(inner)
        self.names = names

    def evaluate(self, ctx: Item) -> list[Item]:
        n = len(ctx.assignments)
        names = [ctx.prefix + names for names in self.names]
        return [
            x.evolve(
                assignments=ctx.assignments
                + tuple(
                    a
                    for a in x.assignments[n:]
                    if not any(_below(a.names, u) for u in names)
                )
            )
            for x in self.inner.evaluate(ctx)
        ]


class Where(_Unary):
    def __init__(self, inner: PlanExpr, pred: Callable[[Any], bool]):
        super().__init__(inner)
        self.pred = pred

    def evaluate(self, ctx: Item) -> list[Item]:
        items = self.inner.evaluate(ctx)
        for x in items:
            refuse_tuned(x, "where")
        return [x for x in items if self.pred(x.view())]


class Map(_Unary):
    def __init__(self, inner: PlanExpr, fn: Callable[[Any], Any]):
        super().__init__(inner)
        self.fn = fn

    def evaluate(self, ctx: Item) -> list[Item]:
        items = self.inner.evaluate(ctx)
        for x in items:
            refuse_tuned(x, "map")
        return [x.extend(to_patch(self.fn(x.view()))) for x in items]


class Expand(_Unary):
    def __init__(self, inner: PlanExpr, fn: Callable[[Any], Any]):
        super().__init__(inner)
        self.fn = fn

    def evaluate(self, ctx: Item) -> list[Item]:
        items = self.inner.evaluate(ctx)
        for x in items:
            refuse_tuned(x, "expand")
        return [y for x in items for y in to_plan(self.fn(x.view())).evaluate(x)]


class Tagged(_Unary):
    def __init__(self, inner: PlanExpr, marks: tuple[Mark, ...]):
        super().__init__(inner)
        self.marks = marks

    def evaluate(self, ctx: Item) -> list[Item]:
        marks = tuple(m.prefixed(ctx.prefix) for m in self.marks)
        return [x.evolve(marks=x.marks + marks) for x in self.inner.evaluate(ctx)]


class At(_Unary):
    def __init__(self, inner: PlanExpr, path: FieldPath):
        super().__init__(inner)
        self.names = path_names(path)
        self.cls = path_root(path)

    def evaluate(self, ctx: Item) -> list[Item]:
        inner_ctx = ctx.evolve(prefix=ctx.prefix + self.names)
        return [x.evolve(prefix=ctx.prefix) for x in self.inner.evaluate(inner_ctx)]


def assignment(path: FieldPath, value: Any, *, tag: bool = False) -> Assignment:
    """An assignment of a typed path (the value is converted)"""
    return Assignment(path_names(path), convert(path_type(path), value), tag=tag)


__all__ = ["PlanExpr", "Patch", "Group", "PlanConflict"]
