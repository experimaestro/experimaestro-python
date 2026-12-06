"""Patches written as assignments: ``@patch`` functions and recorders"""

import copy
import json
import inspect
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any, TypeVar, cast, get_type_hints, overload

import attr

from .paths import (
    InvalidValue,
    UnknownField,
    UnresolvedField,
    convert,
    field_type,
    spec_class_of,
)
from .plan import Assignment, Patch, Step, flag_steps, record, to_patch, written
from .render import Call, FromRecorder, Leaf, function_text

S = TypeVar("S")
T = TypeVar("T")


class _Sink:
    """What the recorders of a patch share: assignments and errors"""

    def __init__(self, cls: type, base: Patch | None, collect: bool):
        self.cls = cls
        #: The steps of the extended patch (applied before the assignments)
        self.base: tuple[Step, ...] = base.steps if base else ()
        self.base_pending = base.pending if base else False
        self.base_assignments = base.assignments if base else ()
        self.assignments: list[Assignment] = []
        self.names = base.names if base else ()
        self.marks = base.marks if base else ()
        self.collect = collect
        self.errors: list[Exception] = []

    def error(self, e: Exception):
        if not self.collect:
            raise e
        self.errors.append(e)

    def patch(self) -> Patch:
        return Patch(
            self.cls, self.base + tuple(self.assignments), self.names, self.marks
        )


class _Absorber:
    """Stands for an unknown field (its error is already collected)"""

    def __getattr__(self, name):
        return self

    def __setattr__(self, name, value):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def update(self, *args, **kwargs):
        pass


class Recorder:
    """Records the assignments of a patch (typed as the specification)

    ``r.a.b = v`` checks the path and the value, and records ``a.b ← v``;
    reading a nested specification field gives its recorder (also a context
    manager: ``with r.learner as learner:``).
    """

    def __init__(self, sink: _Sink, cls: type, prefix: tuple[str, ...]):
        object.__setattr__(self, "_sink", sink)
        object.__setattr__(self, "_cls", cls)
        object.__setattr__(self, "_prefix", prefix)

    @staticmethod
    def create(cls: type, base: Patch | None = None, *, collect: bool) -> "Recorder":
        return Recorder(_Sink(cls, base, collect), cls, ())

    def _where(self, name: str) -> str:
        return ".".join(self._prefix + (name,))

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        try:
            t = field_type(self._cls, name)
        except UnknownField:
            self._sink.error(
                UnknownField(f"{self._cls.__qualname__} has no field {name!r}")
            )
            return _Absorber()
        names = self._prefix + (name,)
        nested = spec_class_of(t)
        if nested is not None:
            return Recorder(self._sink, nested, names)
        return copy.deepcopy(self._read(names))

    def _read(self, names: tuple[str, ...]) -> Any:
        sink = self._sink
        found = _find(sink.assignments, names)
        if found is _NOT_FOUND and not sink.base_pending:
            found = _find(sink.base_assignments, names)
        if found is _NOT_FOUND:
            pending = (
                " (or set by a pending function of the extended patch)"
                if sink.base_pending
                else ""
            )
            raise UnresolvedField(
                f"{'.'.join(names)} is not set by this patch{pending}: its value"
                " is only known when the plan is resolved (use .map())"
            )
        return found

    def __setattr__(self, name: str, value: Any):
        try:
            t = field_type(self._cls, name)
        except UnknownField:
            self._sink.error(
                UnknownField(
                    f"{self._cls.__qualname__} has no field {name!r}"
                    f" (assigning {self._where(name)})"
                )
            )
            return
        if isinstance(value, Recorder):
            # with s.x as x: ... ; s.x = x (no-op)
            return
        try:
            value = convert(t, value)
        except InvalidValue as e:
            self._sink.error(InvalidValue(f"{self._where(name)}: {e}"))
            return
        record(
            self._sink.assignments,
            Assignment(self._prefix + (name,), copy.deepcopy(value)),
        )

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def update(self, values: dict[str, Any] | None = None, /, **kwargs):
        """Records one assignment per key, in order

        A dict value for a nested specification field recurses into it.
        """
        for key, value in {**(values or {}), **kwargs}.items():
            try:
                t = field_type(self._cls, key)
            except UnknownField:
                self.__setattr__(key, value)
                continue
            if isinstance(value, dict) and spec_class_of(t) is not None:
                getattr(self, key).update(value)
            else:
                self.__setattr__(key, value)

    def __repr__(self):
        return f"Recorder({self._cls.__qualname__}, {'.'.join(self._prefix)})"


_NOT_FOUND: Any = object()


def _find(assignments, names: tuple[str, ...]) -> Any:
    """The value at a path given by the last assignment at or above it"""
    for a in reversed(assignments):
        if a.names == names:
            return a.value
        if names[: len(a.names)] == a.names:
            obj = a.value
            for name in names[len(a.names) :]:
                obj = getattr(obj, name)
            return obj
    return _NOT_FOUND


def recorder_patch(recorder: Recorder) -> Patch:
    return written(recorder._sink.patch(), FromRecorder(recorder))


def _first_annotation(fn: Callable) -> type:
    parameters = list(inspect.signature(fn).parameters.values())
    if not parameters:
        raise TypeError(f"@patch: {fn.__qualname__} must take the recorder")
    try:
        hints = get_type_hints(fn)
    except Exception as e:
        raise TypeError(f"@patch: cannot resolve the annotations of {fn}: {e}")
    cls = hints.get(parameters[0].name)
    if cls is None:
        raise TypeError(
            f"@patch: annotate the first parameter of {fn.__qualname__} with"
            " the specification class"
        )
    if not attr.has(cls):
        raise TypeError(f"@patch: {cls!r} is not a specification class")
    return cls


def _run_patch(fn: Callable, extends: Patch | None) -> Patch:
    cls = _first_annotation(fn)
    if extends is not None and extends.cls is not None:
        if not issubclass(cls, extends.cls):
            raise TypeError(
                f"@patch: {fn.__qualname__} is for {cls.__qualname__}, which is"
                f" not a subclass of {extends.cls.__qualname__} (the class of"
                " the patch it extends)"
            )
    recorder = Recorder.create(cls, extends, collect=True)
    fn(recorder)
    sink = recorder._sink
    if sink.errors:
        raise ExceptionGroup(f"errors in the patch {fn.__qualname__}", sink.errors)
    # The patch is written as the name of the function
    return written(sink.patch(), Leaf(function_text(fn)))


@overload
def patch(value: Callable[[Any], Any], /) -> Patch: ...
@overload
def patch(value: type[S], /) -> S: ...
@overload
def patch(value: dict, /) -> Patch: ...
@overload
def patch(*, extends: Any) -> Callable[[Callable[[Any], Any]], Patch]: ...


def patch(value: Any = None, /, *, extends: Any = None) -> Any:
    """Creates a patch

    - ``@patch`` calls the decorated function once, with a recorder of the
      class annotating its first parameter; the name is bound to the
      resulting :class:`Patch`. Errors are raised together (ExceptionGroup)
      when the function returns.
    - ``@patch(extends=q)`` starts from a copy of ``q``'s assignments.
    - ``patch(S)`` returns a recorder of ``S`` (errors are raised at once).
    - ``patch({...})`` makes a dict a patch.
    """
    if value is None:
        base = None if extends is None else to_patch(extends)
        return lambda fn: _run_patch(fn, base)
    if extends is not None:
        raise TypeError("patch(): extends= is only valid as @patch(extends=...)")
    if isinstance(value, dict):
        return to_patch(value)
    if isinstance(value, type):
        if not attr.has(value):
            raise TypeError(f"patch(): {value!r} is not a specification class")
        return Recorder.create(value, collect=False)
    if callable(value):
        return _run_patch(value, None)
    raise TypeError(f"patch() cannot make a patch of {value!r}")


def named(name: str, value: Any) -> Patch:
    """A patch with a readable id (used instead of its ``k=v`` tags)"""
    q = to_patch(value)
    if not name:
        raise ValueError("named(): the name is empty")
    return written(
        Patch(q.cls, flag_steps(q.steps, named=True), (name,), q.marks),
        Call("named", (json.dumps(name), q)),
    )


def nested(recorder: T) -> AbstractContextManager[T]:
    """Typed form of ``with s.recipe as r:`` (``with nested(s.recipe) as r:``)"""
    return cast(AbstractContextManager[T], recorder)
