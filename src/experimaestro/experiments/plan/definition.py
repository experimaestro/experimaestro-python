"""Experiment definitions and studies"""

import dataclasses
import inspect
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Generic, TypeVar, get_args, get_origin, get_type_hints

import attr

from .plan import Assignment, Plan, to_plan
from .scope import ResolvedPlan

S = TypeVar("S")


class Study(Generic[S]):
    """Experiment code that receives the whole resolved plan

    Subclasses are parameterized by their specification class
    (``class MyStudy(Study[MySpec])``) and implement :meth:`run`.
    """

    def run(self, helper, plan: ResolvedPlan[S]) -> None:
        raise NotImplementedError()


def study_class(experiment: Any) -> type | None:
    """The specification class of a study (or a run(helper, spec) function)"""
    if isinstance(experiment, type) and issubclass(experiment, Study):
        for klass in experiment.__mro__:
            for base in getattr(klass, "__orig_bases__", ()):
                if get_origin(base) is Study and (args := get_args(base)):
                    if isinstance(args[0], type):
                        return args[0]
        return None
    fn = getattr(experiment, "callable", experiment)  # ExperimentHelper
    if callable(fn):
        parameters = list(inspect.signature(fn).parameters.values())
        if len(parameters) == 2:
            try:
                hints = get_type_hints(fn)
            except Exception:
                return None
            annotation = hints.get(parameters[1].name)
            if isinstance(annotation, type) and attr.has(annotation):
                return annotation
    return None


def _experiment_doc(experiment: Any) -> str | None:
    """The docstring of an experiment

    For a study, the docstring of its ``run`` method, or else of its class
    (:class:`Study` itself never contributes); for a ``run(helper, spec)``
    function, its docstring.
    """
    if is_study(experiment):
        classes = [
            klass
            for klass in experiment.__mro__
            if klass is not Study and issubclass(klass, Study)
        ]
        for klass in classes:
            if "run" in vars(klass):
                if doc := getattr(vars(klass)["run"], "__doc__", None):
                    return doc
        for klass in classes:
            if doc := vars(klass).get("__doc__"):
                return doc
        return None
    fn = getattr(experiment, "callable", experiment)  # ExperimentHelper
    if inspect.isroutine(fn):
        return fn.__doc__
    return None


def experiment_doc(experiment: Any) -> tuple[str, str]:
    """The title and description given by the docstring of an experiment

    The summary line (the first paragraph) is the title, the rest the
    description; ``("", "")`` without a docstring (or for a ``"module:name"``
    reference, not imported yet).
    """
    doc = _experiment_doc(experiment)
    if not doc:
        return "", ""
    summary, *rest = re.split(r"\n\s*\n", inspect.cleandoc(doc), maxsplit=1)
    return " ".join(summary.split()), rest[0].strip() if rest else ""


def fill_doc_metadata(spec: Any, experiment: Any) -> None:
    """Sets the empty ``title`` and ``description`` of a specification (if it
    has these fields) from the docstring of the experiment"""
    if not attr.has(type(spec)):
        return
    names = {f.name for f in attr.fields(type(spec))}
    title, description = experiment_doc(experiment)
    for name, value in (("title", title), ("description", description)):
        if name in names and value and not getattr(spec, name):
            setattr(spec, name, value)


def is_study(experiment: Any) -> bool:
    return isinstance(experiment, type) and issubclass(experiment, Study)


def _default_plan():
    from .builders import variants

    return variants({})


@dataclasses.dataclass(frozen=True, kw_only=True)
class ExperimentDef:
    """What ``experimaestro run module:name`` runs: an experiment and a plan

    A frozen value: ``d.replace(plan=..., id=...)`` derives
    another definition. Without ``id``, the runner uses
    ``<module>.<variable>``. Without ``title`` (or ``description``), the
    docstring of the experiment gives it (see :func:`experiment_doc`): the
    fields hold the explicit values only, the effective ones are
    :attr:`effective_title` and :attr:`effective_description`.
    """

    #: A :class:`Study` subclass, or a plain ``run(helper, spec)`` function;
    #: ``"module:name"`` imports it when running, after ``pre_experiment``
    experiment: type[Study] | Callable | str
    #: The plan (default: the specification's defaults alone)
    plan: Any = dataclasses.field(default_factory=_default_plan)
    #: The experiment id (default: ``<module>.<variable>``)
    id: str | None = None
    #: The title (default: the summary line of the experiment's docstring)
    title: str = ""
    subtitle: str = ""
    #: The description (default: the rest of the experiment's docstring)
    description: str = ""
    paper: str = ""
    #: The experiment's tags (YAML ``tags:``)
    tags: tuple[str, ...] = ()
    pythonpath: tuple[Path, ...] = ()
    pre_experiment: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "plan", to_plan(self.plan))
        object.__setattr__(self, "tags", tuple(self.tags))
        object.__setattr__(self, "pythonpath", tuple(Path(p) for p in self.pythonpath))
        if isinstance(self.experiment, str):
            # Imported (and checked) when running
            return
        cls = self.spec_class
        if cls is None:
            raise TypeError(
                f"cannot find the specification class of {self.experiment!r}:"
                " use Study[S], or annotate the spec argument of run(helper, spec)"
            )
        plan_cls = self.plan.cls
        if plan_cls is not None and not issubclass(cls, plan_cls):
            raise TypeError(
                f"the plan is for {plan_cls.__qualname__}, but the experiment"
                f" takes {cls.__qualname__}"
            )

    def replace(self, **changes: Any) -> "ExperimentDef":
        """Another definition, with some fields changed

        Same keywords as the constructor; ``dataclasses.replace`` semantics
        (an explicit ``id`` is copied: leave it out for another run of the
        same experiment).
        """
        return dataclasses.replace(self, **changes)

    @property
    def effective_title(self) -> str:
        """The title, or else the summary line of the experiment's docstring"""
        return self.title or experiment_doc(self.experiment)[0]

    @property
    def effective_description(self) -> str:
        """The description, or else the rest of the experiment's docstring"""
        return self.description or experiment_doc(self.experiment)[1]

    @property
    def spec_class(self) -> type | None:
        return study_class(self.experiment)

    def _spec_class(self) -> type:
        cls = self.spec_class
        if cls is None:
            raise TypeError(
                f"cannot find the specification class of {self.experiment!r}"
            )
        return cls

    def initial_assignments(self) -> list[Assignment]:
        """The metadata, as assignments of the specification fields"""
        cls = self._spec_class()
        names = {f.name for f in attr.fields(cls)}
        values = {
            "id": self.id,
            "title": self.effective_title,
            "subtitle": self.subtitle,
            "description": self.effective_description,
            "paper": self.paper,
            "tags": list(self.tags) or None,
            "pythonpath": [str(p) for p in self.pythonpath] or None,
            "pre_experiment": self.pre_experiment,
        }
        return [
            Assignment((name,), value)
            for name, value in values.items()
            if name in names and value not in (None, "")
        ]

    def resolve(self, extra: Plan | None = None) -> ResolvedPlan:
        """Resolves the plan (with ``extra`` combined last, right side winning)"""
        from .resolve import resolve

        plan = self.plan if extra is None else self.plan >> extra
        cls = self._spec_class()
        return ResolvedPlan(cls, resolve(plan, cls, self.initial_assignments()))
