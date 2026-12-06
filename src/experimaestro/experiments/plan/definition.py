"""Experiment definitions"""

import dataclasses
import inspect
import re
import sys
from collections.abc import Callable
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING, Any, get_args, get_origin, get_type_hints

import attr

from .plan import Assignment, Patch, Plan, to_plan
from .scope import ResolvedPlan, Scope

if TYPE_CHECKING:
    from experimaestro.experiments.cli import ExperimentHelper


def run_function(experiment: Any) -> Any:
    """The function of an experiment (unwraps an ExperimentHelper)"""
    from experimaestro.experiments.cli import ExperimentHelper

    if isinstance(experiment, ExperimentHelper):
        return experiment.callable
    return experiment


def _parameter_annotation(experiment: Any) -> Any:
    """The annotation of the second parameter of ``run(helper, x)``"""
    fn = run_function(experiment)
    if not callable(fn) or isinstance(fn, type):
        return None
    try:
        parameters = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return None
    if len(parameters) != 2:
        return None
    try:
        hints = get_type_hints(fn)
    except Exception:
        return None
    return hints.get(parameters[1].name)


def _plan_argument(annotation: Any) -> type | None:
    """``S`` if the annotation is ``Plan[S]`` or ``ResolvedPlan[S]``"""
    origin = get_origin(annotation)
    if isinstance(origin, type) and issubclass(origin, (Plan, Scope)):
        args = get_args(annotation)
        if args and isinstance(args[0], type) and attr.has(args[0]):
            return args[0]
    return None


def experiment_class(experiment: Any) -> type | None:
    """The specification class of an experiment

    The annotation of the second parameter of ``run(helper, spec: S)`` or
    ``run(helper, plan: Plan[S])`` (``ResolvedPlan[S]`` is also accepted);
    None if there is none.
    """
    annotation = _parameter_annotation(experiment)
    if isinstance(annotation, type) and attr.has(annotation):
        return annotation
    return _plan_argument(annotation)


def takes_plan(experiment: Any) -> bool:
    """True for ``run(helper, plan: Plan[S])``, that receives the whole plan"""
    return _plan_argument(_parameter_annotation(experiment)) is not None


def experiment_doc(experiment: Any) -> tuple[str, str]:
    """The title and description given by the docstring of an experiment

    The summary line (the first paragraph) of the docstring of the run
    function is the title, the rest the description; ``("", "")`` without a
    docstring (or for a ``"module:name"`` reference, not imported yet).
    """
    fn = run_function(experiment)
    doc = fn.__doc__ if inspect.isroutine(fn) else None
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


def _caller_module() -> str | None:
    """The module creating a definition (outside this module and dataclasses)"""
    frame: FrameType | None = sys._getframe(1)
    while frame is not None:
        name = frame.f_globals.get("__name__")
        if name not in (__name__, "dataclasses") and not (
            frame.f_code.co_filename.startswith("<")
        ):
            return name
        frame = frame.f_back
    return None


@dataclasses.dataclass(frozen=True, kw_only=True)
class ExperimentDef:
    """What ``experimaestro run`` runs: an experiment and a plan

    A frozen value: ``d.replace(plan=..., id=...)`` derives
    another definition. Without ``id``, the runner uses the module's last
    name component if the module holds only this definition, else
    ``<module>.<variable>``. Without ``title`` (or ``description``), the
    docstring of the experiment gives it (see :func:`experiment_doc`): the
    fields hold the explicit values only, the effective ones are
    :attr:`effective_title` and :attr:`effective_description`.
    """

    #: A ``run(helper, spec: S)`` function (called once, with one
    #: specification) or ``run(helper, plan: Plan[S])`` (called once, with the
    #: resolved plan); ``"module:name"`` imports it when running, after
    #: ``pre_experiment``
    experiment: "Callable | ExperimentHelper | str"
    #: The plan (default: the empty patch, the specification's defaults alone)
    plan: Any = dataclasses.field(default_factory=lambda: Patch(None))
    #: The experiment id (default: see above)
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
    #: The module where the definition was created (not an import of it)
    origin: str | None = dataclasses.field(
        default=None, init=False, compare=False, repr=False
    )

    def __post_init__(self):
        object.__setattr__(self, "origin", _caller_module())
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
                " annotate the second parameter of run, as run(helper, spec: S)"
                " or run(helper, plan: Plan[S])"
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
        return experiment_class(self.experiment)

    @property
    def takes_plan(self) -> bool:
        """True if the experiment receives the whole plan"""
        return takes_plan(self.experiment)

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
