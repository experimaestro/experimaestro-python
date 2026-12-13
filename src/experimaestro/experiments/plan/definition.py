"""Experiment definitions"""

import dataclasses
import functools
import inspect
import re
import sys
from collections.abc import Callable
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING, Any, get_args, get_origin, get_type_hints

import attr

from .plan import Assignment, Patch, PlanExpr, to_plan
from .scope import Plan

if TYPE_CHECKING:
    from experimaestro.experiments.cli import ExperimentHelper

    from .tuning import Tuning


def is_empty_plan(plan: PlanExpr) -> bool:
    """True for the empty patch (the default plan of a definition)"""
    return (
        isinstance(plan, Patch) and not plan.steps and not plan.names and not plan.marks
    )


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
    """``S`` if the annotation is ``Plan[S]`` (the resolved plan)"""
    origin = get_origin(annotation)
    if isinstance(origin, type) and issubclass(origin, Plan):
        args = get_args(annotation)
        if args and isinstance(args[0], type) and attr.has(args[0]):
            return args[0]
    return None


def experiment_class(experiment: Any) -> type | None:
    """The specification class of an experiment

    The annotation of the second parameter of ``run(helper, spec: S)`` or
    ``run(helper, plan: Plan[S])``; None if there is none.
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
class ExperimentDefinition:
    """What ``experimaestro run`` runs: an experiment and a plan

    A frozen value: ``d.replace(plan=..., id=...)`` derives
    another definition (with the same parent). Without ``id``, the runner
    uses the module's last name component if the module holds only this
    definition, else ``<module>.<variable>``. Without ``title`` (or
    ``description``), the docstring of the experiment gives it (see
    :func:`experiment_doc`): the fields hold the explicit values only, the
    effective ones are :attr:`effective_title` and
    :attr:`effective_description`.

    Definitions make a hierarchy with ``parent``: a child takes the
    experiment, the Python path and the paper of its parent when it does not
    give them, adds its tags to the parent's, and its plan refines the
    parent's (:attr:`full_plan` is ``parent.full_plan >> plan``). An
    ``abstract`` definition is a group of experiments: it is listed and
    searched, never run, and may have no experiment.
    """

    #: A ``run(helper, spec: S)`` function (called once, with one
    #: specification) or ``run(helper, plan: Plan[S])`` (called once, with the
    #: resolved plan); ``"module:name"`` imports it when running
    #: (default: the parent's; required unless the definition is abstract)
    experiment: "Callable | ExperimentHelper | str | None" = None
    #: The plan expression (default: the empty patch, the specification's
    #: defaults alone); with a parent, it refines the parent's plan
    plan: Any = dataclasses.field(default_factory=lambda: Patch(None))
    #: The definition this one refines (see above)
    parent: "ExperimentDefinition | None" = None
    #: A group of experiments, never run
    abstract: bool = False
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
    #: How the searches of the plan (``tunable``) are run (default: the
    #: parent's); required when the plan has tuned fields
    tuning: "Tuning | None" = None
    #: The module where the definition was created (not an import of it)
    origin: str | None = dataclasses.field(
        default=None, init=False, compare=False, repr=False
    )

    def __post_init__(self):
        object.__setattr__(self, "origin", _caller_module())
        object.__setattr__(self, "plan", to_plan(self.plan))
        tags = tuple(self.tags)
        pythonpath = tuple(Path(p) for p in self.pythonpath)
        if (parent := self.parent) is not None:
            if not isinstance(parent, ExperimentDefinition):
                raise TypeError(
                    f"parent: expected an ExperimentDefinition, got {parent!r}"
                )
            if self.experiment is None:
                object.__setattr__(self, "experiment", parent.experiment)
            if not self.paper:
                object.__setattr__(self, "paper", parent.paper)
            if self.tuning is None:
                object.__setattr__(self, "tuning", parent.tuning)
            tags = tuple(dict.fromkeys(parent.tags + tags))
            pythonpath = pythonpath or parent.pythonpath
        self._resolve_journal_folder()
        object.__setattr__(self, "tags", tags)
        object.__setattr__(self, "pythonpath", pythonpath)
        if self.experiment is None:
            if self.abstract:
                return
            raise TypeError(
                "an ExperimentDefinition needs an experiment (or a parent"
                " giving one), unless it is abstract"
            )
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
        plan_cls = self.full_plan.cls
        if plan_cls is not None and not issubclass(cls, plan_cls):
            raise TypeError(
                f"the plan is for {plan_cls.__qualname__}, but the experiment"
                f" takes {cls.__qualname__}"
            )

    def replace(self, **changes: Any) -> "ExperimentDefinition":
        """Another definition, with some fields changed

        Same keywords as the constructor; ``dataclasses.replace`` semantics
        (an explicit ``id`` is copied: leave it out for another run of the
        same experiment).
        """
        return dataclasses.replace(self, **changes)

    @functools.cached_property
    def full_plan(self) -> PlanExpr:
        """The plan, refining the parent's (``parent.full_plan >> plan``)"""
        if self.parent is None:
            return self.plan
        base = self.parent.full_plan
        if is_empty_plan(self.plan):
            return base
        if is_empty_plan(base):
            return self.plan
        return base >> self.plan

    @property
    def ancestors(self) -> "list[ExperimentDefinition]":
        """The parent, its parent, ... (closest first)"""
        result = []
        parent = self.parent
        while parent is not None:
            result.append(parent)
            parent = parent.parent
        return result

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
        if self.experiment is None:
            raise TypeError(
                "an abstract definition without experiment has no plan to"
                " resolve (give it an experiment, or use one of its children)"
            )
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
        }
        return [
            Assignment((name,), value)
            for name, value in values.items()
            if name in names and value not in (None, "")
        ]

    def resolve(self, extra: PlanExpr | None = None) -> Plan:
        """Resolves the plan (with ``extra`` combined last, right side winning)"""
        from .resolve import resolve

        from .resolve import PlanError
        from .tuning import TuningContext

        plan = self.full_plan if extra is None else self.full_plan >> extra
        cls = self._spec_class()
        patches = resolve(plan, cls, self.initial_assignments())
        is_open = any(p.open is not None for p in patches)
        if is_open and self.tuning is None:
            raise PlanError(
                "the plan has tuned fields (tunable): give the definition"
                " tuning=Tuning(...)"
            )
        if self.tuning is not None and not is_open:
            raise PlanError("tuning= is given, but the plan has no tunable(...)")
        context = None
        if self.tuning is not None:
            context = TuningContext(self.tuning, self.journal_folder())
        return Plan(cls, patches, context=context)

    def journal_folder(self) -> Path | None:
        """The folder of a ``Journal.folder`` (absolute, see below)"""
        if self.tuning is None:
            return None
        return self.tuning.journal.path

    def _resolve_journal_folder(self):
        """Makes a relative ``Journal.folder`` relative to the module of the
        definition (when it is created: ``replace`` keeps it)"""
        from .tuning import Journal

        if self.tuning is None or (path := self.tuning.journal.path) is None:
            return
        if path.is_absolute():
            return
        module = sys.modules.get(self.origin or "")
        file = getattr(module, "__file__", None) if module is not None else None
        base = Path(file).parent if file else Path.cwd()
        tuning = self.tuning.replace(journal=Journal.folder(base / path))
        object.__setattr__(self, "tuning", tuning)
