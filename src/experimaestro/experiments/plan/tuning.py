"""Hyperparameter tuning: searches whose trials are proposed during the run

A plan declares what is tuned (:func:`tunable`, a search space), the
definition which driver searches it, with what budget and where the search is
recorded (:class:`Tuning`), and the experiment what is measured
(:meth:`Trial.report`).

Each search keeps a *journal* of its events (proposed trials, results, in the
order they happened). A run first replays the journal to the driver, so that
the driver is in the same state as when the journal was written, then
continues the search: the trials proposed again have the same parameters,
hence reuse their jobs. Where the journal is kept is chosen explicitly
(:class:`Journal`).

.. warning::
    This feature is in **alpha**. The API may change in future releases.
"""

import concurrent.futures
import hashlib
import json
import logging
import math
import random
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import attr

from .paths import FieldPath, convert, path_names, path_root, path_type
from .plan import Item, PlanExpr, join_classes, written
from .render import Leaf, path_text, value_text

from .scope import Scope

if TYPE_CHECKING:
    from .resolve import ResolvedPatch

logger = logging.getLogger("xpm.plan.tuning")

JOURNAL_VERSION = 1


# --- Distributions


class Distribution(ABC):
    """The values a tuned field can take"""

    @abstractmethod
    def sample(self, rng: random.Random) -> Any:
        """A random value"""

    @abstractmethod
    def example(self) -> Any:
        """A valid value (to validate the patch before the search)"""

    def bind(self, value_type: Any, path: str) -> "Distribution":
        """Checks the distribution against the field type (converted values)"""
        return self

    def encode(self, value: Any) -> Any:
        """The value as JSON (in the journal)"""
        return value

    def decode(self, data: Any) -> Any:
        return data


def _is_int(value_type: Any) -> bool:
    return value_type is int


def _is_number(value_type: Any) -> bool:
    return value_type in (int, float)


@attr.frozen
class Uniform(Distribution):
    """A float, uniformly between ``low`` and ``high``"""

    low: float
    high: float

    def __attrs_post_init__(self):
        if not self.low < self.high:
            raise ValueError(f"uniform: {self.low} is not below {self.high}")

    def bind(self, value_type, path):
        if value_type is not float:
            raise TypeError(f"{path}: uniform() needs a float field")
        return self

    def sample(self, rng):
        return rng.uniform(self.low, self.high)

    def example(self):
        return self.low

    def __str__(self):
        return f"uniform({self.low!r}, {self.high!r})"


@attr.frozen
class LogUniform(Distribution):
    """A float between ``low`` and ``high``, uniformly on a log scale"""

    low: float
    high: float

    def __attrs_post_init__(self):
        if not 0 < self.low < self.high:
            raise ValueError(
                f"loguniform: needs 0 < low < high, got {self.low}, {self.high}"
            )

    def bind(self, value_type, path):
        if value_type is not float:
            raise TypeError(f"{path}: loguniform() needs a float field")
        return self

    def sample(self, rng):
        return math.exp(rng.uniform(math.log(self.low), math.log(self.high)))

    def example(self):
        return self.low

    def __str__(self):
        return f"loguniform({self.low!r}, {self.high!r})"


@attr.frozen
class IntRange(Distribution):
    """An integer between ``low`` and ``high`` (included), by ``step``"""

    low: int
    high: int
    step: int = 1

    def __attrs_post_init__(self):
        if not self.low <= self.high:
            raise ValueError(f"intrange: {self.low} is above {self.high}")
        if self.step < 1:
            raise ValueError("intrange: the step must be positive")

    def bind(self, value_type, path):
        if not _is_number(value_type):
            raise TypeError(f"{path}: intrange() needs an int (or float) field")
        return self

    def sample(self, rng):
        return rng.randrange(self.low, self.high + 1, self.step)

    def example(self):
        return self.low

    def __str__(self):
        step = f", step={self.step}" if self.step != 1 else ""
        return f"intrange({self.low}, {self.high}{step})"


@attr.frozen
class Choice(Distribution):
    """One of the given values (any type: stored by index in the journal)"""

    values: tuple[Any, ...]

    def __attrs_post_init__(self):
        if not self.values:
            raise ValueError("choice: no value")

    def bind(self, value_type, path):
        return Choice(tuple(convert(value_type, v) for v in self.values))

    def sample(self, rng):
        return self.values[rng.randrange(len(self.values))]

    def example(self):
        return self.values[0]

    def encode(self, value):
        return self.values.index(value)

    def decode(self, data):
        return self.values[data]

    def __str__(self):
        return f"choice([{', '.join(value_text(v) for v in self.values)}])"


def uniform(low: float, high: float) -> Uniform:
    """A float, uniformly between ``low`` and ``high``"""
    return Uniform(float(low), float(high))


def loguniform(low: float, high: float) -> LogUniform:
    """A float between ``low`` and ``high``, uniformly on a log scale"""
    return LogUniform(float(low), float(high))


def intrange(low: int, high: int, step: int = 1) -> IntRange:
    """An integer between ``low`` and ``high`` (included)"""
    return IntRange(int(low), int(high), int(step))


def choice(values) -> Choice:
    """One of the values"""
    return Choice(tuple(values))


# --- The search space in a plan


@attr.frozen
class TunedField:
    """A tuned field of an open patch"""

    names: tuple[str, ...]
    distribution: Distribution
    #: Where the trial's value is assigned (index in the patch's assignments):
    #: assignments made later in the plan would replace it (an error)
    position: int

    @property
    def path(self) -> str:
        return ".".join(self.names)


class Tunable(PlanExpr):
    """``tunable({path: distribution})``: an open patch (see :func:`tunable`)"""

    def __init__(self, space: dict):
        if not isinstance(space, dict) or not space:
            raise TypeError("tunable() takes a non-empty dict {path: distribution}")
        fields: list[tuple[tuple[str, ...], Distribution]] = []
        cls = None
        for path, distribution in space.items():
            if not isinstance(path, FieldPath):
                raise TypeError(f"tunable(): {path!r} is not a path (fields(S).x)")
            if not isinstance(distribution, Distribution):
                raise TypeError(
                    f"tunable(): {path_text(path)} needs a distribution (uniform,"
                    f" loguniform, intrange, choice), not {distribution!r}"
                )
            fields.append(
                (
                    path_names(path),
                    distribution.bind(path_type(path), path_text(path)),
                )
            )
            cls = join_classes(cls, path_root(path))
        self.fields = tuple(fields)
        self.cls = cls

    def __repr__(self):
        return f"tunable({self.space_text()})"

    def space_text(self) -> str:
        return ", ".join(f"{'.'.join(n)} ~ {d}" for n, d in self.fields)

    def evaluate(self, ctx: Item) -> list[Item]:
        from .resolve import PlanError

        if ctx.space:
            raise PlanError(
                "a patch can be combined with one tunable(...) only: put all"
                " the tuned fields in the same tunable({...})"
            )
        position = len(ctx.assignments)
        return [
            ctx.evolve(
                space=tuple(
                    TunedField(ctx.prefix + names, distribution, position)
                    for names, distribution in self.fields
                )
            )
        ]


def tunable(space: dict) -> PlanExpr:
    """A search: patches proposed during the run, from the reported metrics

    ``space`` maps paths to distributions (:func:`uniform`,
    :func:`loguniform`, :func:`intrange`, :func:`choice`). Combined like any
    plan: ``base >> t`` applies shared values to every trial, ``a * t`` runs
    one search per patch of ``a``. The definition says how it is searched
    (``ExperimentDefinition(tuning=Tuning(...))``).
    """
    result = Tunable(space)
    items = ", ".join(
        f"{path_text(path)}: {d}"
        for path, d in zip(space, (d for _, d in result.fields))
    )
    return written(result, Leaf(f"tunable({{{items}}})"))


# --- Drivers


class TuningDriver(ABC):
    """Proposes the trials of one search (created by a :class:`DriverSetting`)

    Calls are made one at a time, in the experiment's main thread. For a
    rerun, the journal is replayed with the same calls in the same order,
    giving the recorded values to ``ask``.
    """

    def start(self, space: dict[str, Distribution], maximize: bool) -> None:
        """Opens the search (the space maps dotted paths to distributions)"""

    @abstractmethod
    def ask(self, fixed: dict[str, Any] | None = None) -> dict[str, Any]:
        """The values of the next trial

        :param fixed: when replaying the journal, the values recorded for this
            trial: the driver must take them (and return them)
        """

    def tell(self, trial: int, value: float | None) -> None:
        """The result of a trial (None: the trial failed)"""


class DriverSetting(ABC):
    """How a search is driven: a plain value creating one driver per search"""

    @abstractmethod
    def create(self) -> TuningDriver: ...

    def key(self) -> str:
        """A stable description (part of the search's key)"""
        return repr(self)


@attr.frozen(kw_only=True)
class RandomSearch(DriverSetting):
    """Independent random samples (seeded)"""

    seed: int

    def create(self) -> TuningDriver:
        return _RandomDriver(self.seed)


class _RandomDriver(TuningDriver):
    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.space: dict[str, Distribution] = {}

    def start(self, space, maximize):
        self.space = space

    def ask(self, fixed=None):
        # Samples even when replaying, so that the generator stays in step
        values = {path: d.sample(self.rng) for path, d in self.space.items()}
        return dict(fixed) if fixed is not None else values


# --- Where the journal is kept


@attr.frozen
class Journal:
    """Where the journal of the searches is kept (see :class:`Tuning`)

    - :meth:`experiment`: in the experiment's folder of the workspace; a rerun
      resumes the searches;
    - :meth:`folder`: in a folder (relative to the module of the definition),
      e.g. in the project, so that it can be versioned;
    - :meth:`none`: no journal; every run starts the searches from scratch.
    """

    kind: str
    path: Path | None = None

    @staticmethod
    def experiment() -> "Journal":
        """In the experiment's folder (``<workspace>/experiments/<id>/tuning``)"""
        return Journal("experiment")

    @staticmethod
    def folder(path: str | Path) -> "Journal":
        """In this folder (relative to the module of the definition)

        Can be versioned (e.g. with git). ``--sync`` never copies the
        journals (``*.xpm-journal.jsonl``), so that those of the remote host
        are kept: to version them, fetch them back from the remote host.
        """
        return Journal("folder", Path(path))

    @staticmethod
    def none() -> "Journal":
        """No journal: each run starts the searches from scratch"""
        return Journal("none")

    def __str__(self):
        match self.kind:
            case "folder":
                return f"Journal.folder({str(self.path)!r})"
            case _:
                return f"Journal.{self.kind}()"


_MISSING: Any = object()


class Tuning:
    """How the searches of a plan are run

    :param driver: the driver setting (``RandomSearch(seed=0)``,
        ``Optuna(seed=0)``)
    :param trials: number of trials per search
    :param journal: where the searches are recorded (required, see
        :class:`Journal`)
    :param parallel: trials running at once, per search
    :param maximize: True if the reported metric is to be maximized
    """

    def __init__(
        self,
        driver: DriverSetting,
        *,
        trials: int,
        journal: Journal = _MISSING,
        parallel: int = 1,
        maximize: bool = True,
    ):
        if journal is _MISSING:
            raise TypeError(
                "Tuning() needs journal=, where the searches are recorded:"
                " Journal.experiment() (in the experiment's folder: a rerun"
                " resumes the search), Journal.folder(path) (e.g. in the"
                " project, to version it) or Journal.none() (every run starts"
                " from scratch)"
            )
        if not isinstance(journal, Journal):
            raise TypeError(f"journal: expected a Journal, got {journal!r}")
        if not isinstance(driver, DriverSetting):
            raise TypeError(f"Tuning: {driver!r} is not a driver setting")
        if trials < 1 or parallel < 1:
            raise ValueError("Tuning: trials and parallel must be positive")
        self.driver = driver
        self.trials = trials
        self.journal = journal
        self.parallel = parallel
        self.maximize = maximize

    def replace(self, **changes) -> "Tuning":
        def get(name: str, value: Any) -> Any:
            return changes.pop(name, value)

        result = Tuning(
            get("driver", self.driver),
            trials=get("trials", self.trials),
            journal=get("journal", self.journal),
            parallel=get("parallel", self.parallel),
            maximize=get("maximize", self.maximize),
        )
        if changes:
            raise TypeError(f"Tuning.replace: unknown {', '.join(changes)}")
        return result

    def __repr__(self):
        return (
            f"Tuning({self.driver.key()}, trials={self.trials},"
            f" parallel={self.parallel}, journal={self.journal},"
            f" maximize={self.maximize})"
        )

    def describe(self) -> str:
        return (
            f"tuning: {self.driver.key()}, {self.trials} trials and"
            f" {self.parallel} in parallel per search ({self.journal})"
        )


# --- Running a search


class TuningContext:
    """What the scopes of a plan share to run its searches"""

    def __init__(self, tuning: Tuning, folder: Path | None):
        self.tuning = tuning
        #: The folder of a Journal.folder (resolved); None otherwise
        self.folder = folder
        self.searches: dict[int, "Search"] = {}
        #: The run's plan.json and its content (see :meth:`attach`)
        self.plan_file: Path | None = None
        self.plan_record: dict | None = None

    def attach(self, plan_file: Path, record: dict):
        """Records the searches in the run's plan.json (key ``searches``)"""
        self.plan_file, self.plan_record = plan_file, record

    def save(self):
        """Writes the run's plan.json with the state of the searches"""
        from experimaestro.utils.atomic import atomic_write_json

        if self.plan_file is None or self.plan_record is None:
            return
        self.plan_record["searches"] = [s.record() for s in self.searches.values()]
        atomic_write_json(self.plan_file, self.plan_record, indent=2)

    def search(self, patch: "ResolvedPatch") -> "Search":
        if (search := self.searches.get(id(patch))) is None:
            search = self.searches[id(patch)] = Search(patch, self)
        return search

    def journal_folder(self) -> Path | None:
        match self.tuning.journal.kind:
            case "none":
                return None
            case "folder":
                assert self.folder is not None
                return self.folder
        from experimaestro.scheduler.experiment import experiment

        xp = experiment.CURRENT
        if xp is None:
            raise RuntimeError("a search runs in an experiment")
        return xp.experiment_base / "tuning"


def _normal_mode() -> bool:
    from experimaestro.run_mode import RunMode
    from experimaestro.scheduler.experiment import experiment

    xp = experiment.CURRENT
    return xp is None or xp.run_mode == RunMode.NORMAL


class Search:
    """A search: the trials of an open patch"""

    def __init__(self, patch: "ResolvedPatch", context: TuningContext):
        assert patch.open is not None
        self.patch = patch
        self.open = patch.open
        self.tuning = context.tuning
        self.context = context
        self.trials: list["Trial"] = []
        #: Results (None: failed), by trial number
        self.results: dict[int, float | None] = {}
        #: Reported trials whose job has not ended
        self._running: dict[int, tuple[concurrent.futures.Future, "Trial"]] = {}
        self._iterated = False
        #: The journal being written: its path and lines (None: not written)
        self._journal: Path | None = None
        self._lines: list[str] = []
        self._lock: Any = None
        # What this run did (recorded in its plan.json)
        self.replayed = {"events": 0, "trials": 0, "results": 0}
        self.added_trials: list[int] = []
        self.added_results: list[int] = []
        self.state = "not started"
        self.space = {f.path: f.distribution for f in self.open.fields}

    # --- Identity and journal

    @property
    def key(self) -> str:
        """Changes when the search changes (base patch, space, driver)"""
        text = repr(
            (
                repr(self.open.base_spec),
                [(f.path, str(f.distribution)) for f in self.open.fields],
                self.tuning.driver.key(),
                self.tuning.maximize,
            )
        )
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    def journal_path(self) -> Path | None:
        folder = self.context.journal_folder()
        if folder is None:
            return None
        name = self.patch.id if self.patch.id != "default" else "search"
        safe = "".join(c if c.isalnum() or c in "-_.=," else "_" for c in name)
        from experimaestro.cli.project import JOURNAL_SUFFIX

        return folder / f"{safe}-{self.key}{JOURNAL_SUFFIX}"

    def _read_journal(self, path: Path | None) -> list[dict]:
        if path is None or not path.exists():
            return []
        events = []
        with path.open() as f:
            for line in f:
                if line.strip():
                    events.append(json.loads(line))
        if events and events[0].get("version") != JOURNAL_VERSION:
            raise RuntimeError(f"{path}: unsupported journal version")
        return events[1:]

    def _write(self, event: dict):
        """Records an event: the whole journal is written to a temporary file,
        synced to disk, then moved in place (a journal is never half-written)"""
        from experimaestro.utils.atomic import atomic_write

        if self._journal is None:
            return
        self._lines.append(json.dumps(event) + "\n")
        atomic_write(self._journal, "".join(self._lines), fsync=True)

    def _lock_journal(self, path: Path | None):
        """Locks the journal while the search runs (one process at a time)"""
        import filelock

        from experimaestro.locking import create_file_lock

        if path is None or not _normal_mode():
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        lock = create_file_lock(path.with_name(path.name + ".lock"), timeout=0)
        try:
            lock.acquire()
        except filelock.Timeout:
            raise RuntimeError(
                f"the search of {self.patch.id} is run by another process"
                f" (its journal {path} is locked)"
            ) from None
        self._lock = lock

    def _open_journal(self, path: Path | None):
        if path is None or not _normal_mode():
            return
        self._journal = path
        if path.exists():
            self._lines = path.read_text().splitlines(keepends=True)
        else:
            self._write(
                {
                    "version": JOURNAL_VERSION,
                    "patch": self.patch.id,
                    "space": {p: str(d) for p, d in self.space.items()},
                    "driver": self.tuning.driver.key(),
                    "maximize": self.tuning.maximize,
                }
            )

    # --- Iteration

    def _trial(self, values: dict[str, Any], scope: "Scope") -> "Trial":
        n = len(self.trials)
        trial = Trial(self, n, self.open.trial(n, values), scope)
        self.trials.append(trial)
        return trial

    def run(self, scope: "Scope") -> Iterator["Trial"]:
        """The trials: those of the journal, then new ones"""
        from .resolve import PlanError

        if self._iterated:
            raise PlanError(f"the search of {self.patch.id} is already iterated")
        self._iterated = True

        driver = self.tuning.driver.create()
        driver.start(dict(self.space), self.tuning.maximize)

        # Replays the journal (locked until the search ends)
        path = self.journal_path()
        self._lock_journal(path)
        self.state = "running"
        try:
            self._replay(driver, path, scope)
            self._open_journal(path)
            self.context.save()
            yield from self._iterate(driver, scope)
            self.state = "complete"
        except GeneratorExit:
            self.state = "stopped"
            raise
        except BaseException:
            self.state = "failed"
            raise
        finally:
            self.context.save()
            self._journal = None
            if self._lock is not None:
                self._lock.release()
                self._lock = None

    def record(self) -> dict:
        """What this run did with the search (for its plan.json)"""
        best = self.ranked()
        path = self.journal_path() if self.tuning.journal.kind != "none" else None
        return {
            "patch": self.patch.id,
            "journal": None if path is None else str(path),
            "key": self.key,
            "tuning": self.tuning.describe(),
            "state": self.state,
            "replayed": dict(self.replayed),
            "added": {
                "trials": _span(self.added_trials),
                "results": _span(self.added_results),
            },
            "best": (
                None
                if not best
                else {"trial": best[0].id, "value": self.results[best[0].n]}
            ),
        }

    def _replay(self, driver: TuningDriver, path: Path | None, scope) -> None:
        """Replays the journal to the driver (the trials, and their results)"""
        warned = False
        events = self._read_journal(path)
        self.replayed["events"] = len(events)
        for event in events:
            if "propose" in event:
                fields = {f.path: f.distribution for f in self.open.fields}
                values = {p: fields[p].decode(v) for p, v in event["values"].items()}
                proposed = driver.ask(dict(values))
                if proposed != values and not warned:
                    logger.warning(
                        "The driver does not reproduce the journal %s (not"
                        " seeded?): the recorded values are used",
                        path,
                    )
                    warned = True
                self._trial(values, scope)
            elif "tell" in event:
                driver.tell(event["tell"], event["value"])
                self.results[event["tell"]] = event["value"]
                self.replayed["results"] += 1
        self.replayed["trials"] = len(self.trials)
        if self.trials:
            logger.info(
                "Search %s: %d trials replayed from %s",
                self.patch.id,
                len(self.trials),
                path,
            )

    def _iterate(self, driver: TuningDriver, scope: "Scope") -> Iterator["Trial"]:
        previous: Trial | None = None
        for trial in list(self.trials):
            self._check_reported(previous)
            yield trial
            previous = trial
            self._collect(driver, block=False)

        normal = _normal_mode()
        while len(self.trials) < self.tuning.trials:
            self._check_reported(previous)
            while len(self._running) >= self.tuning.parallel:
                self._collect(driver, block=True)
            self._collect(driver, block=False)
            if not normal and len(self.trials) >= self.tuning.parallel:
                logger.info(
                    "Search %s: not run (run mode), stopping after %d trials",
                    self.patch.id,
                    len(self.trials),
                )
                break
            values = driver.ask()
            trial = self._trial(values, scope)
            self.added_trials.append(trial.n)
            self._write(
                {
                    "propose": trial.n,
                    "values": {p: self.space[p].encode(v) for p, v in values.items()},
                }
            )
            yield trial
            previous = trial

        self._check_reported(previous)
        while normal and self._running:
            self._collect(driver, block=True)

    def _check_reported(self, trial: "Trial | None"):
        from .resolve import PlanError

        if trial is not None and not trial.reported:
            raise PlanError(
                f"{trial.id} was not reported: call trial.report(task, metric)"
                " in the loop over the trials"
            )

    def _collect(self, driver: TuningDriver, block: bool):
        """Tells the driver the results of the trials whose job ended"""
        if not self._running:
            return
        futures = {future: n for n, (future, _) in self._running.items()}
        if block:
            concurrent.futures.wait(
                futures, return_when=concurrent.futures.FIRST_COMPLETED
            )
        for n in sorted(n for f, n in futures.items() if f.done()):
            future, trial = self._running.pop(n)
            value = trial._value(future)
            self.results[n] = value
            driver.tell(n, value)
            self._write({"tell": n, "value": value})
            self.added_results.append(n)
            self.context.save()
            logger.info("Search %s: %s → %s", self.patch.id, trial.id, value)

    # --- Results

    def ranked(self) -> list["Trial"]:
        """The trials with a result, best first"""
        done = [t for t in self.trials if self.results.get(t.n) is not None]
        return sorted(
            done,
            key=lambda t: self.results[t.n],  # type: ignore[arg-type,return-value]
            reverse=self.tuning.maximize,
        )


def _span(numbers: list[int]) -> list[int]:
    """[first, last] of trial numbers ([] if none)"""
    return [min(numbers), max(numbers)] if numbers else []


class Trial(Scope):
    """A trial of a search: a scope of one patch, with :meth:`report`"""

    def __init__(self, search: Search, n: int, patch: "ResolvedPatch", scope: Scope):
        super().__init__(
            scope.cls, [patch], scope._prefix, dict(scope._fixed), scope._context
        )
        self.search = search
        self.n = n
        self.reported = False
        self.task: Any = None
        self.metric: Callable[[Any], float] | None = None

    @property
    def value(self) -> float | None:
        """The reported value (None: not known yet, or failed)"""
        return self.search.results.get(self.n)

    def report(self, task: Any, metric: Callable[[Any], float]) -> None:
        """Reports the task that measures this trial

        Once the task's job has completed, ``metric(task)`` gives the value
        of the trial (the driver gets it, and the next trials depend on it).
        A failed job (or a failing metric) is a failed trial.
        """
        if self.reported:
            raise RuntimeError(f"{self.id} was already reported")
        self.reported = True
        self.task, self.metric = task, metric
        if self.n in self.search.results:
            # Replayed from the journal
            return
        if not _normal_mode():
            return
        job = task.__xpm__.job
        if job is None:
            raise RuntimeError(f"{self.id}: submit the task before reporting it")
        self.search._running[self.n] = (job.finalState(), self)

    def _value(self, future: concurrent.futures.Future) -> float | None:
        state = future.result()
        if state is None or state.is_error():
            logger.warning("%s failed (job state: %s)", self.id, state)
            return None
        try:
            assert self.metric is not None
            return float(self.metric(self.task))
        except Exception:
            logger.exception("%s: the metric could not be read", self.id)
            return None

    def __repr__(self):
        return f"Trial({self.id}, value={self.value})"


__all__ = [
    "Choice",
    "Distribution",
    "DriverSetting",
    "IntRange",
    "Journal",
    "LogUniform",
    "RandomSearch",
    "Search",
    "Trial",
    "Tuning",
    "TuningDriver",
    "Uniform",
    "choice",
    "intrange",
    "loguniform",
    "tunable",
    "uniform",
]
