# Hyperparameter tuning

:::{note} Alpha feature
Hyperparameter tuning is new, and in **alpha** like the rest of plans (see
[Feature stability](../../stability.md)).
:::

A grid lists its runs before the experiment starts. A *search* proposes them
during the run, from the results of the previous ones. Three parts:

| Part | Where | Example |
| --- | --- | --- |
| What is tuned: the fields and their distributions | the plan | `tunable({p.lr: loguniform(1e-5, 1e-2)})` |
| How it is searched: driver, number of trials, parallelism, journal | the definition | `Tuning(RandomSearch(seed=0), trials=20, parallel=4, journal=...)` |
| What is measured | the experiment | `trial.report(task, read_metric)` |

## A search

```python
# myproject/xps/lr_search.py
from experimaestro.experiments.plan import (
    ExperimentDefinition,
    Journal,
    RandomSearch,
    Tuning,
    fields,
    grid,
    loguniform,
    choice,
    tunable,
)
from myproject.experiment import Training, run

p = fields(Training)

# One search per model size: 2 searches of 20 trials
search = grid(p.model.size, ["small", "large"]) * tunable(
    {
        p.learner.lr: loguniform(1e-5, 1e-2),
        p.learner.warmup: choice([1000, 5000]),
    }
)

xp = ExperimentDefinition(
    experiment=run,
    plan=search,
    tuning=Tuning(
        RandomSearch(seed=0),
        trials=20,  # per search
        parallel=4,  # trials running at once, per search
        maximize=True,  # the reported metric is maximized
        journal=Journal.experiment(),  # see below: required
    ),
)
```

The experiment iterates over the trials like over any patch. Each trial is
reported with the task that measures it, and a function reading the metric
once the task has completed:

```python
def read_ndcg(evaluation: Evaluate) -> float:
    return json.loads(evaluation.results.read_text())["ndcg@10"]


def run(helper, plan: Plan[Training]):
    for model in plan.each(p.model):
        # trials as the driver proposes them: when 4 are running, the next
        # one waits until one of them has completed
        for trial in model.each():
            learner = Learn.C(model=..., lr=trial.spec.learner.lr).submit()
            evaluation = Evaluate.C(model=learner.model).submit()
            trial.report(evaluation, read_ndcg)
        # after the loop, all the trials have completed
        best = model.best()
        Evaluate.C(model=..., dataset=test_set).submit()  # only the best one
```

- **Trials.** A trial is a scope of one patch: `trial.spec`, `trial.id`
  (`size=small,trial-3`, numbered in the order the trials are proposed) and
  `trial.tags` (the patch's tags and the proposed values). Each trial must be
  reported before the loop asks for the next one.
- **Results.** A failed job, or a metric that cannot be read, is a failed
  trial. `scope.best()` gives the best trial below a scope, `scope.best(k=3)`
  the 3 best ones, `scope.trials()` all of them (`trial.value`: the result).
- **Tuned fields** are only known in the trials: reading one from an outer
  scope (`model.spec.learner.lr`), or iterating over it with `each`, raises
  `VaryingField`, so that what is built once for all the trials (test sets,
  data) does not depend on them.
- **Composition.** `tunable(...)` is a plan: `base >> t` applies shared values
  to every trial, `a * t` runs one search per patch of `a`, `a + t` runs the
  patches of `a`, then the search. A patch can be combined with a single
  `tunable`; assigning a tuned field after it, or applying `map`, `where` or
  `expand` to it, is an error (for now).

Distributions:

| Function | Values | Field |
| --- | --- | --- |
| `uniform(low, high)` | a float, uniformly | float |
| `loguniform(low, high)` | a float, uniformly on a log scale | float |
| `intrange(low, high, step=1)` | an integer, `high` included | int |
| `choice([v1, v2, ...])` | one of the values | any |

`experimaestro plan list` shows the tuned fields of each patch, and the
tuning:

```console
$ experimaestro plan list myproject/xps/lr_search.py
size=small  tuned: lr ~ loguniform(1e-05, 0.01), warmup ~ choice([1000, 5000])
size=large  tuned: lr ~ loguniform(1e-05, 0.01), warmup ~ choice([1000, 5000])
tuning: RandomSearch(seed=0), 20 trials and 4 in parallel per search (Journal.experiment())
```

`experimaestro run --trials N --parallel N` overrides the definition.

## The journal: reproducible searches

Each search writes a *journal*: the trials it proposed and their results, in
the order they happened. A run first **replays** the journal to the driver,
which is then in the same state as when the journal was written, and continues
the search from there. The trials of the journal are proposed again with the
same values, hence the same parameters: their jobs are reused, finished or
still running. So:

- a rerun (after a crash, or with `--trials 40`) continues the search instead
  of starting it again;
- the trials are told to the driver as soon as they complete, whatever their
  order: nothing waits for a slow trial, and the journal keeps that order;
- changing the plan's values under the search, its space or its driver starts
  a new search (the journal's file name holds a key of all three).

Where the journal is kept is **required**, since it decides what a rerun does:

| `journal=` | Kept in | A new run |
| --- | --- | --- |
| `Journal.experiment()` | the experiment's folder in the workspace (`<workspace>/experiments/<id>/tuning/`, shared by its runs) | continues the searches |
| `Journal.folder("tuning")` | a folder, relative to the module of the definition: e.g. in the project, to version it with git | continues the searches, wherever the project is run |
| `Journal.none()` | nowhere | starts the searches from scratch |

The journals are files ending with `.xpm-journal.jsonl`, one per search (a
JSON line per event). Each event is written as soon as it happens, through a
temporary file synced to disk and then moved in place, so a journal is never
half-written; a lock (`<journal>.lock`) is held while the search runs, so two
processes cannot run the same search at once (the second one stops with an
error).
Deleting one restarts its search. Committing them records the searches with
the code: someone else running the project gets the same trials, reusing their
jobs if they share the workspace.

**What each run did.** The journal belongs to the search, shared by the runs;
each run records in its `plan.json` (in the run folder) what it did with each
search, updated as the search goes:

```json
"searches": [{
  "patch": "size=small",
  "journal": ".../tuning/size=small-3f2a….xpm-journal.jsonl",
  "key": "3f2a…",
  "tuning": "tuning: RandomSearch(seed=0), 40 trials and 4 in parallel per search (Journal.experiment())",
  "state": "complete",
  "replayed": {"events": 40, "trials": 20, "results": 20},
  "added": {"trials": [20, 39], "results": [20, 39]},
  "best": {"trial": "size=small,trial-27", "value": 0.412}
}]
```

`replayed` is what the run read from the journal (events, trials and results),
`added` the trials it proposed and the results it received (first and last
trial numbers), `state` is `running`, `complete`, `stopped` (the loop was left
early) or `failed`. A journal shorter than the `replayed.events` of an earlier
run was replaced or truncated (e.g. an older version from git).

:::{warning}
`--sync` never copies the journals to the remote host, nor deletes them there,
whatever the [sync options](../../cli.md): the journals written by the runs
on the remote host are kept. To version them, copy them back from the remote
host.
:::

## Drivers

A driver proposes the trials of one search; a *driver setting* (the value
given to `Tuning`) creates one driver per search.

| Setting | Needs | Searches with |
| --- | --- | --- |
| `RandomSearch(seed=0)` | nothing | independent random samples |
| `Optuna(seed=0, sampler="tpe", options={...})` | `pip install experimaestro[optuna]` | an [Optuna](https://optuna.org) sampler: `tpe`, `random`, `cmaes`, `gp`, with its other arguments in `options` |

`Optuna` is imported from `experimaestro.experiments.plan.tuning_optuna`.
Drivers are seeded, so that a search without journal, or whose journal was
lost, proposes the same first trials. When replaying a journal, a driver that
does not reproduce it (another sampler, a version change) takes the recorded
values, with a warning.

A new driver implements `TuningDriver` (`start`, `ask`, `tell`), and its
setting `DriverSetting` (`create`, and `key`, which describes it in the
search's key):

```python
class TuningDriver(ABC):
    def start(self, space: dict[str, Distribution], maximize: bool) -> None: ...
    def ask(self, fixed: dict[str, Any] | None = None) -> dict[str, Any]:
        """The values of the next trial; when replaying the journal, `fixed`
        are the recorded values, which the driver must take"""

    def tell(self, trial: int, value: float | None) -> None:
        """The result of a trial (None: failed)"""
```

The calls are made one at a time, in the experiment's thread.

## Limits (alpha)

- The searches of a plan run one after the other when the loops reach them
  (each search runs `parallel` trials at once).
- No pruning: a trial runs until its task completes.
- `map`, `where` and `expand` cannot be applied to a tunable plan yet.
