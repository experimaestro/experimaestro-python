---
title: "Experimental plans for parameter sweeps (alpha)"
category: announcements
---

A sweep is rarely a plain grid: some values are shared by every run, a few
ablations change one thing, two parameters must change together, and a second
experiment adds three seeds to the first one. Written as nested loops in the
experiment code, or as lists in a YAML file, this quickly becomes hard to read
and easy to get wrong. **Plans** declare the runs of an experiment as Python
values, separately from the code that runs them, and are the way we recommend
for sweeps going forward.

## An example

The specification of the experiment, and the code that runs it:

```python
# myproject/experiment.py
from experimaestro.experiments import ExperimentSpecification, specification
from experimaestro.experiments.plan import Plan, fields


@specification
class Training(ExperimentSpecification):
    lr: float = 1e-3
    dropout: float = 0.1
    seed: int = 0


p = fields(Training)  # typed paths: p.lr, p.dropout... checked at import


def run(helper, plan: Plan[Training]):
    """Learning rate and dropout sweep"""
    for training in plan.each():  # one scope per run
        # Learn: a task of your project
        Learn.C(
            lr=training.spec.lr, dropout=training.spec.dropout, seed=training.spec.seed
        ).submit()
```

One experiment per file, with its plan:

```python
# myproject/xps/sweep.py
from experimaestro.experiments.plan import ExperimentDefinition, grid, named, patch

from myproject.experiment import Training, p, run


@patch
def base(s: Training):  # the values shared by all the runs
    s.seed = 42


sweep = grid({p.lr: [1e-3, 1e-4], p.dropout: [0.1, 0.3]})
xp = ExperimentDefinition(
    experiment=run,
    plan=base >> sweep + named("no-dropout", {p.dropout: 0.0}),
)
```

```console
$ experimaestro run myproject/xps/sweep.py --list-patches
# base >> sweep + named("no-dropout", {dropout: 0.0})
lr=0.001,dropout=0.1
lr=0.001,dropout=0.3
lr=0.0001,dropout=0.1
lr=0.0001,dropout=0.3
no-dropout             dropout=0.0
$ experimaestro run myproject/xps/sweep.py                       # the 5 runs
$ experimaestro run myproject/xps/sweep.py --patch no-dropout    # one of them
$ experimaestro run myproject/xps/sweep.py --show                # shared values, then each run
```

## Key points

- **Patches and operators**: a patch is a list of assignments; `a + b` lists
  alternatives, `a * b` combines every patch of `a` with every patch of `b`
  (an error if both set the same field), `a >> b` applies shared values (the
  right side wins). `grid`, `named`, `arange`, `linspace`, `geomspace` build
  the usual sweeps.
- **Readable ids and tags**: each run gets an id (`lr=0.001,dropout=0.3`, or
  its name), and the values that vary are its tags (`training.tags`).
- **One file per experiment**: the id is the file name. A second experiment
  can derive from the first one; here, the seed 42 runs have the same
  parameters as those of `sweep`, so their jobs are reused:

  ```python
  # myproject/xps/sweep_seeds.py: 5 runs x 3 seeds
  from experimaestro.experiments.plan import grid

  from myproject.experiment import p
  from myproject.xps import sweep

  xp = sweep.xp.replace(plan=sweep.xp.plan >> grid(p.seed, [42, 43, 44]))
  ```

- **Shared work stays shared**: `plan.each(p.dropout)` gives one scope per
  dropout value, so what is built there (say, a model) is shared by the runs
  below it; reading a value that varies below the current scope (here `lr`)
  raises an error instead of being silently wrong.
- **Single configurations as YAML**: `--patch ID --show > best.yaml` exports one
  run of the plan as a YAML file, that `experimaestro run best.yaml` runs again
  (with the same job identifiers).
- **Specifications from configurations** (`ConfigSpec`, 2.10):
  `model: ConfigSpec[Model]` gives the specification one field per parameter of
  the `Model` configuration (with its type, documentation and default), reached
  with `p.model.hidden_dim`, and `to_config()` builds `Model.C(...)`.
- `python_path` (2.8) adds folders to the import path of the task processes:
  `experiment(..., python_path=["src"])`, or `pythonpath` in a YAML file or an
  `ExperimentDefinition`.

## Status: new in 3.0, alpha

Plans are new in 3.0, and **alpha**: the API will
still evolve with your feedback. Backward compatibility will be preserved as
much as possible, and when it cannot be, we will provide upgrade tools (or
agent skills) to migrate your experiment files.

YAML grid search (`GridSearch[T]` fields, lists, `range`, `range_mult`,
`config_dicts`, `imports:`) keeps working and is supported until plans are beta.
`experimaestro tools refactor yaml-to-plan` converts your YAML files (or a whole
folder), and checks that the specifications are the same:

```console
$ experimaestro tools refactor yaml-to-plan myproject/xps --perform
```

What remains is to change the `run` functions that use a grid search. The main
equivalences are:

| YAML grid search | Plan |
| --- | --- |
| `lr: GridSearch[float] = 1e-3` and `lr: [0.1, 0.01]` | `lr: float = 1e-3` and `grid(p.lr, [0.1, 0.01])` |
| `range_mult: [1e-4, 4, 10]` | `grid(p.lr, geometric(1e-4, 4, 10))` |
| several lists | `grid({p.a: [...], p.b: [...]})` |
| `config_dicts: [{lr: 2e-5}, {lr: 1e-5, batch_size: 16}]` | `patch({p.lr: 2e-5}) + {p.lr: 1e-5, p.batch_size: 16}` |
| the other values of the YAML file | a `@patch` (`base`), applied with `base >> ...` |
| `generate_grid(spec)` in `run` | `run(helper, plan: Plan[S])` and `plan.each(...)` |

## Documentation

- [Plans](https://experimaestro-python.readthedocs.io/en/stable/experiments/plans.html)
  (concepts, operators, scopes, a tutorial, the full migration table)
- [Grid search in YAML files](https://experimaestro-python.readthedocs.io/en/stable/experiments/grid_search.html)
- [Feature stability](https://experimaestro-python.readthedocs.io/en/stable/stability.html)
