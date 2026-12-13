# Plans

:::{note} Alpha feature, recommended for sweeps
Plans are the recommended way to declare the runs of an experiment. They are
still in **alpha** (see [Feature stability](../stability.md)): their API may still change, but changes will keep backward compatibility as much as possible, or come with upgrade tools.
[Grid search in YAML files](grid_search.md) still works, and will be
deprecated once plans are beta.
:::

A *plan* lists the runs of an experiment as Python values, separate from the
code that runs them: *patches* (what each run changes) combined with operators
(`+` for alternatives, `*` for products, `>>` for shared values). The
experiment code then receives finished specifications instead of looping over
lists itself, and gets shared values written once, ablations that change one
thing, coupled values, typed paths checked at import, readable run ids, and
what runs share built only once. With a plan, a YAML file gives
[a single configuration](plans/yaml.md#single-configurations-in-yaml-files), e.g. to train
again the best system of the plan.

See [Python, YAML or plan?](../experiments.md#python-yaml-or-plan) for when to use
one.

## Concepts

A *plan* lists the runs of an experiment as Python values, separate from the
code that runs them:

- a **patch** (`Patch[S]`) is an ordered list of assignments `path ← value`
  of a specification class `S`; fields it does not set keep their value from
  what it is combined with, or from the specification's defaults;
- a **plan expression** is an ordered sequence of patches, written by
  combining patches with operators (`*`, `>>`, `+`) and builders (`grid`,
  ...); a patch is a plan expression of one patch (the base class,
  `PlanExpr[S]`, is rarely written);
- a **plan** (`Plan[S]`) is a resolved plan expression: the specifications,
  their ids and tags;
- the **experiment** is a function: `run(helper, spec: S)` is called with one
  specification, `run(helper, plan: Plan[S])` with the whole plan, which it
  iterates over scope by scope;
- an **experiment definition** (`ExperimentDefinition`) binds the experiment and a
  plan expression; `experimaestro run` runs it.

Everything is in `experimaestro.experiments.plan`.

## Project layout

The layout used below (nothing enforces the names):

```text
myproject/
├── experiment.py      # the specification class and the run function(s)
└── xps/
    ├── penalties.py   # one experiment: xp = ExperimentDefinition(...)
    └── penalties_seeds.py
```

`experiment.py` holds the specification and the code that runs it side by
side, as a configuration class next to its model. Each file of `xps/` is one
experiment, run with `experimaestro run myproject/xps/penalties.py` (or
`experimaestro run myproject.xps.penalties`) from the folder containing
`myproject/`; its id is the file name (`penalties`).

## A first plan

```python
# myproject/experiment.py
from experimaestro.experiments import ExperimentSpecification, specification
from experimaestro.experiments.plan import Plan, fields


@specification
class Encoder:
    features: int = 1024
    normalized: bool = False


@specification
class Training(ExperimentSpecification):
    encoder: Encoder = Encoder()
    lr: float = 1e-3
    penalty: float = 0.01
    seed: int = 0


# Typed paths: p.encoder.features is checked when the module is imported
p = fields(Training)


def run(helper, plan: Plan[Training]):
    """Trains sparse encoders

    One training per patch of the plan.
    """
    # One sub-scope per distinct encoder; what is built here is shared
    # by its trainings
    for encoder in plan.each(p.encoder):
        built = build_encoder(encoder.spec.encoder)
        # each() without argument: one sub-scope per patch
        for training in encoder.each():
            train(built, training.spec, tags=training.tags)
```

```python
# myproject/xps/penalties.py
from experimaestro.experiments.plan import ExperimentDefinition, grid, named, patch

from myproject.experiment import Training, p, run


# @patch calls the function once, at import, with a recorder of Training;
# `base` is bound to the resulting Patch
@patch
def base(s: Training):
    s.seed = 12
    with s.encoder as e:  # assignments under encoder.*
        e.features = 32768


# The alternatives, compared with the shared values of base
penalty_grid = grid(p.penalty, [0.02, 0.05, 0.1])  # 3 patches
checks = named("normalized", {p.encoder.normalized: True}) + named(
    "low-lr", {p.lr: 5e-4}
)

xp = ExperimentDefinition(
    experiment=run,
    title="Penalties of the sparse encoder",
    plan=base >> penalty_grid + checks,  # 5 runs
)
```

```console
$ experimaestro plan list myproject/xps/penalties.py
# base >> penalty_grid + checks
penalty=0.02
penalty=0.05
penalty=0.1
normalized    normalized=True
low-lr        lr=0.0005
$ experimaestro run myproject/xps/penalties.py --patch penalty=0.05
$ experimaestro run myproject/xps/penalties.py -c seed=3   # a last patch
$ experimaestro plan show myproject/xps/penalties.py      # shared fields, then each patch
$ experimaestro plan show myproject/xps/penalties.py --patch low-lr > low-lr.yaml
```

`experimaestro plan` prints what `run` would run, without running it: `plan
list` and `plan show` take the same arguments as `run` (`-c`, `--patch`, ...)
and start with the plan's [expression](plans/writing.md#plan-expressions), as a comment. The
other options of `experimaestro run` (workspace, `--run-mode`, `--web`,
`--console`, ...) are the same as with a YAML file.

## Going further

| Page | What it covers |
| --- | --- |
| [Writing plans](plans/writing.md) | Typed paths, patches, `grid` and the value helpers, the operators, tags and ids, how a plan is resolved |
| [Specifications from configurations](plans/specifications.md) | Reusing the parameters of a configuration in a specification (`ConfigSpec`) |
| [Scopes](plans/scopes.md) | Iterating over a plan in the experiment: what is shared, and at which level |
| [Experiment definitions](plans/definitions.md) | Binding an experiment and a plan, hierarchies of definitions, tags and search |
| [Hyperparameter tuning](plans/tuning.md) | Searches whose trials are proposed during the run (random search, Optuna) |
| [Plans and YAML files](plans/yaml.md) | Single configurations in YAML files, and moving from YAML files to plans |
