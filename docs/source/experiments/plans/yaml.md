# Plans and YAML files

## Single configurations in YAML files

A YAML file with an `experiment: module:name` key runs one configuration of
an experiment. `name` is a definition (its metadata is kept, and its plan is
replaced by the file's values) or a run function; the other keys are fields
of its specification (`imports:` and `-c` work as usual).

```yaml
# best.yaml
experiment: myproject.xps.penalties:xp
id: penalties-best
penalty: 0.05
encoder:
  features: 32768
```

```console
$ experimaestro run best.yaml
```

The plan is a single patch (id `default`, the only one listed by
`plan list`): `run(helper, plan: Plan[S])` iterates over it as over any
plan; the same holds for a YAML file naming the run function with `module:`
or `file:` (see [The CLI experiment runner](../cli-runner.md)). Lists and
ranges of the grid search below are refused: the runs to compare belong in a
plan.

### Exporting a patch of a plan

With a single patch (`--patch ID`, or a plan of one patch), `plan show` prints
a YAML file running that patch alone: the plan's expression, the
experiment, the patch it comes from, and the whole specification (the metadata fields, `title` and so on,
only when they are set):

```console
$ experimaestro plan show myproject/xps/penalties.py --patch penalty=0.05 > best.yaml
$ cat best.yaml
# base >> penalty_grid + checks
# Patch penalty=0.05 of myproject.xps.penalties:xp
experiment: myproject.xps.penalties:xp
id: penalties.penalty_0.05
title: Penalties of the sparse encoder
description: One training per patch of the plan.
encoder:
  features: 32768
  normalized: false
lr: 0.001
penalty: 0.05
seed: 12
$ experimaestro run best.yaml
```

The id is the plan's, followed by the patch id, so that these runs are
another experiment. The specification is the same as in the plan, hence the
same job identifiers: jobs already run by the plan are reused.


## Moving from YAML files

`experimaestro tools refactor yaml-to-plan` converts YAML experiment files into
Python files: some of them, or all those of a folder.

```console
$ experimaestro tools refactor yaml-to-plan myproject/xps              # dry run
$ experimaestro tools refactor yaml-to-plan myproject/xps --perform    # a folder
$ experimaestro tools refactor yaml-to-plan a.yaml b.yaml --perform    # some files
```

Run it from the folder you run the experiments from: the experiment modules
are imported (but nothing is run). With `--perform`, the specifications given by
each Python file are compared with those of the YAML file, and the differences
are reported. The experiments keep their ids, and the jobs already run are
found.

The YAML files are kept, unless `--remove-yaml` is given (with `--perform`, at
once or in another run after checking the Python files):

```console
$ experimaestro tools refactor yaml-to-plan myproject/xps --perform --remove-yaml
```

It removes the YAML files that were converted without difference, and that no
other YAML file imports. Those that git cannot restore (not committed, or not in
a git repository) are kept and reported; `--force-remove` removes them too.

For instance, these files

```yaml
# myproject/xps/common.yaml
module: myproject.experiment
seed: 12   # as in the paper
encoder:
  features: 32768
```

```yaml
# myproject/xps/penalties.yaml
imports: [common.yaml]
id: penalties
title: Penalties of the sparse encoder
lr: 5e-4
grid_search:
  penalty: [0.02, 0.05, 0.1]
```

become

```python
# myproject/xps/common.py
from experimaestro.experiments.plan import patch

from myproject.experiment import Training


@patch
def base(s: Training):
    s.seed = 12  # as in the paper
    s.encoder.features = 32768
```

```python
# myproject/xps/penalties.py
from experimaestro.experiments.plan import ExperimentDefinition, fields, grid, patch

from myproject.experiment import Training, run
from myproject.xps.common import base as common_base

p = fields(Training)


@patch(extends=common_base)
def base(s: Training):
    s.lr = 0.0005


xp = ExperimentDefinition(
    id="penalties",
    title="Penalties of the sparse encoder",
    experiment=run,
    plan=base >> grid(p.penalty, [0.02, 0.05, 0.1]),
)
```

and `experimaestro run myproject/xps/penalties.py` replaces
`experimaestro run myproject/xps/penalties.yaml`.

| YAML file | Python file |
| --- | --- |
| `module: myproject.experiment` (or `file:`) | `from myproject.experiment import run`, and `experiment=run` |
| `id`, `title`, `subtitle`, `description`, `paper`, `tags`, `pythonpath` | the same arguments of `ExperimentDefinition` |
| the values of the specification | a `@patch` function (`base`) |
| `imports:` (or `parent:`) | `@patch(extends=...)` the patches of the imported files |
| `pre_experiment:` | an import, [placed first](definitions.md#experiment-definitions) |
| lists and ranges of a grid search | see [below](#moving-from-a-yaml-grid-search) |

What is left to you:

- **the run function of a grid search**: a plan of several patches needs
  `run(helper, plan: Plan[S])` instead of `run(helper, spec)` with
  `generate_grid(spec)`. The command lists the functions to change:

  ```python
  # Before
  def run(helper, spec: Training):
      for point, tags in zip(*generate_grid(spec)):
          train(point, tags)


  # After
  def run(helper, plan: Plan[Training]):
      for training in plan.each():
          train(training.spec, training.tags)
  ```

  A tag is then named by the end of its path (`features` instead of
  `encoder.features`), when it is not ambiguous;
- YAML files that cannot be run (e.g. with unknown fields) are reported, and not
  converted;
- the values of the imported files are copied when they cannot be shared: e.g.
  when several of them set the keys of a same dictionary, which YAML files merge
  but patches replace.

File names become Python names (`l4+3.yaml` gives `l4_3.py`). An existing Python
file is never replaced: `l4_3_xp.py` is written instead or, if it comes from a
previous conversion of the same file, it is only compared with the YAML file
(`--force` replaces it). `--output FOLDER` writes the files there.

### Moving from a YAML grid search

A [YAML grid search](../grid_search.md) translates to a plan as follows:

| YAML grid search | Plan |
| --- | --- |
| `lr: GridSearch[float] = 1e-3` and `lr: [0.1, 0.01]` | `lr: float = 1e-3` and `grid(p.lr, [0.1, 0.01])` |
| `range: [16, 64, 10]` | `grid(p.dim, range(16, 64, 10))` |
| `range_mult: [1e-4, 4, 10]` | `grid(p.lr, geometric(1e-4, 4, 10))` |
| `grid_search: {sub.param: [10, 20]}` | `grid(p.sub.param, [10, 20])` |
| several lists | `grid({p.a: [...], p.b: [...]})`, or `grid(...) * grid(...)` |
| `config_dicts: [{lr: 2e-5}, {lr: 1e-5, batch_size: 16}]` | `patch({p.lr: 2e-5}) + {p.lr: 1e-5, p.batch_size: 16}` |
| the other values of the YAML file | a `@patch` (`base`), applied with `base >> ...` |
| `generate_grid(spec)` in `run` | `run(helper, plan: Plan[S])`, iterating with `plan.each(...)` |
| the `grid` option of `ConfigSpec` | a plain field, swept with `grid(...)` |
