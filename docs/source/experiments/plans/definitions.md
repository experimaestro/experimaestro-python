# Experiment definitions

```python
@dataclass(frozen=True, kw_only=True)
class ExperimentDefinition:
    experiment: Callable | str | None = None  # "module:name" is imported when running
    plan: PlanExpr = patch({})  # the specification's defaults alone
    parent: ExperimentDefinition | None = None  # see "Hierarchy" below
    abstract: bool = False  # a group of experiments, never run
    id: str | None = None  # default: see below
    title: str = ""  # default: the summary line of the docstring
    subtitle: str = ""
    description: str = ""  # default: the rest of the docstring
    paper: str = ""
    tags: tuple[str, ...] = ()  # the experiment's tags
    pythonpath: tuple[Path, ...] = ()
```

`experiment` is a function `run(helper, spec: S)` or `run(helper, plan:
Plan[S])` (also wrapped in an `ExperimentHelper`): the annotation of its
second parameter gives the specification class, and tells whether it
receives one specification or the whole plan. A plan of several patches
needs the second form (or `--patch ID`).

`experimaestro run` takes the experiment as:

| Argument | Runs |
| --- | --- |
| `path/to/xp.py` | the only definition of a Python file (`path/to/xp.py:NAME` picks one of several) |
| `module` | the only definition of a module that is not abstract (with several, `experimaestro plan list module` lists them) |
| `module:NAME` | the definition bound to `NAME` |
| `module:a/b/NAME` | the same, checking its path in the hierarchy (below) |

A Python file is imported as a module: in a package (folders with
`__init__.py`), from its top package; otherwise, under the current folder,
by its path (`myproject/xps/penalties.py` is `myproject.xps.penalties`, so
that `from myproject.experiment import ...` works when run from the project
root); otherwise by its file name. The definitions of a module are the
`ExperimentDefinition` values it creates, not those it imports: a file can import a
definition to derive its own. The default id of the only definition of a
module is the module's last name component (`penalties`); with several
definitions, `<module>.<variable>`. Two definitions with the same id are an
error.

`d.replace(id=..., plan=...)` derives another definition (same keywords as
the constructor; as `dataclasses.replace`, an explicit `id` is copied).
The docstring of the run function gives the default `title` (its summary
line) and `description` (the rest); explicit values replace them field by
field. The fields hold the explicit values only (`d.effective_title` and
`d.effective_description` are the values used), so `d.replace(title=...)`
keeps the description of the docstring. An experiment given as
`"module:name"` has its docstring once imported, when running.

## Hierarchy, tags and search

A definition can refine another one, its `parent`, which gives a hierarchy
of experiments:

```python
# myproject/xps/rates.py
rates = ExperimentDefinition(
    abstract=True,
    experiment=run,
    title="Learning rates",
    tags=["model=mlp"],
    plan={p.seed: 7},
)
small = ExperimentDefinition(parent=rates, plan=grid(p.lr, [0.1, 0.01]), tags=["small"])

# myproject/xps/tiny.py: the parent can be in another module
from .rates import small

tiny = ExperimentDefinition(parent=small, plan={p.seed: 3})
```

A child takes the `experiment`, `pythonpath` and `paper` of its parent when it
does not give them, adds its `tags` to its parent's, and its plan refines the
parent's: `d.full_plan` (what is run) is `parent.full_plan >> plan`, so
`tiny` runs `{seed: 7} >> small.plan >> {seed: 3}`. The `id`, `title` and
`description` are not inherited. `d.replace(...)` keeps the parent (a
sibling). An `abstract` definition is a group: it is listed and searched but
never run, and it may have no experiment (its children then give one).

The *path* of a definition is the names of its ancestors then its own
(`rates/small/tiny`). `experimaestro plan list MODULE` shows the definitions
of a module as a tree (with their ancestors), and `experimaestro plan search`
finds definitions in folders, packages or modules:

```bash
experimaestro plan search tag:small            # in the current folder
experimaestro plan search -i myproject.xps under:rates/small
experimaestro plan search --flat seed          # MODULE:NAME, one per line
```

The terms are all matched (case ignored): a word (in the `MODULE:NAME`, id,
path, title, description or tags), `tag:T` (the tag `T`, or `T=...`),
`tag:k=v`, `under:a/b` (the definitions under `a/b`, `a/b` included). In a
folder or a package, only the files containing `ExperimentDefinition` are
imported (a module that only derives definitions with `.replace(...)` is
found if it names the class, e.g. in an import); those that fail to import
are reported and skipped.

The `pre_experiment` option of YAML files has no equivalent here: to run code
before the experiment is imported (e.g. to [mock heavy
modules](../cli-runner.md#pre-experiment-setup)), import it first:

```python
import myproject.pre_experiment  # noqa: F401  # isort: skip (must come first)
from myproject.experiment import run
```

## Tutorial: from one seed to several

The experiment of [A first plan](../plans.md#a-first-plan) uses a single seed, set by
`base`. To check that its results hold, the same runs are needed with three
seeds. In a new file:

```python
# myproject/xps/penalties_seeds.py
from experimaestro.experiments.plan import grid

from myproject.experiment import p
from myproject.xps import penalties

# >> : the right side wins, so the grid replaces the seed set by base
xp = penalties.xp.replace(
    title="Penalties, 3 seeds",
    plan=penalties.xp.plan >> grid(p.seed, [12, 13, 14]),
)
```

`d.replace(...)` derives a definition from another one: here the same
experiment code and plan, a new title, and the seed grid applied to every
patch (5 × 3 = 15 runs). The id is the file's, `penalties_seeds`: another
experiment.

```console
$ experimaestro plan list myproject/xps/penalties_seeds.py
# penalties.xp.plan >> grid(seed, [12, 13, 14])
penalty=0.02,seed=12
penalty=0.02,seed=13
penalty=0.02,seed=14
penalty=0.05,seed=12
...
normalized,seed=12    normalized=True
normalized,seed=13    normalized=True
normalized,seed=14    normalized=True
low-lr,seed=12        lr=0.0005
low-lr,seed=13        lr=0.0005
low-lr,seed=14        lr=0.0005
$ experimaestro run myproject/xps/penalties_seeds.py --patch low-lr,seed=13
```

What happens:

- **The experiment code does not change.** `plan.each(p.encoder)` still
  gives two encoders, each built once, since the seed is not an encoder
  field; `encoder.each()` now gives 12 trainings for the first one and 3 for
  the normalized one.
- **Nothing is computed twice.** The seed 12 runs have the same parameters as
  those of `penalties`, hence the same job identifiers: their jobs are
  reused, and only seeds 13 and 14 run.
- **Code that assumed a single seed fails instead of being silently wrong.**
  Say `run` shuffled its data once, outside the loops:

  ```python
  def run(helper, plan: Plan[Training]):
      data = shuffle(load_data(), seed=plan.spec.seed)
      ...
  ```

  With `penalties`, `plan.spec.seed` is 12. With `penalties_seeds`, it raises
  `VaryingField: seed has 3 values in this scope: iterate over the patches
  (or a group with p.seed) with each()`: the shuffle must move into a loop
  over the seeds (`for seeded in plan.each(p.seed):`).
- **The command line cannot undo the extension.** `-c seed=1` is refused
  (`seed varies in the plan (3 values): use --patch to run some of the
  patches`).

Two other ways:

- To make the replacement explicit, remove the seed first and combine with
  `*`, which raises an error on a field both sides set instead of silently
  keeping the right one:

  ```python
  plan = penalties.xp.plan.unset(p.seed) * grid(p.seed, [12, 13, 14])
  ```

- With `id="penalties"`, the result is another run of the `penalties`
  experiment instead of a new experiment.
