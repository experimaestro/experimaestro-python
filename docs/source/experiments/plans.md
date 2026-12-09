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
[a single configuration](#single-configurations-in-yaml-files), e.g. to train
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
and start with the plan's [expression](#plan-expressions), as a comment. The
other options of `experimaestro run` (workspace, `--run-mode`, `--web`,
`--console`, ...) are the same as with a YAML file.

## Specifications from configurations

Rather than copying the parameters of a {py:class}`~experimaestro.Config` into
the specification, a {py:class}`~experimaestro.experiments.ConfigSpec` field
mirrors them: plans reach them with typed paths, and the experiment builds the
configuration with `to_config()`.

```python
# classifier/model.py
from experimaestro import Config, Param, field


class Encoder(Config):
    size: Param[int] = field(default=512, ignore_default=True)


class Model(Config):
    encoder: Param[Encoder]
    hidden_dim: Param[int] = field(default=128, ignore_default=True)
    dropout: Param[float] = field(default=0.1, ignore_default=True)
```

```python
# classifier/experiment.py
from experimaestro.experiments import (
    ConfigSpec,
    ExperimentSpecification,
    spec_field,
    specification,
)
from experimaestro.experiments.plan import Plan, fields

from classifier.model import Encoder, Model


@specification
class Training(ExperimentSpecification):
    # One field per parameter of Model a YAML file can give (hidden_dim,
    # dropout); encoder, a configuration, is left out
    model: ConfigSpec[Model]
    encoder: ConfigSpec[Encoder] = spec_field(defaults={"size": 128})


p = fields(Training)


def run(helper, plan: Plan[Training]):
    """Trains classifiers"""
    for training in plan.each():
        encoder = training.spec.encoder.to_config()
        # The parameters left out are given to to_config
        model = training.spec.model.to_config(encoder=encoder)
        ...
```

```python
# classifier/xps/sizes.py
from experimaestro.experiments.plan import ExperimentDefinition, grid, named

from classifier.experiment import p, run

xp = ExperimentDefinition(
    experiment=run,
    plan=grid(p.model.hidden_dim, [64, 256])
    + named("big", {p.model.hidden_dim: 1024, p.encoder.size: 512}),
)
```

```console
$ experimaestro plan list classifier/xps/sizes.py
# grid(model.hidden_dim, [64, 256]) + named("big", {model.hidden_dim: 1024, encoder.size: 512})
hidden_dim=64
hidden_dim=256
big             hidden_dim=1024 size=512
```

The `big` run builds `Model.C(hidden_dim=1024, dropout=0.1,
encoder=Encoder.C(size=512))`. A [YAML file](#single-configurations-in-yaml-files)
gives the same fields as nested values (`model: {hidden_dim: 256, dropout:
0.2}`).

`ConfigSpec[Model]` has one field per parameter of `Model` whose value can be
read from YAML (numbers, strings, booleans, paths, enums, and lists, sets,
tuples and dictionaries of those), with the same type, documentation and
default (required parameters default to `MISSING`). Parameters whose value is
or contains a configuration, constants and generated values (e.g. paths created
by a `PathGenerator`) are left out: give them to `to_config(**extra)`, which
builds `Model.C(...)` from the specification values, `extra` replacing them.
Values go through the configuration's own validation, so the identifier is the
same as when building the configuration by hand. A `ConfigSpec` field defaults
to the specification with all its default values.

The fields can be changed with these options:

| Option | Default | Description |
|--------|---------|-------------|
| `meta` | `False` | Also include the `Meta` parameters |
| `include` | `None` | Only include these parameters |
| `exclude` | `None` | Do not include these parameters |
| `defaults` | `None` | Default values of parameters (`{"lr": 1e-4}`) |
| `grid` | `None` | Parameters accepting a [YAML grid search](grid_search.md) (`GridSearch[T]`) |

They are given either to `spec_field(...)` (other keyword arguments go to
`attr.field`), or as class keyword arguments of a subclass, which can also
declare fields (replacing the generated ones, or new fields that are not given
to the configuration) and methods:

```python
class ModelSpec(ConfigSpec[Model], meta=True, exclude=["dropout"]):
    hidden_dim: int = 128


@specification
class Specification(ExperimentSpecification):
    model: ModelSpec
    small_model: ModelSpec = spec_field(defaults={"hidden_dim": 16})
```

Options are inherited by subclasses, which can add fields but not remove them
(`exclude` or `include` of an inherited field is an error).

## Typed paths

`p = fields(S)` returns a proxy of typed paths: `p.encoder.features` is a
`FieldPath`. An unknown field raises `UnknownField` when the path is created,
that is when the module is imported. Paths are the keys of dict patches
(`{p.lr: 1e-4}`) and the axes of `grid`, `group` and `each`; they can be kept
in variables (`v = p.training.variant`).

For type checkers, `fields(S)` and the recorders are typed as `S`: this gives
completion and checks the assigned values. `with nested(s.encoder) as e:` is
the typed form of `with s.encoder as e:`.

The parameters of a configuration are reached the same way through a
[`ConfigSpec`](#specifications-from-configurations) field
(`p.model.hidden_dim`).

## Patches

In a `@patch` function, the recorder `s` records the assignments:

- `s.a.b = v` checks the path, converts and validates `v` against the field
  type, and records `a.b ← v`;
- assigning a path again replaces the earlier value; assigning a prefix
  (`s.encoder = Encoder(...)`) erases the earlier assignments below it;
- reading `s.a.b` returns the value assigned by the patch; reading a field the
  patch does not set raises `UnresolvedField` (use `.map`, below);
- `s.encoder.update(features=8, normalized=True)` and
  `s.update({"encoder": {"features": 8}})` assign several fields (the
  `@specification` decorator gives every specification class an `update`
  method, so no field can be named `update`);
- errors (`UnknownField`, `InvalidValue`) are collected and raised together as
  an `ExceptionGroup` when the function returns.

`@patch(extends=q)` starts from the assignments of `q` (several parents:
`extends=a >> b`); the function may be annotated with a subclass of `q`'s class.

Other ways to make a patch:

| Expression | Patch |
| --- | --- |
| `{p.x: 1, p.y: 2}` | assigns these paths, in order (wherever a patch is expected) |
| `patch({p.x: 1})` | the same, as a `Patch` (needed when a chain starts with a dict) |
| `patch(S)` | a recorder of `S` whose errors are raised at once |
| `q.extend()` | a recorder pre-filled with `q`'s assignments |
| `named("name", q)` | `q` with a readable id |
| `{}` | the empty patch |

## Building plans

Patches are combined with three operators:

| Expression | Meaning |
| --- | --- |
| `a + b` | the patches of `a`, then those of `b`: alternatives (ablations, values to compare). The assignments of an operand that is a patch are tags |
| `a * b` | every patch of `a` combined with every patch of `b`; an error if both assign the same field (or a field and its prefix) |
| `a >> b` | the same, but the right side wins (as for Python dicts): the usual way to apply shared values |

`named("reference", {})`, in a sum, is the run with the shared values alone.
Plans are immutable: `plan += {...}`, `plan *= ...` and `plan >>= {...}` bind
`plan` to a new plan (`plan = plan + {...}`, ...).

`grid` is a shortcut for a sum of patches of one field:

| Expression | Meaning |
| --- | --- |
| `grid(path, [v1, v2, ...])` | `{path: v1} + {path: v2} + ...` (same tags and ids); repeated values are dropped with a warning; a single value is also a tag |
| `grid({p.a: [...], p.b: [...]})` | `grid(p.a, [...]) * grid(p.b, [...])` (the last axis varies fastest) |

Plans are also transformed by methods:

| Expression | Meaning |
| --- | --- |
| `a.unset(*paths)` | removes the assignments to these paths (and below) |
| `a.where(pred)` | keeps the patches whose specification satisfies `pred(spec)` |
| `a.map(fn)` | combines each patch with the patch `fn(spec)`, right side winning; a patch stays a patch |
| `a.expand(fn)` | combines each patch with every patch of the plan `fn(spec)` |
| `a.tag(*paths, **named)` | tags these paths wherever their value differs from the default |
| `a.untag(*paths)` | never tags these paths |
| `a.at(path)` | moves `a`, written for a nested specification class, under `path` (`{path: a}` is the same) |

Python precedence applies: `*` binds tighter than `+`, which binds tighter
than `>>`, so `base >> a + b * c` is `base >> (a + (b * c))`.
`{...} >> {...}` and `{...} + {...}` are `TypeError`s (dicts do not define
these operators): start the chain with `patch({...})`.

`map`, `where` and `expand` are applied when the plan is resolved, at their
place in the expression: their function sees the specification built so far,
and in `a.map(f) >> b`, `b` wins.

On a patch, `q.map(fn)` is still a patch, whose function is *pending*: it is
called at resolution, at its place among the assignments. Such a patch works
wherever a patch is expected (`named`, `@patch(extends=...)`, `.at`, dict
values); `*` checks the assignments known when it is written at once, and
those of the function at resolution. A `@patch(extends=q)` recorder raises
`UnresolvedField` when reading a field it did not set itself, since a pending
function of `q` may set it. The values set by the function are not tags.

Value helpers for `grid`: `range` (Python's), `arange(start, stop, step)`,
`linspace(start, stop, n)`, `geometric(start, n, factor)` (never
rounded) and `geomspace(start, stop, n)`. `arange`,
`linspace` and `geomspace` round their computed values to 15 significant
digits, so that `arange(0.1, 0.5, 0.1)` gives `0.3` and not
`0.30000000000000004`; `digits=` changes it, and `digits=None` disables it
(`linspace(0, 1, 4, digits=3)` gives 0, 0.333, 0.667, 1).

## Tags and ids

The tags of a patch are the fields assigned by the patches listed by `+` (and
so by `grid`), not those of the shared parts they are combined with: in
`base >> (a + b)`, the fields `a` and `b` assign are tags, those of `base` are
not. A patch is a single operand however it was written: in
`(base >> a) + b`, `base >> a` is one patch, and all its fields are tags. An
operand of several patches (a grid, a product, ...) keeps its own tags, and
the values set by pending functions (`.map`) are never tags.

Each tag is named by the shortest suffix of its path that is unique among the
plan's tags (`lr`, `encoder.features` if another `features` is a tag). A
patch's id is its name (`named`), otherwise `k=v,...` in order of
assignment, and `default` without tag; values containing `,`, `=`, `/` or
spaces are quoted. Two patches with the same id are an error: name one of
them.

```python
named("small", {p.encoder.features: 1024}) + named("big", {p.encoder.features: 32768})
# ids: small, big
patch({p.lr: 1e-3}) + {p.lr: 1e-4}  # ids: lr=0.001, lr=0.0001
```

`.tag(path)` makes a field a tag wherever it differs from the default, even
when a shared part sets it; a nested specification path tags all its fields;
a keyword gives the tag's name (`.tag(kl=v.kl)`).

## Plan expressions

A plan expression remembers how it was written: `str(plan)` gives it, with
parentheses only where Python precedence needs them (`(a + b) * c`,
`a >> (b >> c)`). `plan list`, `plan show` and `plan.json` show the
expression of the plan run, where the plans held in the variables of the
experiment's module are written with their names, so that
`base >> penalty_grid + checks` is shown as written instead of expanded:

| Written | Shown |
| --- | --- |
| a variable of the module (plan, patch or recorder) | its name: `penalty_grid` |
| `d.plan` of a definition `d` of the module | `d.plan` |
| a variable of an imported module of the project (`from myproject.xps import penalties`) | `penalties.xp.plan`, `penalties.base` |
| a `@patch` function | the function name: `base` |
| `{p.lr: 5e-4, p.encoder.normalized: True}` | `{lr: 0.0005, encoder.normalized: True}` |
| `named("low-lr", q)` | `named("low-lr", <q>)` |
| `grid(p.penalty, [...])`, `grid({p.a: [...], p.b: [...]})` | `grid(penalty, [0.02, 0.05, 0.1])`, `grid({a: [...], b: [...]})`; more than 6 values: `grid(seed, [0, 1, 2, <16 more>, 19])` |
| `q.where(fn)`, `q.map(fn)`, `q.expand(fn)` | the function's name (`lambda` for a lambda): `q.where(small)` |
| `q.unset(p.seed)`, `q.tag(p.lr, kl=v.kl)`, `q.at(p.encoder)` | `q.unset(seed)`, `q.tag(lr, kl=kl)`, `q.at(encoder)` |
| `{}`, `patch({})` | `{}` |

The values are written as in Python (`repr`, `Color.RED` for an enum);
`-c` options are shown as a last patch (`... >> {seed: 3}`). A YAML file
gives no expression. `str(plan)` does not know the variable names: only the
`@patch` functions keep a name there.

The imported modules of the project are those of the experiment's top-level
package (`myproject` and `myproject.*` for `myproject.xps.penalties_seeds`);
for an experiment file outside any package, those whose file is under its
folder (installed packages excepted). The plans of other modules (a library)
are written expanded.

## Resolution

`experimaestro run myproject/xps/penalties.py`:

1. imports the file as a module and gets its definition (see
   [Experiment definitions](#experiment-definitions) for the module name and
   the default id);
2. makes the `-c path=value` options a last patch (`plan >> c`); a `-c` on a
   field the plan varies is an error (use `--patch`);
3. resolves the plan: starting from the specification's defaults, with the
   definition's metadata (`id`, `title`, `description`, ...) set in the
   specification fields of the same name, evaluates the expression and
   validates each specification (required fields, attrs validators, and an
   optional `__validate__()` method); duplicate specifications are dropped
   with a warning;
4. computes the tags and ids;
5. runs one experiment, with the id of the definition: `run(helper, plan:
   Plan[S])` is called once with the resolved plan; `run(helper, spec: S)` is
   called once with the specification of the plan's only patch (a plan of
   several patches is an error: use `--patch`);
6. writes `plan.json` in the run folder: the plan's
   [expression](#plan-expressions) (`"expression"`), the title and
   description (when not empty), the fields shared by all patches, the
   patches (id, tags, assignments) and the command line.

## Scopes

`run(helper, plan: Plan[S])` receives the plan, the root *scope*:

- `scope.each(path_or_group)` gives one sub-scope per distinct value, in
  order of first appearance; `scope.each()` one sub-scope per patch (use it
  for the innermost loop). `group(p.a, p.b)` iterates several fields
  together; a nested specification path (`p.encoder`) is a group of all its
  fields.
- `scope.spec` is a read-only view of the specification: reading a field
  whose value differs among the scope's patches raises `VaryingField` (not an
  `AttributeError`). What is built in a scope therefore cannot silently depend
  on what varies below it.
- `scope.id`, `scope.tags`: those of the patch for a single patch, otherwise
  built from the tags shared by the scope's patches.
- `scope.patches`: the resolved patches (`id`, `tags`, `spec`,
  `assignments`).
- `scope.at(path)` sees the scope from a nested specification field: its
  `spec` is the sub-specification, and it keeps the patches where the field
  is set.

What is built in an outer loop is shared by the inner ones; experimaestro
already deduplicates identical tasks by their identifier, so a part shared
across branches can be built in each branch.

## Experiment definitions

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

### Hierarchy, tags and search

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
modules](cli-runner.md#pre-experiment-setup)), import it first:

```python
import myproject.pre_experiment  # noqa: F401  # isort: skip (must come first)
from myproject.experiment import run
```

## Tutorial: from one seed to several

The experiment of [A first plan](#a-first-plan) uses a single seed, set by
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
or `file:` (see [The CLI experiment runner](cli-runner.md)). Lists and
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
| `pre_experiment:` | an import, [placed first](#experiment-definitions) |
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

A [YAML grid search](grid_search.md) translates to a plan as follows:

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
