# Grid search

Most experiments run the same code on several sets of parameters. In
experimaestro, the runs are declared as a [plan](#plans): *patches* (what
each run changes) written in Python and combined with operators (`grid`,
`variants`, `*`, `>>`, ...). The experiment code then receives finished
specifications instead of looping over lists itself, and gets shared values
written once, ablations that change one thing, coupled values, typed paths
checked at import, readable run ids, and a study that builds what runs share
only once.

A YAML file gives [a single configuration](#single-configurations-in-yaml-files),
e.g. to train again the best system of a plan.

A rule of thumb: when the experiment code loops over a list field of its
specification to train one model per value (`learning_rates: [0.001, 0.01,
0.1]`), the list is a grid axis: make it a plain field (`lr: float`) and
write `grid(p.lr, [0.001, 0.01, 0.1])` in the plan. When every run is
measured on the whole list (evaluation datasets, generation budgets), it
stays a list field.

## Plans

A *plan* lists the runs of an experiment as Python values, separate from the
code that runs them:

- a **patch** (`Patch[S]`) is an ordered list of assignments `path ← value`
  of a specification class `S`; fields it does not set keep their value from
  what it is combined with, or from the specification's defaults;
- a **plan** (`Plan[S]`) is an ordered sequence of patches (a patch is a plan
  of one patch);
- an **experiment definition** (`ExperimentDef`) binds an experiment id, the
  experiment code and a plan;
- a **study** (`Study[S]`) is experiment code that receives the whole
  resolved plan, and iterates over it scope by scope.

Everything is in `experimaestro.experiments.plan`.

### A first plan

```python
# myproject/plans.py
from experimaestro.experiments import ExperimentSpecification, specification
from experimaestro.experiments.plan import (
    ExperimentDef,
    Study,
    fields,
    grid,
    named,
    patch,
    variants,
)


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


# @patch calls the function once, at import, with a recorder of Training;
# `base` is bound to the resulting Patch
@patch
def base(s: Training):
    s.seed = 12
    with s.encoder as e:  # assignments under encoder.*
        e.features = 32768


penalties = grid(p.penalty, [0.02, 0.05, 0.1])  # 3 patches
checks = variants(  # 2 patches
    named("normalized", {p.encoder.normalized: True}),
    named("low-lr", {p.lr: 5e-4}),
)


class TrainingStudy(Study[Training]):
    def run(self, helper, plan):
        """Penalties of the sparse encoder

        Five trainings: three penalties, a normalized encoder and a lower
        learning rate.
        """
        # One sub-scope per distinct encoder; what is built here is shared
        # by its trainings
        for encoder in plan.each(p.encoder):
            built = build_encoder(encoder.spec.encoder)
            # each() without argument: one sub-scope per patch
            for training in encoder.each():
                train(built, training.spec, tags=training.tags)


study = ExperimentDef(
    id="penalties",
    experiment=TrainingStudy,
    plan=base >> penalties + checks,  # 5 runs
)
```

```console
$ experimaestro run myproject.plans                  # lists the definitions
$ experimaestro run myproject.plans:study --list-patches
penalty=0.02
penalty=0.05
penalty=0.1
normalized  normalized=True
low-lr      lr=0.0005
$ experimaestro run myproject.plans:study --patch penalty=0.05
$ experimaestro run myproject.plans:study -c seed=3   # a last patch
$ experimaestro run myproject.plans:study --show      # shared fields, then each patch
$ experimaestro run myproject.plans:study --patch low-lr --show > low-lr.yaml
```

The module is imported from the current directory (and the Python path).
The other options of `experimaestro run` (workspace, `--run-mode`, `--web`,
`--console`, ...) are the same as with a YAML file.

### Typed paths

`p = fields(S)` returns a proxy of typed paths: `p.encoder.features` is a
`FieldPath`. An unknown field raises `UnknownField` when the path is created,
that is when the plan module is imported. Paths are the keys of dict patches
(`{p.lr: 1e-4}`) and the axes of `grid`, `group` and `each`; they can be kept
in variables (`v = p.training.variant`).

For type checkers, `fields(S)` and the recorders are typed as `S`: this gives
completion and checks the assigned values. `with nested(s.encoder) as e:` is
the typed form of `with s.encoder as e:`.

### Patches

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

### Building plans

| Expression | Meaning |
| --- | --- |
| `grid(path, values)` | one patch `{path: v}` per value; repeated values are dropped with a warning |
| `grid({p.a: [...], p.b: [...]})` | the product of the grids (the last axis varies fastest) |
| `variants(q1, q2, ...)` | the given patches in order; `{}` is the patch it is combined with, unchanged |
| `a * b` | every patch of `a` combined with every patch of `b`; an error if both assign the same field (or a field and its prefix) |
| `a >> b` | the same, but the right side wins (as for Python dicts): the usual way to apply shared values |
| `a + b` | the patches of `a`, then those of `b` |
| `a.unset(*paths)` | removes the assignments to these paths (and below) |
| `a.where(pred)` | keeps the patches whose specification satisfies `pred(spec)` |
| `a.map(fn)` | combines each patch with the patch `fn(spec)`, right side winning; a patch stays a patch |
| `a.expand(fn)` | combines each patch with every patch of the plan `fn(spec)` |
| `a.tag(*paths, **named)` | tags these paths wherever their value differs from the default |
| `a.untag(*paths)` | never tags these paths |
| `a.at(path)` | moves `a`, written for a nested specification class, under `path` (`{path: a}` is the same) |

Python precedence applies: `*` binds tighter than `+`, which binds tighter
than `>>`, so `base >> a + b * c` is `base >> (a + (b * c))`.
`{...} >> {...}` is a `TypeError` (dicts do not define `>>`): start the chain
with `patch({...})`.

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

### Tags and ids

The tags of a patch are the fields its `grid` values and `variants` entries
assign, not those of the shared parts it is combined with. Each tag is named
by the shortest suffix of its path that is unique among the plan's tags
(`lr`, `encoder.features` if another `features` is a tag). A patch's id is its
name (`named`), otherwise `k=v,...` in order of assignment; values containing
`,`, `=`, `/` or spaces are quoted. Two patches with the same id are an
error: name one of them.

`.tag(path)` makes a field a tag wherever it differs from the default, even
when a shared part sets it; a nested specification path tags all its fields;
a keyword gives the tag's name (`.tag(kl=v.kl)`).

### Resolution

`experimaestro run module:name`:

1. imports the module and gets the definition (`id` defaults to
   `<module>.<variable>`);
2. makes the `-c path=value` options a last patch (`plan >> c`); a `-c` on a
   field the plan varies is an error (use `--patch`);
3. resolves the plan: starting from the specification's defaults, with the
   definition's metadata (`id`, `title`, `description`, ...) set in the
   specification fields of the same name, evaluates the expression and
   validates each specification (required fields, attrs validators, and an
   optional `__validate__()` method); duplicate specifications are dropped
   with a warning;
4. computes the tags and ids;
5. runs one experiment, with the id of the definition: a `Study` receives the
   resolved plan; a plain `run(helper, spec)` function is called once, with
   the specification of the plan's only patch;
6. writes `plan.json` in the run folder: the title and description (when not
   empty), the fields shared by all patches, the patches (id, tags,
   assignments) and the command line.

### Scopes

The study receives a `ResolvedPlan`, the root *scope*:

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

### Experiment definitions

```python
@dataclass(frozen=True, kw_only=True)
class ExperimentDef:
    experiment: type[Study] | Callable | str  # "module:name" is imported when running
    plan: Plan = variants({})  # the specification's defaults alone
    id: str | None = None  # default: <module>.<variable>
    title: str = ""  # default: the summary line of the docstring
    subtitle: str = ""
    description: str = ""  # default: the rest of the docstring
    paper: str = ""
    tags: tuple[str, ...] = ()  # the experiment's tags
    pythonpath: tuple[Path, ...] = ()
    pre_experiment: str | None = None
```

`d.replace(id=..., plan=...)` derives another definition (same keywords as
the constructor; as `dataclasses.replace`, an explicit `id` is copied, so
leaving it out gives another run of the same experiment). A module can hold
several definitions; two with the same id are an error.
The docstring of the experiment (of the `run` method of a study, else of its
class; of a `run(helper, spec)` function) gives the default `title` (its
summary line) and `description` (the rest); explicit values replace them
field by field. The fields hold the explicit values only
(`d.effective_title` and `d.effective_description` are the values used), so
`d.replace(title=...)` keeps the description of the docstring. An experiment
given as `"module:name"` has its docstring once imported, when running.
`pre_experiment` runs after the plan module is imported: give `experiment` as
`"module:name"` so that the experiment code is imported after it.

### Tutorial: from one seed to several

The study of [A first plan](#a-first-plan) uses a single seed, set by `base`.
To check that its results hold, the same runs are needed with three seeds. In
the same module:

```python
# >> : the right side wins, so the grid replaces the seed set by base
study_seeds = study.replace(
    id="penalties-seeds",
    title="Penalties, 3 seeds",  # the description is still the docstring's
    plan=study.plan >> grid(p.seed, [12, 13, 14]),
)
```

`d.replace(...)` derives a definition from another one: here the same
experiment code and plan, a new id and title, and the seed grid applied to every patch
(5 × 3 = 15 runs):

```console
$ experimaestro run myproject.plans:study_seeds --list-patches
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
$ experimaestro run myproject.plans:study_seeds --patch low-lr,seed=13
```

What happens:

- **The study does not change.** `plan.each(p.encoder)` still gives two
  encoders, each built once, since the seed is not an encoder field;
  `encoder.each()` now gives 12 trainings for the first one and 3 for the
  normalized one.
- **Nothing is computed twice.** The seed 12 runs have the same parameters as
  those of `study`, hence the same job identifiers: their jobs are reused,
  and only seeds 13 and 14 run.
- **Code that assumed a single seed fails instead of being silently wrong.**
  Say the study shuffled its data once, outside the loops:

  ```python
  class TrainingStudy(Study[Training]):
      def run(self, helper, plan):
          data = shuffle(load_data(), seed=plan.spec.seed)
          ...
  ```

  With `study`, `plan.spec.seed` is 12. With `study_seeds`, it raises
  `VaryingField: seed has 3 values in this scope: iterate over the patches
  (or a group with p.seed) with each()`: the shuffle must move into a loop
  over the seeds (`for seeded in plan.each(p.seed):`).
- **The command line cannot undo the extension.** `-c seed=1` is refused
  (`seed varies in the plan (3 values): use --patch`).

Two variants:

- To make the replacement explicit, remove the seed first and combine with
  `*`, which raises an error on a field both sides set instead of silently
  keeping the right one:

  ```python
  plan = study.plan.unset(p.seed) * grid(p.seed, [12, 13, 14])
  ```

- Without `id=...`, `replace` copies the explicit id: the result is another
  run of the `penalties` experiment instead of a new experiment.

## Single configurations in YAML files

A YAML file with an `experiment: module:name` key runs one configuration of
an experiment. `name` is a definition (its metadata is kept, and its plan is
replaced by the file's values), a `Study` or a `run(helper, spec)` function;
the other keys are fields of its specification (`imports:` and `-c` work as
usual).

```yaml
# best.yaml
experiment: myproject.plans:study
id: penalties-best
penalty: 0.05
encoder:
  features: 32768
```

```console
$ experimaestro run best.yaml
```

The plan is a single patch (id `default`): a `Study` iterates over it as
over any plan. Lists and ranges of the grid search below are refused: the
runs to compare belong in the plan.

### Exporting a patch of a plan

With a single patch (`--patch ID`, or a plan of one patch), `--show` prints
a YAML file running that patch alone: the experiment, the patch it comes
from, and the whole specification (the metadata fields, `title` and so on,
only when they are set):

```console
$ experimaestro run myproject.plans:study --patch penalty=0.05 --show > best.yaml
$ cat best.yaml
# Patch penalty=0.05 of myproject.plans:study
experiment: myproject.plans:study
id: penalties.penalty_0.05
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

### Grid search in YAML files (deprecated)

Earlier versions declared sweeps in the YAML file: a field typed
`GridSearch[T]` given a list or a range (`values_range`, `range_mult`), a
`grid_search:` block of dotted paths with optional `config_dicts`, expanded
by `generate_grid(spec)` in the `run` function, or by the runner when `run`
is a `Study` (`module: ...` key). They still work, with a `FutureWarning`,
and will be removed. To migrate:

| YAML grid search | Plan |
| --- | --- |
| `lr: GridSearch[float] = 1e-3` and `lr: [0.1, 0.01]` | `lr: float = 1e-3` and `grid(p.lr, [0.1, 0.01])` |
| `range: [16, 64, 10]` | `grid(p.dim, range(16, 64, 10))` |
| `range_mult: [1e-4, 4, 10]` | `grid(p.lr, geometric(1e-4, 4, 10))` |
| `grid_search: {sub.param: [10, 20]}` | `grid(p.sub.param, [10, 20])` |
| several lists | `grid({p.a: [...], p.b: [...]})`, or `grid(...) * grid(...)` |
| `config_dicts: [{lr: 2e-5}, {lr: 1e-5, batch_size: 16}]` | `variants({p.lr: 2e-5}, {p.lr: 1e-5, p.batch_size: 16})` |
| the other values of the YAML file | a `@patch` (`base`), applied with `base >> ...` |
| `generate_grid(spec)` in `run` | a `Study`, iterating with `plan.each(...)` |
| the `grid` option of `ConfigSpec` | a plain field, swept with `grid(...)` |
