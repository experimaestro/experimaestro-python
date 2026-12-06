# Grid search and plans

Most experiments run the same code on several sets of parameters. Experimaestro
offers two ways to declare them, so that the experiment code receives
finished specifications instead of looping over lists itself:

- **YAML grid search** ([below](#yaml-grid-search)): a field declared as
  `GridSearch[T]` takes a list or a range in the YAML file, and
  `generate_grid(spec)` gives the product of all the lists. Enough for a
  product of a few independent lists.
- **Plans** ([below](#plans)): the runs are written in Python as *patches*
  (what each run changes) combined with operators. This is a more structured
  grid search: shared values written once, ablations that change one thing,
  coupled values, typed paths checked at import, readable run ids, and a study
  that builds what runs share only once.

A rule of thumb: when the experiment code loops over a list field of its
specification to train one model per value (`learning_rates: [0.001, 0.01,
0.1]`), the list is a grid axis. When every run is measured on the whole list
(evaluation datasets, generation budgets), it stays a list field.

## YAML grid search

### Defining Search Spaces

To enable grid search for a specification field, use the `GridSearch[T]` type hint. This allows the field to accept either a single value (of type `T`) or a search space definition.

```python
from experimaestro.experiments import ExperimentSpecification, specification
from experimaestro.experiments.grid import GridSearch


@specification
class MySpec(ExperimentSpecification):
    learning_rate: GridSearch[float] = 0.001
    batch_size: GridSearch[int] = 32
```

#### Inline Lists

You can define a list of values directly in your YAML specification:

```yaml
id: my-experiment
learning_rate: [0.1, 0.01, 0.001]
#or yaml list fashion
batch_size:
  - 16
  - 32
```

#### Value Ranges and Steps

You can also define a range of values using a dictionary with `values_range` or its shorthand alias `range`. An optional third argument defines the step size:

```yaml
id: my-experiment

# Generates: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
learning_rate:
  values_range: [0, 10]

# Generates: [16, 26, 36, 46, 56] (with a step of 10)
hidden_dim:
  range: [16, 64, 10]
```

The range lists are expanded using Python's native `range(start, stop, [step])` logic.

#### Multiplier-Based Ranges (Geometric Progression)

For sweeps where parameters scale geometrically (like learning rates), you can define a multiplier-based range using `range_mult` (or `values_mult`). It accepts a list of `[start, n_iter, multiplier]`:

```yaml
id: my-experiment

# Generates: [0.0001, 0.001, 0.01, 0.1]
learning_rate:
  range_mult: [1e-4, 4, 10]
```

### Explicit Grid Search Block

Sometimes you want to define a grid search for parameters that are deeply nested or when you want to keep the search space definition separate from the main specification values. You can use the `grid_search` block in your YAML:

```yaml
id: my-experiment
lr: 0.01
sub_config:
  param: 10

grid_search:
  lr: [0.1, 0.01]
  sub_config.param: [10, 20, 30]
```

The keys in the `grid_search` block are dot-separated paths to the fields in your specification.

Duplicate values (e.g. `lr: [0.1, 0.01, 0.1]`), and duplicate dictionaries in
`config_dicts`, are ignored with a warning: only the first occurrence is used.
Values are compared after conversion to the field type, so `"0.1"` and `0.1`
are duplicates.

#### Coupled Parameters (`config_dicts`)

When you want to evaluate specific combinations of parameters together rather than computing their full Cartesian product, you can use `config_dicts` inside the `grid_search` block:

```yaml
id: my-experiment

grid_search:
  config_dicts:
    - model: "bert-base-uncased"
      batch_size: 32
      lr: 2e-5
    - model: "bert-large-uncased"
      batch_size: 16
      lr: 1e-5
```

or equivalently in one line:
```yaml
id: my-experiment

grid_search:
  config_dicts:
    - {model: "bert-base-uncased", batch_size: 32,  lr: 2e-5 }
    - {model: "bert-large-uncased",  batch_size: 16, lr: 1e-5 }
```

Dictionaries may set different keys: a key missing from a dictionary keeps the
value of the base specification (and is tagged with it when another dictionary
changes it). Only what changes from the base needs to be written:

```yaml
grid_search:
  config_dicts:
    - {lr: 2e-5}
    - {lr: 1e-5, batch_size: 16}   # batch_size: the base value in the first one
```

When the runs are more than a product of lists (shared values, ablations,
coupled values), see [Plans](#plans).

You can also combine `config_dicts` with independent grid search parameters (defined inline or in `grid_search`). Experimaestro will compute the Cartesian product of the coupled parameter sets and the independent grid parameters:

```yaml
id: my-experiment

grid_search:
  seed: [42, 43, 44]
  config_dicts:
    - model: "bert-base-uncased"
      batch_size: 32
    - model: "bert-large-uncased"
      batch_size: 16
```
This generates 3 x 2 = 6 specifications.

### Generating Permutations

The grid search is managed manually in your `run` function. This gives you full control over how to manage experiment IDs, logging, and task submission.

The `generate_grid` function returns two lists:
1.  **`specifications`**: A list of finalized specification objects, each representing one permutation.
2.  **`tags`**: A list of dictionaries containing the specific parameter values that were set for each permutation.

```python
from experimaestro.experiments import (
    ExperimentHelper,
    ExperimentSpecification,
    specification,
)
from experimaestro.experiments.grid import GridSearch, generate_grid


@specification
class MySpec(ExperimentSpecification):
    learning_rate: GridSearch[float] = 0.001


def run(helper: ExperimentHelper, spec: MySpec):
    # Generate all permutations and their corresponding tags
    specifications, all_tags = generate_grid(spec)

    for point_spec, tags in zip(specifications, all_tags):
        # Each permutation is a finalized MySpec specification
        # 'tags' contains the specific values used (e.g., {'learning_rate': 0.1})

        # Use tags to create a descriptive experiment ID
        tag_suffix = ".".join(f"{k}={v}" for k, v in tags.items())
        sub_id = f"{point_spec.id}.{tag_suffix}" if tag_suffix else point_spec.id

        # Run your experiment logic for this specification
        ...
```

### How it Works

1.  **Validation**: When Experimaestro loads your YAML, the `GridSearch[T]` type hint uses a Pydantic validator to coerce the input (scalar, list, or range dict) into a `GenericParams` object.
2.  **Discovery**: The `generate_grid` function recursively scans your specification to find all `GenericParams` that define a search space.
3.  **Permutations**: It computes the Cartesian product of all discovered search spaces.
4.  **Finalization**: For each permutation, it creates a deep copy of your specification, injects the specific values for that permutation, and converts all `GenericParams` back to their underlying native Python types (`float`, `int`, etc.). This ensures that the rest of your code doesn't need to know about `GridSearch`.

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
`linspace(start, stop, n)`, `geometric(start, n, factor)` (as YAML's
`range_mult`, never rounded) and `geomspace(start, stop, n)`. `arange`,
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
6. writes `plan.json` in the run folder: the fields shared by all patches, the
   patches (id, tags, assignments) and the command line.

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
    title: str = ""
    subtitle: str = ""
    description: str = ""
    paper: str = ""
    tags: tuple[str, ...] = ()  # the experiment's tags
    pythonpath: tuple[Path, ...] = ()
    pre_experiment: str | None = None
```

`d.replace(id=..., plan=...)` derives another definition (same keywords as
the constructor; as `dataclasses.replace`, an explicit `id` is copied, so
leaving it out gives another run of the same experiment). A module can hold
several definitions; two with the same id are an error.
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
    plan=study.plan >> grid(p.seed, [12, 13, 14]),
)
```

`d.replace(...)` derives a definition from another one: here the same
experiment code and plan, a new id, and the seed grid applied to every patch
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

### Plans from YAML files

A YAML file whose experiment (`run` in its module) is a `Study` gives a plan:
the field values (and `imports:`) are a patch `base`, the grid search
(`grid_search:` and `GridSearch[T]` values) a plan `axes`, and the plan is
`base >> axes`. `--list-patches` and `--patch` then work as with a plan
module. A YAML file whose experiment is a plain `run(helper, spec)` runs as
before.
