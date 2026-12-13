# Writing plans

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
[`ConfigSpec`](specifications.md#specifications-from-configurations) field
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
   [Experiment definitions](definitions.md#experiment-definitions) for the module name and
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
