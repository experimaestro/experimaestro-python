# Experimaestro projects

While you *can* drive Experimaestro from a single standalone script (see the
[hello-world example](../index.md)), real experiments are organised as a
**project**: a Python package whose experimental plan is launched and monitored
through the `experimaestro run` command line.

A project bundles together everything needed to reproduce a set of experiments:
the {py:class}`~experimaestro.Config`/{py:class}`~experimaestro.Task`
definitions, the orchestration code, the parameter files, and the project
metadata (dependencies, formatting, tests). This page describes how such a
project is laid out and how its pieces fit together.

## The experimaestro ecosystem

A number of libraries and tools are built around experimaestro. Most of them
live in the [experimaestro GitHub organisation](https://github.com/experimaestro):

**Core**

- [experimaestro-python](https://github.com/experimaestro/experimaestro-python) —
  the Python framework documented here.

**Datasets — [datamaestro](https://github.com/experimaestro/datamaestro)**

A companion dataset manager that pairs naturally with experimaestro tasks, with
domain-specific plugins:

- [datamaestro](https://github.com/experimaestro/datamaestro) — core dataset
  handling (download, caching, standardised access).
- [datamaestro_text](https://github.com/experimaestro/datamaestro_text) — NLP /
  information-access datasets.
- [datamaestro_image](https://github.com/experimaestro/datamaestro_image) —
  image datasets (e.g. MNIST, used by the demo).
- [datamaestro_ml](https://github.com/experimaestro/datamaestro_ml) — generic
  machine-learning datasets.
- [datamaestro_ir](https://github.com/xpmir/datamaestro_ir) — information
  retrieval datasets.

**Domain libraries**

Libraries that ship reusable {py:class}`~experimaestro.Config`/
{py:class}`~experimaestro.Task` definitions and a specialised experiment helper
for a whole field (see [Building a domain-specific library](#building-a-domain-specific-library)):

- [xpm-torch](https://github.com/experimaestro/xpm-torch) — an add-on with
  building blocks for PyTorch-based experiments.
- [experimaestro-ir (xpmir)](https://github.com/experimaestro/experimaestro-ir) —
  information-retrieval tasks and configurations (built on top of xpm-torch).
  Each *specific* experiment is then its own
  project that depends on xpmir — many live in the
  [xpmir GitHub organisation](https://github.com/xpmir), e.g.
  [splade](https://github.com/xpmir/splade) (SPLADE paper reproductions),
  [cosplade](https://github.com/xpmir/cosplade),
  [cross-encoders](https://github.com/xpmir/cross-encoders) and
  [mice](https://github.com/xpmir/mice). The
  [xpmir/experiment-template](https://github.com/xpmir/experiment-template) is a
  skeleton for such paper projects.

**Tools & services**

- [xpm-mlboard](https://github.com/experimaestro/xpm-mlboard) — lightweight
  experimaestro [services](../services.md) to monitor ML learning curves
  (TensorBoard, …).

**Starting points**

- [experiment-template](https://github.com/experimaestro/experiment-template) —
  a minimal project skeleton to clone.
- [experimaestro-demo](https://github.com/experimaestro/experimaestro-demo) — a
  fuller worked example (an MNIST CNN, the complete example of the
  [tutorial](../tutorial.md)).

## The smallest possible project

The [`experiment-template`](https://github.com/experimaestro/experiment-template)
repository is a ready-to-clone skeleton with the minimum a project needs:

```
experiment-template/
├── pyproject.toml          # project + dependencies (depends on experimaestro)
├── my_project/
│   ├── __init__.py
│   ├── experiment.py       # the run(helper, spec) entry point
│   └── normal.yaml         # experiment specification (id, module, parameters)
└── README.md
```

The entry point is a `run` function taking an
{py:class}`~experimaestro.experiments.cli.ExperimentHelper` and a specification
object:

```python
# my_project/experiment.py
from experimaestro.experiments import (
    ExperimentSpecification,
    ExperimentHelper,
    specification,
)


@specification
class Specification(ExperimentSpecification):
    my_param: int
    """An experimental parameter"""


def run(helper: ExperimentHelper, spec: Specification):
    # Build and submit your experimental plan here
    ...
```

The matching YAML file selects the module to run and supplies parameter values:

```yaml
# my_project/normal.yaml
id: my-project
module: my_project.experiment
my_param: 42
```

and the experiment is launched with:

```bash
uv run experimaestro run my_project/normal
```

`experimaestro run` reads the YAML, builds the `Specification` object (validating
types), imports the module, and calls its `run(helper, spec)` function. See the
[CLI experiment runner](cli-runner.md) for the full list of
YAML options (`id`, `file`/`module`, `pythonpath`, `imports`, `pre_experiment`,
`dirty_git`, …) and the [CLI documentation](../cli.md#running-experiments) for
the command-line flags (`--run-mode`, `-c`, `--pre-yaml`/`--post-yaml`,
`--show`, …).

## Anatomy of a fuller project

As a project grows, the experimental code is split into focused modules. The
[`experimaestro-demo`](https://github.com/experimaestro/experimaestro-demo)
repository (an MNIST CNN hyper-parameter search, the complete example of the
[tutorial](../tutorial.md)) is a representative example:

```
experimaestro-demo/
├── pyproject.toml            # dependencies + tooling (ruff, mypy, pytest)
├── xpm_settings.yaml         # workspace definitions (copied to ~/.config/experimaestro)
├── mnist_xp/
│   ├── learn.py              # Config / Task definitions (CNN model, Learn, Evaluate)
│   ├── data.py               # dataset configurations (via datamaestro)
│   ├── experiment.py         # run(helper, spec): builds and submits the plan
│   ├── params.yaml           # experiment specification (id, launcher, hyper-parameters)
│   ├── actions.py            # post-experiment Actions (e.g. export best model)
│   ├── analyze.py            # post-hoc result analysis (load_xp_info)
│   └── tensorboard_service.py# a custom experiment service
└── tests/                    # CI smoke tests (DRY_RUN / prepare run modes)
```

The roles of the pieces:

- **Component modules** (`learn.py`, `data.py`) hold the reusable
  {py:class}`~experimaestro.Config` and {py:class}`~experimaestro.Task` classes
  — the experimental building blocks. See
  [Configurations](config.md) and [Tasks](task.md).
- **`experiment.py`** is the orchestration layer: its `run(helper, spec)`
  function composes those components into an
  [experimental plan](plan.md) and submits the tasks. `helper.xp` is the
  underlying {py:class}`~experimaestro.experiment` context (for
  `helper.xp.add_service(...)`, `helper.xp.add_action(...)`,
  `helper.xp.wait()`, …).
- **YAML files** (`params.yaml`) provide the values for the project's
  `Specification` (a {py:class}`~experimaestro.experiments.ExperimentSpecification`
  subclass) and the experiment metadata. Multiple YAML files can be layered with
  `imports:` or `--pre-yaml`/`--post-yaml`, and values overridden on the command
  line with `-c`.
- **`pyproject.toml`** declares the package and its dependencies (at least
  `experimaestro`, plus extras such as
  [`experimaestro[carbon]`](carbon.md) to follow the footprint of the project),
  and configures
  the tooling (ruff, mypy with the `experimaestro.mypy` plugin, pytest).
- **`xpm_settings.yaml`** is an optional, project-local copy of the
  [workspace settings](workspace.md): it declares *where* job outputs go and,
  via `triggers:`, which workspace is auto-selected for a given experiment id.
  Users copy it into `~/.config/experimaestro/settings.yaml`.
- **`actions.py` / `analyze.py`** handle what happens *after* the plan runs —
  see [Actions](actions.md) and [Analysing results](analysis.md).
- **`tests/`** run the plan in `DRY_RUN` (or `prepare`) mode so CI can validate
  the experiment wiring without launching real jobs.

## Workspaces and launchers

A project describes *what* to run; two pieces of per-user configuration describe
*where* it runs, and are intentionally kept outside the project:

- **Workspaces** (`~/.config/experimaestro/settings.yaml`, optionally seeded
  from the project's `xpm_settings.yaml`) decide where job directories are
  created. See [Workspaces](workspace.md) and [Settings](../settings.md).
- **Launchers** (`~/.config/experimaestro/launchers.py`) map a hardware
  requirement string such as `"duration=1h & gpu(mem=4G)*1 & cpu(cores=4)"` to a
  concrete way of running tasks (local, SLURM, …). Generate one with
  `experimaestro launchers direct generate` (single host) or
  `experimaestro launchers slurm generate` (cluster). See the
  [launchers documentation](../launchers/index.md).

Keeping these outside the project is what lets the *same* experiment code run
unchanged on a laptop and on a cluster.

## Developing a project and its libraries together

A project often needs changes to a library that are not released yet. Two needs
then conflict:

- *others* (and the cluster, and yourself in two years) must get the exact
  version of the library the experiments ran with;
- *you* want to edit the library and run the experiment right away, without
  publishing anything.

With [uv](https://docs.astral.sh/uv/), the answer is: **commit a pin, use a local
clone only while you work**. The committed `pyproject.toml` and `uv.lock` always
name a git commit that anyone can fetch; your clone of the library is ignored by
git, and only replaces the pin on your machine.

### Setting it up

In `pyproject.toml`, require a released version as usual, and give the commit in
`[tool.uv.sources]`, with the reason for the pin:

```toml
[project]
dependencies = ["mylibrary>=0.3"]

[tool.uv.sources]
# Not released yet: the new sampler
# (to develop: mylibrary = { path = "mylibrary", editable = true })
mylibrary = { git = "https://github.com/myorg/mylibrary", rev = "<full commit hash>" }
```

Run `uv lock`, and commit both files. Then clone the library in the project
folder, and add the clone to `.gitignore`:

```sh
git clone git@github.com:myorg/mylibrary.git mylibrary
echo "/mylibrary/" >> .gitignore
```

- Use an `https` address in `pyproject.toml`: an `ssh` one only works for those
  who have a key.
- Prefer `rev` to `branch`. With a branch, `uv.lock` does record the commit, but
  `uv lock --upgrade` (or `--upgrade-package mylibrary`) moves it.
- uv also follows the sources of a library that itself comes from git. If it
  complains about *conflicting URLs for package `mylibrary`*, make your pin win:

  ```toml
  [tool.uv]
  override-dependencies = ["mylibrary"]
  ```

### Daily work

**Switch to the clone** by replacing the source:

```toml
mylibrary = { path = "mylibrary", editable = true }
```

`uv run` now uses your files. This changes `pyproject.toml` *and* `uv.lock`: do
not commit them in that state, since `uv sync` and `uv run` fail for anyone who
does not have the clone.

**Go back to the pin** when the library works:

1. commit and push the library;
2. in `pyproject.toml`, restore the `git` source with the new commit (the output
   of `git -C mylibrary rev-parse HEAD`);
3. run `uv lock`, then your tests with `uv run`: they now use the pinned commit;
4. commit `pyproject.toml` and `uv.lock` together.

To try the clone without changing any file, install it in the environment:

```sh
uv pip install -e ./mylibrary
uv run --no-sync experimaestro run experiment.yaml
```

Without `--no-sync`, `uv run` puts the pinned version back.

:::{warning}
Do not launch experiments with `uv run --with-editable ./mylibrary`: uv runs them
in a temporary environment, deleted when the command ends, whereas jobs may
start or go on after it.
:::

:::{note}
Each run saves the commit of the pinned and editable packages, and whether the
latter had uncommitted changes, in its
[`environment.json`](workspace.md#environment-information). The
[dirty git check](cli-runner.md#dirty-git-check) also looks at the clones
installed in editable mode: with `dirty_git: error`, commit your changes to the
library before running. For results that matter, run with the pins.
:::

### Alternative: git submodules

Some projects hold the library as a git submodule, with its path as committed
source:

```toml
[tool.uv.sources]
mylibrary = { path = "mylibrary", editable = true }
```

There is nothing to switch: the commit of the submodule is the pin. In exchange,
everyone has to clone with `git clone --recurse-submodules` and run `git submodule
update` after pulling, or uv fails or uses another commit than the pinned one,
and a library cannot be used without its clone. Prefer the pin above for a new
project.

With a submodule, push the library *before* the commit of the project that uses
it: `git push --recurse-submodules=check` refuses to push otherwise.

### Before releasing

Check the following before publishing the project (making the repository public,
tagging the version used in a paper, uploading to PyPI).

1. **The clones hold nothing that is not pushed.** In each of them, both
   commands print nothing:

   ```sh
   git status --short
   git log --oneline HEAD --not --remotes
   ```

2. **No local path is left.** The only line printed must be the project itself
   (`"."`):

   ```sh
   grep -E 'source = \{ (editable|directory|path|virtual)' uv.lock
   ```

   (or the submodules, if you use them)

3. **Each pinned commit is on a branch or tag of the remote.** For each commit
   given by `grep 'source = { git' uv.lock` (after the `#`), in a clone of the
   library:

   ```sh
   git fetch --prune origin
   git branch -r --contains COMMIT
   ```

   An error, or no branch, means that the commit was not pushed, or that its
   branch was deleted or rewritten (e.g. a squashed pull request): pin a commit
   of the main branch, or a release tag, instead. The repository must also be one
   that your readers can access.

4. **The lock file is up to date**: `uv lock --check`.

5. **It installs from scratch.** From a fresh clone of the *pushed* project:

   ```sh
   git clone https://github.com/myorg/myproject /tmp/myproject
   cd /tmp/myproject
   uv sync --locked --no-cache
   ```

   `--no-cache` matters: uv keeps the commits it has already fetched, so that on
   your machine `uv lock --check` and `uv sync` succeed even when a commit is
   no longer on the remote. It downloads everything again, so do this last.

### Pin, or ask for a release?

Pins are enough for a project that is *cloned* and run with `uv`, such as the
code of a paper. Ask for a release of the library (or make it), then replace the
pin by the version, when:

- **the project is published on PyPI**: sources are not part of a package, so
  that users of `myproject` get any `mylibrary>=0.3`, with or without the pinned
  commit;
- **other projects need the same change**: one release is simpler than a pin in
  each of them;
- **the code has to last**: a version on PyPI outlives branches.

Once released, require the version that contains the commit (`mylibrary>=0.4`),
remove the source, and run `uv lock`.

[uv-release-manager](https://github.com/experimaestro/uv-release-manager) helps
with this case:

```sh
uvx uv-release-manager check    # is everything pinned to a released version?
uvx uv-release-manager update   # move the pins to releases containing them
```

`check` fails on any commit that is not a version published on PyPI, which is
more than needed for a project that keeps its pins.

## Building a domain-specific library

A project can also be a **library** that factors common experimental components
and a specialised experiment helper for a whole research domain, which other
projects then depend on. The pattern is to subclass
{py:class}`~experimaestro.experiments.ExperimentSpecification` for domain-wide
settings and wrap `experimaestro run` with a custom decorator/helper.

[experimaestro-ir (xpmir)](https://github.com/experimaestro/experimaestro-ir) is
the reference example. It provides:

- domain specification bases such as `NeuralIRExperiment(ExperimentSpecification)`
  (adding `gpu`, `seed`, a shared `random`, …);
- experiment decorators `@ir_experiment()` / `@learning_experiment()` and
  matching helpers (`IRExperimentHelper`, `LearningExperimentHelper`) that add
  evaluation, Tensorboard logging and model upload on top of the generic
  helper.

A downstream project then depends on `xpmir` and writes a much shorter
`experiment.py`:

```python
from experimaestro.experiments import specification
from xpmir.experiments.ir import PaperResults, ir_experiment, IRExperimentHelper


@specification
class Specification:
    #: Default learning rate
    learning_rate: float = 1e-3


@ir_experiment()
def run(helper: IRExperimentHelper, spec: Specification) -> PaperResults:
    ...
    return PaperResults(models=..., evaluations=..., tb_logs=...)
```

See xpmir's own [experiments documentation](https://experimaestro-ir.readthedocs.io/en/latest/experiments.html)
for the full helper API.

## See also

- [Tutorial](../tutorial.md) — the main concepts on a small example, and the demo project.
- [Running experiments](../experiments.md) — launching experiments, and the
  practices that keep results reusable.
- [The CLI experiment runner](cli-runner.md) — the YAML experiment specification reference.
- [Experimental plan](plan.md) — composing and submitting tasks.
- [Workspaces](workspace.md) & [Settings](../settings.md) — where outputs go.
