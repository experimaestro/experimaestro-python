---
title: "Experimaestro 3.0"
category: announcements
---

Experimaestro 3.0 is out. Twelve minor releases after 2.0 (February), a lot
has changed: the web UI was rebuilt, every command works on a workspace that
lives on a cluster, SLURM jobs can share allocations, and the carbon footprint
of a project can be added up. 3.0 gathers all of this, and adds:

- **Experimental plans** (alpha): the runs of an experiment declared as
  patches combined in Python, now the recommended way to write parameter
  sweeps;
- **a file browser** in the web UI, previewing the files of a job folder, also
  on a remote workspace;
- **a reorganised documentation**, with an installation page, a glossary and a
  troubleshooting guide (see below).

**3.0 removes what 2.x deprecated.** Your results are kept (task identifiers
are computed as before, so the jobs already run are reused), but code that
still uses a deprecated form has to be updated: see
[Upgrading from 2.x](#upgrading-from-2x) below. Most changes are mechanical,
and the most common one is done by a command.

This post opens a short series, one post per topic, published over the coming
weeks. Features that arrived during 2.x are marked with the version that
introduced them.

## The series

Look for these titles in the [Announcements](https://github.com/experimaestro/experimaestro-python/discussions/categories/announcements) category:

- **The web UI, rebuilt**: the same features as the TUI, links to every page,
  the job filter with completion, and a file browser for job folders (new
  in 3.0).
- **Monitoring: job details, inspector and dependency graphs**: failure
  reasons and details, where jobs run, the parameter inspector, and DAG
  drawings you can export.
- **Remote (SSH) workspaces**: every command but `run` on a workspace that
  lives on a cluster, with automatic reconnection.
- **Experimental plans for parameter sweeps (alpha)**: patches, `grid`, `named` and the
  `+`, `*`, `>>` operators, one file per experiment (new in 3.0).
- **Running on clusters: SLURM pilots, Python environments, offline data**:
  jobs sharing SLURM allocations, the Python environment chosen on the node,
  and preparing data for clusters without internet access.
- **Workspace management: archive folders, copies and orphan jobs**: backup
  folders, copying experiments between workspaces, cleaning up.
- **After the run: analysis and actions**: loading the configurations of a run
  into a DataFrame, and actions such as exporting the best model.
- **ML dashboards with xpm-mlboard: TensorBoard, Weights & Biases, tables**:
  dashboards started as experimaestro services.
- **Carbon footprint of a project**: CO₂ and energy per group of experiments
  and per task.

## The documentation was reorganised

The [documentation](https://experimaestro-python.readthedocs.io/en/stable/) is
now organised by what you want to do (get started, define tasks, run, monitor,
get help, reference), and several pages are new:

- [Installation](https://experimaestro-python.readthedocs.io/en/stable/installation.html)
  and a [tutorial](https://experimaestro-python.readthedocs.io/en/stable/tutorial.html)
  covering configurations, tasks, plans, launchers and monitoring on a small
  example;
- [Concepts and glossary](https://experimaestro-python.readthedocs.io/en/stable/concepts.html):
  configuration, identifier, tag, job, workspace, launcher... each with a link
  to the page describing it;
- [Troubleshooting](https://experimaestro-python.readthedocs.io/en/stable/troubleshooting.html):
  a task that runs again although it already ran, a task that fails, a job
  that stays waiting, a job shown as running whose process is dead;
- [Feature stability](https://experimaestro-python.readthedocs.io/en/stable/stability.html):
  what *alpha* and *beta* mean, and which features are concerned.

Many examples were also fixed along the way, and are now checked when the
documentation is built.

## Upgrading from 2.x

```bash
pip install -U experimaestro   # or: uv add "experimaestro>=3"
```

**Your results are kept**: task identifiers are computed as in 2.x, so the jobs
already run are found and reused. What 2.x deprecated is removed, which can
require changes:

- **Bare default values** (`x: Param[int] = 23`) and `field(ignore_default=23)`
  are refused: write `field(default=23, ignore_default=True)` (same
  identifiers). `experimaestro tools refactor default-values PATH --perform`
  rewrites them for you.
- **`Option`** is removed: use `Meta`.
- **`experiment(..., port=...)`** (and `host`, `token`, `wait_for_quit`,
  `no_db`) no longer exist: they did nothing since the web server stopped
  being started by `experiment()`. Use `experimaestro run --web`, or follow
  any workspace with `experimaestro monitor --web`.
- **`load_configs()`** is removed: use `load_xp_info()` (its `jobs`), which
  also returns the actions.
- **Settings**: `alt_workspaces` is refused, use `folders` entries with
  `mode: use`.
- **Command line**: the old command names (`run-experiment`, `ssh-monitor`,
  `orphans`, `cleanup`, `experiments history`, …), the hidden options
  (`run --host/--port/--no-db`, `monitor --sync`) and
  `experimaestro run PARAMS.json` are removed. `experimaestro --help` lists the
  commands; the workspace is given before the command
  (`experimaestro -w ID …`, `--workdir PATH`, `--ssh HOST:PATH`).
- **Workspaces of experimaestro 1.x** (an `xp/` folder) are refused: migrate
  them with experimaestro 2.x first,
  `uvx --from 'experimaestro<3' experimaestro --workdir PATH workspace migrate v1-to-v2`.
- **A task that runs again starts from an empty directory.** 2.x kept the files
  of the failed run, and warned that this would change: a task that reuses
  them, such as checkpoints, must now be a `ResumableTask` (which keeps them).
- **Remote workspaces need 3.0 on both sides.** The protocol used to monitor a
  workspace over SSH changed: a 3.0 client refuses a 2.x server (and the
  reverse) with a message saying which side to upgrade. Nothing to do with the
  default setup, which runs the same version on the cluster
  (`uv tool run experimaestro==<local version>`); if you point to an installed
  experimaestro (`xpm_path`, `--remote-xpm`), upgrade it too.
- Less used names are gone too: `Job.jobpath` (`Job.path`), the
  `job_submitted`/`job_state`/`service_add` listener methods (the `on_*`
  ones), `mock_modules(decorators=...)`, `Array`, `Choice`, `configmethod`,
  `config_only`, and the aliases `ExperimentTUI` (`ExperimaestroUI`),
  `EffectiveConfig` and `EffectivePartition`.

Still deprecated, and still working in 3.0: `@configuration` and
`ConfigurationBase` (use `@specification` and `ExperimentSpecification`), and
the `parent:` key of YAML files (use `imports:`). Grid search in YAML files
keeps working, and will be deprecated once plans are beta;
`experimaestro tools refactor yaml-to-plan` converts YAML files to plans.

The full list of changes is in the notes of the
[GitHub releases](https://github.com/experimaestro/experimaestro-python/releases).
Questions and feedback are welcome in the replies, or in the
[Q&A](https://github.com/experimaestro/experimaestro-python/discussions/categories/q-a) category.
