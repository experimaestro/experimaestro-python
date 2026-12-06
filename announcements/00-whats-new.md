---
title: "What's new since experimaestro 2.0"
category: announcements
---

Experimaestro 2.0 came out in February. Twelve minor releases
later (2.12 is the current one), a lot has changed: the web UI was rebuilt,
every command works on a workspace that lives on a cluster, SLURM jobs can share
allocations, and a new way to declare experimental plans is on its way. This
post opens a short series, one post per topic, published over the coming weeks.

## The series

Look for these titles in the [Announcements](https://github.com/experimaestro/experimaestro-python/discussions/categories/announcements) category:

- **The web UI, rebuilt**: the same features as the TUI, links to every page,
  the job filter with completion, and a file browser for job folders.
- **Monitoring: job details, inspector and dependency graphs**: failure
  reasons and details, where jobs run, the parameter inspector, and DAG
  drawings you can export.
- **Remote (SSH) workspaces**: every command but `run` on a workspace that
  lives on a cluster, with automatic reconnection.
- **Experimental plans for parameter sweeps (alpha)**: patches, `grid`, `named` and the
  `+`, `*`, `>>` operators, one file per experiment (in the next release).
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

The [documentation](https://experimaestro-python.readthedocs.io/en/latest/) is
now organised by what you want to do (get started, define tasks, run, monitor,
get help, reference), and several pages are new:

- [Installation](https://experimaestro-python.readthedocs.io/en/latest/installation.html)
  and a [tutorial](https://experimaestro-python.readthedocs.io/en/latest/tutorial.html)
  covering configurations, tasks, plans, launchers and monitoring on a small
  example;
- [Concepts and glossary](https://experimaestro-python.readthedocs.io/en/latest/concepts.html):
  configuration, identifier, tag, job, workspace, launcher... each with a link
  to the page describing it;
- [Troubleshooting](https://experimaestro-python.readthedocs.io/en/latest/troubleshooting.html):
  a task that runs again although it already ran, a task that fails, a job
  that stays waiting, a job shown as running whose process is dead;
- [Feature stability](https://experimaestro-python.readthedocs.io/en/latest/stability.html):
  what *alpha* and *beta* mean, and which features are concerned.

Many examples were also fixed along the way. In particular, default values are
now written `field(default=X, ignore_default=True)` (or `field(default=X)` to
keep the value in the identifier) everywhere; bare defaults such as
`x: Param[int] = 23` are deprecated, and
`experimaestro tools refactor default-values` rewrites them for you.

To upgrade:

```bash
pip install -U experimaestro   # or: uv add experimaestro@latest
```

The full list of changes is in the notes of the
[GitHub releases](https://github.com/experimaestro/experimaestro-python/releases).
Questions and feedback are welcome in the replies, or in the
[Q&A](https://github.com/experimaestro/experimaestro-python/discussions/categories/q-a) category.
