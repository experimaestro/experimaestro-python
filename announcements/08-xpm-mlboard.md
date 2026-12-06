---
title: "ML dashboards with xpm-mlboard: TensorBoard, Weights & Biases, tables"
category: announcements
---

Following the training curves and comparing the results of a sweep usually
means pointing TensorBoard at the right folders, uploading runs to Weights &
Biases with the right names, or merging CSV files by hand. The
[xpm-mlboard](https://github.com/experimaestro/xpm-mlboard) package (a sibling
project, without any torch dependency) provides experimaestro *services* that
do this from the experiment itself: each task registers its outputs, and the
dashboard is started from the TUI, the web UI or the command line.

```bash
uv add "xpm-mlboard[tensorboard,tables]"
```

## TensorBoard

```python
from xpm_mlboard import TensorboardService

with experiment(workdir, "my-experiment", port=12345) as xp:
    board = xp.add_service(TensorboardService())  # under xp.resultspath / "runs"
    for lr in [1e-3, 1e-4]:
        task = Learn.C(lr=tag(lr)).submit()
        board.add(task, task.logpath)  # one TensorBoard run per task
```

TensorBoard runs in its own process, and each task's log folder is linked
under a name made from its tags (`lr=0.001`). Open it through the web UI
(*Services*), which proxies it, or start it from the TUI.

## Weights & Biases (0.3)

The TensorBoard service has a `wandb` sub-service that exports its runs to
W&B: one W&B project per experiment, one run per task, named and tagged with
its experimaestro tags. Tasks never talk to W&B themselves (compute nodes are
often offline): the export reads the TensorBoard event files from the
submitting machine, and gives each run a deterministic id, so exporting again
updates the same runs.

```bash
experimaestro experiments services list my-experiment
experimaestro experiments services start tensorboard/wandb my-experiment
```

## Table viewer (0.4)

`TableViewerService` shows the tables written by the tasks (results, metrics)
in a [Perspective](https://perspective-dev.github.io) viewer: sort, filter,
pivot and chart them in the browser. The files registered under the same name
are concatenated, with one column per experimaestro tag:

```python
from xpm_mlboard import TableViewerService

tables = xp.add_service(TableViewerService())  # under xp.resultspath / "tables"
for lr in [1e-3, 1e-4]:
    task = Evaluate.C(model=model, lr=tag(lr)).submit()
    tables.add(task, task.results_path, name="eval")  # the file may not exist yet
```

Parquet, CSV, TSV, JSON lines, JSON and Arrow files are read, again when they
change, and the viewer configuration of each table is kept across runs.

## What experimaestro provides

These services rely on features added to experimaestro since 2.0, available to
any service you write:

- **sub-services** (2.6), such as `tensorboard/wandb`, listed and started with
  `experimaestro experiments services`, the TUI or the web UI;
- **services of past runs** and of experiments that are not running anymore,
  started from the TUI and the web UI;
- **a proxy in the web UI**, for HTTP and, since 2.9, websockets (the table
  viewer needs them);
- **remote workspaces**: the folders of a service are copied with `rsync` when
  it starts on your laptop, and `Service.sync_files()` (2.10) lists other files
  to copy, such as the tables of the jobs (in the next xpm-mlboard release).

## Documentation

- [xpm-mlboard README](https://github.com/experimaestro/xpm-mlboard#readme)
- [Services](https://experimaestro-python.readthedocs.io/en/stable/services.html)
