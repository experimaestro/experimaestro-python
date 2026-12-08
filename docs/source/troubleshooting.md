# Troubleshooting

The most common problems, and where to look. For problems with the
interfaces over SSH, see [Remote monitoring:
troubleshooting](interfaces.md#troubleshooting).

## A task runs again, although it already ran

A task is run once per [identifier](experiments/config.md#configuration-identifiers),
computed from its parameters: if it runs again, its identifier changed. The
usual causes:

- a parameter was renamed, or its type changed;
- a parameter was added without a default ignored in the identifier (use
  `field(default=..., ignore_default=True)`, see [Default values](experiments/config.md#default-values));
- the class was renamed or moved to another module, without pinning its
  identifier with `__xpmid__`;
- a value differs slightly (a float computed differently, a path given as a
  parameter instead of `Meta`).

Compare the parameters of the old and new jobs, then see [Keep task
identifiers stable](experiments.md#keep-task-identifiers-stable) and
[Deprecating a configuration or attributes](experiments/config.md#deprecating-a-configuration-or-attributes):

```bash
experimaestro jobs diff <old job folder> <new job folder>
uv run experimaestro run --run-mode dry_run params.yaml   # the identifiers it would use
```

## A task fails

- Its error output is in its job folder (`<scriptname>.err`, e.g.
  `learn.err`), also shown with `experimaestro jobs log <task id>/<hash>`
  and in the logs of the interfaces.
- The job details of the [interfaces](interfaces.md#failure-details) show the
  failure reason: the exception and where it was raised, or what the launcher
  reported (e.g. a SLURM time limit or out-of-memory).
- Tasks depending on a failed task are not run. Running the experiment again
  only runs the failed tasks again.
- To debug the task, run it again in a debugger: see [How to debug a failed
  task](faq.md#how-to-debug-a-failed-task).

## `ModuleNotFoundError` in a task

Jobs are separate processes, which load the module of the task from its file,
but do not inherit the `sys.path` of the experiment. If the task imports
modules by name at run time, give the roots of the packages with
`python_path` (Python) or `pythonpath` (YAML): see [Running
experiments](experiments.md#two-ways-to-run). The Python environment of the
experiment must also be the one available where the jobs run.

## A job stays waiting

A job starts once its dependencies are done and its resources are free:

- **A dependency is not done yet**, or failed: the job details of the
  interfaces list the dependencies and their status.
- **A token has no free unit**: other jobs (possibly of other experiments of
  the workspace) hold it; see [Tokens](experiments/tokens.md).
- **The job is running in another experiment**: a job shared by two
  experiments is run once, and the second one waits for it.
- **The launcher queues it**: a SLURM job pending in the queue is shown as
  *scheduled*, with the reason given by SLURM (see
  [Pending jobs](#slurm-pending)). A job flagged with ⚠ may not start by
  itself (e.g. the nodes of its partition are down): give
  [fallback launchers](#launcher-fallbacks) in the launcher file so that such
  jobs are moved automatically, or change the job by hand
  (`scontrol update jobid=… partition=…`).

## The experiment does not start

- **"Experiment is locked (held by HOST), waiting for lock to be
  released..."**: another process runs the same experiment. Only one instance of an experiment runs at a time;
  see [Experiment lock](experiments/workspace.md#experiment-lock).
- **No launcher found**: `find_launcher` returns `None` when no launcher of
  `launchers.py` matches the requirements it is given; see [Debugging the launcher
  file](launchers/index.md#debugging-the-launcher-file).
- **Wrong workspace**: check which workspace a trigger selected (logged as
  `Using workspace ID` when the experiment starts); see [Workspace
  selection](settings.md#workspace-selection).

## A job is shown as running, but its process is dead

Starting a monitor (`experimaestro monitor`) cleans up the workspace: jobs
whose process died without writing a marker are marked as failed. Jobs no
longer used by any experiment are listed by `experimaestro workspace orphans`.
See [Monitoring and recovering](experiments.md#monitoring-and-recovering).
