# Concepts and glossary

The words used throughout this documentation, from what you write to where it
runs. Each entry links to the page that describes it.

## What you write

Configuration
: A class deriving from {py:class}`~experimaestro.Config`, whose parameters
  are declared with `Param[type]`. `MyConfig.C(...)` creates a configuration
  object: a *description* from which nothing is computed yet. See
  [Configurations](experiments/config.md).

Parameter, metadata
: A **parameter** (`Param[T]`) is part of the identifier of its
  configuration; a **metadata** value (`Meta[T]`, e.g. the path of an output
  file) is not. See [Parameters](experiments/config.md#parameters).

Task
: A configuration that can be run: it derives from
  {py:class}`~experimaestro.Task` and implements `execute()`. See
  [Tasks](experiments/task.md).

Task outputs, dependency
: What `submit()` returns, described by `task_outputs()`: usually
  configurations that point to the files the task writes. A task using them as
  parameters **depends** on the first one, and only starts once it has
  completed. See [Tasks outputs and dependencies](experiments/task.md#tasks-outputs-and-dependencies).

Identifier
: A hash of the type of a configuration and of the values of its parameters.
  Two configurations with the same parameters have the same identifier; a task
  is run at most once per identifier. Identifiers must stay stable as the code
  evolves. See [Configuration identifiers](experiments/config.md#configuration-identifiers)
  and [Keep task identifiers stable](experiments.md#keep-task-identifiers-stable).

Tag
: A parameter value marked with `tag(value)` to be shown in the interfaces and
  kept with the results. Tags do not change identifiers, and are inherited by
  the configurations using a tagged one. See [Tags](experiments/plan.md#tags).

## Running experiments

Experiment
: Python code that submits tasks, within the
  {py:class}`~experimaestro.experiment` context manager, or as a
  `run(helper, cfg)` function started by `experimaestro run`. An experiment
  has an ID (e.g. `linear`). See [Running experiments](experiments.md).

Run
: One execution of an experiment. Each run is recorded in the workspace
  (`experiments/<experiment ID>/<run ID>/`), and the interfaces show the
  history of the runs. See [Workspace layout](experiments/workspace.md).

Specification
: The typed values given to an experiment run with `experimaestro run`: a
  class (`ExperimentSpecification`) whose fields are read from a YAML file.
  See [The CLI experiment runner](experiments/cli-runner.md).

Plan, patch
: A **plan** declares the runs of an experiment (the specifications it runs)
  by combining **patches**, what each run changes, in Python. It is the
  recommended way to write sweeps (alpha). The older **grid search** gives
  lists of values in the YAML file. See [Plans](experiments/plans.md) and
  [Grid search in YAML files](experiments/grid_search.md).

Job
: A submitted task, run in its own folder,
  `<workspace>/jobs/<task id>/<identifier>/`, with its parameters, logs and
  outputs. A job is shared by every experiment (and every run) that submits
  the same task. See [Workspace layout](experiments/workspace.md).

Run mode
: `NORMAL`, `DRY_RUN` (show what would run), `GENERATE_ONLY` (write the job
  folders without running them) or `PREPARE` (only download and prepare
  data). See [Run modes](cli.md#run-modes).

## Where it runs

Workspace
: The folder where jobs and experiments are written. Workspaces are usually
  declared in `~/.config/experimaestro/settings.yaml`, and selected by ID
  (`-w ID`) or automatically from the experiment ID (triggers). Jobs are
  shared within a workspace. See [Settings](settings.md).

Launcher
: How a job is started: directly as a process, or through SLURM. The
  experiment asks for resources (`cuda(mem=24G) & cpu(cores=4)`) and
  `find_launcher` picks a matching launcher declared in `launchers.py`. See
  [Launchers](launchers/index.md).

Connector
: How the files and processes of a machine are accessed. Only the local
  connector is supported: tasks run on the machine running the experiment, or
  through SLURM. See [Connectors](connectors/index.md).

Token
: A counter of units that limits how many jobs run at the same time. See
  [Tokens](experiments/tokens.md).

## After the run

Interfaces
: The terminal UI (`--console`) and the web UI (`--web`) follow running
  experiments and browse past ones, locally or over SSH. See
  [Interfaces](interfaces.md).

Actions, services
: **Actions** are post-processing steps registered by an experiment (e.g.
  exporting the best model) and run later from the CLI or the interfaces;
  **services** are long-running servers (e.g. TensorBoard) started from the
  interfaces. See [Actions](experiments/actions.md) and [Services](services.md).

Orphan job
: A job folder that no experiment of the workspace refers to anymore. Orphans
  are reported (`experimaestro workspace orphans`) rather than deleted.
