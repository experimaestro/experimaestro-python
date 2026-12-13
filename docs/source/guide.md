# Guide to the documentation

Where to find what, depending on what you are trying to do. The words used
throughout the documentation are defined in [Concepts](./concepts.md).

## I want to…

| Goal | Page |
|------|------|
| Install experimaestro | [Installation](./installation.md) |
| Know if experimaestro fits my needs | [Comparison with other tools](./comparison.md) |
| Run my first experiment | [Tutorial](./tutorial.md) |
| Describe parameters and nested objects | [Configurations](./experiments/config.md) |
| Write the code of a task, and its dependencies | [Tasks](./experiments/task.md) |
| Download or prepare data before the tasks | [Prepare configurations](./experiments/prepare.md) |
| Choose between Python code, YAML files and plans | [Python, YAML or plan?](./experiments.md#python-yaml-or-plan) |
| Launch an experiment, and do it right | [Running experiments](./experiments.md) |
| Drive experiments from `YAML` files | [The CLI experiment runner](./experiments/cli-runner.md) |
| Compare many parameter combinations | [Plans](./experiments/plans.md) (or [grid search in YAML files](./experiments/grid_search.md)) |
| Search hyperparameters (random search, Optuna) | [Hyperparameter tuning](./experiments/plans/tuning.md) |
| Lay out a project | [Experimaestro projects](./experiments/projects.md) |
| Develop a project and its libraries, and release it | [Developing a project and its libraries together](./experiments/projects.md#developing-a-project-and-its-libraries-together) |
| Run on a cluster | [Launchers](./launchers/index.md) |
| Follow a cluster's experiments from my laptop | [Connectors and remote machines](./connectors/index.md) |
| Limit how many jobs run at the same time | [Tokens](./experiments/tokens.md) |
| Watch what is running | [Interfaces](./interfaces.md) |
| Share a workspace with colleagues | [Sharing a workspace](./experiments.md#sharing-a-workspace) |
| Collect and plot results | [Analysis](./experiments/analysis.md) |
| Measure the carbon footprint of a project | [Carbon footprint](./experiments/carbon.md) |
| Understand why a task runs again, fails, or waits | [Troubleshooting](./troubleshooting.md) |
| Understand what is written on disk | [Workspace layout](./experiments/workspace.md) |
| Know which features may still change | [Feature stability](./stability.md) |
| Look up a class or a command | [API reference](./api/index.md) and [CLI reference](./cli.md) |

## 🏁 Getting started

If you are new to the project, [install it](./installation.md) and follow the
[Tutorial](./tutorial.md). It introduces the main concepts (configurations,
tasks, experimental plans, launchers, monitoring) on a small example, and
points to a complete project.

## 🧪 Defining tasks

- [Configurations](./experiments/config.md): the heart of Experimaestro.
  Define parameters, defaults, validation, and keep identifiers stable.
- [Tasks](./experiments/task.md): define the execution logic and manage
  dependencies — including resumable tasks and dynamic outputs.
- [Advanced configurations](./experiments/config-advanced.md): composition,
  partial identifiers, value classes and instance-based configurations.
- [Prepare configurations](./experiments/prepare.md): download and prepare
  data before the tasks, e.g. for offline clusters.
- [Serialization](./serialization.md): save and reload configurations.
- [Documenting](./documenting.md): document your own configurations.

## 📋 Defining plans

- [Plans](./experiments/plans.md): declare the runs of an experiment (alpha,
  recommended): [writing plans](./experiments/plans/writing.md),
  [scopes](./experiments/plans/scopes.md),
  [experiment definitions](./experiments/plans/definitions.md),
  [hyperparameter tuning](./experiments/plans/tuning.md) and
  [YAML files](./experiments/plans/yaml.md);
  [grid search in YAML files](./experiments/grid_search.md) still works.

## ▶️ Running experiments

- [Running experiments](./experiments.md): the two ways to launch an
  experiment, and the practices that keep results reusable — workspaces, shared
  workspaces, identifier stability, cluster runs, recovery.
- [Submitting tasks and tags](./experiments/plan.md): writing the experiment
  code, and tagging the values that vary.
- [The CLI experiment runner](./experiments/cli-runner.md): the `YAML`
  configuration format and `experimaestro run`.
- [Experimaestro projects](./experiments/projects.md): how to lay out a project.
- [Settings](./settings.md): workspaces, auxiliary folders, remote workspaces,
  and lock file permissions.
- [Launchers](./launchers/index.md) (direct, SLURM), [Tokens](./experiments/tokens.md)
  and [Connectors](./connectors/index.md): where and how the jobs run.

## 📺 Monitoring and analysing

- [Interfaces](./interfaces.md): follow experiments from the terminal UI, the
  web UI, or over SSH.
- [Analysis](./experiments/analysis.md) and [Actions](./experiments/actions.md):
  collect and compare results, and act on them.
- [Services](./services.md): expose long-running services from an experiment.
- [Carbon footprint](./experiments/carbon.md): the energy and CO₂ of your jobs,
  for a whole project or group of experiments.

## 🛠️ Help and how-to

- [Troubleshooting](./troubleshooting.md) and the [FAQ](./faq.md).
- [Jupyter integration](./jupyter.md): interact with your experiments from
  notebooks.
- [Utilities](./utilities.md): copying experiments between workspaces.

## 📚 Reference

- [API reference](./api/index.md): the classes and methods.
- [CLI reference](./cli.md): every `experimaestro` command.
- [Workspace layout](./experiments/workspace.md): what experimaestro writes on
  disk, and how to read it.
- [Feature stability](./stability.md) and the [Changelog](./changelog.md).
