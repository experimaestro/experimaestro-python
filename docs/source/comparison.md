---
myst:
  html_meta:
    description: "How Experimaestro compares with Hydra and submitit, Snakemake, MLflow, Weights & Biases, DVC, Ray Tune, exca and Sacred, and when to use each."
---

# Comparison with other tools

Experimaestro is a Python experiment manager: experiments are written as typed
Python configurations and tasks, and it runs the tasks in the order of their
dependencies, locally or on a Slurm cluster, without running twice a task with
the same parameters.

Many tools cover a part of this, and some are a better choice for other needs.
This page says which, and when tools can be combined. It was last reviewed in
December 2026; [tell us](https://github.com/experimaestro/experimaestro-python/issues)
if something is wrong or outdated.

## In short

| You mostly want to… | Consider |
|---------------------|----------|
| Run many dependent tasks (data → training → evaluation) with typed parameters, on Slurm, reusing what is already computed | Experimaestro |
| Configure one application from YAML files and the command line | [Hydra](#hydra-and-submitit) |
| Send a Python function to Slurm | [submitit](#hydra-and-submitit) |
| Build a pipeline around files and command-line tools | [Snakemake](#snakemake) |
| Log and compare metrics in a dashboard, possibly with a team | [MLflow or Weights & Biases](#mlflow-and-weights-biases) |
| Version data and models along with a Git repository | [DVC](#dvc) |
| Search hyperparameters with an optimisation algorithm | [Ray Tune](#ray-tune) |
| Cache the methods of Pydantic models | [exca](#exca) |

## Hydra and submitit

[Hydra](https://hydra.cc) composes the configuration of an application from
YAML files and command-line overrides, optionally typed with dataclasses
(structured configs). [submitit](https://github.com/facebookincubator/submitit)
submits Python functions to Slurm, and Hydra's
[submitit launcher](https://hydra.cc/docs/plugins/submitit_launcher/) uses it
to run a sweep (`--multirun`) as Slurm jobs.

The unit of Hydra is one run of an application. In Experimaestro it is a
*task*, and an experiment is a graph of tasks: an evaluation takes the training
task as a parameter, and starts when the training is done. Each task has an
[identifier](./experiments/config.md) computed from its parameters, so two
experiments needing the same training share it.

- **Use Hydra (with submitit)** if each run is independent, if you want to
  change any value from the command line, or if your project already has Hydra
  configurations.
- **Use Experimaestro** if the runs have several steps, share some of them, or
  if you have written code to skip what was already computed.

## Snakemake

[Snakemake](https://snakemake.readthedocs.io) describes a workflow as rules
producing output files from input files, and runs them locally, on a cluster
([Slurm included](https://snakemake.github.io/snakemake-plugin-catalog/plugins/executor/slurm.html))
or in the cloud. It can also deploy the software required by each rule.

In Snakemake, dependencies follow from file names, and the values that vary are
often part of the paths. In Experimaestro, dependencies follow from the Python
objects given as parameters, and the folder of each task is chosen for you:
this suits parameters that are numerous or nested, such as the description of
a neural model.

- **Use Snakemake** if your steps are mostly command-line tools or scripts in
  several languages that read and write files, or to rely on the workflows
  shared by its community.
- **Use Experimaestro** if your steps are Python code with structured
  parameters.

## MLflow and Weights & Biases

[MLflow Tracking](https://mlflow.org/docs/latest/ml/tracking/) and
[Weights & Biases](https://wandb.ai) are *trackers*: your code logs parameters,
metrics and files, which you then compare in a dashboard. Weights & Biases
also has [sweeps](https://docs.wandb.ai/guides/sweeps/), which search
hyperparameters with agents you start on your machines.

Experimaestro works upstream: it decides what must run, and runs it. Its
[interfaces](./interfaces.md) show the jobs and their state, not learning
curves. The two are complementary:

- **Use a tracker alone** if launching the runs is not a problem, and comparing
  them is.
- **Use both** to have the runs launched by Experimaestro and the curves in
  a dashboard: log from the tasks as usual, or use
  [xpm-mlboard](./announcements/08-xpm-mlboard.md), which provides TensorBoard
  as a service of the experiment and exports the runs to Weights & Biases.

## DVC

[DVC](https://dvc.org) versions data and models next to a Git repository, and
runs [pipelines](https://doc.dvc.org/user-guide/experiment-management/running-experiments)
whose stages (commands, dependencies and outputs) are declared in `dvc.yaml`.
It only runs again the stages whose dependencies changed, including the code
files declared as dependencies.

Experimaestro does not version data nor code: a task is identified by its
parameters, not by the content of its source files.

- **Use DVC** if the history of the data and models matters most, and if each
  experiment is a variant of one pipeline.
- **Use Experimaestro** if an experiment builds many tasks from Python code,
  e.g. several models compared on several datasets, to be run on Slurm.

## Ray Tune

[Ray Tune](https://docs.ray.io/en/latest/tune/index.html) searches
hyperparameters, with algorithms that choose the next values to try or stop
the bad runs early (ASHA, population-based training, Bayesian optimisation
through other libraries). It runs in a Ray cluster, which can be
[started inside a Slurm job](https://docs.ray.io/en/latest/cluster/vms/user-guides/community/slurm.html).

Experimaestro has no such algorithm: you declare the values to compare, with
[plans](./experiments/plans.md) (alpha) or
[grid search](./experiments/grid_search.md), and each task is a separate job.

- **Use Ray Tune** to find the best values of a large search space.
- **Use Experimaestro** to compare chosen conditions (models, ablations,
  seeds, datasets) and keep each result. A search can also be one task of an
  experiment.

## exca

[exca](https://github.com/facebookresearch/exca) is one of the closest
relatives: it also combines configuration, caching and execution on a cluster.
It decorates methods of [Pydantic](https://docs.pydantic.dev) models to cache
their results and to submit them with submitit.

- **Use exca** to add caching and Slurm execution to existing Pydantic models,
  with few changes.
- **Use Experimaestro** for explicit graphs of tasks, with an experiment
  you can follow as a whole: terminal and web
  [interfaces](./interfaces.md), tags, and the history of the runs.

## Sacred, Comet, Sumatra and FGLab

- [Sacred](https://github.com/IDSIA/sacred) configures, logs and reproduces the
  runs of a Python script; it does not schedule graphs of tasks.
- [Comet](https://www.comet.com) is a commercial tracker: see
  [MLflow and Weights & Biases](#mlflow-and-weights-biases).
- [Sumatra](https://github.com/open-research/sumatra) is an electronic lab
  notebook recording the runs of simulations and analyses.
- [FGLab](https://github.com/Kaixhin/FGLab) is a dashboard launching runs from
  parameter files; its repository has not changed since 2018.

## Slurm and OAR

[Slurm](https://slurm.schedmd.com) and [OAR](https://oar.imag.fr) allocate the
resources of a cluster; Experimaestro decides which jobs an experiment needs.
It [submits its tasks to Slurm](./launchers/index.md#slurm) and follows them;
there is no launcher for OAR.

## What Experimaestro does not do

- **Automatic hyperparameter optimisation**: see [Ray Tune](#ray-tune).
- **Data versioning**: see [DVC](#dvc). Datasets can be described and
  downloaded with its companion
  [datamaestro](https://github.com/experimaestro/datamaestro).
- **Detecting code changes**: changing the code of a task does not run it
  again.
- **Cloud or SSH execution**: tasks run on the machine running the
  experiment, or through Slurm.
