---
title: "Running on clusters: SLURM pilots, Python environments, offline data"
category: announcements
---

On a SLURM cluster, the time lost is often not in the jobs: it is in the queue
when you submit 300 ten-minute evaluations, on a GPU node where your PyTorch
build has no kernels, or on a compute node that cannot download the dataset.
Several features added since 2.0 address these cases.

## Pilot allocations (beta, 2.9)

With the `pilot` option, a SLURM launcher submits *pilot* jobs that each hold
an allocation and run the queued jobs one after another, instead of one SLURM
job per task:

```python
from experimaestro.launchers.slurm import PilotOptions, SlurmLauncher, SlurmOptions

launcher = SlurmLauncher(
    options=SlurmOptions(partition="gpu", gpus_per_node=1, time="1:00:00"),
    pilot=PilotOptions(time="20:00:00", idle_timeout=600, max_pilots=4),
)
```

- A pilot only takes a job that fits in its remaining time, and stops it at the
  job's own time limit (a `ResumableTask` is then retried, and
  `remaining_time()` accounts for it).
- Pilots are shared by all the experiments of a workspace that use the same
  options, and stop shortly after the experiments end.
- The job details show the pilot and node running a job;
  `experimaestro workspace pilots` lists the pilots and the waiting jobs, and
  `--stop` asks them to stop taking jobs.
- The workspace must be on a file system shared with the compute nodes.

This is **beta**: the options and the files written in `pilots/` may still
change.

## The Python environment chosen on the node (2.11)

When the nodes of a cluster differ (GPU generations, x86 and ARM), a single
environment may not run everywhere. The environment running the experiment can
list others in an `experimaestro-envs.json` file, each with a shell test run on
the node; the job uses the first that succeeds:

```json
{"environments": [
  {"python": "/home/user/project/.venv-arm/bin/python",
   "when": "[ \"$(uname -m)\" = aarch64 ]"}
]}
```

`experimaestro tools environments --check` shows which interpreter a job would
use on the current node. [xpm-torch](https://xpm-torch.readthedocs.io/en/stable/cuda.html)
generates this file with one environment per CUDA build of PyTorch.

## Knowing why a SLURM job did not run

A job rejected or stopped by SLURM now says so: the job details show the reason
given by SLURM (a pending reason such as `PartitionTimeLimit`, or the time
limit), and a job killed at its time limit is reported as a timeout, so that a
resumable task is retried (2.0.4, failure details in 2.8).

To start with a cluster, `experimaestro launchers slurm generate` (2.8) reads
its partitions and writes a `launchers.py` file, so that tasks only declare
their requirements (e.g. `"duration=4h & cuda(mem=24G)"`).

## Preparing data for offline clusters (2.5, as a job in 2.7)

A `Prepare` configuration declares a step to run before the tasks that use it,
such as downloading a dataset:

```python
from experimaestro import Param, Prepare


class DatasetPrep(Prepare):
    name: Param[str]

    def is_prepared(self) -> bool:
        return cache_path_for(self.name).exists()

    def prepare(self) -> None:
        download(self.name)
```

It runs in the experiment process, once per identifier, before the tasks that
reference it. On a cluster whose nodes have no internet access, run the
preparations alone from the login node, then the experiment:

```bash
experimaestro run --run-mode prepare my_experiment.yaml
experimaestro run my_experiment.yaml
```

A heavy preparation can also run as a job on a compute node
(`DatasetPrep.C(name="...").submit(launcher=...)`), without changing the
identifiers of the tasks using it.

## Documentation

- [SLURM launcher](https://experimaestro-python.readthedocs.io/en/stable/launchers/index.html#slurm):
  [pilot allocations](https://experimaestro-python.readthedocs.io/en/stable/launchers/index.html#pilot-allocations-beta),
  [Python environments](https://experimaestro-python.readthedocs.io/en/stable/launchers/index.html#python-environments-chosen-on-the-node),
  [launcher file](https://experimaestro-python.readthedocs.io/en/stable/launchers/index.html#launcher-file)
- [Prepare configurations](https://experimaestro-python.readthedocs.io/en/stable/experiments/prepare.html)
- [Failure details](https://experimaestro-python.readthedocs.io/en/stable/interfaces.html#failure-details)
