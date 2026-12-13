
<div align="center">

<img src="docs/source/img/icon-adaptive.svg" alt="Experimaestro" width="400" align="center" hspace="15" vspace="8"/>

---

[![PyPI version](https://badge.fury.io/py/experimaestro.svg)](https://badge.fury.io/py/experimaestro)
[![RTD](https://app.readthedocs.org/projects/experimaestro-python/badge/?version=stable)](https://experimaestro-python.readthedocs.io/en/stable/)
</div>


**Experimaestro** is a Python experiment manager for machine learning and other computational research. You describe experiments as typed Python configurations and tasks; it runs them in the order of their dependencies, on your machine or on a **Slurm** cluster, and never computes the same result twice.

Use it to compare models, hyperparameters, ablations or datasets when an experiment has several steps (prepare, train, evaluate) and many variants. Unlike job schedulers, it focuses on the **experimental logic**: how configurations relate to each other and how results are organized. See how it [compares with Hydra, Snakemake, MLflow, DVC and others](https://experimaestro-python.readthedocs.io/en/latest/comparison.html).


### Why Experimaestro?

- **🧩 Configuration-as-Code:** Define your experiments using strongly-typed Python objects. Forget about fragile JSON/YAML files; benefit from IDE autocompletion, type checking, and recursive parameter management.
- **🛡️ Deduplication & Reproducibility:** Every task is assigned a unique identifier based on its parameters. If you try to run the same experiment twice, Experimaestro knows—ensuring you never waste compute time on results you already have.
- **📁 Organized by Design:** Results are automatically cached in a predictable directory structure derived from task identifiers. No more "results_v2_final_fixed.pt"—your file system stays as clean as your code.
- **🏗️ Built-in Scalability:** Seamlessly transition from local testing to high-performance clusters: **Launchers** (Direct, Slurm) run the same experimental code on your machine or on a cluster, and remote workspaces let you follow a cluster's experiments from your laptop over SSH.
- **📺 Real-time Monitoring:** Track running and completed experiments as they progress, from a textual (terminal) UI or a web UI.
- **🌱 [Carbon Footprint](https://experimaestro-python.readthedocs.io/en/stable/experiments/carbon.html):** Track the **energy and CO₂ of your jobs**, and add them up for a whole project or group of experiments, with per-experiment and per-task details.

## Documentation

The full documentation is at [experimaestro-python.readthedocs.io](https://experimaestro-python.readthedocs.io):

- [Installation](https://experimaestro-python.readthedocs.io/en/stable/installation.html) — requirements, optional extras, and installing on a cluster.
- [Tutorial](https://experimaestro-python.readthedocs.io/en/stable/tutorial.html) — the main concepts on a small example that runs in seconds (fitting a line); the [experimaestro-demo](https://github.com/experimaestro/experimaestro-demo) repository applies them to a CNN trained on MNIST.
- [Configurations](https://experimaestro-python.readthedocs.io/en/stable/experiments/config.html) & [Tasks](https://experimaestro-python.readthedocs.io/en/stable/experiments/task.html) — define parameters, dependencies and execution logic.
- [Launchers](https://experimaestro-python.readthedocs.io/en/stable/launchers/index.html) & [Connectors](https://experimaestro-python.readthedocs.io/en/stable/connectors/index.html) — control where and how your code runs.
- [Comparison with other tools](https://experimaestro-python.readthedocs.io/en/latest/comparison.html) — Hydra and submitit, Snakemake, MLflow, Weights & Biases, DVC, Ray Tune, exca: when to use which.

# Screenshots

## Textual interface (new in v2)

<figure>
  <img src="docs/source/img/tui-experiments.png" alt="Experiments screen">
  <figcaption>Experiments overview: monitor (local or SSH) running and completed experiments</figcaption>
</figure>

<figure>
  <img src="docs/source/img/tui-jobs.png" alt="Jobs screen">
  <figcaption>Jobs view: track job status, progress, and dependencies</figcaption>
</figure>

<figure>
  <img src="docs/source/img/tui-job-details.png" alt="Job details screen">
  <figcaption>Job details: inspect individual job parameters and output</figcaption>
</figure>

<figure>
  <img src="docs/source/img/tui-logs.png" alt="Logs screen">
  <figcaption>Logs view: real-time log streaming for running tasks</figcaption>
</figure>

<figure>
  <img src="docs/source/img/tui-services.png" alt="Services screen">
  <figcaption>Services view: monitor background services and their status</figcaption>
</figure>

## Web interface

<figure>
  <img src="docs/source/img/webui-tasks.png" alt="Web UI tasks screen">
  <figcaption>Tasks view: filter, sort and monitor jobs by status, tags, duration and CO₂, with live progress and per-job logs/actions</figcaption>
</figure>

# Install

## With pip

You can then install the package using `pip install experimaestro`

## Develop

Checkout the git directory, then

```
pip install -e .
```

Contributors must install the pre-commit hooks (`pre-commit install`) — see
[CONTRIBUTING.md](CONTRIBUTING.md) for the development guidelines.

# Coding assistant skill

Experimaestro ships an [agent skill](https://www.anthropic.com/news/skills) that
teaches LLM coding assistants (Claude Code, Cursor, …) the framework's
conventions and best practices. Install it with:

```bash
# Default: ~/.agents/skills/ (cross-client open standard)
experimaestro tools install-skill

# Install for a specific tool
experimaestro tools install-skill claude     # ~/.claude/skills/
experimaestro tools install-skill cursor     # ~/.cursor/skills/

# Install to several targets at once
experimaestro tools install-skill agents claude

# List available targets and what is already installed
experimaestro tools install-skill --list
```

# Example

This very simple example shows how to submit two tasks that concatenate two strings.
Under the curtain,

- A directory is created for each task (in `workdir/jobs/helloworld.add/HASHID`)
  based on a unique ID computed from the parameters
- Two processes for `Say` are launched (there are no dependencies, so they will be run in parallel)
- A tag `y` is created for the main task

<!-- SNIPPET: MAIN ARGS[%WORKDIR% --sleeptime=0.0001] -->

```python
# --- Task and types definitions

import logging

logging.basicConfig(level=logging.DEBUG)
from pathlib import Path
from experimaestro import Task, Param, experiment, progress
import click
import time
import os
from typing import List

# --- Just to be able to monitor the tasks


def slowdown(sleeptime: int, N: int):
    logging.info("Sleeping %ds after each step", sleeptime)
    for i in range(N):
        time.sleep(sleeptime)
        progress((i + 1) / N)


# --- Define the tasks


class Say(Task):
    word: Param[str]
    sleeptime: Param[float]

    def execute(self):
        slowdown(self.sleeptime, len(self.word))
        print(
            self.word.upper(),
        )


class Concat(Task):
    strings: Param[List[Say]]
    sleeptime: Param[float]

    def execute(self):
        says = []
        slowdown(self.sleeptime, len(self.strings))
        for string in self.strings:
            with open(string.__xpm_stdout__) as fp:
                says.append(fp.read().strip())
        print(" ".join(says))


# --- Defines the experiment


@click.option("--sleeptime", type=float, default=2, help="Sleep time")
@click.argument("workdir", type=Path)
@click.command()
def cli(workdir, sleeptime):
    """Runs an experiment"""
    # Sets the working directory and the name of the xp
    with experiment(workdir, "helloworld") as xp:
        # Submit the tasks
        hello = Say.C(word="hello", sleeptime=sleeptime).submit()
        world = Say.C(word="world", sleeptime=sleeptime).submit()

        # Concat will depend on the two first tasks
        Concat.C(strings=[hello, world], sleeptime=sleeptime).tag("y", 1).submit()


if __name__ == "__main__":
    cli()
```

which can be launched with `python test.py /tmp/helloworld-workdir`, and
followed with `experimaestro --workdir /tmp/helloworld-workdir monitor --web`

# Ecosystem

A number of libraries and tools are built around experimaestro:

**Datasets** — [datamaestro](https://github.com/experimaestro/datamaestro), a companion dataset manager, with plugins [datamaestro_text](https://github.com/experimaestro/datamaestro_text), [datamaestro_image](https://github.com/experimaestro/datamaestro_image), [datamaestro_ml](https://github.com/experimaestro/datamaestro_ml) and [datamaestro_ir](https://github.com/xpmir/datamaestro_ir).

**Domain libraries**
- [xpm-torch](https://github.com/experimaestro/xpm-torch) — building blocks for PyTorch-based experiments.
- [experimaestro-ir (xpmir)](https://github.com/experimaestro/experimaestro-ir) — information-retrieval tasks and configurations (built on xpm-torch). Specific experiments are their own projects in the [xpmir organisation](https://github.com/xpmir), e.g. [splade](https://github.com/xpmir/splade), [cosplade](https://github.com/xpmir/cosplade), [cross-encoders](https://github.com/xpmir/cross-encoders) and [mice](https://github.com/xpmir/mice).

**Tools & services** — [xpm-mlboard](https://github.com/experimaestro/xpm-mlboard), lightweight services to monitor ML learning curves (TensorBoard, …).

**Starting points** — [experiment-template](https://github.com/experimaestro/experiment-template) (minimal skeleton) and [experimaestro-demo](https://github.com/experimaestro/experimaestro-demo) (fuller MNIST example, also the [tutorial](https://experimaestro-python.readthedocs.io/en/stable/tutorial.html)).

See the [Experimaestro projects guide](https://experimaestro-python.readthedocs.io/en/stable/experiments/projects.html) for how to structure your own project.

## License

Experimaestro is distributed under the GNU Lesser General Public License,
version 3 or later ([LICENSE](LICENSE), which completes the GPL in
[COPYING](COPYING)). Versions up to 3.1.2 were released under the GPL 3.0.
