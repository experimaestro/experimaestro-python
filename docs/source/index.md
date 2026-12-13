---
myst:
  html_meta:
    description: "Experimaestro is a Python experiment manager for machine learning research: typed configurations, task dependencies, caching, Slurm job submission and monitoring."
---

# Experimaestro

```{image} ./img/icon-adaptive.svg
:alt: Experimaestro
:width: 120px
:align: left
```

Documentation for {{ version_badge }}

**Experimaestro** is a Python experiment manager for machine learning and other computational research. You describe experiments as typed Python configurations and tasks; it runs them in the order of their dependencies, on your machine or on a **Slurm** cluster, and never computes the same result twice.

Use it to compare models, hyperparameters, ablations or datasets when an experiment has several steps (prepare, train, evaluate) and many variants. Unlike job schedulers, it focuses on the **experimental logic**: how configurations relate to each other and how results are organized.

![Experimaestro TUI](./img/tui-jobs.png)

![Experimaestro web UI](./img/webui-tasks.png)

## At a glance

```python
from pathlib import Path
from experimaestro import Task, Param, Meta, PathGenerator, field, experiment, tag


class Learn(Task):
    lr: Param[float]
    epochs: Param[int] = field(default=100, ignore_default=True)
    model_path: Meta[Path] = field(default_factory=PathGenerator("model.pt"))

    def execute(self): ...  # train, then save to self.model_path


with experiment("/path/to/workspace", "my-experiment") as xp:
    for lr in [1e-3, 1e-2]:
        Learn.C(lr=tag(lr)).submit()  # runs once per set of parameters
```

Each task runs in its own folder, named after a hash of its parameters: run
the experiment again and the finished tasks are reused, change a parameter and
only what depends on it runs.

## Why Experimaestro?

Experimaestro solves common pain points in research workflows by providing:

- **🧩 Configuration-as-Code:** Define your experiments using strongly-typed Python objects. Forget about fragile JSON/YAML files; benefit from IDE autocompletion, type checking, and recursive parameter management.

- 🛡️ **Deduplication & Reproducibility**: Every task is assigned a unique identifier based on its parameters. If you try to run the same experiment twice, Experimaestro knows—ensuring you never waste compute time on results you already have.

- 📁 **Organized by Design** Results are automatically cached in a predictable directory structure derived from task identifiers. No more "results_v2_final_fixed.pt"—your file system stays as clean as your code.

- 🏗️ **Built-in Scalability** Seamlessly transition from local testing to high-performance clusters: **Launchers** (Direct, Slurm) run the same experimental code on your machine or on a cluster, and remote workspaces let you follow a cluster's experiments from your laptop over SSH.

- 📺 **Real-time Monitoring** Track running and completed experiments as they progress, from a textual (terminal) UI or a web UI.

- 🌱 **[Carbon Footprint](./experiments/carbon.md)** Track the **energy and CO₂ of your jobs**, and add them up for a whole project or group of experiments, with per-experiment and per-task details.

## Where to start

- **New here?** [Install experimaestro](./installation.md), then follow the
  [Tutorial](./tutorial.md): it introduces configurations, tasks,
  experimental plans, launchers and monitoring on a small example.
- **Looking for something specific?** The [Guide to the documentation](./guide.md)
  says which page answers which question, and [Concepts](./concepts.md)
  defines the vocabulary.
- **Something does not work?** See [Troubleshooting](./troubleshooting.md)
  and the [FAQ](./faq.md).

## Difference with Other Projects

Experimaestro builds graphs of tasks from typed Python configurations, reuses
what was already computed, and runs the rest locally or on Slurm. Configuration
tools (Hydra), trackers (MLflow, Weights & Biases), file-based workflows
(Snakemake, DVC) and hyperparameter search (Ray Tune) solve related problems:
[Comparison with other tools](./comparison.md) says when to use which, and how
to combine them.

```{toctree}
---
maxdepth: 1
caption: "Get started"
---
installation
tutorial
concepts
guide
comparison
```

```{toctree}
---
maxdepth: 1
caption: "Define tasks"
---
experiments/config
experiments/task
experiments/config-advanced
experiments/prepare
serialization
documenting
```

```{toctree}
---
maxdepth: 1
caption: "Define plans"
---
experiments/plans
experiments/plans/writing
experiments/plans/specifications
experiments/plans/scopes
experiments/plans/definitions
experiments/plans/tuning
experiments/plans/yaml
experiments/grid_search
```

```{toctree}
---
maxdepth: 1
caption: "Run experiments"
---
experiments
experiments/plan
experiments/cli-runner
experiments/projects
settings
launchers/index
experiments/tokens
connectors/index
```

```{toctree}
---
maxdepth: 1
caption: "Monitor and analyse"
---
interfaces
experiments/analysis
experiments/actions
services
experiments/carbon
```

```{toctree}
---
maxdepth: 1
caption: "Help and how-to"
---
troubleshooting
faq
jupyter
utilities
```

```{toctree}
---
maxdepth: 1
caption: "Reference"
---
api/index
cli
experiments/workspace
stability
changelog
announcements/index
```

```{toctree}
---
maxdepth: 1
caption: "Development"
---
development/contributing
development/experiment
development/filesystem-protocol
development/api
```

:::{note}
Experimaestro and datamaestro are described in the following paper

Benjamin Piwowarski. 2020.
[Experimaestro and Datamaestro: Experiment and Dataset Managers (for IR).](https://doi.org/10.1145/3397271.3401410)
*In Proceedings of the 43rd International ACM SIGIR*
:::
