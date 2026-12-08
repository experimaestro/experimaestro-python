# Experimaestro

```{image} ./img/icon-adaptive.svg
:alt: Experimaestro
:width: 120px
:align: left
```

Documentation for {{ version_badge }}

**Experimaestro** is a Python framework designed for researchers and engineers who need to manage complex, large-scale experimental workflows without losing track of reproducibility.

Unlike traditional schedulers, Experimaestro focuses on the **experimental logic**: how configurations relate to each other and how results are organized.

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

- 🏗️ **Built-in Scalability** Seamlessly transition from local testing to high-performance clusters. Use **Connectors** (Local, SSH) and **Launchers** (Direct, Slurm) to run the same experimental code across different environments.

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

Experimaestro differentiates itself from traditional job scheduling software
like [OAR](https://oar.imag.fr) and [Slurm](https://slurm.schedmd.com), which
focus more on resource allocation than on managing experimental workflows. It
also stands apart from other experiment management tools like
[Comet](https://www.comet.ml), [Sacred](https://github.com/IDSIA/sacred),
[FGLab](https://github.com/Kaixhin/FGLab), and
[Sumatra](http://neuralensemble.org/sumatra/). For instance, Comet emphasizes
collaboration and note-taking for machine learning experiments but is not
open-source and focuses on single-shot experiments. Sumatra and FGLab, based on
parameter files, offer less flexibility. Sacred, though open-source and allowing
for pre-processing steps, doesn't support the construction of complex
experimental plans like Experimaestro.

A closer relative is [exca](https://github.com/facebookresearch/exca)
("execute and cache seamlessly in python"), which—like Experimaestro—combines
configuration, caching, and cluster execution. exca decorates
[Pydantic](https://docs.pydantic.dev) model methods with `@infra.apply` to cache
their results and submit jobs through [submitit](https://github.com/facebookincubator/submitit).
Experimaestro goes further: it computes a unique identifier from the *full*
configuration for automatic deduplication and reuse across runs, composes tasks
into explicit dependency graphs and experimental plans, and abstracts execution
through pluggable launchers (direct, Slurm) and connectors (local, SSH) with
built-in monitoring.

Experimaestro's distinct features include:

1. **Comprehensive Task Composition**: It allows for the composition of types
   and tasks within an experimental plan.
2. **Parameter Monitoring**: Offers a clear method to monitor experimental
   parameters using tags.
3. **Automated Output Organization**: Efficiently manages task outputs in the
   file system, simplifying result storage.
4. **Imperative Experiment Definition**: Unlike other tools that define
   experiments declaratively, Experimaestro adopts an imperative approach,
   enhancing flexibility in complex experimental planning.

```{toctree}
---
maxdepth: 1
caption: "Get started"
---
installation
tutorial
concepts
guide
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
caption: "Run experiments"
---
experiments
experiments/plan
experiments/cli-runner
experiments/grid_search
experiments/plans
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
