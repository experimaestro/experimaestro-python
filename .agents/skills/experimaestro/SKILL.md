---
name: experimaestro
description: Experimaestro experiment manager best practices and conventions. Use when working with experimaestro tasks, configurations, experiments, plans (parameter sweeps), launchers, or SLURM job scheduling. Helps write correct Config/Task classes, set up experiments, configure launchers, and follow framework patterns.
---

# Experimaestro

Official experimaestro skill for writing experiment code with best practices and correct patterns.

Experimaestro is a Python experiment manager and workflow orchestrator. It manages task automation, dependencies, resource allocation, and reproducibility through a type system based on `Config` and `Task` classes.

**Documentation**: https://experimaestro-python.readthedocs.io

This skill describes experimaestro 3.x (check with `experimaestro version`).
Features marked *alpha* or *beta* may still change.

## Python 3.11+ Syntax

Always use modern Python syntax:

- `dict[str, int]`, `list[Path]`, `tuple[int, ...]` instead of `Dict`, `List`, `Tuple`
- `X | Y` instead of `Union[X, Y]`; `X | None` instead of `Optional[X]`

## Defining Configurations

Configurations inherit from `Config` and use `Param[T]` for parameters:

```python
from experimaestro import Config, Param, field


class MyModel(Config):
    """A model configuration.

    Attributes:
        hidden_size: Size of hidden layers
        num_layers: Number of transformer layers
    """

    hidden_size: Param[int]
    num_layers: Param[int] = field(default=6, ignore_default=True)
```

### Supported types

- Primitives: `str`, `int`, `float`, `bool`, `Path`
- Collections: `list[T]`, `set[T]`, `dict[U, V]`
- Enumerations: `enum.Enum` subclasses
- Other `Config` subclasses (nested configurations)

### Parameter defaults with `field()`

Always use `field()` for defaults:

```python
from experimaestro import Config, Param, field


class MyConfig(Config):
    # Default always included in identifier computation
    x: Param[int] = field(default=1)

    # Default ignored in identifier when value == default
    # Use this when adding new parameters to existing configs
    y: Param[int] = field(default=1, ignore_default=True)

    # Factory default
    z: Param[SomeConfig] = field(default_factory=SomeConfig.C)
```

**When to use which:**

| Syntax | Identifier includes default? | Use case |
|--------|------------------------------|----------|
| `field(default=X)` | Yes | Default is part of the task signature |
| `field(default=X, ignore_default=True)` | No (when value==X) | Adding new params without breaking old identifiers |

Bare defaults (`x: Param[int] = 1`) and `field(ignore_default=<value>)` are
**errors** since 3.0. Rewrite them (identifiers are kept) with
`experimaestro tools refactor default-values PATH --perform`.

### Metadata (not part of identifier)

Use `Meta[T]` for parameters ignored during identifier computation (`Option`
was removed in 3.0). Parameters of type `Path` are ignored too:

```python
from experimaestro import Config, Meta


class MyConfig(Config):
    name: Meta[str]  # Not included in identifier
```

### Path generators

For output paths relative to the task directory:

```python
from experimaestro import Task, Meta, PathGenerator, field
from pathlib import Path


class MyTask(Task):
    output: Meta[Path] = field(default_factory=PathGenerator("output.txt"))
```

### Constants

Use `Constant[T]` for values that signal behavior changes:

```python
from experimaestro import Config, Constant


class MyConfig(Config):
    version: Constant[str] = "2.1"
```

### Sets

Sets are supported. Order does not matter for identifiers.

For `Config` objects in sets, elements must be sealed first:

```python
from experimaestro import Config, Param, sealed_set


class Model(Config):
    lr: Param[float]


class Ensemble(Config):
    models: Param[set[Model]]


m1 = Model.C(lr=0.01)
m2 = Model.C(lr=0.02)
ensemble = Ensemble.C(models=sealed_set(m1, m2))
```

### Composition operator (`@`)

The `@` operator composes configurations when the target parameter type is unambiguous:

```python
class Inner(Config):
    x: Param[int]


class Outer(Config):
    inner: Param[Inner]


# These are equivalent:
outer1 = Outer.C(inner=Inner.C(x=42))
outer2 = Outer.C() @ Inner.C(x=42)
```

### Validation

Use `__validate__` for parameter validation before submission:

```python
class ModelLearn(Config):
    batch_size: Param[int] = field(default=100, ignore_default=True)
    micro_batch_size: Param[int] = field(default=100, ignore_default=True)

    def __validate__(self):
        assert self.batch_size % self.micro_batch_size == 0
```

### Object lifecycle

During task execution:
1. `__init__()` is called
2. Attributes are set
3. `__post_init__()` is called (if defined)
4. Pre-tasks run (if any)

Use `@initializer` for one-time deferred initialization.

## Defining Tasks

Tasks inherit from `Task` and implement `execute()`:

```python
from experimaestro import Task, Param, Meta, PathGenerator, field
from pathlib import Path


class ModelLearn(Task):
    """Train a model.

    Attributes:
        epochs: Number of training epochs
        model: The model to train
    """

    epochs: Param[int] = field(default=100, ignore_default=True)
    model: Param[Model]
    parameters: Meta[Path] = field(default_factory=PathGenerator("parameters.pth"))

    def execute(self):
        # Task implementation
        # self.__taskdir__ is the task directory
        # self.__tags__ contains tags as a dictionary
        for epoch in range(self.epochs):
            train_one_epoch(self.model)
        save(self.parameters)
```

### Task outputs with `__submit__`

Override `__submit__` to customize task outputs and register actions.
The `add_action` callable registers actions with the experiment.
Use `**kwargs` to ensure forward compatibility:

```python
class RandomFold(Task):
    dataset: Param[Dataset]
    topics: Param[Path] = field(default_factory=PathGenerator("topics.tsv"))

    def __submit__(self, dep, add_action, **kwargs) -> Dataset:
        return dep(
            Dataset.C(
                topics=dep(Topics.C(path=self.topics)),
                documents=self.dataset.documents,  # No dep() = no dependency
            )
        )
```

Legacy `task_outputs(self, dep)` still works for backward compatibility.

### Task dependencies

Tasks automatically resolve dependencies:

```python
task1 = Task1.C(...).submit()
task2 = Task2.C(...).submit()
task3 = Task3.C(inputs=[task1, task2]).submit()  # Waits for task1 and task2
```

Since paths are not part of identifiers, never pass the output `Path` of a task
to another one: the second task would have the same identifier whatever the
first one is. Pass the task itself, or a `Config` wrapping the path and marked
with `dep(...)` in `__submit__`.

### Initialization tasks

A `LightweightTask` runs within the process of another task, before its
`execute()`; typically, to load the learned state of a model:

```python
from experimaestro import LightweightTask, Meta, Param, PathGenerator, Task, field
from pathlib import Path


class ModelLoader(LightweightTask):
    model: Param[Model]
    path: Meta[Path]

    def execute(self):
        self.model.load(self.path)


class Learn(Task):
    model: Param[Model]
    path: Meta[Path] = field(default_factory=PathGenerator("model.pth"))

    def __submit__(self, dep, add_action, **kwargs) -> ModelLoader:
        return dep(ModelLoader.C(model=self.model, path=self.path))

    def execute(self): ...


loader = Learn.C(model=model).submit()
Evaluate.C(model=model).submit(init_tasks=[loader])
```

### Tags

Tags mark the values that vary in an experiment; they do not change identifiers:

```python
from experimaestro import tag, tagspath

task = Learn.C(model=model, lr=tag(1e-3))
task.tags()  # {"lr": 0.001}, plus the tags of the nested configurations
tagspath(task)  # Path-friendly name built from the tags
```

### Getting a task's identifier

Every `Config`/`Task` has a unique identifier computed from its parameters.
Use `__identifier__()` to retrieve it:

```python
task = MyTask.C(x=1, y="a")

ident = task.__identifier__()  # Identifier object
hexid = ident.all.hex()  # hex hash that names the job directory
str(ident)  # same hex string

# Task class id (the __xpmid__ / type name)
type_id = str(task.__xpmtype__.identifier)
```

The job directory is `workdir/jobs/<type_id>/<hexid>/`. The identifier reflects
the current parameter values; it is frozen once the config is sealed (at submit
time), so changing a parameter afterwards is not allowed.

## Resumable Tasks

For long-running tasks that may timeout (e.g., SLURM walltime), and for any task
reusing the files of a previous run: since 3.0, the directory of a task that is
not a `ResumableTask` is **emptied** before it runs again.

```python
from experimaestro import (
    ResumableTask,
    GracefulTimeout,
    Param,
    Meta,
    PathGenerator,
    field,
)
from pathlib import Path


class LongTraining(ResumableTask):
    epochs: Param[int] = field(default=1000, ignore_default=True)
    checkpoint: Meta[Path] = field(default_factory=PathGenerator("checkpoint.pth"))

    def execute(self):
        start_epoch = 0
        if self.checkpoint.exists():
            start_epoch = load_checkpoint(self.checkpoint)

        for epoch in range(start_epoch, self.epochs):
            remaining = self.remaining_time()
            if remaining is not None and remaining < 300:
                save_checkpoint(self.checkpoint, epoch)
                raise GracefulTimeout("Not enough time for another epoch")

            train_one_epoch()
            save_checkpoint(self.checkpoint, epoch)
```

Key points:

- `remaining_time()` returns seconds remaining (SLURM) or `None` (local)
- Raise `GracefulTimeout` to stop cleanly and trigger retry
- Only timeout failures trigger retries (not other errors)
- Configure retries: `task.submit(max_retries=10)` or globally in settings

### Graceful termination (SIGTERM/SIGINT)

Catch `TaskCancelled` for custom cleanup:

```python
from experimaestro import Task, TaskCancelled


class MyTask(Task):
    def execute(self):
        try:
            do_work()
        except TaskCancelled:
            save_partial_state()
            raise  # Always re-raise
```

## Running Experiments

| Use | For |
|-----|-----|
| A plan (Python file, *alpha*) | Several runs: sweeps, ablations, seeds (recommended) |
| A YAML file | A single configuration |
| `with experiment(...)` | Scripts and notebooks that do not use the CLI |

### Plans (alpha)

The specification and the code that runs it:

```python
# myproject/experiment.py
from experimaestro import tag
from experimaestro.experiments import ExperimentSpecification, specification
from experimaestro.experiments.plan import Plan, fields


@specification
class Training(ExperimentSpecification):
    hidden_size: int = 128
    lr: float = 1e-3
    seed: int = 0


p = fields(Training)  # typed paths, checked at import


def run(helper, plan: Plan[Training]):
    """Trains models

    The docstring gives the default title and description.
    """
    # One sub-scope per distinct value; what is built here is shared
    for sized in plan.each(p.hidden_size):
        model = Model.C(hidden_size=tag(sized.spec.hidden_size))
        # each() without argument: one sub-scope per run
        for training in sized.each():
            spec = training.spec
            Learn.C(model=model, lr=tag(spec.lr), seed=tag(spec.seed)).submit()
```

One file per experiment (its id is the file name):

```python
# myproject/xps/lrs.py
from experimaestro.experiments.plan import ExperimentDefinition, grid, named, patch

from myproject.experiment import Training, p, run


@patch
def base(s: Training):  # shared values
    s.hidden_size = 256


xp = ExperimentDefinition(
    experiment=run,
    # 3 learning rates, and an ablation
    plan=base >> grid(p.lr, [1e-4, 1e-3, 1e-2]) + named("small", {p.hidden_size: 64}),
)
```

| Expression | Meaning |
|------------|---------|
| `a + b` | Alternatives: the runs of `a`, then those of `b` |
| `a * b` | Product; an error if both set the same field |
| `a >> b` | Product where the right side wins (shared values: `base >> ...`) |
| `grid(p.x, [...])` | One run per value |
| `named("id", {...})` | A patch with a readable id |

Precedence is Python's: `base >> a + b * c` is `base >> (a + (b * c))`. Dicts
cannot start a chain: use `patch({...})`. Reading from `scope.spec` a field that
varies within the scope raises `VaryingField`: move the code into an `each()`
loop.

```bash
experimaestro run myproject/xps/lrs.py --list-patches   # the runs and their ids
experimaestro run myproject/xps/lrs.py --patch small    # only this run
experimaestro run myproject/xps/lrs.py -c seed=3        # set a field for all the runs
```

`experimaestro tools refactor yaml-to-plan DIR` converts YAML experiments.
See https://experimaestro-python.readthedocs.io/en/latest/experiments/plans/

### YAML files

```yaml
# best.yaml: one configuration of an experiment
experiment: myproject.xps.lrs:xp
id: lrs-best
lr: 1e-3
```

Without a plan, `file:` (or `module:`) gives the Python code defining
`run(helper, spec)`:

```python
# experiment.py
from experimaestro.experiments import (
    ExperimentHelper,
    ExperimentSpecification,
    specification,
)


@specification
class Specification(ExperimentSpecification):
    learning_rate: float = 1e-3


def run(helper: ExperimentHelper, spec: Specification):
    MyTask.C(lr=spec.learning_rate).submit()
```

```yaml
# experiment.yaml
id: my-experiment
file: experiment
dirty_git: error  # refuse uncommitted changes (default: warn)
learning_rate: 1e-4
```

### Command line

The same options work with plans and YAML files:

```bash
experimaestro run --show experiment.yaml            # print the specification, do not run
experimaestro run --run-mode dry_run experiment.yaml
experimaestro run -c learning_rate=1e-5 experiment.yaml
experimaestro run --web experiment.yaml             # with the web UI (or --console)
```

### Specifications from a `Config`

`ConfigSpec` mirrors the parameters of a `Config` instead of copying them:

```python
from experimaestro.experiments import (
    ConfigSpec,
    ExperimentSpecification,
    specification,
)


@specification
class Training(ExperimentSpecification):
    model: ConfigSpec[Model]


# p.model.hidden_size in plans; in run:
model = spec.model.to_config()  # nested configs are given here: to_config(encoder=...)
```

### Python API

```python
from experimaestro import experiment

with experiment(workdir, "my-experiment") as xp:
    task = MyTask.C(param1="value", param2=42).submit()
```

`experiment()` does not start the web UI (`port=` was removed in 3.0): follow the
workspace with `experimaestro monitor`.

### Limiting concurrency (tokens)

```python
with experiment(workdir, "my-experiment") as xp:
    gpu = xp.token("gpu", 2)  # shared by the experiments of the workspace
    for lr in [1e-3, 1e-2, 1e-1]:
        gpu(1, Learn.C(lr=lr)).submit()  # at most 2 run at the same time
```

## Launchers

### Direct (local)

Default launcher, runs tasks as local processes.

### SLURM

```python
from experimaestro.launchers.slurm import SlurmLauncher, SlurmOptions

launcher = SlurmLauncher(options=SlurmOptions(nodes=1))
# .config(**kwargs) returns a new launcher with the options merged in
gpulauncher = launcher.config(gpus_per_node=1)

with experiment(workdir, "my-experiment", launcher=launcher) as xp:
    # Default launcher
    task1.submit()

    # GPU launcher for specific tasks
    task2.submit(launcher=gpulauncher)
```

### Launcher finder (`launchers.py`)

Define how requirements map to launchers in `~/.config/experimaestro/launchers.py`:

```python
from experimaestro.launcherfinder import (
    HostRequirement,
    HostSpecification,
    CudaSpecification,
    CPUSpecification,
)
from experimaestro.launchers.slurm import SlurmLauncher, SlurmOptions
from experimaestro.launchers.direct import DirectLauncher
from experimaestro.connectors.local import LocalConnector


def find_launcher(requirements: HostRequirement, tags: set[str] = set()):
    if match := requirements.match(HostSpecification(accelerators=[])):
        return DirectLauncher(connector=LocalConnector.instance())

    if match := requirements.match(
        HostSpecification(
            max_duration=100 * 3600,
            cpu=CPUSpecification(cores=32, memory=129 * (1024**3)),
            accelerators=[CudaSpecification(memory=24 * (1024**3)) for _ in range(8)],
        )
    ):
        return SlurmLauncher(
            connector=LocalConnector.instance(),
            options=SlurmOptions(gpus_per_node=len(match.requirement.accelerators)),
        )

    return None
```

`find_launcher` may also return a list of launchers: the first one is used, the
others are its fallbacks (see below).

Use in code:

```python
from experimaestro.launcherfinder import find_launcher

launcher = find_launcher("duration=4h & gpu(mem=8GiB) * 2 & cpu(mem=16GiB)")
```

Prefer `gpu(...)` (any accelerator) to `cuda(...)` or `mps(...)`, unless the code
requires one of them. Memory sizes need a unit.

### Fallback launchers (SLURM)

A job stuck in the queue (nodes down, partition inactive, ...) is moved to the
first fallback that SLURM accepts:

```python
launcher = SlurmLauncher(options=SlurmOptions(partition="gpu", constraint="a100"))
launcher.fallbacks = [SlurmLauncher(options=SlurmOptions(partition="gpu-shared"))]
launcher.fallback_delay = 300  # seconds (default: 600)
```

### Pilot allocations (SLURM, beta)

Many short jobs can share SLURM allocations instead of queueing one by one (the
jobs need a `time` option):

```python
from experimaestro.launchers.slurm import PilotOptions, SlurmLauncher, SlurmOptions

launcher = SlurmLauncher(
    options=SlurmOptions(partition="gpu", gpus_per_node=1, time="1:00:00"),
    pilot=PilotOptions(time="20:00:00", idle_timeout=600, max_pilots=4),
)
```

### Dynamic launcher

Select from multiple launchers based on priority:

```python
from experimaestro.launchers import DynamicLauncher
from experimaestro.launchers.slurm import SlurmLauncher, SlurmOptions

fast = SlurmLauncher(options=SlurmOptions(partition="fast"))
fast.priority = 10  # higher = preferred (default: 0)
slow = SlurmLauncher(options=SlurmOptions(partition="slow"))
dynamic = DynamicLauncher([fast, slow])
```

## Dynamic Task Outputs

For tasks producing outputs during execution (e.g., checkpoints):

```python
from experimaestro import ResumableTask, Config, Param, DependentMarker


class Checkpoint(Config):
    step: Param[int]
    model: Param[Model]


class Validation(Config):
    model: Param[Model]

    def checkpoint(self, dep: DependentMarker, *, step: int) -> Checkpoint:
        return dep(Checkpoint.C(model=self.model, step=step))

    def compute(self, step: int):
        self.register_task_output(self.checkpoint, step=step)


class Learn(ResumableTask):
    model: Param[Model]
    validation: Param[Validation]

    def execute(self):
        for step in range(100):
            train_step()
            if step % 10 == 0:
                self.validation.compute(step)


# Watch outputs
def on_checkpoint(checkpoint: Checkpoint):
    Evaluate.C(checkpoint=checkpoint).submit()


learn = Learn.C(model=model, validation=validation)
learn.watch_output(validation.checkpoint, on_checkpoint)
learn.submit()
```

## Prepare (data preparation)

`Prepare` is a `Config` declaring an in-process step that runs *before* any task
depending on it (downloading a dataset, fetching credentials, warming a cache).
Subclass it and override `prepare()`:

```python
from experimaestro import Prepare, Task, Param


class DatasetPrep(Prepare):
    name: Param[str]

    def prepare(self) -> None:
        # Must be idempotent: the underlying tool should no-op when cache is warm
        actually_fetch_dataset(self.name)


class Train(Task):
    dataset: Param[DatasetPrep]

    def execute(self): ...


# Referencing a Prepare in a task's params auto-attaches an in-memory dependency
Train.C(dataset=DatasetPrep.C(name="foo")).submit()
```

Key points:

- **No on-disk footprint**: a `Prepare` is a resource, not a job — no workdir
  under `jobs/`, no `.done` marker. Idempotence is `prepare()`'s responsibility.
- **Dedup by identifier**: instances with the same params share one `prepare()`
  call per process; distinct ones run concurrently.
- **`prepare()` runs in the driver process** (via `asyncio.to_thread`).
- **`RunMode.PREPARE`**: run only the discovered Prepares, skipping tasks — useful
  to pre-warm caches before submitting to an offline cluster:

```bash
experimaestro run --run-mode PREPARE my_experiment.yaml
```

## Deprecation

### Deprecating a configuration

When renaming or restructuring a config, use `@deprecate` to preserve identifier compatibility:

```python
from experimaestro import Config, Param, deprecate


class NewConfig(Config):
    values: Param[list[int]]


@deprecate(NewConfig)
class OldConfig(Config):
    value: Param[int]

    def __convert__(self):
        return NewConfig(values=[self.value])
```

### Deprecating a parameter

```python
class Learning(Config):
    losses: Param[list[Loss]]

    @deprecate
    def loss(self, value):
        assert len(self.losses) == 0
        self.losses.append(value)
```

Fix deprecated identifiers:

```bash
experimaestro tools deprecated list WORKDIR
```

## Value Classes

Separate configuration from implementation (e.g., avoid importing PyTorch at config time):

```python
from experimaestro import Config, Param


class Model(Config):
    hidden_size: Param[int]


@Model.value_class()
class TorchModel(Model):
    def __post_init__(self):
        import torch.nn as nn

        self.layers = nn.Linear(self.hidden_size, self.hidden_size)

    def forward(self, x):
        return self.layers(x)
```

## Caching with `@cache`

For lightweight computations worth caching without a full task:

```python
from experimaestro import Config, cache
from pathlib import Path
import numpy as np


class Terms(Config):
    @cache("terms.npy")
    def load(self, path: Path):
        if path.is_file():
            return np.load(path)
        weights = self.compute_weights()
        np.save(path, weights)
        return weights
```

## Workspace Settings

Configure in `~/.config/experimaestro/settings.yaml`:

```yaml
workspaces:
  - id: my-workspace
    path: ~/experiments
    env:
      CUDA_VISIBLE_DEVICES: "0"
    triggers:
      - "my-experiment-*"
    max_retries: 3
    folders:  # beta (replaces alt_workspaces, refused since 3.0)
      - path: /slow/backup/my-workspace
        mode: backup  # or use (read-only lookup), move (symlinked archive)

history:
  max_done: 5
  max_failed: 1
```

## Monitoring and Managing Jobs

The workspace is given **before** the command: `-w ID` (from the settings),
`--workdir PATH` or `--ssh HOST:PATH` (remote; every command but `run`). With a
`remote.yaml` file in the project folder, `run --sync NAME` copies the project to a
remote host (rsync) and runs the experiment there (output in `run/*.{out,err}`), and
`monitor --remote NAME` monitors it (`--remote` never copies; since 3.1.0).

```bash
# TUI (terminal)
experimaestro --workdir /path/to/workdir monitor --console

# Web UI
experimaestro --workdir /path/to/workdir monitor --web --port 12345

# Remote workspace
experimaestro --ssh host:/path/to/workdir monitor --web

# Jobs
experimaestro -w ID jobs list --experiment my-experiment --tags
experimaestro -w ID jobs log mymodule.MyTask/abc123        # stderr (--std: stdout)
experimaestro -w ID jobs kill --filter 'model = "bm25"'    # dry run: --perform to kill
```

Filters compare tags and `@state`, `@name`, `@host`, `@partition` with `=`, `~`
(regex), `in` and `not in`: `lr in ["0.1", "0.01"] and @state = "RUNNING"`.

## Experiment Actions (beta)

Actions are user-defined operations (`Config` subclasses) registered during
submission and executable after completion. They support interactive user input.

### Defining an Action

```python
from experimaestro import Action, Interaction, Param


class ExportToHub(Action):
    model: Param[Model]

    def describe(self) -> str:
        return "Export model to HF Hub"

    def execute(self, interaction: Interaction) -> None:
        name = interaction.text("name", "Hub model name:", default="my-model")
        self.model.push_to_hub(name)
```

### Registering actions via `__submit__`

```python
class TrainModel(Task):
    model: Param[Model]

    def __submit__(self, dep, add_action, **kwargs):
        add_action(ExportToHub.C(model=self.model))
        return self
```

### Running actions

```bash
# List actions
experimaestro experiments actions list my-experiment

# Run interactively
experimaestro experiments actions run my-experiment <action_id>

# Pre-fill answers
experimaestro experiments actions run my-experiment <action_id> --set name=my-model
```

In the TUI, select an experiment, go to the **Actions** tab, and press Enter.

## Analyzing Experiment Results

### Loading experiment data

Job configs and actions are streamed to `objects.jsonl` during submission.
Use `load_xp_info()` to load them:

```python
from experimaestro import load_xp_info

info = load_xp_info("/path/to/workspace/experiments/my-exp/20260319_120000")
# info.jobs: dict[str, Config] — job configs with shared references preserved
# info.actions: dict[str, Action] — registered actions
```

Via `WorkspaceStateProvider` (lookup by experiment name):

```python
from experimaestro.scheduler.workspace_state_provider import WorkspaceStateProvider

provider = WorkspaceStateProvider(workspace_path)
info = provider.load_xp_info("my-experiment")
```

### Building DataFrames with tags

Use `provider.get_tags_map()` to combine tags with configs:

```python
from experimaestro.scheduler.workspace_state_provider import WorkspaceStateProvider
import pandas as pd

provider = WorkspaceStateProvider(workspace_path)
info = provider.load_xp_info("my-experiment")
tags_map = provider.get_tags_map("my-experiment")

rows = []
for job_id, config in info.jobs.items():
    row = tags_map.get(job_id, {}).copy()
    row["job_id"] = job_id
    row["param"] = config.some_param
    rows.append(row)
df = pd.DataFrame(rows)
```

## Common Pitfalls

1. **Identifier stability**: Changing parameter names, types, or `__xpmid__` breaks caching. Use `deprecate` for backward compatibility.
2. **Unsealed configs in sets**: Always use `sealed_set()` or `.seal()` before putting configs in `set[T]` parameters.
3. **RPyC serialization**: Keep task parameters simple (primitives, Paths, Config objects).
4. **Experiment locking**: an experiment (same id, same workspace) runs once at a time: a second run waits for the first one. Different experiments can share a workspace.
5. **Paths are not in identifiers**: wrap task outputs in a `Config` with `dep(...)` rather than passing a `Path`.
6. **Files lost on restart**: use a `ResumableTask` for tasks with checkpoints.
