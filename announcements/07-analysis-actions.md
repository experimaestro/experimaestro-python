---
title: "After the run: analysis and actions"
category: announcements
---

Once the jobs of a sweep are done, two questions come next: how do the results
compare, and what do I do with the best model? Answering the first used to
mean rebuilding the list of configurations by hand; the second often ended up
as a one-off script. Experimaestro now keeps the configurations of each run,
and lets an experiment declare *actions* to run on its results later.

## The configurations of a run, ready to analyse (2.1.5, 2.3)

Each experiment run saves the configurations of its jobs as they are submitted
(`objects.jsonl` in the run folder, shared sub-configurations kept shared), and
the tags of its jobs. Load them back, e.g. into a pandas DataFrame with one
column per tag:

```python
import pandas as pd
from experimaestro.scheduler.workspace_state_provider import WorkspaceStateProvider

provider = WorkspaceStateProvider("/path/to/workspace")
info = provider.load_xp_info("my-experiment")  # the latest run by default
tags = provider.get_tags_map("my-experiment")

df = pd.DataFrame(
    {"job": job_id, **tags.get(job_id, {}), "model_layers": config.model.layers}
    for job_id, config in info.jobs.items()
)
```

`load_xp_info(run_folder)` (from `experimaestro`) loads the configurations of
a run folder directly, without a workspace. The configurations are the objects you submitted,
so their output paths can be read directly to collect the metrics.

## Experiment actions (beta)

An action is a configuration registered by a task when it is submitted, and
run later on demand, from the command line, the TUI or the web UI. It can ask
questions (a choice, a checkbox, a text):

```python
from pathlib import Path
from experimaestro import Action, Interaction, Param, Task, field


class ExportModel(Action):
    model: Param[Model]
    default_folder: Param[str] = field(default="exports", ignore_default=True)

    def describe(self) -> str:
        return "Export the trained model"

    def execute(self, interaction: Interaction) -> None:
        folder = interaction.text("folder", "Export to:", default=self.default_folder)
        self.model.save(Path(folder))


class Train(Task):
    model: Param[Model]

    def __submit__(self, dep, add_action, **kwargs):
        add_action(ExportModel.C(model=self.model))
        return self

    def execute(self): ...
```

```bash
experimaestro experiments actions list my-experiment
experimaestro experiments actions run my-experiment               # choose the action
experimaestro experiments actions run my-experiment ACTION --set folder=/data/best
```

- In the TUI, the *Actions* tab of an experiment; in the web UI, its *Actions*
  page and *Run*.
- Actions belong to a run: running the action of a former run is possible, after
  a confirmation (2.9).
- The [MNIST demo](https://github.com/experimaestro/experimaestro-demo)
  registers an action that picks the best model by validation accuracy and
  copies it to a folder of your choice.

Actions arrived as alpha in 2.3 and are now **beta**: complete and used in real
experiments, but the API may still change in a minor release (announced in the
changelog).

## Documentation

- [Analysing experiment results](https://experimaestro-python.readthedocs.io/en/stable/experiments/analysis.html)
- [Experiment actions](https://experimaestro-python.readthedocs.io/en/stable/experiments/actions.html)
