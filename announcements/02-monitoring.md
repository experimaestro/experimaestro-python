---
title: "Monitoring: job details, inspector and dependency graphs"
category: announcements
---

When a sweep of 200 jobs has 12 failures, you want to know which ones failed,
why, and whether they failed on their own or because a dependency did, without
opening log files one by one. The TUI and the web UI now answer these
questions directly, and new tools show what a job (or an exported model) was
built from.

![TUI: the details of a job](https://raw.githubusercontent.com/experimaestro/experimaestro-python/master/docs/source/img/tui-job-details.png)

## In both interfaces

- **Failure reasons** (2.8): the status icon tells why a job failed (the job
  itself, a failed dependency, a timeout, memory, rejected by the launcher).
  The job details show **what happened**: the exception and where it was raised
  (`ValueError: the learning rate must be positive`, `train.py:42 in execute`),
  or the reason given by SLURM (e.g. `PartitionTimeLimit`), and the exit code.
- **Dependencies** of a job with their status, as links: follow them to the job
  at the source of a failure, and come back with `Esc` (TUI) or the browser's
  back button.
- **Where a job runs** (2.12): *Runs on* `node042 (partition gpu, 8 CPUs, GPUs
  0,1)`. It is recorded by the job process when it starts, so it is shown also
  over SSH and after the job ended. Select jobs by host or partition with the
  `@host` and `@partition` filter fields.
- **Experiment tags** (2.8): `experiment(..., tags=["ablation"])` (or `tags:`
  in the YAML file); experiments are searched by tag and grouped by tag or
  prefix (`g`). Job tags that are the same everywhere can be hidden (`#` in the
  TUI, *Tags* menu in the web UI).

## In the TUI

- **Tree view** (`t`, 2.1): jobs grouped by status, task and/or tag.
- **Sorting** by status, task, date or name (`S`, `T`, `D`, `O`; the same key
  again reverses it), and keys to copy the folder of a job or experiment (`f`).

## Parameter inspector

`experimaestro inspect` (a shortcut for `experimaestro jobs inspect`, 2.8)
opens the parameters of a job in a terminal UI: nested configurations as a
tree, a search over names and values, and the Python code (`MyTask.C(...)`)
that rebuilds the configuration. It also reads `params.json`, the
`experimaestro.json` of an exported model, and jobs of a remote workspace:

```bash
experimaestro inspect mymodule.Learn/1822b2b
experimaestro -w my-cluster inspect mymodule.Learn/1822b2b
experimaestro inspect ./exported-model/experimaestro.json
```

The TUI shows the same inspector for the selected job.

## Dependency graphs

![Dependency graph with a stack of similar evaluations](https://raw.githubusercontent.com/experimaestro/experimaestro-python/master/docs/source/img/DAG_example.png)

`experimaestro dag` (or `experimaestro experiments dag`, 2.8) draws the
dependency graph of an experiment run: jobs coloured by status, similar nodes
(the same evaluation on 20 datasets) stacked into one, and an inspector on the
side. Since 2.8.2 it also draws serialized objects and exported models, local
or on the Hugging Face Hub, without a workspace:

```bash
experimaestro dag my-experiment                    # opens it in the browser
experimaestro dag my-experiment --html dag.html    # a self-contained page
experimaestro dag ./exported-model/ --mermaid -    # Mermaid, for a model card
experimaestro dag my-experiment --tree             # stage by stage, in the terminal
```

The same view is the *Graph* tab of the web UI.

## Documentation

- [Monitoring interfaces](https://experimaestro-python.readthedocs.io/en/stable/interfaces.html):
  [failure details](https://experimaestro-python.readthedocs.io/en/stable/interfaces.html#failure-details),
  [hosts and resources](https://experimaestro-python.readthedocs.io/en/stable/interfaces.html#hosts-and-resources),
  [experiment tags](https://experimaestro-python.readthedocs.io/en/stable/interfaces.html#experiment-tags)
- Command line: [dependency graphs](https://experimaestro-python.readthedocs.io/en/stable/cli.html#experiment-dag-visualization)
  and the [parameter inspector](https://experimaestro-python.readthedocs.io/en/stable/cli.html#job-parameters-inspector-experimaestro-jobs-inspect)
