---
title: "Carbon footprint of a project"
category: announcements
---

The footprint of a research project is not that of its final training run: it
includes the sweeps, the crashed attempts and the evaluations run again and
again. Since experimaestro launches all these jobs, it can account for them.
With one extra dependency and no change to your tasks, every job run records
its energy and CO₂, and you can add them up for a whole project.

```bash
pip install "experimaestro[carbon]"
```

## A project is a group of experiments (2.11)

Give the experiments of a project the same experiment tag (2.8), in their YAML
file (`tags: [project-x]`) or with `experiment(..., tags=["project-x"])`, then:

```console
$ experimaestro experiments carbon summary --group project-x -v --by-task
Total Emissions:
  CO2:      6.70kg
  Energy:   134.00kWh
  Duration: 15.3 hours
  Jobs:     4 (unique: 4)

Per-Experiment Breakdown:
  retrieval-bm25: 400.0g (2 jobs)
  retrieval-dense: 6.60kg (3 jobs)

Per-Task Breakdown:
  mypkg.Train: 6.10kg (1 jobs)
  mypkg.Evaluate: 300.0g (2 jobs)
  mypkg.Preprocess: 300.0g (1 jobs)
```

- **Each job is counted once**, even when several experiments share it: reused
  jobs add no emissions. Above, both experiments use the same preprocessing
  job, which is why their lines add up to more than the total.
- **Retries count**: by default all the runs of a job are summed, failed
  attempts included; `--latest-only` keeps the last run of each job, closer to
  what reproducing the results would take. A `ResumableTask` restarted after a
  timeout accumulates its measures across restarts (2.0.6).
- `--json` for a script or a report, `--name` (regular expression) and `--tag`
  (run tags) for other selections; it also works on a remote workspace
  (`experimaestro -w my-cluster experiments carbon summary ...`).
- In the TUI and the web UI, group the experiments by tag (`g`): each group
  header shows its total, and the job details show energy and power.

## How far to trust the figures

They are estimates, good for comparing runs and for orders of magnitude: the
energy of CPU, GPU and RAM while a job runs (through
[CodeCarbon](https://mlco2.github.io/codecarbon/)), converted with the average
carbon intensity of a country (set `country_iso_code` in the settings on a
cluster). Cooling, hardware manufacturing, storage and network are not
covered. Apple Silicon is supported through [Zeus](https://ml.energy/zeus), but
is **alpha**: the counters cover the whole chip, and macOS 27 freezes most of
them.

Tracking is turned off with `carbon: {enabled: false}` in `settings.yaml`, or
for one experiment with `experiment(..., no_environmental_impact=True)`.

## Documentation

- [Carbon footprint of a project](https://experimaestro-python.readthedocs.io/en/stable/experiments/carbon.html)
- [Experiment tags](https://experimaestro-python.readthedocs.io/en/stable/interfaces.html#experiment-tags)
- [Carbon tracking settings](https://experimaestro-python.readthedocs.io/en/stable/settings.html#carbon-tracking)
