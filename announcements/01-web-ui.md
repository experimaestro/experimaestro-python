---
title: "The web UI, rebuilt"
category: announcements
---

Until 2.0, the web UI showed less than the terminal UI (TUI), and some of it no
longer worked. Since 2.6, it has been rebuilt to reach feature parity with the
TUI, and both interfaces now share their logic: the same job filter, the same
status order, the same checks and messages when killing or deleting. Use
whichever fits the moment: the TUI over an SSH session, the web UI to dig into
logs, files and graphs.

![Web UI: the jobs of an experiment](https://raw.githubusercontent.com/experimaestro/experimaestro-python/master/docs/source/img/webui-tasks.png)

Start it during an experiment (`experiment(workdir, "my-xp", port=12345)`,
or `experimaestro run --web`), or on any workspace, local or
[remote](https://experimaestro-python.readthedocs.io/en/latest/connectors/index.html):

```bash
experimaestro --workdir /path/to/workspace monitor --web --port 12345
experimaestro -w my-cluster monitor --web
```

## What you get

- **A URL per page**: `/xps/<experiment>/jobs`, `/xps/<experiment>/graph`,
  `/xps/<experiment>/jobs/<task>/<job>/logs`, `?run=<run>` for a past run...
  Bookmark them, share them, and use the browser's back and forward buttons
  (2.8).
- **The filter language of the TUI and the CLI**, e.g.
  `@state = 'error' and model = 'bm25'`, evaluated by the server so that every
  interface selects the same jobs, with completion of fields, operators and
  values while you type (2.8).
- **Grouping**: jobs by status, task or tag value; experiments by prefix or
  experiment tag, with their status counts and CO₂ (2.8).
- **A hover bar on each job**, each action with its key: details `i`, logs `l`,
  copy the job id `c` or its folder `f`, kill `k`, delete `d` (2.9). The TUI
  keys also work for sorting (`S`, `D`, `O`, `T`) and searching (`/`).
- **Job details**: parameters, where the job runs, why it failed, and its
  dependencies with their status (see the next post).
- **Logs** rendered as in a terminal (tqdm bars on one line), followed as they
  grow, earlier lines loaded when scrolling up.
- **Dependency graph** of a run, updated while it runs, with a parameter
  inspector on the side (2.6, extended in 2.8).
- **Services** of the current or of a past run, started and stopped from the
  browser, and the running ones listed on every page.
- **Orphan and stray jobs** with their disk usage, deleted one by one or all at
  once after confirmation (2.8).
- **The scheduler log** of the experiment (2.6).

## Coming in the next release: a file browser

The *Files* tab of a job browses its folder and previews its files according
to their type (detected by the `file` command): images, JSON as a tree, JSON
lines, CSV/TSV as a table (first 1000 rows) and text; any file can be
downloaded. It also works on a remote workspace: the folder is listed and the
files are previewed on the cluster, and only what is shown crosses the
network. This is on `master` and will be in the next release, together with
the start time of the run shown and the `c`/`f` keys to copy an experiment id
or folder in the experiment list.

## Documentation

- [Monitoring interfaces](https://experimaestro-python.readthedocs.io/en/latest/interfaces.html)
  (features, page URLs, keyboard shortcuts)
- [Job filter expressions](https://experimaestro-python.readthedocs.io/en/latest/interfaces.html#job-filter-expressions)
