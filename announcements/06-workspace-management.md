---
title: "Workspace management: archive folders, copies and orphan jobs"
category: announcements
---

A workspace grows with every experiment: results to keep safe when the scratch
space is purged, experiments to bring back from a cluster, jobs that no
experiment uses anymore. These tools help keep it under control.

## Auxiliary folders (beta, 2.4)

A workspace can declare other folders where successful jobs are archived or
looked up, in `settings.yaml`:

```yaml
workspaces:
  - id: nlp
    path: /scratch/me/nlp           # fast, but purged regularly
    folders:
      - path: /archive/me/nlp
        mode: backup                # copy each job once it succeeded
      - path: /shared/team/nlp
        mode: use                   # read-only: reuse the jobs found there
```

| Mode | What happens |
|------|--------------|
| `use` | Jobs found there are reused when the workspace has no copy; nothing is written |
| `backup` | A successful job is copied there; it is restored when the workspace copy is missing |
| `move` | A successful job is moved there, and replaced by a symbolic link |

Copies are atomic and made in the background, so the scheduler is never
blocked. `experimaestro jobs recover TASK/HASH` restores a job by hand, and
`.submit(backup=False)` opts a job out. `use` folders replace the
`alt_workspaces` setting (removed in 3.0). This is **beta**: the YAML keys may still change.

## Copying experiments between workspaces (2.3)

```bash
# Dry run: what would be copied
experimaestro experiments copy --from-workspace my-cluster --to-workspace laptop my-experiment
# Copy (the run folder and all its jobs; jobs already there are skipped)
experimaestro experiments copy --from-workspace my-cluster --to-workspace laptop my-experiment -y
```

Both workspaces can be local or remote (SSH). Copies are portable because,
since 2.4, the `params.json` of a job stores its paths relative to the job or
workspace folder: a job copied or moved elsewhere still finds its files.

## Orphan and stray jobs, and the `workspace` command (2.7)

The `workspace` command group (alias `ws`) gathers the workspace-wide tools:

```bash
experimaestro workspace list                 # the workspaces of settings.yaml
experimaestro workspace orphans --size       # finished jobs no experiment run references
experimaestro workspace orphans --clean      # ... and delete them
experimaestro workspace stray --size         # running jobs the experiments no longer use
experimaestro workspace cleanup              # interactive cleanup of all the above
```

Jobs present in a `backup` or `move` folder are recoverable, not orphans. The
TUI and the web UI also list orphan and stray jobs with their disk usage, to
delete them one by one or all at once.

## Documentation

- [Auxiliary folders](https://experimaestro-python.readthedocs.io/en/stable/settings.html#auxiliary-folders-beta)
- [Copying experiments](https://experimaestro-python.readthedocs.io/en/stable/cli.html#copy-command)
  and [workspace management](https://experimaestro-python.readthedocs.io/en/stable/cli.html#workspaces-management)
- [Paths in params.json](https://experimaestro-python.readthedocs.io/en/stable/serialization.html#paths-in-params-json)
