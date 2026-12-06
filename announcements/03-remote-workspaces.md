---
title: "Remote (SSH) workspaces"
category: announcements
---

Experiments usually run on a cluster, while you sit at your laptop. Since 2.8,
a workspace that lives on a cluster can be declared once in your local
settings, and then every experimaestro command except `run` works on it from
your laptop: monitoring, listing and killing jobs, reading logs, inspecting
parameters, copying experiments, carbon summaries...

Declare it in `~/.config/experimaestro/settings.yaml`, with an `ssh:` section:

```yaml
workspaces:
  - id: my-cluster
    path: /scratch/me/experiments   # the path on the cluster
    ssh:
      host: me@cluster              # or an alias of ~/.ssh/config
      shell_init: "module load python"
```

Then select it with `-w`, before the command:

```bash
experimaestro -w my-cluster monitor --console     # or --web
experimaestro -w my-cluster jobs list --filter "@state = 'error'"
experimaestro -w my-cluster jobs log mymodule.Learn/1822b2b
experimaestro -w my-cluster experiments carbon summary
```

For a one-off, `--ssh HOST:PATH` does the same without settings. Experiments
are still run *on* the cluster (`experimaestro run` on the login node, in a
`tmux` session for instance); the remote workspace is how you follow and
manage them from elsewhere.

## Key points

- **Nothing to install by hand**: on the cluster, experimaestro is started with
  `uv tool run experimaestro==<your version>`; `uv_offline: true` uses the uv
  cache when the cluster has no internet access, and `xpm_path` points to an
  existing installation instead.
- **Only what is shown crosses the network**: the UIs only receive the events
  of the experiment shown, logs are rendered on the cluster and sent by pages
  (the end first, earlier lines when you scroll up), and files are copied with
  `rsync` when opened (2.8).
- **Automatic reconnection** (2.8): when the connection drops (network loss,
  laptop sleep), the monitor reconnects and reads the state again; the
  interfaces show *reconnecting (attempt 2/5)* or *disconnected*. The policy is
  set by the `reconnect:` settings, globally or per workspace.
- **Version differences are handled** (2.8): a remote experimaestro with a
  different protocol is refused with a message telling which side to upgrade;
  an older one with the same major protocol works, and the interfaces tell you
  which features it lacks instead of failing.
- **Tracing** a slow interface: each request is logged with its time and size,
  on both sides:

  ```bash
  experimaestro --logging xpm.remote.trace=DEBUG -w my-cluster monitor --console \
      --remote-logging xpm.remote.trace=DEBUG
  ```

- **Safe on shared workspaces**: a job whose process cannot be checked from
  your machine is considered active, and files owned by other users are never
  modified.

## Documentation

- [Connectors and remote machines](https://experimaestro-python.readthedocs.io/en/stable/connectors/index.html)
- [Remote workspace settings](https://experimaestro-python.readthedocs.io/en/stable/settings.html#remote-workspaces-ssh)
  (SSH settings, reconnection)
- [Remote monitoring via SSH](https://experimaestro-python.readthedocs.io/en/stable/interfaces.html#remote-monitoring-via-ssh)
  (how it works, version compatibility, troubleshooting)
- [Command line: remote workspaces](https://experimaestro-python.readthedocs.io/en/stable/cli.html#remote-ssh-workspaces)
