# Connectors and remote machines

Experimaestro uses SSH for two different things, which should not be confused:

| | Remote workspaces | SSH connector |
|---|---|---|
| What for | Monitoring and managing, from your laptop, a workspace that lives on a cluster | Running the tasks of an experiment on another machine |
| How | The system `ssh` command (and `rsync`), with experimaestro installed on the remote host | {py:class}`~experimaestro.connectors.ssh.SshConnector`, through the `[ssh]` extra (paramiko) |
| Status | Stable | Not supported |

**To run experiments on a cluster**, run `experimaestro run` *on the cluster*
(e.g. on its login node, in a `tmux` or `screen` session): jobs are submitted to
SLURM by the [SLURM launcher](../launchers/index.md#slurm). Then follow and
manage them from your laptop through a remote workspace.

## Remote workspaces

Declare the workspace of the cluster in your local
`~/.config/experimaestro/settings.yaml`, with its `ssh` settings:

```yaml
workspaces:
  - id: my-cluster
    path: /scratch/me/experiments   # the path on the cluster
    ssh:
      host: me@cluster              # or an alias of ~/.ssh/config
      shell_init: "module load python"
```

Every command but `run` then works on it:

```bash
experimaestro -w my-cluster monitor --console   # or --web
experimaestro -w my-cluster jobs list
experimaestro -w my-cluster jobs log mymodule.MyTask/abc123   # stderr of a job
```

On the cluster, experimaestro is started with `uv tool run
experimaestro==<local version>` (which requires `uv` there), or from the path
given by `xpm_path` (see [Version
compatibility](../interfaces.md#version-compatibility)). Only what is displayed crosses the network: the logs are rendered
on the cluster, and files are copied with `rsync` when opened.

See:

- [Remote workspaces](../settings.md#remote-workspaces-ssh) for all the `ssh`
  settings (shell initialisation, offline `uv`, reconnection policy);
- [Remote (SSH) workspaces](../cli.md#remote-ssh-workspaces) for the command
  line, including ad-hoc workspaces (`--ssh HOST:PATH`);
- [Remote monitoring via SSH](../interfaces.md#remote-monitoring-via-ssh) for
  the interfaces;
- `experimaestro experiments copy` to copy a finished experiment between
  workspaces (see [Copying experiments](../utilities.md#copying-experiments)).

## Connectors

A connector defines how to access a computer: its files, and how to start
processes on it. Launchers use one to start the jobs.

- {py:class}`~experimaestro.connectors.local.LocalConnector`: the local
  machine (the default).
- {py:class}`~experimaestro.connectors.ssh.SshConnector`: a remote machine
  through SSH. **Not supported**: it does not work, and is not maintained. To
  use a cluster, run the experiment on the cluster (see above).

New connectors can be added by plugins, through the `experimaestro.connectors`
entry point.
