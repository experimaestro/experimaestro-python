# Installation

Experimaestro requires Python 3.11 or later, and runs on Linux and macOS (on
Windows, see [the FAQ](faq.md#running-on-windows)).

## In a project

Add experimaestro to the dependencies of the project that holds your tasks and
experiments, e.g. with [uv](https://docs.astral.sh/uv/):

```bash
uv add experimaestro
uv run experimaestro --help
```

or with pip, in the environment of the project:

```bash
pip install experimaestro
```

The tasks run in the Python environment of the experiment, so this environment
must also be available where the jobs run (e.g. on the nodes of a cluster,
through a shared file system). See [Experimaestro
projects](experiments/projects.md) for the layout of a project.

## Optional features

| Extra | Install with | For |
|-------|--------------|-----|
| `carbon` | `pip install "experimaestro[carbon]"` | [Carbon footprint](experiments/carbon.md) of the jobs (CodeCarbon, or Zeus on macOS) |
| `huggingface` | `pip install "experimaestro[huggingface]"` | Saving and loading configurations on the [HuggingFace Hub](serialization.md#huggingface-integration) |
| `ssh` | `pip install "experimaestro[ssh]"` | The [SSH connector](connectors/index.md#connectors), which is not supported; not needed to monitor a remote workspace |

## On a cluster

Install experimaestro in the environment of your project on the cluster, and
run the experiments there (e.g. on the login node). To also follow them from
your laptop, declare the cluster's workspace as a [remote
workspace](connectors/index.md#remote-workspaces): experimaestro is then
started on the cluster with `uv tool run`, so `uv` should be available there.

## First steps

1. Declare a workspace in `~/.config/experimaestro/settings.yaml` (see
   [Settings](settings.md)), or give `--workdir` on the command line.
2. Follow the [Tutorial](tutorial.md).
3. Optionally, generate a launcher file for your machine with
   `experimaestro launchers direct generate`, or for a cluster with
   `experimaestro launchers slurm generate` (see [Launchers](launchers/index.md)).

## Coding assistants

Experimaestro ships an agent skill that teaches coding assistants (Claude Code,
Cursor, …) its conventions: install it with `experimaestro tools
install-skill` (see [the CLI reference](cli.md#installing-the-agent-skill)).

## Development version

```bash
git clone https://github.com/experimaestro/experimaestro-python
cd experimaestro-python
uv sync
```

See [Contributing](development/contributing.md).
