# Command Line Interface

## Overview

```
experimaestro [-w WORKSPACE | --workdir PATH | --ssh HOST:PATH | --remote NAME | --sync NAME] COMMAND
  run           Run an experiment
  monitor       Monitor the experiments of a workspace (local or SSH)
  experiments   Experiments (alias: xp): list, dag, copy, runs, services, actions, carbon
  jobs          Jobs: list, kill, clean, log, path, recover, inspect, diff
  workspace     Workspaces (alias: ws): list, cleanup, orphans, stray
  tools         Developer tools: check-documentation, find-launchers,
                install-skill, refactor, deprecated
  launchers, connectors, tokens
                Commands provided by plugins
  version
```

The workspace is selected once, before the command: `-w`/`--workspace` takes
a workspace ID from the [settings](settings.md), `--workdir` a directory and
`--ssh` a directory on a remote host (see [](#remote-workspaces)).
Without either, the default (first) workspace is used — or, for `run`, the
workspace whose triggers match the experiment ID.

```bash
experimaestro -w my-cluster monitor --web
experimaestro --workdir /path/to/workspace jobs list
experimaestro --ssh user@cluster:/scratch/experiments jobs list
```

:::{note}
Commands were reorganized in experimaestro 2.x, and the old names
(`run-experiment`, `ssh-monitor`, `experiments history`, `orphans`,
`cleanup`, `workspaces`, `refactor`, …) were removed in 3.0, as was
`experimaestro run PARAMS.json` (running a single task from its `params.json`).
`experimaestro inspect` (for `experimaestro jobs inspect`), `xp`
(`experiments`), `ws` (`workspace`) and `dag` (`experiments dag`) are
shortcuts.
:::

(remote-workspaces)=
## Remote (SSH) Workspaces

A workspace is remote when it has [SSH settings](settings.md#remote-workspaces-ssh)
(`experimaestro -w my-cluster …`), or when it is given with `--ssh HOST:PATH`.
All the commands work on a remote workspace, except `run` (experiments are run
on the host of their workspace, see [](#remote-projects) to start them from your
machine):

- `monitor`, `experiments list`, `experiments dag`, `experiments services list`
  and `jobs list/kill/clean` read the workspace through a monitoring server
  started on the remote host (JSON-RPC over SSH);
- the other commands are run on the remote host (`experimaestro --workdir PATH
  COMMAND …` over SSH), with their output and prompts shown locally.

When the connection of a monitoring server drops (e.g. `monitor`), it is
re-established automatically, a bounded number of times (see
[reconnection settings](settings.md#reconnection)); the TUI and the web UI
show the connection state.

The remote host needs experimaestro: by default, it is run with `uv tool run`,
with a version compatible with the local one. The SSH options are given before
the command, and override the workspace SSH settings:

| Option | Description |
|--------|-------------|
| `--ssh HOST:PATH` | Remote workspace `PATH` on `HOST` (cannot be used with `--workdir`) |
| `--remote-xpm PATH` | Path to experimaestro on remote host |
| `-o, --ssh-option OPT` | Additional SSH options (can be repeated) |
| `--remote-shell-init CMD` | Shell commands to run before remote experimaestro |
| `--uv-offline` | Pass `--offline` to `uv tool run` (no network) |
| `--remote-python NAME` | Python interpreter for `uv tool run --python` |
| `--force-version` | Run exactly the local experimaestro version (instead of the same minor version) |
| `--request-timeout SECS` | Timeout for remote RPC requests (default: 60) |
| `--connect-timeout SECS` | Time for the remote server to start and answer (default: the `ssh.connect_timeout` setting, or 60) |
| `--remote-logging LEVELS` | Logging levels of the remote server, shown locally (e.g. `xpm.remote.trace=DEBUG`) |

Examples:

```bash
# Using workspace SSH settings from settings.yaml
experimaestro -w my-cluster jobs list --filter '@state = "error"'
experimaestro -w my-cluster experiments runs list my-experiment

# Ad-hoc remote workspace
experimaestro --ssh user@host:/workspace workspace orphans

# With shell init for HPC environments
experimaestro --ssh host:/workspace --remote-shell-init "source /etc/profile; module load python/3.10" jobs list

# Offline mode (no PyPI access)
experimaestro --ssh host:/workspace --uv-offline --remote-python python3 jobs list

# With SSH port and identity file
experimaestro --ssh myserver:/workspace -o "-p 2222" -o "-i ~/.ssh/mykey" experiments list

# With custom experimaestro path on remote
experimaestro --ssh host:/workspace --remote-xpm /path/to/venv/bin/experimaestro jobs log mymodule.MyTask/abc123
```

(remote-projects)=
## Remote Projects

:::{versionadded} 3.1.0
:::

A common workflow is to copy a project to a cluster and run its experiments
there. The remotes of a project are described in a `remote.yaml` file, in the
project folder (do not version it: it depends on the user):

```yaml
gpu:
  host: user@gpu.example.com
  folder: projects/my-project      # remote project folder (relative to the home)
  workdir: /scratch/experiments    # remote workspace (monitor, jobs, ...)

cluster:
  workspace: my-cluster            # or: a remote workspace of settings.yaml, giving
  folder: work/my-project          # host, workdir, shell_init and options
  command: uv run --offline experimaestro
```

Then, from the project folder:

```bash
# Copy the project, and run an experiment in the remote folder
uv run experimaestro run --sync gpu experiments/xps.py:debug

# Monitor the remote workspace, with the experimaestro version of the project
uv run experimaestro monitor --remote gpu --web

# The other commands (the option is given before the command)
uv run experimaestro --remote gpu jobs list
```

| Option | Description |
|--------|-------------|
| `--sync NAME` | Copy the current folder to the remote one with rsync, then use it |
| `--remote NAME` | Use the remote folder as it is (nothing is copied) |
| `run --dry-run`, `plan … --dry-run`, `monitor --dry-run` | Explain what would be done (files to copy or delete, remote command) without doing it. The remote host is only contacted to list the files (`--sync`). Not to be confused with `run --run-mode dry_run`, which loads the experiment (on the remote host) without running its jobs |
| `run --detach` | Follow the output only until the experiment has started (it may first wait for the experiment lock), then return |
| `run --output-name NAME` | Name of the output files (default: experiment and time) |

**Running.** `run` does not depend on the SSH connection: the experiment goes on
if it drops. Ctrl+C stops the run if its experiment has not started yet (e.g.
while it waits for the lock of the experiment, held by another run): nothing is
run then. Once the experiment has started, Ctrl+C only stops following the
output. Either way, `run` says what it did, and for a run left running, its host,
process ID and output files. (An older experimaestro on the remote host does not
report whether its experiment has started: Ctrl+C then never stops it.) In the remote folder,
`run/<experiment>-<time>.out` and `.err` contain the output, `.pid` the host and
process ID (`kill` it to stop the experiment), and `.exit` the exit code once it
is over. `--console` and the run modes other than `normal` run in the terminal
instead, without output files. `--web` cannot be used: use `monitor`.
`plan list`, `plan show` and `plan search` also accept `--remote` and `--sync`: they then run
in the remote folder, in the terminal.

The workspace of the experiment is chosen on the remote host, by *its*
`settings.yaml`, unless `--workspace` or `--workdir` is given (or is in
`run_args`).

**Copying.** The project is copied with `rsync -az`, `.git` included. The files
ignored by git, `.venv`, the usual caches (`__pycache__`, `.ruff_cache`,
`node_modules`, …), `remote.yaml` and the outputs are not copied. Nothing is deleted on the remote host unless `sync.delete` is set.

| `remote.yaml` key | Description |
|-----|-------------|
| `folder` | Project folder on the remote host (required) |
| `host` | SSH host (required without `workspace`) |
| `workdir` | Path of the remote workspace (required by the commands other than `run`, without `workspace`) |
| `workspace` | ID of a [remote workspace](settings.md#remote-workspaces-ssh) of the local settings |
| `command` | Command running experimaestro in the folder (default: `uv run experimaestro`) |
| `shell_init`, `options` | As in the [SSH settings](settings.md#ssh-settings) |
| `output` | Folder of the output files (default: `run`) |
| `run_args` | List of arguments added to `experimaestro run` |
| `sync.exclude` | More files not to copy (list of rsync patterns) |
| `sync.include` | Files to copy even if ignored by git (list of rsync patterns) |
| `sync.delete` | Delete the remote files that do not exist locally (default: `false`) |
| `sync.extra` | Additional rsync options (list, e.g. `[-v, --bwlimit=1000]`); their filters take precedence |
| `sync.options` | rsync options replacing the default ones: `-az`, and the default exclusions (only `remote.yaml` and the outputs are then always excluded). E.g. `[-azv, --exclude=.venv]` |

:::{warning}
Jobs import the code of the remote folder when they start: copying a new version
changes what the queued jobs of a running experiment will run.
:::

Some clusters kill the processes of a user at logout (`KillUserProcesses` of
systemd), and the experiment with them.

(running-experiments)=
## Running Experiments

The general command to launch experiments is:

```bash
experimaestro run [OPTIONS] YAML_FILE [ARGS]
experimaestro run [OPTIONS] FILE.py[:NAME]   # the experiment definition of a Python file
experimaestro run [OPTIONS] MODULE[:NAME]    # the same, from a module
```

See [Plans](experiments/plans.md) for experiment definitions (a
module with several of them needs a `NAME`: `experimaestro plan list MODULE`
lists them). A YAML file gives a
single configuration (`experiment: MODULE:NAME` to run one of a definition,
see
[Single configurations in YAML files](experiments/plans/yaml.md#single-configurations-in-yaml-files)).

### run Options

| Option | Description |
|--------|-------------|
| `--run-mode MODE` | Set run mode: `NORMAL`, `DRY_RUN`, `GENERATE_ONLY`, or `PREPARE` (case-insensitive) |
| `--workspace ID` | Use a workspace from settings by ID (same as `experimaestro -w ID run`) |
| `--workdir PATH` | Specify working directory directly |
| `--console` | Use the terminal (Textual) UI |
| `--web` | Start the web interface (host, port and token from the `server` section of the [settings](settings.md)) |
| `--env KEY VALUE` | Set environment variable (can be repeated) |
| `--xpm-config-dir PATH` | Custom experimaestro config directory |
| `--debug` | Enable debug logging |

and the options giving the experiment, shared with `plan`:

| Option | Description |
|--------|-------------|
| `--pre-yaml FILE` | Load YAML file before the main one (can be repeated) |
| `--post-yaml FILE` | Load YAML file after the main one (can be repeated) |
| `-c KEY=VALUE` | Override configuration values (with a plan: a last patch, refused on a field the plan varies) |
| `--file PATH` | Python file containing the `run` function |
| `--module-name NAME` | Python module containing the `run` function |
| `--patch ID` | Only this patch of the plan (can be repeated) |

### Checking an experiment: plan

`experimaestro plan` (also `experiments plan`) loads the experiment as `run`
does, with the same arguments, and prints what `run` would run, without
running anything:

```bash
experimaestro plan list xps/sweep.py            # the patches and their ids
experimaestro plan show xps/sweep.py            # the shared values, then each patch
experimaestro plan show xps/sweep.py --patch ID > best.yaml   # one patch, as a YAML file
experimaestro plan search -i xps tag:ablation   # find experiment definitions
```

| Command | Description |
|---------|-------------|
| `plan list TARGET` | Print the plan's expression (as a comment), then the ids of its patches (a YAML file of a single configuration: `default`). A module with several definitions and no `NAME`: their tree (with their [parents](experiments/plans/definitions.md#hierarchy-tags-and-search)), names, ids, titles and tags |
| `plan show TARGET` | Print the plan's expression (as a comment), the shared fields, then each patch; with a single patch, a YAML file running it alone. A YAML file: its merged configuration (`--pre-yaml`, `--post-yaml`, `-c`), as JSON |
| `plan search [TERMS…]` | Find definitions, in the current folder or under `-i ROOT` (a folder, a Python file, a module or a package; can be repeated). Terms: words, `tag:T`, `tag:k=v`, `under:a/b` (see [Hierarchy, tags and search](experiments/plans/definitions.md#hierarchy-tags-and-search)). Prints them as a tree of `MODULE:NAME`; `--flat`: one `MODULE:NAME` per line; `--json` |

The output is coloured when it is a terminal (and `NO_COLOR` is not set);
`plan --color …` / `plan --no-color …` force it.

To see the jobs and their identifiers, use `run --run-mode dry_run` (below).

### Run Modes

`experimaestro run --run-mode [DRY_RUN|NORMAL|GENERATE_ONLY|PREPARE]`

- `DRY_RUN` - Display task hashes and dependencies without launching
- `GENERATE_ONLY` - Generate job folders without [launching](./launchers/index.md) tasks
- `NORMAL` - Generate and launch jobs (default)
- `PREPARE` - Run only data-preparation steps (every
  {py:class}`~experimaestro.Prepare` instance referenced by submitted tasks),
  skipping the tasks themselves. Useful for pre-warming caches before
  running jobs on an offline cluster. See [Prepare configurations](./experiments/prepare.md).

## Job Control

Besides the web interface, it is possible to use the command line to check the job
status and control jobs.

### Available Commands

| Command | Description |
|---------|-------------|
| `experimaestro jobs list` | List all jobs in the workspace (sorted by date, most recent first) |
| `experimaestro jobs kill` | Kill running jobs |
| `experimaestro jobs clean` | Clean (delete) finished jobs |
| `experimaestro jobs log JOBID` | View job log (stderr by default) |
| `experimaestro jobs path JOBID` | Print the path to a job directory |
| `experimaestro jobs recover JOBID` | Recover a job from a backup folder |
| `experimaestro jobs inspect [TARGET]` | Inspect job parameters (interactive TUI; shortcut: `experimaestro inspect`) |
| `experimaestro jobs diff PATH1 PATH2` | Difference between two job configurations |

### Common Options

The `list`, `kill` and `clean` commands support these options (the workspace
is selected with `experimaestro -w ID jobs …` or `experimaestro --workdir PATH jobs …`):

- `--experiment ID`: Filter by experiment ID
- `--filter EXPR`: Filter using a filter expression (see below)
- `--tags`: Show job tags in output
- `--fullpath`: Show full paths instead of `task.id/hash` format

### List Command Options

The `list` command has additional options:

- `--count N` or `-c N`: Limit output to the N most recent jobs

A job queued by its launcher is followed by the reason given by the launcher
(e.g. `[pending: Priority]` for a SLURM job), in red when the job may not
start by itself (see [Pending jobs](interfaces.md#pending-jobs)).

```bash
# Show only the 10 most recent jobs
experimaestro jobs list -c 10

# Show the 5 most recent running jobs
experimaestro jobs list --filter '@state = "running"' -c 5
```

### Kill and Clean Commands

The `kill` and `clean` commands require `--perform` to actually execute:

```bash
# Dry run - shows what would be killed
experimaestro jobs kill --filter '@state = "running"'

# Actually kill the jobs
experimaestro jobs kill --filter '@state = "running"' --perform
```

```bash
# Dry run - shows what would be cleaned
experimaestro jobs clean --filter '@state = "done"'

# Actually clean the jobs (deletes the job directories)
experimaestro jobs clean --filter '@state = "done"' --perform
```

### Log and Path Commands

The `log` and `path` commands take a JOBID in the format `task.name/hash`:

```bash
# View stderr log (default)
experimaestro jobs log mymodule.MyTask/abc123def

# View stdout log
experimaestro jobs log --std mymodule.MyTask/abc123def

# Follow log (like tail -f)
experimaestro jobs log -f mymodule.MyTask/abc123def

# Get job directory path
experimaestro jobs path mymodule.MyTask/abc123def

# Inspect job parameters in interactive TUI
experimaestro jobs inspect mymodule.MyTask/abc123def
```

## Filter Expressions

The job filter is a boolean expression that allows filtering jobs by state, name, or tags.

### Special Variables

- `@state`: Job state (values: `unscheduled`, `waiting`, `ready`, `scheduled`, `running`, `done`, `error`)
- `@name`: Task identifier (e.g., `mymodule.MyTask`)
- `@host`: Host running the job (or that ran it, for its last run); a job
  running on several nodes matches when one of them does
- `@partition`: SLURM partition of the job

### Operators

- `=`: Equality comparison
- `~`: Regex matching
- `in`: Membership in a list
- `not in`: Non-membership in a list
- `and`: Logical AND
- `or`: Logical OR

Values are quoted with `"` or `'` (there is no escape character: a value
containing a `"` is written between `'`). Parentheses are not supported.
In the web UI, the filter input suggests fields, operators, states and the tag
keys and values of the displayed jobs (see
[Job Filter Expressions](interfaces.md#job-filter-expressions)).

### Examples

Filter by state:
```bash
# List only running jobs
experimaestro jobs list --filter '@state = "running"'

# List completed jobs
experimaestro jobs list --filter '@state = "done"'

# List failed jobs
experimaestro jobs list --filter '@state = "error"'
```

Filter by tag:
```bash
# Filter by a single tag
experimaestro jobs list --filter 'model = "bm25"'

# Filter by multiple tags
experimaestro jobs list --filter 'model = "bm25" and dataset = "msmarco"'
```

Complex filters:
```bash
# Running or waiting jobs
experimaestro jobs list --filter '@state = "running" or @state = "waiting"'

# Jobs with model in a list
experimaestro jobs list --filter 'model in ["bm25", "splade"]'

# Jobs NOT matching a value
experimaestro jobs list --filter 'mode not in ["debug", "test"]'

# Combine state and tag filters
experimaestro jobs list --filter '@state = "error" and model = "bm25"'
```

## Tags

Using the `--tags` flag, lists all jobs and shows their tagged arguments:

```bash
experimaestro jobs list --tags
```

Output example:
```
DONE    mymodule.MyTask/abc123 [my_experiment] model=bm25 dataset=msmarco
RUNNING mymodule.MyTask/def456 [my_experiment] model=splade dataset=msmarco
```

### Cleanup Partial Directories

Partial directories are shared checkpoint locations created by `partial()`.
When all jobs using a partial are deleted, the partial becomes orphaned;
`experimaestro workspace cleanup` offers to remove them.

## Experiment Management

The `experiments` command group provides tools for managing experiments:

```bash
experimaestro experiments [OPTIONS] COMMAND
```

### Available Commands

| Command | Description |
|---------|-------------|
| `list` | List experiments in the workspace (`--group TAG`: only those with this experiment tag, can be repeated) |
| `dag` | Show the dependency graph of an experiment (see [below](#experiment-dag-visualization)) |
| `copy` | Copy an experiment between workspaces |
| `runs list` / `runs prune` | History of the runs of an experiment, and pruning |
| `runs tag` / `runs untag` / `runs tags` | Tag runs of an experiment |
| `services list` / `services start` | Inspect and start experiment services |
| `actions list` / `actions run` | Experiment actions (beta) |
| `carbon summary` / `carbon stats` | Carbon footprint (see [below](#carbon-summary-command)) |

A run's status is `completed`, `failed`, `running` (its experiment is still
running) or `aborted` (the experiment process died before the end of the run,
e.g. killed or crashed). `runs prune` never removes the running run, and
`--status aborted` selects the aborted runs.

### List Command

List experiments with their status and metadata:

```bash
experimaestro --workdir /path/to/workspace experiments list
```

Output format:
```
experiment-id [hostname] (finished_jobs/total_jobs jobs)
```

- `experiment-id`: The experiment identifier
- `hostname`: The host where the experiment was launched (if recorded)
- Job counts: Number of completed jobs out of total

## Monitoring

`experimaestro monitor` launches an interactive monitoring interface for the
experiments of a workspace; choose the interface with `--web` or `--console`
(there is no default):

```bash
# Web interface (default) on port 12345
experimaestro --workdir /path/to/workspace monitor --web

# Console TUI interface
experimaestro --workdir /path/to/workspace monitor --console

# Custom port for web interface
experimaestro --workdir /path/to/workspace monitor --web --port 8080
```

### Carbon Summary Command

Adds up the energy and CO₂ recorded for the selected experiments, each job being
counted once (see [Carbon footprint of a project](experiments/carbon.md)):

```bash
# The whole workspace
experimaestro experiments carbon summary

# A group: the experiments having this tag in their current run, all their runs
# being counted; with the details per experiment and per task
experimaestro experiments carbon summary --group project-x -v --by-task
```

| Option | Description |
|--------|-------------|
| `--group`, `-g` | Experiments with this [experiment tag](interfaces.md#experiment-tags) (can be repeated) |
| `--name`, `-n` | Experiments whose ID matches this regular expression |
| `--tag`, `-t` | Only the runs with this run tag (can be repeated) |
| `--latest-only` | Only the latest run of each job |
| `--verbose`, `-v` | Details per experiment (a shared job is listed in each of them) |
| `--by-task` | Details per task type |
| `--json` | Output as JSON |

### Remote (SSH) workspaces

A [remote workspace](#remote-workspaces) is monitored through SSH:

```bash
# Using workspace SSH settings from settings.yaml
experimaestro -w my-cluster monitor --web

# Ad-hoc remote workspace, with the console TUI
experimaestro --ssh user@host:/workspace monitor --console
```

See [Remote Monitoring via SSH](interfaces.md#remote-monitoring-via-ssh) for detailed documentation.

### Copy Command

Copy an experiment (run directory and all referenced job directories) between workspaces.
Supports local and remote (SSH) workspaces.

```bash
experimaestro experiments copy [OPTIONS] [EXPERIMENT_ID] [RUN_ID]
```

| Option | Description |
|--------|-------------|
| `--from-workspace ID` | Source workspace ID (from settings.yaml) |
| `--to-workspace ID` | Destination workspace ID |
| `-y, --yes` | Actually perform the copy (default is dry-run) |

When arguments or options are omitted, the command prompts for interactive selection.

**Examples:**

```bash
# Dry-run (default) — shows what would be copied
experimaestro experiments copy --from-workspace cluster --to-workspace local my_experiment

# Actually copy
experimaestro experiments copy --from-workspace cluster --to-workspace local my_experiment -y

# Interactive mode — prompts for everything
experimaestro experiments copy
```

**What gets copied:**

- The experiment run directory (`experiments/<id>/<run_id>/`) — metadata, events, configs
- All job directories referenced in `jobs.jsonl` — outputs, logs, params
- Jobs that already exist at the destination are skipped

**Path encoding:** Since experimaestro 2.4, `params.json` stores paths relative to
the job root or workspace (see [serialization](serialization.md#paths-in-params-json)),
so copying a job between workspaces does not require rewriting paths inside the file.
The top-level `"workspace"` field — and any absolute paths produced by older
versions — are still rewritten for backward compatibility.

**Atomic staging:** Each job is first rsynced into a temporary staging directory
(`.xpm-staging/`) inside the destination workspace, then moved to its final location.
This prevents partial copies from leaving broken state.

See also the [Python API](utilities.md#copying-experiments) for programmatic use.

## Workspaces Management

The `workspace` command group (alias: `ws`) lists and cleans up
workspaces. You can list the workspaces configured in your `settings.yaml`:

```bash
experimaestro workspace list [OPTIONS]
```

```
Options:
  `-v`, `--verbose`  Output all workspace configuration parameters (e.g. ssh, env, folders) |
```

### Cleaning Up

```bash
# Interactive cleanup: orphaned events, stray and orphan jobs, orphan partials
experimaestro workspace cleanup

# Jobs that are not part of any experiment
experimaestro workspace orphans [--size] [--clean] [--no-folders]

# Stray jobs (running, but not in the latest run of any experiment) and finished
# orphan jobs: kill the former, delete the latter
experimaestro workspace stray [--size] [--kill] [--delete] [--perform] [--force]
```

Until the latest run of an experiment has ended normally, it may still need the
running jobs of the former runs (e.g. callbacks may submit them): `workspace
stray` (and the TUI and web UI) leave them out, unless `--force` is given.

A killed stray job that is part of a former run keeps its files until this run
is removed (`experiments runs prune`).

### SLURM pilots (beta)

```bash
# Pilot allocations of the workspace and the jobs waiting for one
experimaestro workspace pilots [--all]

# Ask the pilots to stop taking jobs (running jobs are not stopped)
experimaestro workspace pilots --stop
```

See {ref}`slurm-pilots`.

### Migrating from experimaestro 1.x

`workspace migrate v1-to-v2` was removed in 3.0: see
[Workspaces of experimaestro 1.x](experiments/workspace.md#workspaces-of-experimaestro-1-x).

## Difference between two configurations

It is possible to look at the differences (that explain that two tasks have a
different identifier) with `experimaestro jobs diff PARAMS1 PARAMS2`, and at
the reason of an identifier change for a job with
`experimaestro tools deprecated diff JOBPATH`.

## Developer Tools

The `tools` command group gathers helpers for developers of
experimaestro-based code: `check-documentation`, `find-launchers`,
`environments`, `install-skill`, `refactor` and `deprecated`.

### Python environments

```bash
# Environments listed by the current one (experimaestro-envs.json)
experimaestro tools environments [--prefix PATH]

# Also run their tests, and show the interpreter a job would use on this node
experimaestro tools environments --check
```

See {ref}`slurm-python-environments`.

## Refactoring Code

### Convert YAML Files to Python

The `refactor yaml-to-plan` command converts YAML experiment files (or all those of a
folder) to Python files with [plans](experiments/plans/yaml.md#moving-from-yaml-files), and
checks that they give the same specifications:

```bash
# Dry run (default)
experimaestro tools refactor yaml-to-plan myproject/xps

# Write the Python files (next to the YAML files, which are kept)
experimaestro tools refactor yaml-to-plan myproject/xps --perform

# ... and remove the converted YAML files, if they are committed in git
# (--force-remove: even if they are not)
experimaestro tools refactor yaml-to-plan myproject/xps --perform --remove-yaml
```

### Fix Bare Default Values

The `refactor default-values` command rewrites bare default values (refused since 3.0)
to the explicit `field(default=..., ignore_default=True)` syntax:

```bash
# Dry run - shows what would be changed (default)
experimaestro tools refactor default-values /path/to/project

# Actually apply the changes
experimaestro tools refactor default-values /path/to/project --perform
```

This converts patterns like:
```python
x: Param[int] = 23
```

To the explicit form:
```python
x: Param[int] = field(default=23, ignore_default=True)
```

The tool:

- Scans Python files for `Param`, `Meta`, or `Option` annotations with bare default values
- Suggests converting to `field(default=..., ignore_default=True)` to maintain backwards compatibility
- Runs in dry-run mode by default (use `--perform` to apply changes)
- Handles simple single-line defaults; multi-line defaults require manual intervention

## Installing the Agent Skill

Experimaestro ships an [Agent Skill](https://agentskills.io) that provides LLM
coding assistants (Claude Code, Cursor, Gemini CLI, VS Code Copilot, etc.) with
experimaestro best practices and patterns. The skill teaches the assistant how to
correctly write `Config`/`Task` classes, set up experiments, configure launchers, and
more.

### Install

```bash
# Install to ~/.agents/skills/ (open standard, works with all compatible tools)
experimaestro tools install-skill

# Install for a specific tool
experimaestro tools install-skill claude

# Install to multiple targets at once
experimaestro tools install-skill agents claude cursor
```

### Available targets

| Target | Directory | Description |
|--------|-----------|-------------|
| `agents` | `~/.agents/skills/` | Cross-client open standard (default) |
| `claude` | `~/.claude/skills/` | Claude Code |
| `cursor` | `~/.cursor/skills/` | Cursor |

### List targets and status

```bash
experimaestro tools install-skill --list
```

Shows all targets, which tools are detected on your system, and whether the skill
is already installed.

### Updating

Run the same `tools install-skill` command again after upgrading experimaestro to update
the skill to the latest version.

## (Sphinx) Checking undocumented configurations

Use `experimaestro tools check-documentation objects.inv my_package` to check for undocumented members. The `objects.inv` file should be generated by sphinx

## Experiment DAG Visualization

The `dag` command (`experimaestro dag` or `experimaestro experiments dag`) shows
the dependency graph of an experiment run, a serialized object, or an exported
model. It is the same view as the *Graph* tab of the
[web UI](interfaces.md#experiment-dag-visualization), exported as a standalone
HTML page that needs no server, or rendered directly in the terminal or as a
Mermaid diagram.

`experimaestro dag` is a top-level shortcut for `experimaestro experiments dag`.

![Experimaestro DAG Visualization](img/DAG_example.png)

### Key Features

- **Interactive Graph Canvas**: Nodes are coloured by job status; clicking a node
  highlights its ancestors and descendants.
- **Stacked Nodes**: Structurally equivalent nodes (e.g. the same evaluation run on
  many datasets) are stacked into a single visual block with tabbed member selection.
- **Config & Init Task Links**: Configurations (e.g. a trained model) linking tasks,
  as well as initialization tasks (`init_tasks`), can be shown or hidden.
- **Universal Target Resolution**: Inspect active workspace experiments, local
  parameter/object files, exported model directories, or remote Hugging Face Hub repositories.
- **Mermaid Export**: Generate clean GitHub- and HuggingFace-compatible Mermaid flowcharts
  (`flowchart TD`) directly for model cards and READMEs.
- **Interactive Right-Panel Inspector**: Click any node to inspect its full parameter hierarchy,
  recursive sub-configurations, and synthesized Python code.
- **Grid Search Integration**: With workspace experiments wired with
  [Grid Search](experiments/grid_search.md), the graph can be restricted to specific configurations.

### Usage Examples

```bash
# Open an experiment graph in the browser (default)
experimaestro dag my_experiment

# Inspect a standalone serialized file (no workspace needed)
experimaestro dag /path/to/experimaestro.json
experimaestro dag /path/to/params.json

# Inspect a model from a local directory or Hugging Face Hub
experimaestro dag ./my_exported_model/
experimaestro dag VictorMorand/Mice-P-61m

# Output as a Mermaid diagram to stdout or a file (ideal for HF model cards / READMEs)
experimaestro dag VictorMorand/Mice-P-61m --mermaid -
experimaestro dag ./my_model/ --mermaid model_card.md

# Save a standalone, self-contained HTML page
experimaestro dag my_experiment --html dag.html

# List grid search configurations, and print one stage by stage
experimaestro dag my_experiment --list-configs
experimaestro dag my_experiment --tree -c 0
experimaestro dag my_experiment --tree --filter "lr=0.001,kernel_size=3"

# Dump the graph and all its views as JSON
experimaestro dag my_experiment --json -
```

### Options

| Option | Description |
|--------|-------------|
| `TARGET` | Experiment identifier, path to `experimaestro.json` / `params.json` / `objects.jsonl`, exported model directory, or Hugging Face repository ID (e.g. `owner/model`). Looked up in this order: local path, workspace job, Hugging Face Hub (with `huggingface_hub` if installed, otherwise directly over HTTPS, using `HF_TOKEN` or the saved Hugging Face token), workspace experiment. If omitted in a workspace, prompts for an experiment. |
| `-r, --run TEXT` | Run ID (default: current run) |
| `-w, --workspace TEXT` | Workspace ID or directory (default: `experimaestro -w`, or from the settings) |
| `--html PATH` | Save the graph as a standalone, self-contained HTML page |
| `--mermaid PATH` | Save the graph as a Mermaid diagram (`-` for standard output) |
| `--json PATH` | Save the graph and its views as JSON (`-` for standard output) |
| `-t, --tree` | Print the graph stage by stage in the terminal |
| `--list-configs` | List the grid search configurations |
| `-c, --config INTEGER` | With `--tree`, restrict to a configuration (see `--list-configs`) |
| `--filter TEXT` | With `--tree`, restrict to the nodes with these tags (e.g. `lr=0.001,seed=1`) |
| `--all-nodes` | With `--tree`, also show configurations (not only jobs) |
| `--stack / --no-stack` | With `--tree`, stack similar nodes (default: stacked) |

### Interactive Right-Panel Inspector

In both the live Web UI and the standalone HTML export (`--html`), clicking any
node opens an interactive parameter inspector in the right panel:

- **Recursive Sub-Configurations**: Nested `Config` and `Task` instances are
  recursively unfolded into an expandable hierarchical tree, with cycle detection
  (`🔁 [Cycle]`) and shared reference indicators (`↪ [Shared]`).
- **Parameter Categorization**: Parameters are automatically organized into logical
  sections: *Hyperparameters*, *Paths & Outputs*, *Sub-Configurations*, *Collections*,
  and *Init Tasks*.
- **Substring Search & Highlighting**:
  - Typing in the search bar instantly filters parameters and sub-configurations.
  - Matching parameter names and values are visually highlighted in yellow (`<mark>`).
  - Collapsed sub-configurations containing matches are automatically unfolded.
  - A match counter (e.g. `1 of 5 matches`) displays current position, with `▲` / `▼`
    buttons and keyboard shortcuts (`Enter` / `Shift+Enter`) to cycle and scroll between matches.
- **View Modes**:
  - **Tree View**: Interactive expandable parameter hierarchy with per-field copy buttons.
  - **Python View (.C)**: Synthesizes reproducible Python configuration code (e.g. `MyModel.C(...)`)
    ready to paste into experiment scripts.
  - **JSON View**: Full formatted JSON representation of the serialized parameters.
- **Stacked Run Navigation**: When a node represents multiple stacked runs, numeric
  member tabs (`#1`, `#2`, ...) allow inspecting parameters for each individual run.
- **Panel Controls**: Toggle the panel width (`⇤` / `⇥`) for deeper configurations, or
  close it (`✕`) to maximize the canvas.

## Job Parameters Inspector (`experimaestro jobs inspect`)

Experimaestro provides an interactive terminal-based (TUI) parameters inspector built with Textual. It visualizes the hierarchical configuration graph of jobs and serialized objects, with support for cycle detection, relative path resolution, Python code synthesis, and remote workspace job inspection via SSH.

It can inspect jobs of a workspace, standalone `params.json` files, or serialized objects (such as `experimaestro.json` in exported models, or `objects.jsonl`). `experimaestro inspect` is a shortcut for `experimaestro jobs inspect`.

```bash
# Inspect current directory / job
experimaestro inspect

# Inspect a specific job by task name or hash prefix
experimaestro inspect mymodule.MyTask/1822b2b

# Inspect a specific params.json or exported model config directly
experimaestro inspect /path/to/experimaestro.json

# Inspect a job in a remote SSH workspace
experimaestro -w my_cluster inspect mymodule.MyTask/1822b2b
experimaestro --ssh user@cluster:/scratch/experiments inspect 1822b2b
```

For a remote workspace, the inspector runs locally: the job is looked up
through the remote state (as with `monitor`) and its parameters file is
copied into a local cache for the duration of the command.

### Options

The workspace is selected with the root options
`experimaestro [-w WORKSPACE | --workdir PATH | --ssh HOST:PATH] jobs inspect [TARGET]`.

| Option | Description |
|--------|-------------|
| `TARGET` | Job ID or hash prefix (`[task/]hash`), path to `params.json` / `experimaestro.json` / `objects.jsonl`, or job directory (default: `.`) |

### Keybindings

| Key | Action |
|-----|--------|
| `q` / `Esc` | Quit / close active search or modal |
| `/` | Focus search bar to filter nodes by parameter name or value |
| `g` | Toggle parameter grouping (alphabetical vs categorized) |
| `p` | Toggle path display (relative vs absolute) |
| `c` | Copy synthesized Python code snippet to clipboard |
| `s` | Copy selected parameter value or resolved path to clipboard |
| `J` | Toggle raw JSON view |
| `e` | Expand all nodes |
| `c` (on parent) | Collapse all child nodes |
| `?` | Show interactive keyboard shortcuts and help |
