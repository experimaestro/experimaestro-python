# flake8: noqa: T201
"""``experimaestro workspace``: list and clean up workspaces"""

__lazy_modules__ = ["yaml", "experimaestro.scheduler"]  # PEP 810 (Python 3.15+)

import logging
from dataclasses import asdict
from pathlib import Path

import click
from rich_click import RichGroup
import yaml
from termcolor import colored, cprint

from experimaestro.scheduler import job_operations
from experimaestro.settings import get_settings
from experimaestro.utils.disk_usage import folder_size, format_size

from . import RunConfig
from .remote import RemoteCommand


@click.group(cls=RichGroup)
def workspace():
    """Workspaces: list, clean up (alias: ws)"""


@workspace.command(name="list")
@click.option(
    "-v", "--verbose", is_flag=True, help="Display all parameters for each workspace"
)
def list_workspaces(verbose):
    """List workspaces configured in settings.yaml"""
    settings = get_settings()

    if not settings.workspaces:
        cprint("No workspaces configured in settings.yaml", "yellow")
        return

    cprint("Experimaestro workspaces:", "white", attrs=["bold"])
    for ws in settings.workspaces:
        tags = []
        if ws.is_remote:
            tags.append(f"remote: {ws.ssh.host}")

        tags_str = f" [{', '.join(tags)}]" if tags else ""
        cprint(f"- {ws.id}: {ws.path}{tags_str}", "cyan")

        if verbose:
            # Print a structured representation of all workspace parameters
            ws_dict = asdict(ws)
            # Remove redundant ID and path from the verbose dump as they are already printed
            ws_dict.pop("id", None)
            ws_dict.pop("path", None)

            # path is a Path object, which might not serialize cleanly with simple yaml dump in older PyYAML, but asdict() might keep it as Path.
            # We convert Path to str just to be safe.
            def sanitize(d):
                for k, v in list(d.items()):
                    if hasattr(v, "__fspath__"):
                        d[k] = str(v)
                    elif isinstance(v, dict):
                        sanitize(v)
                    elif isinstance(v, list):
                        for i, item in enumerate(v):
                            if hasattr(item, "__fspath__"):
                                v[i] = str(item)
                            elif isinstance(item, dict):
                                sanitize(item)

            sanitize(ws_dict)
            cprint(
                yaml.dump(ws_dict, sort_keys=False, default_flow_style=False), "white"
            )


def _orphans(path: Path, clean: bool, size: bool, include_folders: bool):
    """Check for tasks that are not part of an experimental plan

    Uses the same orphan detection as the TUI (WorkspaceStateProvider.get_orphan_jobs).
    """
    from experimaestro.scheduler.liveness import (
        JobInUseError,
        remove_job_directory,
        remove_removal_leftovers,
    )
    from experimaestro.scheduler.workspace_state_provider import WorkspaceStateProvider
    from experimaestro.utils.disk_usage import folder_size, format_size

    def show(job, prefix=""):
        key = f"{job.task_id}/{job.identifier}"
        if size:
            print(prefix, f"{format_size(folder_size(job.path))}\t{job.path}", sep=None)
        else:
            print(prefix, key, sep=None)

    # Use WorkspaceStateProvider.get_orphan_jobs() - same as TUI
    provider = WorkspaceStateProvider.get_instance(path)
    if clean:
        # Job directories whose removal failed earlier
        if leftovers := remove_removal_leftovers(path / "jobs"):
            print(f"Removed {leftovers} partially removed job folder(s)")
    orphan_jobs = provider.get_orphan_jobs(include_folders=include_folders)

    if not orphan_jobs:
        print("No orphan jobs found.")
        return

    print(f"Found {len(orphan_jobs)} orphan job(s):")
    failed = 0
    for job in orphan_jobs:
        show(job)
        if clean:
            logging.info("Removing data in %s", job.path)
            try:
                remove_job_directory(job)
            except JobInUseError as e:
                print(f"  skipped: {e}")
            except OSError as e:
                failed += 1
                print(f"  failed: {e}")
    if failed:
        print(f"{failed} orphan job(s) could not be removed")


@click.option("--clean", is_flag=True, help="Prune the orphan folders")
@click.option("--size", is_flag=True, help="Show size of each folder")
@click.option(
    "--include-folders/--no-folders",
    default=True,
    help=(
        "Treat jobs reachable through backup/move folders as non-orphan "
        "(default: enabled). Disable to scan only the primary workspace."
    ),
)
@workspace.command(cls=RemoteCommand)
@click.pass_obj
def orphans(cfg: RunConfig, clean: bool, size: bool, include_folders: bool):
    """Check for jobs that are not part of any experiment

    Uses the same orphan detection as the TUI (WorkspaceStateProvider.get_orphan_jobs).
    """
    _orphans(cfg.workspace.path, clean, size, include_folders)


@click.option("--all", "show_all", is_flag=True, help="Also show stopped pilots")
@click.option(
    "--stop",
    is_flag=True,
    help="Ask the pilots to stop taking jobs (running jobs are not stopped)",
)
@workspace.command(cls=RemoteCommand)
@click.pass_obj
def pilots(cfg: RunConfig, show_all: bool, stop: bool):
    """SLURM pilot allocations (beta): pilots and the jobs waiting for one"""
    from datetime import datetime

    from experimaestro.launchers.slurm.pilot import list_pilots, stop_pilots

    path = cfg.workspace.path
    if stop:
        for pilot in stop_pilots(path):
            print(f"Asked pilot {pilot.id} (SLURM job {pilot.slurm_id}) to stop")
        return

    pilots, queued = list_pilots(path)
    colors = {"running": "green", "idle": "yellow", "pending": "cyan"}
    shown = [p for p in pilots if show_all or p.status not in ("stopped", "ended")]
    if not shown and not queued:
        cprint("No pilot", "yellow")
        return

    jobspath = path / "jobs"
    for pilot in shown:
        line = (
            f"{colored(f'{pilot.status:9}', colors.get(pilot.status, 'red'))}"
            f" pilot {pilot.id} (SLURM job {pilot.slurm_id}, pool {pilot.pool})"
        )
        if pilot.end is not None and pilot.status not in ("stopped", "ended"):
            line += f", until {datetime.fromtimestamp(pilot.end):%Y-%m-%d %H:%M}"
        if pilot.job:
            line += f"\n          running {_relative(Path(pilot.job), jobspath)}"
        print(line)
    for job in queued:
        print(
            f"{colored('waiting  ', 'cyan')} {_relative(Path(job.job), jobspath)}"
            f" ({job.time}s, pool {job.pool})"
        )


def _relative(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


@workspace.command("cleanup", cls=RemoteCommand)
@click.pass_obj
def cleanup(cfg: RunConfig):
    """Perform comprehensive workspace cleanup

    Scans the workspace for cleanup issues and presents them interactively:
    - Orphaned experiment events (from crashes)
    - Orphaned job events (from crashes)
    - Stray jobs (running jobs not in latest run)
    - Orphan jobs (finished jobs not in any run)
    - Orphan partials (unused checkpoint directories)

    Safe issues (orphaned events with events_count) are fixed automatically.
    Issues requiring user confirmation are presented interactively.

    Running experiments are silently skipped (not reported).

    Examples:

    \b
    # Run comprehensive workspace cleanup
    experimaestro workspace cleanup
    """
    from experimaestro.scheduler.cleanup import perform_workspace_cleanup
    from experimaestro.scheduler.workspace_state_provider import WorkspaceStateProvider

    workdir = cfg.workspace.path

    cprint("=== Workspace Cleanup ===", "cyan", attrs=["bold"])
    print()

    # Get or create workspace state provider (without automatic cleanup)
    cprint("Initializing workspace...", "cyan")
    provider = WorkspaceStateProvider.get_instance(workdir, no_cleanup=True)

    # Perform cleanup using the unified cleanup function
    cprint("Scanning workspace for cleanup issues...", "cyan")
    warnings, callbacks = perform_workspace_cleanup(
        workdir, auto_fix=True, provider=provider
    )

    if not warnings:
        cprint("✓ No cleanup issues found.", "green")
        return

    # Present warnings interactively
    cprint(
        f"\nFound {len(warnings)} issue(s) requiring confirmation:\n",
        "yellow",
        attrs=["bold"],
    )

    for idx, warning in enumerate(warnings, 1):
        title = warning.context.get("title", "Warning")
        cprint(f"[{idx}] {title}", "yellow", attrs=["bold"])
        print()
        print(warning.description)
        print()

        # Show actions
        if not warning.actions:
            continue

        # Get callbacks for this warning
        warning_callbacks = callbacks.get(warning.warning_key, {})

        # Ask user which action to take
        action_keys = list(warning.actions.keys())
        action_labels = list(warning.actions.values())

        print("  Choose an action:")
        for i, (action_key, action_label) in enumerate(
            zip(action_keys, action_labels), 1
        ):
            print(f"    [{i}] {action_label}")
        print()

        # Get user choice
        while True:
            try:
                choice_str = input(f"  Enter choice [1-{len(action_keys)}]: ").strip()
                choice_idx = int(choice_str) - 1
                if 0 <= choice_idx < len(action_keys):
                    break
                else:
                    cprint(
                        f"  Invalid choice. Please enter 1-{len(action_keys)}.", "red"
                    )
            except (ValueError, EOFError, KeyboardInterrupt):
                cprint("\n  Skipping this warning.", "yellow")
                choice_idx = None
                break

        if choice_idx is not None:
            action_key = action_keys[choice_idx]
            action_label = action_labels[choice_idx]
            callback = warning_callbacks.get(action_key)

            if callback is not None:
                try:
                    cprint(f"\n  Executing: {action_label}...", "cyan")
                    callback()
                    cprint(f"  ✓ {action_label} completed successfully", "green")
                except Exception as e:
                    cprint(f"  ✗ {action_label} failed: {e}", "red")
            else:
                cprint(f"  Skipping (no callback for {action_key})", "yellow")

        print()

    cprint("Cleanup completed.", "green")


@click.option(
    "--kill", is_flag=True, help="Kill running stray jobs (requires --perform)"
)
@click.option(
    "--delete", is_flag=True, help="Delete finished orphan jobs (requires --perform)"
)
@click.option("--perform", is_flag=True, help="Actually perform the operation")
@click.option(
    "--force",
    is_flag=True,
    help="Include the jobs that a run that is not closed may need",
)
@click.option("--size", is_flag=True, help="Show size of each job folder")
@click.option("--fullpath", is_flag=True, help="Show full paths")
@workspace.command(cls=RemoteCommand)
@click.pass_context
def stray(
    ctx,
    kill: bool,
    delete: bool,
    perform: bool,
    force: bool,
    size: bool,
    fullpath: bool,
):
    """Manage stray jobs (running jobs that no experiment needs anymore)

    Stray jobs are running jobs that are not in the latest run of any
    experiment. This can happen when:

    \b
    - An experiment is relaunched with another plan
    - An experiment is deleted while its jobs are running

    The finished orphan jobs (not in any run) are listed too. A killed stray
    job that is part of a former run is not an orphan: it is kept until this
    run is removed (see "experiments runs prune").

    Safety: until the latest run of an experiment has ended normally, the jobs
    it needs are not known (e.g. callbacks may submit jobs), and the running jobs
    of its former runs are left out. Use --force to include them.

    Examples:

    \b
    # List the stray jobs and the finished orphan jobs
    experimaestro workspace stray

    \b
    # List them with their sizes
    experimaestro workspace stray --size

    \b
    # Kill running stray jobs (dry run)
    experimaestro workspace stray --kill

    \b
    # Kill running stray jobs (for real)
    experimaestro workspace stray --kill --perform

    \b
    # Delete the finished orphan jobs
    experimaestro workspace stray --delete --perform

    \b
    # Kill all stray jobs, even if they may be needed, and delete orphan jobs
    experimaestro workspace stray --kill --delete --perform --force
    """
    from experimaestro.scheduler.workspace_state_provider import WorkspaceStateProvider
    from experimaestro.scheduler import JobState

    provider = WorkspaceStateProvider.get_instance(ctx.obj.workspace.path)

    # Stray (running) jobs, and orphan jobs
    stray_jobs, unclosed = provider.find_stray_jobs(include_unclosed=force)
    stray_jobs = [j for j in stray_jobs if j.path and j.path.exists()]

    if unclosed:
        names = ", ".join(unclosed)
        cprint(
            f"The latest run is running, or did not end normally: {names}",
            "yellow",
        )
        if force:
            cprint("Some of the jobs below may still be needed (--force).", "yellow")
        else:
            cprint(
                "Running jobs it may still need are left out "
                "(use --force to include them).",
                "yellow",
            )

    # (the running orphan jobs are either stray, or left out above)
    finished_jobs = [
        j
        for j in provider.get_orphan_jobs()
        if j.path and j.path.exists() and job_operations.check_kill_job(j) is not None
    ]

    if not stray_jobs and not finished_jobs:
        cprint("No stray or orphan jobs found.", "green")
        return

    # Print summary
    print(
        f"Found {len(stray_jobs)} stray (running) and {len(finished_jobs)} orphan (finished) jobs:"
    )
    if stray_jobs:
        cprint(f"  {len(stray_jobs)} stray (running)", "yellow")
    if finished_jobs:
        cprint(f"  {len(finished_jobs)} orphan (finished)", "cyan")
    print()

    # Combine for display (stray first, then finished orphans)
    all_jobs = stray_jobs + finished_jobs

    # Process each job
    killed_count = 0
    deleted_count = 0

    for job in all_jobs:
        job_str = str(job.path) if fullpath else f"{job.task_id}/{job.identifier}"
        state_name = job.state.name if job.state else "UNKNOWN"

        # Determine color based on state
        if job.state and job.state.running():
            state_color = "yellow"
        elif job.state == JobState.DONE:
            state_color = "green"
        elif job.state == JobState.ERROR:
            state_color = "red"
        else:
            state_color = "white"

        # Show job info
        print(colored(f"{state_name:12}{job_str}", state_color), end="")

        # Show size if requested
        if size and job.path and job.path.exists():
            print(f"  [{format_size(folder_size(job.path))}]", end="")

        print()

        # Kill running jobs if requested
        if kill and job_operations.check_kill_job(job) is None:
            if perform:
                outcome = job_operations.kill_job(provider, job)
                if outcome.ok:
                    cprint("  KILLED", "light_red")
                    killed_count += 1
                    if runs := provider.runs_of_job(job):
                        print(f"  Files kept: still referenced by {', '.join(runs)}")
                else:
                    cprint(f"  KILL FAILED: {outcome.message}", "red")
            else:
                cprint("  Would kill (dry run)", "yellow")

        # Delete finished jobs if requested (orphan partials are cleaned once,
        # at the end)
        if (
            delete
            and job in finished_jobs
            and job_operations.check_delete_job(job) is None
        ):
            if perform:
                outcome = job_operations.delete_job(provider, job, cleanup=False)
                if outcome.ok:
                    cprint("  DELETED", "light_red")
                    deleted_count += 1
                else:
                    cprint(f"  DELETE FAILED: {outcome.message}", "red")
            else:
                cprint("  Would delete (dry run)", "yellow")

    # Summary
    print()
    if perform:
        if kill and killed_count > 0:
            cprint(f"Killed {killed_count} running job(s)", "green")
        if delete and deleted_count > 0:
            cprint(f"Deleted {deleted_count} job(s)", "green")
            # Clean up orphan partials after deleting jobs
            provider.cleanup_orphan_partials(perform=True)
    else:
        if kill or delete:
            cprint("Dry run - no changes made. Use --perform to execute.", "yellow")
