"""Why a job queued by its launcher is pending

The experiment records the reason given by the launcher (SLURM: ``squeue
%r``) with the job state: a monitor kept open (``WorkspaceStateProvider``, or
the SSH client of a remote workspace) and a monitor started later show it,
until the job starts.

A job that stays queued for a reason that does not go away by itself is moved
to the fallback launchers of its launcher.
"""

import json

import shutil
from pathlib import Path

import pytest

from experimaestro.connectors.local import LocalConnector
from experimaestro.launchers.slurm import SlurmLauncher, SlurmOptions
from experimaestro.scheduler.interfaces import PendingInfo
from experimaestro.scheduler.job_status import display_state
from experimaestro.scheduler.state_provider import StateProvider
from experimaestro.scheduler.workspace_state_provider import WorkspaceStateProvider

from .test_relaunch_jobs_list import (
    SLURM_BIN,
    ssh_provider,
    submit,
    workspace_provider,
)
from .utils import TemporaryExperiment, wait_for

pytestmark = pytest.mark.tasks

NAME = "pending-reason"


def pending(provider: StateProvider) -> dict[str, tuple[str, PendingInfo | None]]:
    """Jobs of the current run: name -> displayed state and why it is queued"""
    experiment = provider.get_experiment(NAME)
    tags = provider.get_tags_map(NAME)
    return {
        str(tags.get(job.identifier, {}).get("name", job.identifier)): (
            display_state(job, experiment).name,
            job.pending,
        )
        for job in provider.get_jobs(NAME)
    }


def fresh_view(workdir: Path) -> dict[str, tuple[str, PendingInfo | None]]:
    """What a monitor started now shows"""
    provider = WorkspaceStateProvider(workdir, no_cleanup=True)
    try:
        return pending(provider)
    finally:
        provider.close()


@pytest.mark.parametrize("make_provider", [workspace_provider, ssh_provider])
def test_pending_reason_is_shown(tmp_path, make_provider):
    workdir, control = tmp_path / "workdir", tmp_path / "control"
    workdir.mkdir()
    control.mkdir()

    # Mock SLURM: the jobs are pending while the "hold" file exists, for the
    # reason given by the "reason" file
    shutil.copytree(SLURM_BIN, tmp_path / "bin")
    slurm = tmp_path / "slurm"
    slurm.mkdir()
    hold, reason = slurm / "hold", slurm / "reason"
    launcher = SlurmLauncher(
        connector=LocalConnector.instance(),
        binpath=tmp_path / "bin",
        interval=0.01,
    )

    provider = make_provider(workdir)
    provider.watch(object(), {NAME})
    hold.touch()
    reason.write_text("PartitionDown")
    try:
        with TemporaryExperiment(NAME, workdir=workdir, timeout_multiplier=6) as xp:
            try:
                submit(control, "held", launcher=launcher)

                # The nodes are down: the job may not start by itself
                expected = {"held": ("scheduled", PendingInfo("PartitionDown", True))}
                wait_for(lambda: pending(provider) == expected, what="stuck job")
                wait_for(
                    lambda: fresh_view(workdir) == expected,
                    what="stuck job (monitor started now)",
                )

                # The reason changes
                reason.write_text("ReqNodeNotAvail, UnavailableNodes:n[1-3]")
                expected = {
                    "held": (
                        "scheduled",
                        PendingInfo(
                            "ReqNodeNotAvail",
                            True,
                            "ReqNodeNotAvail, UnavailableNodes:n[1-3]",
                        ),
                    )
                }
                wait_for(lambda: pending(provider) == expected, what="other reason")

                reason.write_text("Priority")
                expected = {"held": ("scheduled", PendingInfo("Priority"))}
                wait_for(lambda: pending(provider) == expected, what="waiting")
                wait_for(
                    lambda: fresh_view(workdir) == expected,
                    what="waiting (monitor started now)",
                )
            finally:
                hold.unlink()

            # The job runs: it is not pending anymore
            expected = {"held": ("running", None)}
            wait_for(lambda: pending(provider) == expected, what="running job")
            assert fresh_view(workdir) == expected

            (control / "release-held").touch()
            xp.wait()

        wait_for(lambda: pending(provider) == {"held": ("done", None)}, what="job done")
    finally:
        hold.unlink(missing_ok=True)
        (control / "release-held").touch()
        provider.close()


def slurm_launcher(
    tmp_path: Path, *partitions: str, delay: float, threshold: int | None = None
) -> SlurmLauncher:
    """Mock SLURM launcher for the first partition, with the other ones as
    fallbacks (threshold: stuck jobs after which a partition is skipped)"""
    launchers = [
        SlurmLauncher(
            connector=LocalConnector.instance(),
            binpath=tmp_path / "bin",
            interval=0.01,
            options=SlurmOptions(partition=partition),
        )
        for partition in partitions
    ]
    launcher = launchers[0]
    launcher.fallbacks = list(launchers[1:])
    launcher.fallback_delay = delay
    if threshold is not None:
        launcher.fallback_threshold = threshold
    return launcher


def test_stuck_job_moves_to_fallback_launchers(tmp_path):
    workdir, control = tmp_path / "workdir", tmp_path / "control"
    workdir.mkdir()
    control.mkdir()

    # Mock SLURM: the jobs are pending while the "hold" file exists; the
    # partitions named "down..." are down, and "invalid" does not exist
    shutil.copytree(SLURM_BIN, tmp_path / "bin")
    slurm = tmp_path / "slurm"
    slurm.mkdir()
    hold, changes = slurm / "hold", slurm / "scontrol.log"
    hold.touch()
    (slurm / "reason").write_text("PartitionDown")

    def partition(task) -> str:
        return task.__xpm__.job.launcher.options.partition

    try:
        with TemporaryExperiment(NAME, workdir=workdir, timeout_multiplier=6) as xp:
            try:
                launcher = slurm_launcher(
                    tmp_path, "down1", "invalid", "down2", "ok", "spare", delay=0.3
                )
                held = submit(control, "held", launcher=launcher)
                job = held.__xpm__.job
                wait_for(lambda: job.pidpath.is_file(), what="job submitted")
                slurm_id = json.loads(job.pidpath.read_text())["pid"]
                assert partition(held) == "down1"

                # The job is stuck: it is moved to the first fallback that
                # SLURM accepts, and again since that one is down as well
                wait_for(lambda: partition(held) == "ok", what="job moved")
                assert changes.read_text().splitlines() == [
                    f"JobId={slurm_id} Partition=down2",
                    f"JobId={slurm_id} Partition=ok",
                ]
                wait_for(
                    lambda: job.pending == PendingInfo("Priority"),
                    what="job not stuck anymore",
                )
                # ... and is the same SLURM job
                assert json.loads(job.pidpath.read_text())["pid"] == slurm_id

                # A job launched now does not go through the partition that
                # is down, when one stuck job is enough to skip it
                other = submit(
                    control,
                    "block",
                    launcher=slurm_launcher(
                        tmp_path, "down1", "ok", delay=600, threshold=1
                    ),
                )
                wait_for(
                    lambda: other.__xpm__.job.pidpath.is_file(), what="job submitted"
                )
                assert partition(other) == "ok"
                assert (
                    "--partition=ok"
                    in other.__xpm__.job.path.joinpath("block.sh").read_text()
                )

                # ... but it does by default (3 stuck jobs in a row)
                third = submit(
                    control,
                    "ok",
                    launcher=slurm_launcher(tmp_path, "down1", "ok", delay=600),
                )
                wait_for(
                    lambda: third.__xpm__.job.pidpath.is_file(), what="job submitted"
                )
                assert partition(third) == "down1"
            finally:
                hold.unlink()

            (control / "release-held").touch()
            (control / "release-block").touch()
            xp.wait()

        # The job stayed where it was once not stuck
        assert len(changes.read_text().splitlines()) == 2
    finally:
        hold.unlink(missing_ok=True)
        for name in ("held", "block"):
            (control / f"release-{name}").touch()
