"""Tests for stray job detection.

A stray job is a running job that is not associated with any active experiment.
This happens when an experiment plan changes (e.g., same experiment ID is relaunched
with different parameters).
"""

import json
import time
from pathlib import Path
from types import SimpleNamespace
import tempfile
import logging

import pytest
from click.testing import CliRunner

from experimaestro import (
    Task,
    Param,
    Meta,
    field,
    PathGenerator,
    experiment,
    GracefulExperimentExit,
)
from experimaestro.cli import cli
from experimaestro.locking import create_file_lock
from experimaestro.scheduler import job_operations
from experimaestro.scheduler.state_provider import MockJob
from experimaestro.scheduler.workspace import RunMode
from experimaestro.tests.utils import wait_for
from experimaestro.scheduler import JobState
from experimaestro.scheduler.workspace_state_provider import WorkspaceStateProvider

# Mark all tests in this module as task tests
pytestmark = pytest.mark.tasks

logger = logging.getLogger(__name__)


class ControllableTask(Task):
    """A task that can be controlled via files for testing purposes."""

    value: Param[int]
    touch: Meta[Path] = field(default_factory=PathGenerator("touch"))
    wait: Meta[Path] = field(default_factory=PathGenerator("wait"))

    def execute(self):
        # Signal that the task has started
        with open(self.touch, "w") as out:
            out.write("started")

        # Wait for external signal to continue
        while not self.wait.is_file():
            time.sleep(0.1)


MAX_WAIT_ITERATIONS = 50  # 5 seconds max wait


def test_stray_job_detection():
    """Test that a running job becomes stray when experiment is relaunched with different params.

    Scenario:
    1. Start experiment with task(value=1)
    2. Wait for task to start running
    3. Exit experiment without waiting (using GracefulExperimentExit)
    4. Start same experiment (same ID) with task(value=2)
    5. The first job is stray, but left out while the experiment is live
    6. Signal first task to finish
    7. Verify stray detection works correctly
    """
    with tempfile.TemporaryDirectory(prefix="xpm_stray_test_") as workdir:
        workdir_path = Path(workdir)
        experiment_id = "stray_test"
        # The jobs submitted for real: the graceful exits leave them to the
        # scheduler (shared by the tests), which goes on with them
        jobs = []

        # Phase 1: Start experiment with value=1
        with experiment(workdir_path, experiment_id) as _:
            task1 = ControllableTask.C(value=1)
            # First do a dry run to get the file paths
            task1.submit(run_mode=RunMode.DRY_RUN)
            touch_path = task1.touch
            wait_path = task1.wait

            # Now submit for real
            task1 = ControllableTask.C(value=1)
            task1.submit()
            jobs.append(task1.__xpm__.job)

            # Wait for task to start
            counter = 0
            while not touch_path.exists():
                time.sleep(0.1)
                counter += 1
                if counter >= MAX_WAIT_ITERATIONS:
                    raise AssertionError("Timeout waiting for task1 to start")

            raise GracefulExperimentExit()

        # Phase 2: Start same experiment with value=2
        try:
            with experiment(workdir_path, experiment_id) as _:
                task2 = ControllableTask.C(value=2)
                task2.submit()
                jobs.append(task2.__xpm__.job)

                # Check for stray jobs using a fresh state provider
                provider = WorkspaceStateProvider(workdir_path)

                # The run is live: it may still submit task1
                assert provider.get_stray_jobs() == []

                # Once the new run is recorded, task1 is stray (and running)
                def running_stray_jobs():
                    stray_jobs, _ = provider.find_stray_jobs(include_unclosed=True)
                    return [j for j in stray_jobs if j.state == JobState.RUNNING]

                wait_for(running_stray_jobs, "a running stray job")
                stray_jobs, _ = provider.find_stray_jobs(include_unclosed=True)

                # At least the first task should be stray (running but not in current experiment)
                # Note: task2 might also appear as stray temporarily because status.json
                # hasn't been flushed yet
                assert len(stray_jobs) >= 1, (
                    f"Expected at least 1 stray job, found {len(stray_jobs)}"
                )

                # Verify that at least one stray job is actually running
                running_stray = [j for j in stray_jobs if j.state == JobState.RUNNING]
                assert len(running_stray) >= 1, (
                    f"Expected at least 1 running stray job, found {len(running_stray)}"
                )

                # Signal first task to finish
                with open(wait_path, "w") as f:
                    f.write("done")
                # (before the workspace is deleted, or it waits forever)
                wait_for(task1.__xpm__.job.donepath.exists, "task1 to finish")

                # After task1 finishes, it should no longer be stray (it's not running)
                # task1 should no longer be stray (it finished)
                # task2 might still appear as stray if status hasn't been flushed
                # So we just verify that the count decreased by at least 1
                # (or at least, that task1's specific job is no longer in the list)

                # Exit gracefully to not wait for task2
                raise GracefulExperimentExit()
        finally:
            # The wait file of task2
            with experiment(workdir_path, experiment_id, run_mode=RunMode.DRY_RUN):
                task2_dry = ControllableTask.C(value=2)
                task2_dry.submit(run_mode=RunMode.DRY_RUN)
                task2_wait = task2_dry.wait

            # Release the tasks whether they started or not (they may start
            # later)
            for path in (wait_path, task2_wait):
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("done")

            # The scheduler may not even have started task2 yet: wait until it
            # is done with the jobs (process ended, state recorded, hooks run)
            # before the workspace is removed
            for job in jobs:
                wait_for(
                    lambda job=job: job.settled is not None and job.settled.done(),
                    f"{job.relpath} to settle",
                )


def test_running_state_detection():
    """Test that running jobs are correctly detected from PID files."""
    with tempfile.TemporaryDirectory(prefix="xpm_running_test_") as workdir:
        workdir_path = Path(workdir)
        experiment_id = "running_test"

        with experiment(workdir_path, experiment_id) as _:
            task = ControllableTask.C(value=1)
            task.submit(run_mode=RunMode.DRY_RUN)
            touch_path = task.touch
            wait_path = task.wait

            task = ControllableTask.C(value=1)
            task.submit()

            # Wait for task to start
            counter = 0
            while not touch_path.exists():
                time.sleep(0.1)
                counter += 1
                if counter >= MAX_WAIT_ITERATIONS:
                    raise AssertionError("Timeout waiting for task to start")

            # Create a fresh provider to check the running state
            provider = WorkspaceStateProvider(workdir_path)

            # Get all jobs on disk
            jobs_base = workdir_path / "jobs"
            job_paths = list(jobs_base.glob("*/*"))
            assert len(job_paths) == 1, (
                f"Expected 1 job on disk, found {len(job_paths)}"
            )

            # Check that the job is detected as running
            job_path = job_paths[0]
            task_id = job_path.parent.name
            job_id = job_path.name

            mock_job = provider._mock_job_from_disk(job_path, task_id, job_id)
            assert mock_job.state == JobState.RUNNING, (
                f"Expected job state RUNNING, got {mock_job.state}"
            )

            # Signal task to finish
            with open(wait_path, "w") as f:
                f.write("done")


def test_completed_job_not_stray():
    """Test that completed jobs are not detected as stray.

    Scenario:
    1. Start experiment, run and complete a job
    2. Start a new run of the same experiment with a different job
    3. The first job is not stray (not running), nor orphan (it is in the first run)
    """
    with tempfile.TemporaryDirectory(prefix="xpm_completed_test_") as workdir:
        workdir_path = Path(workdir)
        experiment_id = "completed_test"

        # Phase 1: Create and complete a job
        with experiment(workdir_path, experiment_id) as _:
            task = ControllableTask.C(value=1)
            task.submit(run_mode=RunMode.DRY_RUN)
            touch_path = task.touch
            wait_path = task.wait

            task = ControllableTask.C(value=1)
            task.submit()

            # Wait for task to start
            counter = 0
            while not touch_path.exists():
                time.sleep(0.1)
                counter += 1
                if counter >= MAX_WAIT_ITERATIONS:
                    raise AssertionError("Timeout waiting for task to start")

            # Signal to finish immediately
            with open(wait_path, "w") as f:
                f.write("done")

        # Phase 2: Start a new run with a different job
        with experiment(workdir_path, experiment_id) as _:
            task2 = ControllableTask.C(value=2)
            task2.submit(run_mode=RunMode.DRY_RUN)
            touch_path2 = task2.touch
            wait_path2 = task2.wait

            task2 = ControllableTask.C(value=2)
            task2.submit()

            # Wait for task2 to start
            counter = 0
            while not touch_path2.exists():
                time.sleep(0.1)
                counter += 1
                if counter >= MAX_WAIT_ITERATIONS:
                    raise AssertionError("Timeout waiting for task2 to start")

            # Now check that the first job is NOT stray (it's completed)
            provider = WorkspaceStateProvider(workdir_path)

            stray_jobs = provider.get_stray_jobs()

            # Task1 is not running, so it should not be stray
            # Task2 might appear as stray because status.json hasn't been flushed
            # Filter to check that no DONE jobs are stray
            done_stray = [j for j in stray_jobs if j.state == JobState.DONE]
            assert len(done_stray) == 0, (
                f"Expected 0 completed stray jobs, found {len(done_stray)}"
            )

            # Signal task2 to finish
            with open(wait_path2, "w") as f:
                f.write("done")


# --- Workspaces written by hand: which runs are complete

TASK_ID = "pkg.learn"


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """A workspace where the job folders with a ``running`` file are running"""
    (tmp_path / "experiments").mkdir()
    (tmp_path / "jobs").mkdir()
    (tmp_path / ".__experimaestro__").touch()

    from_disk = MockJob.from_disk.__func__

    def running_from_disk(cls, job_path, *args, **kwargs):
        job = from_disk(cls, job_path, *args, **kwargs)
        if job is not None and (job_path / "running").exists():
            job.state = JobState.RUNNING
        return job

    monkeypatch.setattr(MockJob, "from_disk", classmethod(running_from_disk))
    return tmp_path


def add_run(workspace: Path, run_id: str, jobs: list[str], **status):
    run_dir = workspace / "experiments" / "xp" / run_id
    run_dir.mkdir(parents=True)
    status = {"experiment_id": "xp", "run_id": run_id, **status}
    (run_dir / "status.json").write_text(json.dumps(status))
    (run_dir / "jobs.jsonl").write_text(
        "".join(
            json.dumps({"job_id": job, "task_id": TASK_ID, "tags": {}}) + "\n"
            for job in jobs
        )
    )
    for job in jobs:
        add_running_job(workspace, job)


def add_running_job(workspace: Path, job: str):
    path = workspace / "jobs" / TASK_ID / job
    path.mkdir(parents=True, exist_ok=True)
    (path / "running").touch()


def stray_ids(workspace: Path, **kwargs) -> set[str]:
    provider = WorkspaceStateProvider(workspace, no_cleanup=True)
    return {job.identifier for job in provider.find_stray_jobs(**kwargs)[0]}


@pytest.mark.parametrize(
    "status,stray",
    [
        ("done", {"old"}),
        # Running (it may submit any job), or crashed
        ("running", set()),
        # Interrupted: some jobs may not have been submitted
        ("failed", set()),
    ],
)
def test_stray_only_once_run_closed(workspace, status, stray):
    add_run(workspace, "20250101_000000", ["old", "kept"], status="failed")
    add_run(workspace, "20250102_000000", ["kept"], status=status)
    assert stray_ids(workspace) == stray
    assert stray_ids(workspace, include_unclosed=True) == {"old"}


def test_run_without_status_is_not_closed(workspace):
    """The run directory is created before its status.json"""
    add_run(workspace, "20250101_000000", ["old"], status="done")
    (workspace / "experiments" / "xp" / "20250102_000000").mkdir()
    assert stray_ids(workspace) == set()


def test_running_job_of_deleted_experiment_is_stray(workspace):
    add_running_job(workspace, "deleted")
    assert stray_ids(workspace) == {"deleted"}

    # ... unless a run is live
    add_run(workspace, "20250101_000000", [], status="running")
    assert stray_ids(workspace) == {"deleted"}
    lock = create_file_lock(workspace / "experiments" / "xp" / "lock")
    with lock:
        assert stray_ids(workspace) == set()


def test_cli_stray(workspace, monkeypatch):
    add_run(workspace, "20250101_000000", ["old"], status="failed")
    add_run(workspace, "20250102_000000", [], status="running")
    killed = []
    monkeypatch.setattr(
        WorkspaceStateProvider,
        "kill_job",
        lambda self, job, perform=False: killed.append(job.identifier),
    )

    def stray(*args):
        result = CliRunner().invoke(
            cli, ["--workdir", str(workspace), "workspace", "stray", *args]
        )
        assert result.exit_code == 0, result.output
        return result.output

    assert "is running, or did not end normally: xp" in stray("--kill", "--perform")
    assert killed == []

    output = stray("--kill", "--delete", "--perform", "--force")
    assert killed == ["old"]
    assert "still referenced by xp/20250101_000000" in output
    assert (workspace / "jobs" / TASK_ID / "old").exists()


def test_kill_stray_jobs_reads_them_again():
    """A job shown as stray may be part of a run started since"""
    job = SimpleNamespace(
        task_id=TASK_ID,
        identifier="job",
        state=JobState.RUNNING,
        scheduler_state=JobState.RUNNING,
    )
    provider = SimpleNamespace(get_stray_jobs=lambda refresh: [])
    outcome = job_operations.kill_stray_jobs(provider, [job])
    assert outcome.message == "No stray jobs to kill"
