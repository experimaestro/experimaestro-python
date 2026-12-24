from pathlib import Path
import os
import signal
import sys
import time
import asyncio
import threading
import concurrent.futures
from types import SimpleNamespace
from experimaestro.connectors import Redirect
from experimaestro.tests.utils import TemporaryExperiment
from experimaestro.connectors.local import LocalConnector
from experimaestro.launchers.slurm import (
    SlurmLauncher,
)
from experimaestro.launchers.slurm.base import (
    BatchSlurmProcess,
    SlurmJobState,
    SlurmOptions,
    SlurmProcessWatcher,
)
from experimaestro.scheduler.base import Scheduler
from experimaestro.scheduler.interfaces import (
    FailureDetails,
    JobFailureStatus,
    PendingInfo,
)
from experimaestro import field, ResumableTask, Param, Task
from experimaestro.scheduler import JobState
import shutil
import pytest
from .common import waitFromSpec, takeback

# Mark all tests in this module as launcher tests
pytestmark = pytest.mark.launchers

BINPATH = Path(__file__).parent / "bin"


@pytest.fixture(scope="session")
def slurmlauncher(tmp_path_factory):
    tmpdir = tmp_path_factory.mktemp("slurm-launcher")
    assert tmpdir.is_dir()

    binpath = tmpdir / "bin"
    (tmpdir / "slurm").mkdir()
    shutil.copytree(BINPATH, binpath)

    launcher = SlurmLauncher(
        connector=LocalConnector.instance(),
        binpath=binpath,
        interval=0.01,
    )
    yield launcher


@pytest.mark.timeout(10)
def test_slurm_ok(slurmlauncher: SlurmLauncher):
    builder = slurmlauncher.processbuilder()
    builder.command = [sys.executable, slurmlauncher.binpath / "test.py"]
    p = builder.start()
    assert p.wait() == 0


@pytest.mark.timeout(10)
def test_slurm_failed(slurmlauncher: SlurmLauncher):
    builder = slurmlauncher.processbuilder()
    builder.command = [sys.executable, slurmlauncher.binpath / "test.py", "--fail"]
    p = builder.start()
    assert p.wait() == 1


@pytest.mark.timeout(10)
def test_slurm_config(tmp_path, slurmlauncher: SlurmLauncher):
    """Test that sbatch is called properly"""
    options = {
        "nodes": 2,
        "gpus_per_node": 3,
        "time": 4,
    }
    launcher = slurmlauncher.config(**options)
    builder = launcher.processbuilder()

    outpath = tmp_path / "out.txt"
    builder.stdout = Redirect.file(outpath)
    builder.command = [sys.executable, slurmlauncher.binpath / "test.py"]
    p = builder.start()
    assert p.wait() == 0

    gotoptions = {}
    for line in outpath.read_text().split("\n"):
        if line != "":
            key, value = line.split("=")
            gotoptions[key] = value

    assert gotoptions == {key: str(value) for key, value in options.items()}


@pytest.mark.timeout(3)
def test_slurm_batchprocess(tmp_path: Path, slurmlauncher: SlurmLauncher):
    waitFromSpec(tmp_path, slurmlauncher)


def test_slurm_takeback(slurmlauncher, tmp_path):
    """Test whether a task can be taken back when running"""
    txp1 = TemporaryExperiment("slurm-takeback-1", workdir=tmp_path / "xp")
    txp2 = TemporaryExperiment("slurm-takeback-2", workdir=tmp_path / "xp")
    datapath = tmp_path / "data"

    takeback(slurmlauncher, datapath, txp1, txp2)


def sigterm_self():
    """Terminate the task as SLURM does (the job is then marked cancelled)"""
    os.kill(os.getpid(), signal.SIGTERM)
    time.sleep(30)  # Interrupted by TaskCancelled


class SigtermTask(Task):
    """A task terminated with SIGTERM, e.g. by scancel"""

    def execute(self):
        sigterm_self()


class SlurmResumableTask(ResumableTask):
    """ResumableTask that simulates timeout on first N attempts for SLURM testing"""

    checkpoint: Param[Path]
    timeout_count: Param[int] = field(default=2, ignore_default=True)
    slurm_jobs_dir: Param[Path]  # Path to mock SLURM jobs directory
    output_file: Param[Path] = field(default=None, ignore_default=True)
    #: Simulate the timeout as SLURM does: SIGTERM (otherwise, by failing)
    sigterm: Param[bool] = field(default=False, ignore_default=True)

    def execute(self):
        import os

        # Read current attempt count from checkpoint
        attempt = 1
        if self.checkpoint.exists():
            attempt = int(self.checkpoint.read_text()) + 1

        print(f"SlurmResumableTask attempt #{attempt}")  # noqa: T201

        # Write updated attempt count
        self.checkpoint.write_text(str(attempt))

        # Simulate timeout for first timeout_count attempts
        if attempt <= self.timeout_count:
            print(f"Simulating SLURM TIMEOUT on attempt {attempt}")  # noqa: T201
            # Create timeout marker file for mock SLURM
            # The marker needs to be named <jobid>.timeout in the SLURM jobs directory
            # Use SLURM_JOB_ID environment variable (set by mock sbatch, like real SLURM)
            job_id = os.environ.get("SLURM_JOB_ID")
            if job_id:
                timeout_marker = self.slurm_jobs_dir / f"{job_id}.timeout"
                timeout_marker.write_text(f"timeout on attempt {attempt}")
            if self.sigterm:
                # SLURM sends SIGTERM when the time limit is reached
                sigterm_self()
            # Exit with error to trigger SLURM timeout handling
            raise RuntimeError(f"Simulated timeout on attempt {attempt}")

        # Success - task completed
        print(f"Task completed successfully on attempt {attempt}")  # noqa: T201
        if self.output_file:
            self.output_file.write_text(f"Completed after {attempt} attempts")


@pytest.mark.timeout(30)
def test_slurm_resumable_task(tmp_path: Path, slurmlauncher: SlurmLauncher):
    """Test that ResumableTask retries and resumes after SLURM timeouts"""
    with TemporaryExperiment(
        "slurm-resumable", workdir=tmp_path / "xp", timeout_multiplier=10.0
    ):
        checkpoint = tmp_path / "checkpoint.txt"
        output_file = tmp_path / "output.txt"

        # Get the SLURM jobs directory from the launcher's binpath
        slurm_jobs_dir = slurmlauncher.binpath.parent / "slurm" / "jobs"

        # Submit task with max_retries to allow multiple timeout retries
        task = SlurmResumableTask.C(
            checkpoint=checkpoint,
            timeout_count=2,  # Timeout on first 2 attempts
            slurm_jobs_dir=slurm_jobs_dir,
            output_file=output_file,
        ).submit(launcher=slurmlauncher, max_retries=5)

        # Wait for the task to complete
        state = task.__xpm__.job.wait()

        # Verify task completed successfully after retries
        assert state == JobState.DONE, f"Task did not complete successfully: {state}"
        assert task.__xpm__.job.retry_count == 2, (
            f"Expected 2 retries, got {task.__xpm__.job.retry_count}"
        )

        # Verify checkpoint shows 3 attempts (2 timeouts + 1 success)
        assert checkpoint.exists(), "Checkpoint file was not created"
        assert int(checkpoint.read_text()) == 3, (
            f"Expected 3 attempts, got {checkpoint.read_text()}"
        )

        # Verify output file was created on success
        assert output_file.exists(), "Output file was not created"
        assert "Completed after 3 attempts" in output_file.read_text()


@pytest.mark.timeout(30)
def test_slurm_timeout_sigterm(tmp_path: Path, slurmlauncher: SlurmLauncher):
    """At the time limit, SLURM terminates the job with SIGTERM: the job is
    marked cancelled, but it timed out — a resumable task is retried, and the
    marker records the timeout"""
    with TemporaryExperiment(
        "slurm-timeout-sigterm", workdir=tmp_path / "xp", timeout_multiplier=10.0
    ):
        checkpoint = tmp_path / "checkpoint.txt"
        task = SlurmResumableTask.C(
            checkpoint=checkpoint,
            timeout_count=1,
            slurm_jobs_dir=slurmlauncher.binpath.parent / "slurm" / "jobs",
            sigterm=True,
            output_file=tmp_path / "output.txt",
        ).submit(launcher=slurmlauncher, max_retries=3)
        assert task.__xpm__.job.wait() == JobState.DONE
        assert task.__xpm__.job.retry_count == 1
        assert int(checkpoint.read_text()) == 2

        # Out of retries: the timeout is recorded in the marker
        checkpoint.unlink()
        task = SlurmResumableTask.C(
            checkpoint=checkpoint,
            timeout_count=10,
            slurm_jobs_dir=slurmlauncher.binpath.parent / "slurm" / "jobs",
            sigterm=True,
            output_file=tmp_path / "output-2.txt",
        ).submit(launcher=slurmlauncher, max_retries=1)
        job = task.__xpm__.job
        state = job.wait()
        assert state.failure_reason == JobFailureStatus.TIMEOUT
        assert JobState.from_path(job.path, job.name).failure_reason == (
            JobFailureStatus.TIMEOUT
        )
        details = FailureDetails.from_path(job.path, job.name)
        assert details.message == "SLURM job time limit reached"
        assert details.job_message == "Job terminated by SIGTERM"


@pytest.mark.timeout(30)
def test_slurm_sigterm_cancelled(tmp_path: Path, slurmlauncher: SlurmLauncher):
    """A job terminated by SIGTERM for another reason (e.g. scancel) stays
    cancelled"""
    with TemporaryExperiment(
        "slurm-sigterm", workdir=tmp_path / "xp", timeout_multiplier=10.0
    ):
        task = SigtermTask.C().submit(launcher=slurmlauncher)
        job = task.__xpm__.job
        assert job.wait().failure_reason == JobFailureStatus.CANCELLED
        details = FailureDetails.from_path(job.path, job.name)
        assert details.message == "Job terminated by SIGTERM"
        assert details.job_message is None


@pytest.mark.timeout(30)
def test_slurm_watcher_race_condition(slurmlauncher: SlurmLauncher):
    """Stress test for SlurmProcessWatcher race conditions.

    This test verifies that concurrent access to the watcher doesn't cause:
    - Premature watcher shutdown
    - Deadlocks
    - Lost notifications
    """
    num_threads = 20
    iterations_per_thread = 10
    errors: list[Exception] = []
    barrier = threading.Barrier(num_threads)

    def worker(thread_id: int):
        """Worker that repeatedly gets/releases the watcher and submits jobs."""
        try:
            barrier.wait()  # Synchronize all threads to start at once
            for i in range(iterations_per_thread):
                # Rapidly get and release the watcher
                with SlurmProcessWatcher.get(slurmlauncher) as watcher:
                    # Do a quick job check to exercise the watcher
                    _ = watcher.getjob(f"nonexistent-{thread_id}-{i}", timeout=0.01)
        except Exception as e:
            errors.append(e)

    # Run workers concurrently
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = [executor.submit(worker, i) for i in range(num_threads)]
        concurrent.futures.wait(futures)

    # Check for errors
    assert not errors, f"Errors during stress test: {errors}"

    # Verify watcher properly cleaned up (no leaked watchers)
    # Poll with timeout since cleanup is asynchronous
    import time

    timeout = 5.0
    start = time.time()
    while slurmlauncher.key in SlurmProcessWatcher.WATCHERS:
        if time.time() - start > timeout:
            assert False, "Watcher was not cleaned up after all users exited"
        time.sleep(0.05)


@pytest.mark.timeout(30)
def test_slurm_concurrent_processes(slurmlauncher: SlurmLauncher):
    """Test that multiple processes can be created and waited on concurrently."""
    num_processes = 5

    # Submit multiple processes
    processes = []
    for _ in range(num_processes):
        builder = slurmlauncher.processbuilder()
        builder.command = [sys.executable, slurmlauncher.binpath / "test.py"]
        processes.append(builder.start())

    # Wait for all processes in parallel threads
    results: list[int | None] = [None] * num_processes
    errors: list[Exception] = []

    def wait_for_process(idx: int):
        try:
            results[idx] = processes[idx].wait()
        except Exception as e:
            errors.append(e)

    threads = [
        threading.Thread(target=wait_for_process, args=(i,))
        for i in range(num_processes)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"Errors waiting for processes: {errors}"
    assert all(r == 0 for r in results), f"Not all processes succeeded: {results}"


@pytest.mark.timeout(30)
def test_slurm_async_concurrent_wait(slurmlauncher: SlurmLauncher):
    """Test that async waiting works correctly with multiple concurrent waiters."""

    async def run_test():
        num_processes = 5

        # Submit multiple processes
        processes = []
        for _ in range(num_processes):
            builder = slurmlauncher.processbuilder()
            builder.command = [sys.executable, slurmlauncher.binpath / "test.py"]
            processes.append(builder.start())

        # Wait for all processes concurrently using asyncio
        results = await asyncio.gather(*[p.aio_wait() for p in processes])

        assert all(r == 0 for r in results), f"Not all processes succeeded: {results}"

    asyncio.run(run_test())


@pytest.mark.timeout(30)
def test_slurm_watcher_reuse_after_cleanup(slurmlauncher: SlurmLauncher):
    """Test that a new watcher is properly created after the previous one cleans up."""
    # First, use and release a watcher
    with SlurmProcessWatcher.get(slurmlauncher) as watcher1:
        _ = watcher1.getjob("test-job", timeout=0.01)

    # Wait for the cleanup
    import time

    deadline = time.time() + 5
    while slurmlauncher.key in SlurmProcessWatcher.WATCHERS:
        assert time.time() < deadline, "the watcher was not cleaned up"
        time.sleep(0.01)

    # Now get a new watcher - should work without issues
    with SlurmProcessWatcher.get(slurmlauncher) as watcher2:
        # Watcher should be running and functional
        assert watcher2.is_alive()
        _ = watcher2.getjob("test-job-2", timeout=0.01)

    # Submit and wait for a real process to confirm everything works
    builder = slurmlauncher.processbuilder()
    builder.command = [sys.executable, slurmlauncher.binpath / "test.py"]
    p = builder.start()
    assert p.wait() == 0


def _job_ended_yesterday(launcher: SlurmLauncher, jobid: str, code: int = 0):
    """A job that sacct only reports when asked for its ID"""
    jobs = launcher.binpath.parent / "slurm" / "jobs"
    jobs.mkdir(exist_ok=True)
    (jobs / f"{jobid}.yesterday").touch()
    (jobs / f"{jobid}.status").write_text(str(code))
    (jobs / f"{jobid}.start").write_text("2000-01-01T23:00:00")


@pytest.mark.timeout(30)
def test_slurm_ended_before_midnight(slurmlauncher: SlurmLauncher):
    """The end of a job that sacct does not list anymore is seen (#334)"""
    _job_ended_yesterday(slurmlauncher, "yesterday-ok")
    _job_ended_yesterday(slurmlauncher, "yesterday-failed", code=1)

    assert BatchSlurmProcess(slurmlauncher, "yesterday-ok").wait() == 0
    failed = BatchSlurmProcess(slurmlauncher, "yesterday-failed")
    assert asyncio.run(failed.aio_wait()) == 1

    # Asked for without waiting (e.g. the pilots)
    with SlurmProcessWatcher.get(slurmlauncher) as watcher:
        while not (state := watcher.getjob("yesterday-ok", wait_for_update=False)):
            time.sleep(0.01)
        assert state.finished()
        # Still known after the next polls
        for _ in range(3):
            assert watcher.getjob("yesterday-ok").finished()


@pytest.mark.timeout(30)
def test_slurm_watcher_survives_errors(slurmlauncher: SlurmLauncher):
    """The watcher goes on (with the states it knows) when sacct fails or cannot
    be started"""
    _job_ended_yesterday(slurmlauncher, "known")
    _job_ended_yesterday(slurmlauncher, "unknown")
    sacct = slurmlauncher.binpath / "sacct"
    moved = slurmlauncher.binpath / "sacct.moved"
    fail = slurmlauncher.binpath.parent / "slurm" / "sacct.fail"

    with SlurmProcessWatcher.get(slurmlauncher) as watcher:
        while not watcher.getjob("known"):
            pass

        fail.touch()
        try:
            for _ in range(3):
                assert watcher.getjob("known").finished()
        finally:
            fail.unlink()

        sacct.rename(moved)
        try:
            for _ in range(3):
                assert watcher.getjob("known").finished()
        finally:
            moved.rename(sacct)

        assert watcher.is_alive()
        assert BatchSlurmProcess(slurmlauncher, "unknown").wait() == 0


def test_slurm_rejection_recorded(tmp_path: Path):
    """A job SLURM refuses to start: the reason is kept in the .failed marker
    written by the scheduler, and shown in the job details"""
    process = BatchSlurmProcess(None, "1234")
    process._last_state = SlurmJobState("PENDING", None, None)
    process._last_state.set_pending_reason("PartitionTimeLimit")

    state = process.get_job_state(1)
    assert state.failure_reason == JobFailureStatus.REJECTED_TIMELIMIT
    assert state.message == "Rejected by SLURM (reason: PartitionTimeLimit)"

    # The job process never ran: the scheduler writes the marker
    job = SimpleNamespace(failedpath=tmp_path / "task.failed")
    Scheduler._write_launcher_failure(job, 1, state)
    assert JobState.from_path(tmp_path, "task").failure_reason == (
        JobFailureStatus.REJECTED_TIMELIMIT
    )
    assert FailureDetails.from_path(tmp_path, "task") == FailureDetails(
        code=1, message="Rejected by SLURM (reason: PartitionTimeLimit)"
    )


@pytest.mark.parametrize(
    "reason, expected",
    [
        ("Priority", PendingInfo("Priority")),
        ("Resources", PendingInfo("Resources")),
        ("QOSMaxJobsPerUserLimit", PendingInfo("QOSMaxJobsPerUserLimit")),
        ("None", None),
        ("", None),
        ("PartitionDown", PendingInfo("PartitionDown", stuck=True)),
        ("JobHeldAdmin", PendingInfo("JobHeldAdmin", stuck=True)),
        ("BadConstraints", PendingInfo("BadConstraints", stuck=True)),
        (
            "ReqNodeNotAvail, UnavailableNodes:n[1-3]",
            PendingInfo(
                "ReqNodeNotAvail",
                stuck=True,
                detail="ReqNodeNotAvail, UnavailableNodes:n[1-3]",
            ),
        ),
        (
            "Nodes required for job are DOWN, DRAINED or reserved for jobs in "
            "higher priority partitions",
            PendingInfo(
                "Nodes required for job are DOWN, DRAINED or reserved for jobs "
                "in higher priority partitions",
                stuck=True,
            ),
        ),
    ],
)
def test_slurm_pending_info(reason: str, expected: PendingInfo | None):
    """The SLURM pending reason, and whether it goes away by itself"""
    state = SlurmJobState("PENDING", None, None)
    state.set_pending_reason(reason)
    assert state.pending_info() == expected


def test_slurm_pending_info_running():
    """A job that runs is not pending (the reason is kept between polls)"""
    state = SlurmJobState("RUNNING", None, None)
    state.reason = "Priority"
    assert state.pending_info() is None


@pytest.mark.parametrize(
    "source, target, expected",
    [
        # Another partition, with its constraint and QoS
        (
            SlurmOptions(partition="gpu", time="1:0:0"),
            SlurmOptions(partition="gpu2", constraint="a100", qos="long", time="1:0:0"),
            ["QOS=long", "Partition=gpu2", "Features=a100"],
        ),
        # A constraint that the target does not have is removed
        (
            SlurmOptions(partition="gpu", constraint="a100", exclude="n1"),
            SlurmOptions(partition="cpu"),
            ["Partition=cpu", "Features=", "ExcNodeList="],
        ),
        (
            SlurmOptions(partition="cpu", mem="4000M", cpus_per_task="4"),
            SlurmOptions(partition="cpu", mem="8000M", cpus_per_task="8"),
            ["MinMemoryNode=8000", "CPUsPerTask=8"],
        ),
        # The memory is given in mebibytes
        (SlurmOptions(mem="4000"), SlurmOptions(mem="8G"), ["MinMemoryNode=8192"]),
        (SlurmOptions(mem="4000"), SlurmOptions(mem="2000K"), ["MinMemoryNode=2"]),
        (SlurmOptions(mem="4000"), SlurmOptions(mem="much"), None),
        # The QoS and the account of the target are the default ones
        (
            SlurmOptions(partition="gpu", qos="long", account="lab"),
            SlurmOptions(partition="gpu"),
            ["Account=", "QOS="],
        ),
        # Nothing to change
        (SlurmOptions(partition="cpu"), SlurmOptions(partition="cpu"), []),
        # Cannot be changed for a pending job
        (SlurmOptions(partition="gpu", gpus=1), SlurmOptions(partition="gpu"), None),
        (
            SlurmOptions(partition="gpu", gpus=1),
            SlurmOptions(partition="gpu2", gpus=2),
            None,
        ),
        # Cannot be removed
        (SlurmOptions(partition="gpu", time="1:00"), SlurmOptions(partition="g"), None),
    ],
)
def test_slurm_options_changes(source, target, expected):
    """Settings changing a pending job to the options of a fallback launcher"""
    assert source.changes(target) == expected


def test_launcher_failure_without_message(tmp_path: Path):
    """No marker is written when the launcher does not explain the failure"""
    job = SimpleNamespace(failedpath=tmp_path / "task.failed")
    Scheduler._write_launcher_failure(job, 1, JobState.ERROR)
    assert not job.failedpath.exists()
