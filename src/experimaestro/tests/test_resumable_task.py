"""Tests for ResumableTask with timeout retry logic"""

import json
from pathlib import Path

import pytest

from experimaestro import field, ResumableTask, Task, Param, GracefulTimeout
from experimaestro.scheduler.workspace import RunMode
from experimaestro.scheduler import JobState, JobFailureStatus
from experimaestro.scheduler.jobs import JobStateError
from experimaestro.scheduler.interfaces import JobState as JobStateClass
from experimaestro.connectors import Process, ProcessState
from experimaestro.connectors.local import LocalConnector
from experimaestro.launchers.direct import DirectLauncher
from experimaestro.commandline import CommandLineJob
from .utils import TemporaryExperiment

# Mark all tests in this module as resumable task tests (depends on tasks)
pytestmark = [
    pytest.mark.resumable,
    pytest.mark.dependency(depends=["mod_tasks"], scope="session"),
]


class MockTimeoutCommandLineJob(CommandLineJob):
    """CommandLineJob that simulates timeouts based on attempt count"""

    def __init__(self, *args, timeout_count=0, checkpoint_file=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.timeout_count = timeout_count
        self.test_checkpoint_file = checkpoint_file

    async def aio_run(self):
        """Override to simulate timeout behavior"""
        # Execute the actual task in a thread
        from experimaestro.utils.asyncio import asyncThreadcheck

        await asyncThreadcheck("execute", self.config.execute)

        # Return a mock process that simulates timeout based on attempt count
        return MockTimeoutProcess(self.test_checkpoint_file, self.timeout_count)

    async def aio_process(self):
        """No existing process"""
        return None


class MockTimeoutProcess(Process):
    """Process that returns TIMEOUT for first N attempts"""

    def __init__(self, checkpoint_file: Path, timeout_count: int):
        self.checkpoint_file = checkpoint_file
        self.timeout_count = timeout_count

    def wait(self) -> int:
        # Always return success (code 0) - timeout detection is in get_job_state
        return 0

    async def aio_state(self, timeout: float | None = None) -> ProcessState:
        return ProcessState.DONE

    def get_job_state(self, code: int) -> "JobState":
        """Return TIMEOUT for first timeout_count attempts"""
        # Read attempt count from checkpoint
        attempt = 1
        if self.checkpoint_file.exists():
            attempt = int(self.checkpoint_file.read_text())

        # Return TIMEOUT for first timeout_count attempts
        if attempt <= self.timeout_count:
            return JobStateError(JobFailureStatus.TIMEOUT)

        return JobState.DONE


class MockTimeoutLauncher(DirectLauncher):
    """Launcher that creates jobs simulating timeouts"""

    def __init__(self, timeout_count: int, checkpoint_file: Path):
        super().__init__(LocalConnector())
        self.timeout_count = timeout_count
        self.checkpoint_file = checkpoint_file


# Monkey-patch the task type to use our mock job
# This is done by overriding the task factory
def create_mock_timeout_task(timeout_count: int, checkpoint_file: Path):
    """Create a task type that uses MockTimeoutCommandLineJob"""

    def mock_job_factory(commandline):
        class MockCommandLineTask:
            def __init__(self, commandline):
                self.commandline = commandline

            def __call__(
                self,
                pyobject,
                *,
                launcher=None,
                workspace=None,
                run_mode=None,
                max_retries=None,
            ):
                return MockTimeoutCommandLineJob(
                    self.commandline,
                    pyobject,
                    launcher=launcher,
                    workspace=workspace,
                    run_mode=run_mode,
                    max_retries=max_retries,
                    timeout_count=timeout_count,
                    checkpoint_file=checkpoint_file,
                )

        return MockCommandLineTask(commandline)

    return mock_job_factory


class CountingResumableTask(ResumableTask):
    """Resumable task that counts execution attempts"""

    checkpoint: Param[Path]

    def execute(self):
        # Count attempts in checkpoint file
        attempt = 1
        if self.checkpoint.exists():
            attempt = int(self.checkpoint.read_text()) + 1

        self.checkpoint.write_text(str(attempt))


class SimpleResumableTask(ResumableTask):
    """Simple resumable task for testing"""

    def execute(self):
        # This would normally contain checkpoint logic
        pass


class SimpleNonResumableTask(Task):
    """Simple non-resumable task for testing"""

    def execute(self):
        pass


def test_resumable_task_has_resumable_flag():
    """Test that ResumableTask instances are correctly identified"""
    with TemporaryExperiment("resumable_flag"):
        launcher = DirectLauncher(LocalConnector())

        # Submit resumable task
        resumable = SimpleResumableTask.C().submit(
            launcher=launcher, run_mode=RunMode.DRY_RUN
        )
        assert resumable.__xpm__.job.resumable is True

        # Submit non-resumable task
        non_resumable = SimpleNonResumableTask.C().submit(
            launcher=launcher, run_mode=RunMode.DRY_RUN
        )
        assert non_resumable.__xpm__.job.resumable is False


def test_max_retries_default():
    """Test that default max_retries is 3"""
    with TemporaryExperiment("max_retries_default"):
        launcher = DirectLauncher(LocalConnector())

        task = SimpleResumableTask.C().submit(
            launcher=launcher, run_mode=RunMode.DRY_RUN
        )

        # Default should be 3 (from workspace settings)
        assert task.__xpm__.job.max_retries == 3
        assert task.__xpm__.job.retry_count == 0


def test_max_retries_custom():
    """Test that custom max_retries parameter is respected"""
    with TemporaryExperiment("max_retries_custom"):
        launcher = DirectLauncher(LocalConnector())

        task = SimpleResumableTask.C().submit(
            launcher=launcher, run_mode=RunMode.DRY_RUN, max_retries=5
        )

        assert task.__xpm__.job.max_retries == 5
        assert task.__xpm__.job.retry_count == 0


def test_max_retries_zero():
    """Test that max_retries=0 is allowed (no retries)"""
    with TemporaryExperiment("max_retries_zero"):
        launcher = DirectLauncher(LocalConnector())

        task = SimpleResumableTask.C().submit(
            launcher=launcher, run_mode=RunMode.DRY_RUN, max_retries=0
        )

        assert task.__xpm__.job.max_retries == 0
        assert task.__xpm__.job.retry_count == 0


def test_resumable_task_succeeds_after_timeouts():
    """Test that a resumable task retries and succeeds after timeouts"""
    with TemporaryExperiment("resumable_timeout_success", timeout_multiplier=9) as xp:
        checkpoint_file = xp.workspace.path / "checkpoint.txt"
        launcher = DirectLauncher(LocalConnector())

        # Create task config
        task_config = CountingResumableTask.C(checkpoint=checkpoint_file)

        # Create mock job directly
        job = MockTimeoutCommandLineJob(
            None,  # commandline not used
            task_config,
            workspace=xp.workspace,
            launcher=launcher,
            max_retries=5,
            timeout_count=2,
            checkpoint_file=checkpoint_file,
        )

        # Set the job on the config
        task_config.__xpm__.job = job

        # Submit to scheduler
        from experimaestro.scheduler import experiment

        experiment.CURRENT.submit(job)

        # Should succeed after 3 attempts (2 timeouts + 1 success)
        state = job.wait()
        assert state == JobState.DONE
        assert job.retry_count == 2
        # Checkpoint should show 3 executions
        assert int(checkpoint_file.read_text()) == 3


def test_resumable_task_fails_after_max_retries():
    """Test that a resumable task fails after exceeding max_retries"""
    with TemporaryExperiment("resumable_timeout_fail", timeout_multiplier=9) as xp:
        checkpoint_file = xp.workspace.path / "checkpoint.txt"
        launcher = DirectLauncher(LocalConnector())

        # Create task config
        task_config = CountingResumableTask.C(checkpoint=checkpoint_file)

        # Create mock job directly
        job = MockTimeoutCommandLineJob(
            None,  # commandline not used
            task_config,
            workspace=xp.workspace,
            launcher=launcher,
            max_retries=3,
            timeout_count=10,
            checkpoint_file=checkpoint_file,
        )

        # Set the job on the config
        task_config.__xpm__.job = job

        # Submit to scheduler
        from experimaestro.scheduler import experiment

        experiment.CURRENT.submit(job)

        # Wait for job to complete (will fail)
        state = job.wait()

        # Verify job failed correctly (must be inside with block, workdir is cleaned up after)
        assert isinstance(state, JobStateError)
        assert state.failure_reason == JobFailureStatus.TIMEOUT
        # retry_count equals max_retries when exhausted (initial + max_retries-1 retries)
        assert job.retry_count == 3
        # Checkpoint should show 3 executions (initial + 2 retries before giving up)
        assert int(checkpoint_file.read_text()) == 3

    assert xp.failed


# =============================================================================
# Tests for JobState.from_path and .failed file format
# =============================================================================


class MockFailingProcess(MockTimeoutProcess):
    """Process whose first N attempts fail with a given reason"""

    def __init__(self, checkpoint_file: Path, count: int, reason: JobFailureStatus):
        super().__init__(checkpoint_file, count)
        self.reason = reason

    def get_job_state(self, code: int) -> "JobState":
        if int(self.checkpoint_file.read_text()) <= self.timeout_count:
            return JobStateError(self.reason)
        return JobState.DONE


class MockFailingCommandLineJob(MockTimeoutCommandLineJob):
    """CommandLineJob whose first ``timeout_count`` attempts fail with
    ``REASON``, writing the ``.failed`` marker as a real job does"""

    REASON = JobFailureStatus.FAILED

    async def aio_run(self):
        await super().aio_run()
        if int(self.test_checkpoint_file.read_text()) <= self.timeout_count:
            self.failedpath.write_text(
                json.dumps({"code": 1, "reason": self.REASON.name.lower()})
            )
        return MockFailingProcess(
            self.test_checkpoint_file, self.timeout_count, self.REASON
        )


class MockTimeoutMarkerCommandLineJob(MockFailingCommandLineJob):
    """CommandLineJob whose first ``timeout_count`` attempts time out"""

    REASON = JobFailureStatus.TIMEOUT


def _mock_job(xp, job_class, *, max_retries, timeout_count):
    checkpoint_file = xp.workspace.path / "checkpoint.txt"
    task_config = CountingResumableTask.C(checkpoint=checkpoint_file)
    job = job_class(
        None,
        task_config,
        workspace=xp.workspace,
        launcher=DirectLauncher(LocalConnector()),
        max_retries=max_retries,
        timeout_count=timeout_count,
        checkpoint_file=checkpoint_file,
    )
    task_config.__xpm__.job = job
    return job, checkpoint_file


def test_resumable_task_failure_is_not_a_retry():
    """A failure that is not a timeout neither counts as a retry nor prevents
    the job from running again when resubmitted"""
    with TemporaryExperiment("resumable_failure_retry", timeout_multiplier=9) as xp:
        job, checkpoint_file = _mock_job(
            xp, MockFailingCommandLineJob, max_retries=3, timeout_count=1
        )

        xp.submit(job)
        state = job.wait()
        assert isinstance(state, JobStateError)
        assert state.failure_reason == JobFailureStatus.FAILED
        assert job.retry_count == 0
        assert int(checkpoint_file.read_text()) == 1

        # Retry count left by earlier versions, which counted every failure
        job.retry_count = 3
        job.write_status()

        # Resubmitted: the job runs again, with a fresh retry count
        xp.submit(job)
        assert job.wait() == JobState.DONE
        assert int(checkpoint_file.read_text()) == 2
        assert job.retry_count == 0


class MockSlurmTimeoutProcess(MockTimeoutProcess):
    """Process of a job terminated at its time limit: the job wrote that it
    was cancelled (on SIGTERM), the launcher knows it timed out"""

    def get_job_state(self, code: int) -> "JobState":
        return JobStateError(JobFailureStatus.TIMEOUT, message="Time limit reached")


class MockReattachedCommandLineJob(MockTimeoutMarkerCommandLineJob):
    """Job whose first attempt was started by an earlier scheduler: the
    scheduler finds its process running, and it then reaches its time limit"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reattached = False

    async def aio_process(self):
        if self.reattached:
            return None
        self.reattached = True

        # The attempt of the earlier scheduler
        from experimaestro.utils.asyncio import asyncThreadcheck

        await asyncThreadcheck("execute", self.config.execute)
        self.path.mkdir(parents=True, exist_ok=True)
        self.failedpath.write_text(json.dumps({"code": 15, "reason": "cancelled"}))
        return MockSlurmTimeoutProcess(self.test_checkpoint_file, self.timeout_count)


def test_resumable_task_reattached_restarts_after_timeout():
    """A resumable task whose running process the scheduler found (started by
    an earlier scheduler) is restarted when it times out"""
    with TemporaryExperiment("resumable_reattached", timeout_multiplier=9) as xp:
        job, checkpoint_file = _mock_job(
            xp, MockReattachedCommandLineJob, max_retries=3, timeout_count=1
        )

        xp.submit(job)
        assert job.wait() == JobState.DONE
        assert job.reattached
        # The reattached attempt, then the restart
        assert int(checkpoint_file.read_text()) == 2
        assert job.retry_count == 1


def test_resumable_task_reattached_timeout_counts_as_retry():
    """The timeout of a reattached process counts as a retry (and is recorded
    in the .failed marker): with no retry left, the job is not restarted"""
    with TemporaryExperiment("resumable_reattached_max", timeout_multiplier=9) as xp:
        job, checkpoint_file = _mock_job(
            xp, MockReattachedCommandLineJob, max_retries=1, timeout_count=2
        )

        xp.submit(job)
        state = job.wait()
        assert isinstance(state, JobStateError)
        assert state.failure_reason == JobFailureStatus.TIMEOUT
        assert int(checkpoint_file.read_text()) == 1
        assert job.retry_count == 1
        assert json.loads(job.failedpath.read_text())["reason"] == "timeout"

    assert xp.failed


def test_resumable_task_retries_exhausted_warning():
    """A job with no retry left is reported by a warning, whose action
    retries it anyway"""
    from experimaestro.scheduler.job_status import retries_summary
    from experimaestro.scheduler.state_status import WarningEvent

    with TemporaryExperiment("resumable_exhausted", timeout_multiplier=9) as xp:
        warnings = []
        scheduler = xp.scheduler
        scheduler.add_listener(
            lambda event: isinstance(event, WarningEvent) and warnings.append(event)
        )

        job, checkpoint_file = _mock_job(
            xp, MockTimeoutMarkerCommandLineJob, max_retries=2, timeout_count=2
        )
        xp.submit(job)
        state = job.wait()
        assert state.failure_reason == JobFailureStatus.TIMEOUT
        assert job.retry_count == 2
        assert int(checkpoint_file.read_text()) == 2
        assert retries_summary(job, state) == "2/2 — exhausted, not restarted"

        assert len(warnings) == 1
        warning = warnings[0]
        assert warning.warning_key == f"retries_exhausted_{job.identifier}"
        assert warning.experiment_id == xp.experiment_id
        assert set(warning.actions) == {"retry", "dismiss"}

        # Retry anyway: the job runs again (and now succeeds)
        scheduler.execute_warning_action(warning.warning_key, "retry")
        assert job.wait() == JobState.DONE
        assert int(checkpoint_file.read_text()) == 3
        assert job.retry_count == 0
        assert retries_summary(job) == "0/2"

        # The state written on disk tells offline UIs the retry limit
        status = json.loads(job.status_path.read_text())
        assert status["max_retries"] == 2


def test_job_state_from_path_json_timeout(tmp_path):
    """Test JobState.from_path reads JSON format with timeout reason"""
    failed_file = tmp_path / "test.failed"
    failed_file.write_text(
        json.dumps({"code": 1, "reason": "timeout", "message": "Graceful"})
    )

    state = JobStateClass.from_path(tmp_path, "test")
    assert isinstance(state, JobStateError)
    assert state.failure_reason == JobFailureStatus.TIMEOUT


def test_job_state_from_path_json_memory(tmp_path):
    """Test JobState.from_path reads JSON format with memory reason"""
    failed_file = tmp_path / "test.failed"
    failed_file.write_text(json.dumps({"code": 1, "reason": "memory"}))

    state = JobStateClass.from_path(tmp_path, "test")
    assert isinstance(state, JobStateError)
    assert state.failure_reason == JobFailureStatus.MEMORY


def test_job_state_from_path_json_dependency(tmp_path):
    """Test JobState.from_path reads JSON format with dependency reason"""
    failed_file = tmp_path / "test.failed"
    failed_file.write_text(json.dumps({"code": 1, "reason": "dependency"}))

    state = JobStateClass.from_path(tmp_path, "test")
    assert isinstance(state, JobStateError)
    assert state.failure_reason == JobFailureStatus.DEPENDENCY


def test_job_state_from_path_json_failed(tmp_path):
    """Test JobState.from_path reads JSON format with failed reason"""
    failed_file = tmp_path / "test.failed"
    failed_file.write_text(json.dumps({"code": 1, "reason": "failed"}))

    state = JobStateClass.from_path(tmp_path, "test")
    assert isinstance(state, JobStateError)
    assert state.failure_reason == JobFailureStatus.FAILED


def test_job_state_from_path_json_unknown_reason(tmp_path):
    """Test JobState.from_path handles unknown reason gracefully"""
    failed_file = tmp_path / "test.failed"
    failed_file.write_text(json.dumps({"code": 1, "reason": "unknown_reason"}))

    state = JobStateClass.from_path(tmp_path, "test")
    assert isinstance(state, JobStateError)
    assert state.failure_reason == JobFailureStatus.FAILED  # Falls back to FAILED


def test_job_state_from_path_legacy_integer_nonzero(tmp_path):
    """Test JobState.from_path reads legacy integer format (non-zero = error)"""
    failed_file = tmp_path / "test.failed"
    failed_file.write_text("1")

    state = JobStateClass.from_path(tmp_path, "test")
    assert isinstance(state, JobStateError)
    assert state.failure_reason == JobFailureStatus.FAILED


def test_job_state_from_path_legacy_integer_zero(tmp_path):
    """Test JobState.from_path reads legacy integer format (zero = done)"""
    failed_file = tmp_path / "test.failed"
    failed_file.write_text("0")

    state = JobStateClass.from_path(tmp_path, "test")
    assert state == JobState.DONE


def test_job_state_from_path_done_file(tmp_path):
    """Test JobState.from_path reads .done file"""
    done_file = tmp_path / "test.done"
    done_file.touch()

    state = JobStateClass.from_path(tmp_path, "test")
    assert state == JobState.DONE


def test_job_state_from_path_no_file(tmp_path):
    """Test JobState.from_path returns None when no file exists"""
    state = JobStateClass.from_path(tmp_path, "test")
    assert state is None


def test_job_state_from_path_done_takes_precedence(tmp_path):
    """Test JobState.from_path prefers .done over .failed"""
    done_file = tmp_path / "test.done"
    done_file.touch()
    failed_file = tmp_path / "test.failed"
    failed_file.write_text(json.dumps({"code": 1, "reason": "failed"}))

    state = JobStateClass.from_path(tmp_path, "test")
    assert state == JobState.DONE


# =============================================================================
# Tests for GracefulTimeout exception
# =============================================================================


class GracefulTimeoutTask(ResumableTask):
    """Task that raises GracefulTimeout"""

    checkpoint: Param[Path]
    should_timeout: Param[bool] = field(default=True, ignore_default=True)

    def execute(self):
        # Count attempts in checkpoint file
        attempt = 1
        if self.checkpoint.exists():
            attempt = int(self.checkpoint.read_text()) + 1
        self.checkpoint.write_text(str(attempt))

        # Raise GracefulTimeout on first attempt if should_timeout is True
        if self.should_timeout and attempt == 1:
            raise GracefulTimeout("Not enough time for another epoch")


# =============================================================================
# Tests for remaining_time() method with mock launcher
# =============================================================================


class MockLauncherWithRemainingTime(DirectLauncher):
    """Mock launcher that provides remaining_time via launcher_info_code()"""

    def __init__(self, remaining_time_value: float | None):
        super().__init__(LocalConnector())
        self.remaining_time_value = remaining_time_value

    def launcher_info_code(self) -> str:
        """Generate code to set up MockLauncherInformation with the specified value"""
        if self.remaining_time_value is None:
            return (
                "    from experimaestro.tests.test_resumable_task import MockLauncherInformation\n"
                "    from experimaestro import taskglobals\n"
                "    taskglobals.Env.instance().launcher_info = MockLauncherInformation(None)\n"
            )
        return (
            "    from experimaestro.tests.test_resumable_task import MockLauncherInformation\n"
            "    from experimaestro import taskglobals\n"
            f"    taskglobals.Env.instance().launcher_info = MockLauncherInformation({self.remaining_time_value})\n"
        )


class MockLauncherInformation:
    """Mock launcher info for testing remaining_time()"""

    def __init__(self, remaining: float | None):
        self._remaining = remaining

    def remaining_time(self) -> float | None:
        return self._remaining


class RemainingTimeTask(ResumableTask):
    """Task that records the remaining_time() value"""

    output_file: Param[Path]

    def execute(self):
        remaining = self.remaining_time()
        self.output_file.write_text(str(remaining) if remaining is not None else "None")


def test_remaining_time_with_mock_launcher():
    """Test remaining_time() works with a mock launcher that provides launcher_info_code()"""
    with TemporaryExperiment("remaining_time", timeout_multiplier=6) as xp:
        output_file = xp.workspace.path / "remaining.txt"
        launcher = MockLauncherWithRemainingTime(remaining_time_value=1234.5)

        task = RemainingTimeTask.C(output_file=output_file).submit(launcher=launcher)

        state = task.__xpm__.job.wait()
        assert state == JobState.DONE

        # Verify the task received the remaining time value
        assert output_file.exists()
        assert output_file.read_text() == "1234.5"


def test_remaining_time_none_with_mock_launcher():
    """Test remaining_time() returns None when launcher has no time limit"""
    with TemporaryExperiment("remaining_time_none", timeout_multiplier=6) as xp:
        output_file = xp.workspace.path / "remaining.txt"
        launcher = MockLauncherWithRemainingTime(remaining_time_value=None)

        task = RemainingTimeTask.C(output_file=output_file).submit(launcher=launcher)

        state = task.__xpm__.job.wait()
        assert state == JobState.DONE

        # Verify the task received None
        assert output_file.exists()
        assert output_file.read_text() == "None"


# =============================================================================
# Tests for run_group_id and carbon accumulation across retries
# =============================================================================


def test_run_group_id_in_state_dict():
    """Unit test: run_group_id round-trips through state_dict / from_state_dict"""
    from experimaestro.scheduler.state_provider import MockJob

    job = MockJob(
        identifier="test-job-id",
        task_id="test.Task",
        path=Path("/tmp/test"),
        state="done",
        starttime=None,
        endtime=None,
        progress=[],
        updated_at="",
        run_group_id="20260301-143022.45",
    )

    d = job.state_dict()
    assert d["run_group_id"] == "20260301-143022.45"

    # Round-trip through from_state_dict
    job2 = MockJob.from_state_dict(d, Path("/tmp"))
    assert job2.run_group_id == "20260301-143022.45"


def test_run_group_id_none_not_in_state_dict():
    """Unit test: run_group_id=None is not included in state_dict"""
    from experimaestro.scheduler.state_provider import MockJob

    job = MockJob(
        identifier="test-job-id",
        task_id="test.Task",
        path=Path("/tmp/test"),
        state="done",
        starttime=None,
        endtime=None,
        progress=[],
        updated_at="",
    )

    d = job.state_dict()
    assert "run_group_id" not in d


def test_previous_carbon_in_state_dict():
    """Unit test: previous_carbon_metrics round-trips through state_dict / from_state_dict"""
    from experimaestro.scheduler.state_provider import CarbonMetricsData, MockJob

    prev_carbon = CarbonMetricsData(
        co2_kg=0.5,
        energy_kwh=1.0,
        duration_s=3600.0,
        region="US",
    )

    job = MockJob(
        identifier="test-job-id",
        task_id="test.Task",
        path=Path("/tmp/test"),
        state="done",
        starttime=None,
        endtime=None,
        progress=[],
        updated_at="",
        previous_carbon_metrics=prev_carbon,
    )

    d = job.state_dict()
    assert "previous_carbon_metrics" in d
    assert d["previous_carbon_metrics"]["co2_kg"] == 0.5
    assert d["previous_carbon_metrics"]["energy_kwh"] == 1.0

    # Round-trip through from_state_dict
    job2 = MockJob.from_state_dict(d, Path("/tmp"))
    assert job2._previous_carbon_metrics is not None
    assert job2._previous_carbon_metrics.co2_kg == 0.5
    assert job2._previous_carbon_metrics.energy_kwh == 1.0
    assert job2._previous_carbon_metrics.duration_s == 3600.0


def test_clear_transient_fields_preserves_run_group_id():
    """Test that _clear_transient_fields preserves run_group_id"""
    from experimaestro.scheduler.state_provider import CarbonMetricsData, MockJob

    job = MockJob(
        identifier="test-job-id",
        task_id="test.Task",
        path=Path("/tmp/test"),
        state="running",
        starttime=None,
        endtime=None,
        progress=[],
        updated_at="",
        run_group_id="20260301-143022.45",
        carbon_metrics=CarbonMetricsData(co2_kg=0.5, energy_kwh=1.0, duration_s=3600.0),
    )

    job._clear_transient_fields()

    # run_group_id should be preserved
    assert job.run_group_id == "20260301-143022.45"
    # carbon_metrics should be cleared and moved to _previous
    assert job.carbon_metrics is None
    assert job._previous_carbon_metrics is not None
    assert job._previous_carbon_metrics.co2_kg == 0.5


def test_clear_transient_fields_accumulates_previous_carbon():
    """Test that _clear_transient_fields accumulates carbon across multiple clears"""
    from experimaestro.scheduler.state_provider import CarbonMetricsData, MockJob

    job = MockJob(
        identifier="test-job-id",
        task_id="test.Task",
        path=Path("/tmp/test"),
        state="running",
        starttime=None,
        endtime=None,
        progress=[],
        updated_at="",
        previous_carbon_metrics=CarbonMetricsData(
            co2_kg=0.3, energy_kwh=0.5, duration_s=1800.0
        ),
        carbon_metrics=CarbonMetricsData(co2_kg=0.2, energy_kwh=0.3, duration_s=1200.0),
    )

    job._clear_transient_fields()

    # Previous should be accumulated (0.3 + 0.2 = 0.5)
    assert job._previous_carbon_metrics is not None
    assert abs(job._previous_carbon_metrics.co2_kg - 0.5) < 1e-9
    assert abs(job._previous_carbon_metrics.energy_kwh - 0.8) < 1e-9
    assert abs(job._previous_carbon_metrics.duration_s - 3000.0) < 1e-9


def test_carbon_metrics_event_run_group_id():
    """Test that CarbonMetricsEvent carries run_group_id"""
    from experimaestro.scheduler.state_status import CarbonMetricsEvent

    event = CarbonMetricsEvent(
        job_id="test-job",
        co2_kg=0.1,
        energy_kwh=0.2,
        run_group_id="20260301-143022.45",
    )

    assert event.run_group_id == "20260301-143022.45"

    # Test JSON round-trip
    json_str = event.to_json()
    from experimaestro.scheduler.state_status import EventBase

    event2 = EventBase.from_dict(json.loads(json_str))
    assert isinstance(event2, CarbonMetricsEvent)
    assert event2.run_group_id == "20260301-143022.45"


def test_carbon_record_run_group_id():
    """Test that CarbonRecord carries run_group_id"""
    from experimaestro.carbon.storage import CarbonRecord

    record = CarbonRecord(
        job_id="test-job",
        task_id="test.Task",
        started_at="2026-03-01T14:30:00",
        ended_at="2026-03-01T15:30:00",
        co2_kg=0.1,
        energy_kwh=0.2,
        cpu_power_w=50.0,
        gpu_power_w=100.0,
        ram_power_w=10.0,
        duration_s=3600.0,
        region="US",
        run_group_id="20260301-143022.45",
    )

    d = record.to_dict()
    assert d["run_group_id"] == "20260301-143022.45"

    record2 = CarbonRecord.from_dict(d)
    assert record2.run_group_id == "20260301-143022.45"


def test_apply_event_sets_run_group_id():
    """Test that apply_event picks up run_group_id from CarbonMetricsEvent"""
    from experimaestro.scheduler.state_provider import MockJob
    from experimaestro.scheduler.state_status import CarbonMetricsEvent

    job = MockJob(
        identifier="test-job-id",
        task_id="test.Task",
        path=Path("/tmp/test"),
        state="running",
        starttime=None,
        endtime=None,
        progress=[],
        updated_at="",
    )

    event = CarbonMetricsEvent(
        job_id="test-job-id",
        co2_kg=0.1,
        energy_kwh=0.2,
        run_group_id="20260301-143022.45",
    )

    job.apply_event(event)

    assert job.run_group_id == "20260301-143022.45"
    assert job.carbon_metrics is not None
    assert job.carbon_metrics.co2_kg == 0.1


def test_resumable_task_gets_run_group_id():
    """Integration test: resumable task that times out gets a run_group_id"""
    with TemporaryExperiment("run_group_id_test", timeout_multiplier=9) as xp:
        checkpoint_file = xp.workspace.path / "checkpoint.txt"
        launcher = DirectLauncher(LocalConnector())

        task_config = CountingResumableTask.C(checkpoint=checkpoint_file)

        job = MockTimeoutCommandLineJob(
            None,
            task_config,
            workspace=xp.workspace,
            launcher=launcher,
            max_retries=5,
            timeout_count=1,
            checkpoint_file=checkpoint_file,
        )

        task_config.__xpm__.job = job

        from experimaestro.scheduler import experiment

        experiment.CURRENT.submit(job)

        state = job.wait()
        assert state == JobState.DONE
        assert job.retry_count == 1

        # run_group_id should be set
        assert job.run_group_id is not None
        assert len(job.run_group_id) == 18  # YYYYMMDD-HHMMSS.MM
