"""Command line parsing"""

import os
from datetime import datetime
from pathlib import Path
import signal
import sys
import json
import threading
import time
import traceback
from typing import TYPE_CHECKING
from experimaestro.notifications import progress, report_eoj, start_of_job
from experimaestro.utils.multiprocessing import delayed_shutdown
from experimaestro.exceptions import GracefulTimeout, TaskCancelled
from experimaestro.locking import JobDependencyLocks, create_file_lock
from .core.types import ObjectType
from experimaestro.utils import logger
from experimaestro.utils.atomic import atomic_write_json
from experimaestro.utils.crashpoints import crashpoint
from experimaestro.core.objects import ConfigInformation
import experimaestro.taskglobals as taskglobals
from experimaestro.taskglobals import (
    ENV_FOLDER_CHECK_INTERVAL,
    ENV_FOLDER_REMOVED_GRACE,
)
import atexit

if TYPE_CHECKING:
    import filelock

    from experimaestro.scheduler.state_provider import CarbonMetricsData, MockJob


def parse_commandline(argv=None):
    """Called when executing a task"""
    if argv is None:
        argv = sys.argv[1:]
    taskid, params = argv
    tasktype = ObjectType.REGISTERED[taskid]
    with open(params, "r") as fp:
        params = json.load(fp)
        ConfigInformation.LOADING = True
        task = tasktype(**params)
        ConfigInformation.LOADING = False
        task.execute()


def run(parameters: Path):
    with open(parameters, "r") as fp:
        params = json.load(fp)
        ConfigInformation.check_params_version(params, source=str(parameters))

        env = taskglobals.Env.instance()
        env.wspath = Path(params["workspace"])
        env.taskpath = parameters.parent

        task = ConfigInformation.fromParameters(params["objects"])
        task.__taskdir__ = Path.cwd()

        # Store task reference for signal handlers (graceful termination)
        env.current_task = task

        # Notify that the task has started
        progress(0)

        # Execute the task
        task.execute()


#: Defaults of the job folder check (see ``TaskRunner._watch_folder``)
DEFAULT_FOLDER_CHECK_INTERVAL = 10.0

DEFAULT_FOLDER_REMOVED_GRACE = 30.0


def _env_seconds(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        logger.warning("Invalid %s value %r", name, value)
        return default


def rmfile(path: Path):
    if path.is_file():
        logger.debug("Removing file %s", path)
        path.unlink()


# =============================================================================
# Carbon Tracking Integration
# =============================================================================


def _init_carbon_tracking(
    workspace_path: Path,
    task_path: Path,
    job_id: str,
    carbon_settings: dict | None = None,
    previous_carbon: "CarbonMetricsData | None" = None,
    run_group_id: str = "",
) -> tuple["CarbonTracker | None", "threading.Thread | None", "threading.Event | None"]:
    """Initialize carbon tracking for a job.

    Args:
        workspace_path: Path to the workspace.
        task_path: Path to the task directory.
        job_id: Job identifier.
        carbon_settings: Carbon settings dict from params.json (preferred), or None
            to use default settings.

    Returns:
        Tuple of (tracker, reporter_thread, stop_event) or (None, None, None) if unavailable.
    """
    try:
        from experimaestro.carbon import create_tracker, is_available
        from experimaestro.settings import CarbonSettings

        # Use provided settings or defaults
        if carbon_settings is None:
            carbon_settings = {}
        settings = CarbonSettings(**carbon_settings)

        if not settings.enabled:
            logger.debug("Carbon tracking disabled in settings")
            return None, None, None

        if not is_available():
            logger.debug("CodeCarbon not installed, carbon tracking unavailable")
            return None, None, None

        # Create tracker with settings
        tracker = create_tracker(
            country_iso_code=settings.country_iso_code,
            region=settings.region,
        )

        # Start tracking
        tracker.start()
        logger.info("Carbon tracking started")

        # Set up in environment
        env = taskglobals.Env.instance()
        env.carbon_tracker = tracker

        # Create periodic reporter thread
        stop_event = threading.Event()
        reporter_thread = threading.Thread(
            target=_carbon_reporter_loop,
            args=(
                tracker,
                workspace_path,
                task_path,
                job_id,
                settings.report_interval_s,
                stop_event,
                previous_carbon,
                run_group_id,
            ),
            daemon=True,
            name="carbon-reporter",
        )
        reporter_thread.start()

        return tracker, reporter_thread, stop_event

    except Exception as e:
        logger.warning("Failed to initialize carbon tracking: %s", e)
        return None, None, None


def _carbon_reporter_loop(
    tracker,
    workspace_path: Path,
    task_path: Path,
    job_id: str,
    interval_s: float,
    stop_event: threading.Event,
    previous_carbon: "CarbonMetricsData | None" = None,
    run_group_id: str = "",
):
    """Background thread that periodically emits carbon metrics events.

    Args:
        tracker: Carbon tracker instance.
        workspace_path: Path to the workspace.
        task_path: Path to the task directory.
        job_id: Job identifier.
        interval_s: Reporting interval in seconds.
        stop_event: Event to signal thread termination.
        previous_carbon: Carbon metrics from previous runs (for accumulation).
        run_group_id: Run group ID linking retries together.
    """
    from experimaestro.scheduler.state_status import CarbonMetricsEvent, JobEventWriter

    task_id = task_path.parent.name

    # Get shared event writer for this job (same instance as progress reporter)
    try:
        event_writer = JobEventWriter.get(
            workspace_path, task_id, job_id, 0, job_path=task_path
        )
    except Exception as e:
        logger.warning("Failed to create carbon event writer: %s", e)
        return

    # Offsets from previous runs for accumulation
    prev_co2 = previous_carbon.co2_kg if previous_carbon else 0.0
    prev_energy = previous_carbon.energy_kwh if previous_carbon else 0.0
    prev_duration = previous_carbon.duration_s if previous_carbon else 0.0

    try:
        while not stop_event.wait(timeout=interval_s):
            try:
                metrics = tracker.get_current_metrics()
                event = CarbonMetricsEvent(
                    job_id=job_id,
                    co2_kg=metrics.co2_kg + prev_co2,
                    energy_kwh=metrics.energy_kwh + prev_energy,
                    cpu_power_w=metrics.cpu_power_w,
                    gpu_power_w=metrics.gpu_power_w,
                    ram_power_w=metrics.ram_power_w,
                    duration_s=metrics.duration_s + prev_duration,
                    region=metrics.region,
                    is_final=False,
                    run_group_id=run_group_id,
                )
                event_writer.write_event(event)
                logger.debug(
                    "Carbon metrics: %.4f kg CO2, %.4f kWh",
                    metrics.co2_kg + prev_co2,
                    metrics.energy_kwh + prev_energy,
                )
            except Exception as e:
                logger.debug("Failed to emit carbon metrics: %s", e)

        # Write one final periodic update before exiting (before the main thread writes is_final=True)
        try:
            metrics = tracker.get_current_metrics()
            event = CarbonMetricsEvent(
                job_id=job_id,
                co2_kg=metrics.co2_kg + prev_co2,
                energy_kwh=metrics.energy_kwh + prev_energy,
                cpu_power_w=metrics.cpu_power_w,
                gpu_power_w=metrics.gpu_power_w,
                ram_power_w=metrics.ram_power_w,
                duration_s=metrics.duration_s + prev_duration,
                region=metrics.region,
                is_final=False,
                run_group_id=run_group_id,
            )
            event_writer.write_event(event)
            logger.debug("Final periodic carbon metrics written before shutdown")
        except Exception as e:
            logger.debug("Failed to emit final periodic carbon metrics: %s", e)
    finally:
        # Don't close — writer is shared with progress reporter.
        # The progress reporter's eoj() will archive and close.
        event_writer.flush()


def _stop_carbon_tracking(
    tracker,
    reporter_thread: "threading.Thread | None",
    stop_event: "threading.Event | None",
    workspace_path: Path,
    task_path: Path,
    job_id: str,
    task_id: str,
    start_time: datetime,
    mock_job: "MockJob",
    previous_carbon: "CarbonMetricsData | None" = None,
    run_group_id: str = "",
):
    """Stop carbon tracking and record final metrics.

    Args:
        tracker: Carbon tracker instance.
        reporter_thread: Periodic reporter thread.
        stop_event: Event to signal thread termination.
        workspace_path: Path to the workspace.
        task_path: Path to the task directory.
        job_id: Job identifier.
        task_id: Task type identifier.
        start_time: Job start time.
        mock_job: MockJob to apply the carbon event to.
        previous_carbon: Carbon metrics from previous runs (for accumulation).
        run_group_id: Run group ID linking retries together.
    """
    if tracker is None:
        return

    # Stop reporter thread
    if stop_event is not None:
        stop_event.set()
    if reporter_thread is not None:
        reporter_thread.join(timeout=5.0)

    try:
        # Stop tracker and get final metrics
        metrics = tracker.stop()
        logger.info(
            "Carbon tracking stopped: %.4f kg CO2, %.4f kWh, %.0f s",
            metrics.co2_kg,
            metrics.energy_kwh,
            metrics.duration_s,
        )

        # Record to carbon storage first (per-run values, NOT accumulated)
        from experimaestro.carbon.storage import CarbonRecord, CarbonStorage

        record = CarbonRecord(
            job_id=job_id,
            task_id=task_id,
            started_at=start_time.isoformat(),
            ended_at=datetime.now().isoformat(),
            co2_kg=metrics.co2_kg,
            energy_kwh=metrics.energy_kwh,
            cpu_power_w=metrics.cpu_power_w,
            gpu_power_w=metrics.gpu_power_w,
            ram_power_w=metrics.ram_power_w,
            duration_s=metrics.duration_s,
            region=metrics.region,
            run_group_id=run_group_id,
        )

        written = False
        try:
            storage = CarbonStorage(workspace_path)
            storage.write_record(record)
            written = True
        except Exception as storage_error:
            logger.warning(
                "Failed to write carbon record to storage: %s", storage_error
            )

        # Emit final carbon event with written status
        from experimaestro.scheduler.state_status import (
            CarbonMetricsEvent,
            JobEventWriter,
        )

        task_id_from_path = task_path.parent.name
        # Compute accumulated values for the event (includes previous runs)
        prev_co2 = previous_carbon.co2_kg if previous_carbon else 0.0
        prev_energy = previous_carbon.energy_kwh if previous_carbon else 0.0
        prev_duration = previous_carbon.duration_s if previous_carbon else 0.0

        event_writer = JobEventWriter.get(
            workspace_path, task_id_from_path, job_id, 0, job_path=task_path
        )
        try:
            event = CarbonMetricsEvent(
                job_id=job_id,
                co2_kg=metrics.co2_kg + prev_co2,
                energy_kwh=metrics.energy_kwh + prev_energy,
                cpu_power_w=metrics.cpu_power_w,
                gpu_power_w=metrics.gpu_power_w,
                ram_power_w=metrics.ram_power_w,
                duration_s=metrics.duration_s + prev_duration,
                region=metrics.region,
                is_final=True,
                written=written,
                run_group_id=run_group_id,
            )
            event_writer.write_event(event)

            # Apply event to MockJob so it's included in status.json
            mock_job.apply_event(event)
        finally:
            # Don't close — writer is shared with progress reporter.
            # The progress reporter's eoj() will archive and close.
            event_writer.flush()

    except Exception as e:
        logger.warning("Failed to finalize carbon tracking: %s", e)

    # Clear from environment
    env = taskglobals.Env.instance()
    env.carbon_tracker = None


# Type hint for optional import
try:
    from experimaestro.carbon.base import CarbonTracker
except ImportError:
    CarbonTracker = None  # type: ignore


#: Maximum length of the exception message recorded in the ``.failed`` marker
MAX_FAILURE_MESSAGE = 2000


def exception_details(e: BaseException) -> dict[str, str]:
    """Message and location of an exception, for the ``.failed`` marker

    The location is the innermost frame of the traceback, where the
    exception was raised (the full traceback is in the job's stderr).
    """
    message = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
    if len(message) > MAX_FAILURE_MESSAGE:
        message = message[: MAX_FAILURE_MESSAGE - 1] + "…"
    location = ""
    if frames := traceback.extract_tb(e.__traceback__):
        frame = frames[-1]
        location = f"{frame.filename}:{frame.lineno} in {frame.name}"
    return {"message": message, "location": location}


class TaskRunner:
    """Runs a task, after locking"""

    def __init__(self, scriptpath: str, lockfiles: list[str]):
        # Sets the working directory
        self.scriptpath = Path(scriptpath)
        self.pidfile = self.scriptpath.with_suffix(".pid")
        self.lockfiles = lockfiles
        self.donepath = self.scriptpath.with_suffix(".done")
        self.failedpath = self.scriptpath.with_suffix(".failed")
        self.started = False
        self.locks: list[filelock.FileLock] = []
        self.dynamic_locks = JobDependencyLocks()
        env = taskglobals.Env.instance()
        env.taskpath = self.scriptpath.parent

        self.cleaned = False
        self._cleanup_lock = threading.Lock()

        # Set when SIGTERM/SIGINT received - prevents marking task as done
        # if task catches and suppresses TaskCancelled
        self._cancelled = False

        # The outcome marker (.done or .failed) published by this run: the
        # first one wins, and .done is never written after a cancellation
        # (see filesystem-protocol.md, I3)
        self._outcome: str | None = None
        self._outcome_lock = threading.Lock()

        # Background thread spawned by the SIGTERM handler to write the .failed
        # file and release locks. The main thread joins it before exiting so the
        # interpreter shutdown does not kill it mid-write (see _join_cleanup_thread).
        self._cleanup_thread: "threading.Thread | None" = None

        # Carbon tracking state
        self._carbon_tracker = None
        self._carbon_reporter_thread = None
        self._carbon_stop_event = None
        self._job_start_time: datetime | None = None
        self._previous_carbon: "CarbonMetricsData | None" = None
        self._run_group_id: str = ""

        # MockJob for tracking state (loaded from status.json)
        self._mock_job: "MockJob | None" = None

        # Set when the job folder was removed while the job runs: nothing
        # can be written there any more
        self.folder_removed = False

    def _watch_folder(self, interval: float, grace: float):
        """Stops the job when its folder is removed

        A job whose folder was deleted (e.g. by ``experimaestro jobs
        delete``, or a workspace removed by hand) can no longer publish
        anything: it is cancelled as by SIGTERM (the task gets a
        ``TaskCancelled``), then killed if it does not end within
        ``grace`` seconds. The folder must be missing for two
        checks in a row, so that a transient error (NFS) does not stop it.
        """
        folder = self.scriptpath.parent
        missing = 0
        while True:
            time.sleep(interval)
            if folder.is_dir():
                missing = 0
                continue
            missing += 1
            if missing < 2:
                continue

            logger.warning("The job folder %s was removed: stopping the job", folder)
            self.folder_removed = True
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(grace)
            logger.warning("The job did not end after its folder was removed")
            os._exit(1)

    def _load_mock_job(self) -> "MockJob":
        """Load MockJob from disk for state tracking."""
        from experimaestro.scheduler.state_provider import MockJob

        workdir = self.scriptpath.parent
        job_id = workdir.name
        task_id = workdir.parent.name

        return MockJob.from_disk(workdir, task_id, job_id)

    def _update_status_running(self) -> None:
        """Update status.json to 'running' state before writing event files."""
        from experimaestro.scheduler.execution import ExecutionInfo
        from experimaestro.scheduler.interfaces import JobState

        try:
            mock_job = self._load_mock_job()
            mock_job.set_state(JobState.RUNNING)
            # Where the job runs (hosts, allocated resources)
            mock_job.execution = ExecutionInfo.current()
            mock_job.write_status()
        except Exception as e:
            logger.warning("Failed to update status.json to running: %s", e)

    def _write_status(self) -> None:
        """Write status.json from MockJob state (while still holding locks)."""
        if self._mock_job is None:
            return

        try:
            self._mock_job.write_status()
        except Exception as e:
            logger.warning("Failed to write status.json: %s", e)

    def _publish_outcome(self, kind: str, write) -> bool:
        """Publish the outcome marker of this run, once

        ``kind`` is ``"done"`` or ``"failed"``; ``write`` writes the marker.
        Only the first outcome is published, and ``.done`` is refused once
        the job has been cancelled (the SIGTERM handler runs in another
        thread, hence the lock).

        Returns:
            Whether the marker was written
        """
        with self._outcome_lock:
            if self._outcome is not None or self.folder_removed:
                return False
            if kind == "done" and self._cancelled:
                logger.info("Job cancelled: not marking it as done")
                return False
            write()
            self._outcome = kind
            return True

    def write_done(self):
        """Write the ``.done`` marker, with the number of dynamic outputs

        The scheduler uses the count to know when it has read all of them,
        even if the file system shows it the end of the outputs file late.
        Written atomically so that the marker never appears empty, and
        before the job lock is released (I2).
        """
        from experimaestro.scheduler.dynamic_outputs import count_task_outputs

        def write():
            outputs_path = taskglobals.Env.instance().xpm_path / "task-outputs.jsonl"
            atomic_write_json(
                self.donepath,
                {"task_outputs": count_task_outputs(outputs_path)},
                fsync=True,
            )

        if self._publish_outcome("done", write):
            crashpoint("job.done_written")

    def write_failed(
        self, code, reason: str, message: str = "", location: str = ""
    ) -> bool:
        """Write the ``.failed`` marker (unless an outcome was published)

        Its ``message`` and ``location`` are shown in the job details (see
        :class:`~experimaestro.scheduler.interfaces.FailureDetails`).
        """
        failure_info = {"code": code, "reason": reason}
        if message:
            failure_info["message"] = message
        if location:
            failure_info["location"] = location
        return self._publish_outcome(
            "failed",
            lambda: atomic_write_json(self.failedpath, failure_info, fsync=True),
        )

    def cleanup(self):
        with self._cleanup_lock:
            if self.cleaned:
                return
            self.cleaned = True
        logger.info("Cleaning up")
        env = taskglobals.Env.instance()

        if not env.slave:
            rmfile(self.pidfile)

        # Load MockJob for state tracking (none if the folder was removed)
        if not self.folder_removed:
            self._mock_job = self._load_mock_job()

        # Stop carbon tracking and record metrics
        if self._carbon_tracker is not None:
            workdir = self.scriptpath.parent
            task_path = workdir
            job_id = workdir.name
            task_id = workdir.parent.name

            # Load workspace path from params if available
            workspace_path = None
            params_path = workdir / "params.json"
            if params_path.exists():
                try:
                    with params_path.open() as f:
                        params = json.load(f)
                    workspace_path = Path(params.get("workspace", ""))
                except Exception:
                    pass

            if workspace_path and self._job_start_time and self._mock_job:
                _stop_carbon_tracking(
                    self._carbon_tracker,
                    self._carbon_reporter_thread,
                    self._carbon_stop_event,
                    workspace_path,
                    task_path,
                    job_id,
                    task_id,
                    self._job_start_time,
                    self._mock_job,
                    previous_carbon=self._previous_carbon,
                    run_group_id=self._run_group_id,
                )
            self._carbon_tracker = None

        # Write status.json while still holding locks
        if not env.slave:
            self._write_status()

        # Release IPC locks. These are raw filelock.FileLock objects
        # (see create_file_lock), so the held flag is `is_locked`.
        for lock in self.locks:
            try:
                if lock.is_locked:
                    logger.info("Releasing lock")
                    lock.release()
                    logger.info("Released lock")
            except Exception:
                logger.exception("Error while releasing lock %s", lock)
        if not env.slave:
            crashpoint("job.lock_released")

        # Note: dynamic dependency locks are released via context manager
        # in the run() method, not here

        if self.started and not env.slave:
            # Report final state: "error" if .failed exists, "done" otherwise
            final_state = (
                "error" if self.folder_removed or self.failedpath.exists() else "done"
            )
            report_eoj(final_state)
        logger.info("Finished cleanup")

    def handle_error(
        self,
        code,
        frame_type,
        reason: str = "failed",
        message: str = "",
        location: str = "",
    ):
        """Handle task error and write failure information.

        Args:
            code: Exit code
            frame_type: Signal frame type (unused)
            reason: Failure reason (e.g., "failed", "timeout")
            message: Optional message with details
            location: Optional place where the error was raised
        """
        logger.info("Error handler: finished with code %d, reason=%s", code, reason)
        env = taskglobals.Env.instance()
        if not env.slave and self.write_failed(code, reason, message, location):
            crashpoint("job.failed_written")

        self.cleanup()
        logger.info("Exiting")
        delayed_shutdown(60, exit_code=code)
        sys.exit(1)

    def _background_cleanup(self, reason: str, message: str = ""):
        """Publish the cancellation (in a background thread)

        Only the ``.failed`` marker is written here, so that it exists even
        if the task code never returns. The job lock and the pid file are
        released by the main thread when it exits — or by the kernel if the
        process is killed — never while the task code may still run (I1).
        """
        try:
            logger.info("Background cleanup: reason=%s", reason)
            env = taskglobals.Env.instance()
            if not env.slave:
                self.write_failed(signal.SIGTERM, reason, message)
            logger.info("Background cleanup finished")
        except Exception:
            logger.exception("Error during background cleanup")

    def _join_cleanup_thread(self, timeout: float = 30.0):
        """Wait for the SIGTERM cleanup thread (if any) to finish.

        The cleanup thread writes the ``.failed`` file and releases locks. The
        main thread must wait for it before exiting, otherwise interpreter
        shutdown can kill the daemon thread mid-write, leaving an empty or
        truncated ``.failed`` file (which the scheduler then fails to parse).
        """
        thread = self._cleanup_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
            if thread.is_alive():
                logger.warning(
                    "Background cleanup thread did not finish within %.0fs", timeout
                )

    def handle_sigterm(self, signum, frame):
        """Handle SIGTERM signal for graceful termination.

        This is called when the job is cancelled (e.g., via scancel).
        Spawns a cleanup thread and raises TaskCancelled to allow the
        task to do its own cleanup if needed.
        """
        if self.folder_removed:
            message = "Job folder removed"
            logger.warning("Job folder removed, initiating graceful termination")
        else:
            message = "Job terminated by SIGTERM"
            logger.warning("SIGTERM received, initiating graceful termination")

        # Mark as cancelled to prevent marking as done if task catches exception
        self._cancelled = True

        # Start framework cleanup in background thread
        # This runs regardless of whether the task catches TaskCancelled
        cleanup_thread = threading.Thread(
            target=self._background_cleanup,
            args=("cancelled", message),
            daemon=True,
        )
        self._cleanup_thread = cleanup_thread
        cleanup_thread.start()

        # Get remaining time from launcher if available
        remaining_time = None
        env = taskglobals.Env.instance()
        if env.launcher_info is not None:
            try:
                remaining_time = env.launcher_info.remaining_time()
            except Exception:
                pass

        # Raise exception to interrupt main thread
        # Task can catch this to do its own cleanup
        raise TaskCancelled(
            "Job folder removed" if self.folder_removed else "Job cancelled by SIGTERM",
            remaining_time=remaining_time,
        )

    def run(self):
        # Test suite only: checks the filesystem protocol of this process
        from experimaestro.utils.protocol_check import install_from_env

        install_from_env("job")

        atexit.register(self.cleanup)
        # Both SIGTERM (scancel) and SIGINT (Ctrl+C) trigger graceful termination
        sigterm_handler = signal.signal(signal.SIGTERM, self.handle_sigterm)
        sigint_handler = signal.signal(signal.SIGINT, self.handle_sigterm)

        def remove_signal_handlers(remove_cleanup=True):
            """Removes cleanup in forked processes"""
            signal.signal(signal.SIGTERM, sigterm_handler)
            signal.signal(signal.SIGINT, sigint_handler)
            atexit.unregister(self.cleanup)

        if sys.platform != "win32":
            os.register_at_fork(after_in_child=remove_signal_handlers)

        try:
            workdir = self.scriptpath.parent
            os.chdir(workdir)
            logger.info("Working in directory %s", workdir)

            # Stops the job if its folder is removed
            threading.Thread(
                target=self._watch_folder,
                args=(
                    _env_seconds(
                        ENV_FOLDER_CHECK_INTERVAL, DEFAULT_FOLDER_CHECK_INTERVAL
                    ),
                    _env_seconds(
                        ENV_FOLDER_REMOVED_GRACE, DEFAULT_FOLDER_REMOVED_GRACE
                    ),
                ),
                name="xpm-folder-watch",
                daemon=True,
            ).start()

            # Identify non-zero ranks in distributed settings (SLURM, DDP, etc.)
            # A process is a slave if any distributed rank environment variable is > 0
            def get_rank(name):
                val = os.environ.get(name)
                logger.debug("Rank detection: %s=%s", name, val)
                return int(val) if val is not None else 0

            rank = max(
                get_rank("SLURM_PROCID"), get_rank("RANK"), get_rank("LOCAL_RANK")
            )
            env = taskglobals.Env.instance()
            if rank > 0:
                logger.info("Non-zero rank (%d): marking as slave process", rank)
                env.slave = True
            else:
                logger.debug(
                    "Rank 0 or no distributed environment detected (rank=%d)", rank
                )

            if not env.slave:
                for lockfile in self.lockfiles:
                    fullpath = str(Path(lockfile).resolve())
                    logger.info("Locking %s", fullpath)
                    lock = create_file_lock(fullpath)
                    # MAYBE: should have a clever way to lock
                    # Problem = slurm would have a job doing nothing...
                    # Fix = maybe with two files
                    lock.acquire()
                    self.locks.append(lock)
                crashpoint("job.lock_acquired")

            # Load and setup dynamic dependency locks from locks.json (only
            # the master process holds them: another rank must not release
            # them when it ends, I10)
            locks_path = workdir / "locks.json"
            if not env.slave and locks_path.exists():
                logger.info("Loading dynamic dependency locks from %s", locks_path)
                with locks_path.open() as f:
                    locks_data = json.load(f)
                self.dynamic_locks = JobDependencyLocks.from_json(
                    locks_data.get("dynamic_locks", [])
                )
                logger.info(
                    "Loaded %d dynamic dependency locks", len(self.dynamic_locks.locks)
                )

            # Check if failed/done have been generated by another job
            if self.donepath.is_file():
                logger.info("Job already completed")
            else:
                logger.info("Running task")
                rmfile(self.failedpath)
                self.started = True

                if not env.slave:
                    # Update status.json to "running" before writing events
                    self._update_status_running()

                    # Notify that the job has started (writes event file)
                    start_of_job()

                # Initialize carbon tracking
                self._job_start_time = datetime.now()
                job_id = workdir.name

                # Load workspace path and carbon settings from params
                params_path = workdir / "params.json"
                workspace_path = None
                carbon_settings = None
                if params_path.exists():
                    try:
                        with params_path.open() as f:
                            params_data = json.load(f)
                        workspace_path = Path(params_data.get("workspace", ""))
                        carbon_settings = params_data.get("carbon")
                    except Exception as e:
                        logger.debug("Failed to load params for carbon tracking: %s", e)

                if workspace_path and not env.slave:
                    # Load previous carbon metrics from status.json for accumulation
                    try:
                        init_mock = self._load_mock_job()
                        self._previous_carbon = init_mock._previous_carbon_metrics
                        self._run_group_id = init_mock.run_group_id or ""
                    except Exception as e:
                        logger.debug(
                            "Failed to load previous carbon from status.json: %s", e
                        )

                    (
                        self._carbon_tracker,
                        self._carbon_reporter_thread,
                        self._carbon_stop_event,
                    ) = _init_carbon_tracking(
                        workspace_path,
                        workdir,
                        job_id,
                        carbon_settings=carbon_settings,
                        previous_carbon=self._previous_carbon,
                        run_group_id=self._run_group_id,
                    )

                # Acquire dynamic dependency locks while running the task
                # (none for the other ranks)
                with self.dynamic_locks.dependency_locks():
                    if not env.slave:
                        crashpoint("job.running")
                    run(workdir / "params.json")

                # ... remove the handlers
                remove_signal_handlers(remove_cleanup=False)

                # Check if cancellation occurred (task caught and suppressed TaskCancelled)
                if self._cancelled:
                    logger.info(
                        "Task completed but was cancelled - not marking as done"
                    )
                    # Wait for the background cleanup to flush .failed before exiting
                    self._join_cleanup_thread()
                    sys.exit(1)

                # Everything went OK: the marker is published before the
                # job lock is released (I2)
                logger.info("Task ended successfully")
                if not env.slave:
                    self.write_done()
                self.cleanup()
                sys.exit(0)
        except GracefulTimeout as e:
            logger.info("Task requested graceful timeout: %s", e.message)
            self.handle_error(1, None, reason="timeout", message=e.message)

        except TaskCancelled as e:
            # Cleanup is already running in background thread (started by signal handler)
            # Wait for it to flush .failed and release locks before exiting, so
            # interpreter shutdown does not kill it mid-write
            logger.info("Task cancelled: %s", e.message)
            self._join_cleanup_thread()
            sys.exit(1)

        except Exception as e:
            logger.exception("Got exception while running")
            self.handle_error(1, None, **exception_details(e))

        except SystemExit as e:
            env = taskglobals.Env.instance()
            if self._cancelled:
                # Cancelled, even if the task exited normally: .failed is
                # written by the background thread
                self._join_cleanup_thread()
                raise
            elif e.code == 0:
                if not env.slave:
                    # Normal exit (sys.exit(0) in the task): create the
                    # ".done" file before the cleanup releases the job lock
                    self.write_done()

                # ... and finish the exit process
                raise
            else:
                self.handle_error(e.code, None)
