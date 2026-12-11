import json
import logging
import shutil
import threading
import time
from collections.abc import Hashable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import (
    Any,
    Optional,
    ClassVar,
    NoReturn,
    TYPE_CHECKING,
)
import asyncio


import filelock

from experimaestro.exceptions import GracefulTimeout
from experimaestro.locking import create_async_file_lock
from experimaestro.utils.atomic import atomic_write_json
from experimaestro.utils.crashpoints import crashpoint
from experimaestro.scheduler import experiment
from experimaestro.scheduler.jobs import (
    Job,
    JobState,
    JobError,
    JobDependency,
    JobStateError,
    JobFailureStatus,
)
from experimaestro.scheduler.services import Service
from experimaestro.scheduler.interfaces import (
    BaseJob,
    BaseExperiment,
    BaseService,
    FailureDetails,
    PendingInfo,
    STATE_NAME_TO_JOBSTATE,
    deserialize_to_datetime,
    serialize_timestamp,
)
from experimaestro.scheduler.state_provider import StateProvider
from experimaestro.scheduler.state_status import (
    CarbonMetricsEvent,
    EventReader,
    ExperimentJobStateEvent,
    JobProgressEvent,
    JobStateChangedEvent,
    WatchedDirectory,
    job_entity_id_extractor,
    task_id_hash,
)
from experimaestro.scheduler.state_provider import CarbonMetricsData


import concurrent.futures

if TYPE_CHECKING:
    from experimaestro.launchers import Launcher
    from experimaestro.webui import WebUIServer
    from experimaestro.settings import ServerSettings
    from experimaestro.scheduler.workspace import Workspace
    from experimaestro.connectors import Process
    from experimaestro.scheduler.interfaces import ExperimentJobInformation

    # vulture: ignore
    from experimaestro.scheduler.experiment import experiment as Experiment


logger = logging.getLogger("xpm.scheduler")


class RunSuperseded(Exception):
    """Another scheduler acted on a job (started another run, or completed it):
    the job is re-evaluated from what is on disk"""


#: No run recorded (see ``Scheduler._check_start``)
_NO_RUN = object()


def _same_process(a: dict | None, b: dict | None) -> bool:
    """Whether two process specifications designate the same process"""
    if a is None or b is None:
        return a is b
    return (a.get("type"), str(a.get("pid"))) == (b.get("type"), str(b.get("pid")))


@dataclass
class SchedulerExperimentRunInfo:
    """Per-(experiment, run) metadata tracked by the scheduler.

    Unifies tags, dependencies, and experiment job info into one structure.
    """

    tags: dict[str, dict[str, str]] = field(default_factory=dict)
    """job_id -> {tag_key: tag_value}"""

    dependencies: dict[str, list[str]] = field(default_factory=dict)
    """job_id -> [depends_on_job_ids]"""

    job_infos: dict[str, "ExperimentJobInformation"] = field(default_factory=dict)
    """job_id -> ExperimentJobInformation"""


class Listener:
    def on_job_submitted(self, job):
        """Called when job is submitted (new preferred method)"""
        pass

    def on_job_state_changed(self, job):
        """Called when job state changes (new preferred method)"""
        pass

    def on_service_added(self, service: Service):
        """Called when a new service is added (new preferred method)"""
        pass


class Scheduler(StateProvider, threading.Thread):
    """A job scheduler (singleton) that provides live state

    The scheduler is based on asyncio for easy concurrency handling.
    This is a singleton - only one scheduler instance exists per process.

    Inherits from StateProvider to allow TUI/Web interfaces to access
    live job and experiment state during experiment execution.
    """

    _instance: ClassVar[Optional["Scheduler"]] = None
    _lock: ClassVar[threading.Lock] = threading.Lock()

    #: Scheduler is always live
    is_live: bool = True

    def __init__(self, name: str = "Global"):
        StateProvider.__init__(self)  # Initialize state listener management
        threading.Thread.__init__(self, name=f"Scheduler ({name})", daemon=True)
        self._ready = threading.Event()

        # Name of the scheduler
        self.name = name

        # Track experiments (simple dict for now)
        self.experiments: dict[str, "experiment"] = {}

        # Exit mode activated
        self.exitmode = False

        # List of all jobs
        self.jobs: dict[str, "Job"] = {}

        # Services: (experiment_id, run_id) -> {service_id -> Service}
        self.services: dict[tuple[str, str], dict[str, Service]] = {}

        # Per-(experiment, run) metadata
        self._run_infos: dict[tuple[str, str], SchedulerExperimentRunInfo] = {}

        # List of jobs
        self.waitingjobs: set[Job] = set()

        # Legacy listeners with thread-safe access
        self._listeners: set[Listener] = set()
        self._listeners_lock = threading.Lock()

        # Hooks run on each job (see scheduler/hooks.py)
        from experimaestro.scheduler.hooks import JobHook, default_hooks

        self.hooks: list[JobHook] = default_hooks()

        # Tasks running hooks (the loop only keeps weak references to tasks)
        self._settling: set[asyncio.Task] = set()

        # Notification thread pool (single worker to serialize notifications)
        self._notification_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="NotificationWorker"
        )

        # Server (managed by scheduler)
        self.server: "WebUIServer" | None = None

        # Job event readers per workspace
        # Uses EventReader to watch .events/jobs/ directory
        self._job_event_readers: dict[Path, EventReader] = {}
        self._job_event_readers_lock = threading.Lock()

        # Log file handler of each workspace with running experiments, and
        # the number of these experiments (the handler is removed when the
        # last one exits, so that it does not outlive the workspace)
        self._workspace_logging: dict[Path, tuple[logging.FileHandler, int]] = {}
        self._scheduler_log_file: Path | None = None

        # Last (scheduler_state, failure_reason, pending) written to each experiment's
        # event file per job. Used to deduplicate ExperimentJobStateEvent
        # writes in notify_job_state (avoids huge logs when notify_job_state
        # is called repeatedly without an actual scheduler_state change, e.g.
        # on every JobProgressEvent from the job process).
        self._last_written_scheduler_state: dict[
            tuple[str, str, str], tuple[str, str | None, PendingInfo | None]
        ] = {}

        # Jobs in a row that stayed stuck in the queue of a launcher, and the
        # last time (monotonic) it happened, by launcher availability key:
        # past the launcher threshold, the next jobs use their fallbacks
        self._stuck_launchers: dict[Hashable, tuple[int, float]] = {}

    @staticmethod
    def has_instance() -> bool:
        """Check if a scheduler instance exists without creating one"""
        return Scheduler._instance is not None

    @staticmethod
    def instance() -> "Scheduler":
        """Get or create the global scheduler instance"""
        if Scheduler._instance is None:
            with Scheduler._lock:
                if Scheduler._instance is None:
                    Scheduler._instance = Scheduler._create()
        return Scheduler._instance

    @staticmethod
    def _create(name: str = "Global"):
        """Internal method to create and initialize scheduler"""
        instance = Scheduler(name)
        # Initialize the scheduler (sets up loop variables)
        # Don't call start() - scheduler uses EventLoopThread's loop
        instance.run()
        return instance

    @staticmethod
    def create(name: str = "Global"):
        """Create or get the scheduler instance

        Args:
            name: Name for the scheduler (only used on first creation)

        Returns:
            The global scheduler instance
        """
        return Scheduler.instance()

    def setup_workspace_logging(self, workspace: "Workspace") -> logging.FileHandler:
        """Setup logging to workspace .scheduler/{run_id}/experimaestro.log"""
        log_file = workspace.scheduler_run_path / "experimaestro.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)

        # Add file handler to experimaestro logger
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        )

        xpm_logger = logging.getLogger("xpm")
        xpm_logger.addHandler(file_handler)

        # Remember the most recent log file so it can be exposed (e.g. WebUI)
        self._scheduler_log_file = log_file

        logger.info(f"Logging to {log_file}")
        return file_handler

    def release_workspace_logging(self, workspace_path: Path) -> None:
        """Called when an experiment of the workspace exits: removes the log
        file handler of the workspace once no experiment uses it"""
        if (entry := self._workspace_logging.get(workspace_path)) is None:
            return
        handler, count = entry
        if count > 1:
            self._workspace_logging[workspace_path] = (handler, count - 1)
            return
        del self._workspace_logging[workspace_path]
        logging.getLogger("xpm").removeHandler(handler)
        handler.close()

    def get_scheduler_log_path(self) -> Path | None:
        """Return the experimaestro log file for the active workspace run."""
        return self._scheduler_log_file

    def register_experiment(self, xp: "Experiment"):
        """Register an experiment with the scheduler"""
        # Use experiment name as key (not workdir.name which is now run_id)
        key = xp.name
        self.experiments[key] = xp

        # Setup workspace logging on first experiment registration
        workspace_path = xp.workspace.path
        if (entry := self._workspace_logging.get(workspace_path)) is not None:
            handler, count = entry
            self._workspace_logging[workspace_path] = (handler, count + 1)
        else:
            handler = self.setup_workspace_logging(xp.workspace)
            self._workspace_logging[workspace_path] = (handler, 1)

            # Cleanup old run directories (runs at most once per day)
            try:
                deleted, errors = xp.workspace.cleanup_old_scheduler_runs()
                if deleted > 0:
                    logger.info(f"Cleaned up {deleted} old scheduler run directories")
            except Exception as e:
                logger.warning(f"Scheduler run cleanup failed: {e}")

        # Start watching job events for this workspace
        self._start_job_event_reader(xp.workspace.path)

        logger.debug("Registered experiment %s with scheduler", key)

    def unregister_experiment(self, xp: "Experiment"):
        """Mark experiment as finished but keep it registered for TUI visibility

        Previously this removed the experiment from the scheduler, but this caused
        issues with the TUI where jobs would disappear when the experiment finished.
        Now we keep the experiment registered so its jobs remain visible in the TUI.
        The experiment's status (DONE/FAILED/DETACHED) reflects that it's finished.
        """
        key = xp.name
        if key in self.experiments:
            # Don't remove - just log that the experiment has finished
            # The experiment's _status property will be DONE/FAILED/DETACHED
            logger.debug("Experiment %s finished (status: %s)", key, xp.status.name)

    def get_carbon_totals(self, groups):
        from experimaestro.carbon.base import CarbonAggregateData
        from experimaestro.carbon.storage import aggregate_experiment_groups

        workspaces = {
            xp.experiment_id: xp.workspace.path for xp in self.experiments.values()
        }
        totals = {name: CarbonAggregateData() for name in groups}
        for path in set(workspaces.values()):
            in_workspace = {
                name: [xp_id for xp_id in ids if workspaces.get(xp_id) == path]
                for name, ids in groups.items()
            }
            for name, data in aggregate_experiment_groups(path, in_workspace).items():
                total = totals[name]
                total.co2_kg += data.co2_kg
                total.energy_kwh += data.energy_kwh
                total.duration_s += data.duration_s
                total.job_count += data.job_count
        return totals

    def start_server(
        self,
        settings: "ServerSettings | None" = None,
        wait_for_quit: bool = False,
    ):
        """Start the web server (if not already running)

        Args:
            settings: Server settings
            wait_for_quit: If True, server waits for explicit quit from web UI
        """
        if self.server is None:
            from experimaestro.webui import WebUIServer

            # Use the Scheduler itself as the StateProvider for live state access
            self.server = WebUIServer.instance(settings, self, wait_for_quit)
            self.server.start()
            logger.info("Web server started by scheduler")
        else:
            logger.debug("Web server already running")

    def stop_server(self):
        """Stop the web server"""
        if self.server is not None:
            self.server.stop()
            logger.info("Web server stopped by scheduler")

    def wait_for_server_quit(self, should_stop=None):
        """Wait for explicit quit from web interface

        Only blocks if server was started with wait_for_quit=True. ``should_stop``
        is an optional predicate that, when it returns True (e.g. the experiment
        was interrupted with Ctrl+C), releases the wait.
        """
        if self.server is not None:
            self.server.wait(should_stop=should_stop)

    def run(self):
        """Initialize scheduler using EventLoopThread's event loop.

        The scheduler shares the event loop with lock management and file watching,
        ensuring all async operations happen in a single loop.
        """
        logger.debug("Initializing scheduler")
        from experimaestro.locking import EventLoopThread

        # Use the central event loop from EventLoopThread
        event_loop_thread = EventLoopThread.instance()
        self.loop = event_loop_thread.loop

        # Set loop-dependent variables (must be created in the event loop's context)
        # Schedule their creation on the event loop
        init_done = threading.Event()

        def init_loop_vars():
            self.dependencyLock = asyncio.Lock()
            init_done.set()

        self.loop.call_soon_threadsafe(init_loop_vars)
        init_done.wait()

        self._ready.set()
        logger.debug("Scheduler initialized with EventLoopThread's loop")

    def addlistener(self, listener: Listener):
        with self._listeners_lock:
            self._listeners.add(listener)

    def removelistener(self, listener: Listener):
        with self._listeners_lock:
            self._listeners.discard(listener)

    def clear_listeners(self):
        """Clear all listeners (for testing purposes)"""
        with self._listeners_lock:
            self._listeners.clear()

    def wait_for_notifications(self, timeout: float = 5.0) -> bool:
        """Wait for all pending notifications to be processed.

        This submits a sentinel task and waits for it to complete,
        ensuring all previously submitted notifications have been processed.

        Args:
            timeout: Maximum time to wait in seconds

        Returns:
            True if all notifications were processed, False if timeout occurred
        """
        try:
            # Submit a no-op and wait for it to complete
            future = self._notification_executor.submit(lambda: None)
            future.result(timeout=timeout)
            return True
        except concurrent.futures.TimeoutError:
            logger.warning("Timeout waiting for notification queue to drain")
            return False

    def getJobState(self, job: Job) -> "concurrent.futures.Future[JobState]":
        # Check if the job belongs to this scheduler
        if job.identifier not in self.jobs:
            # If job is not in this scheduler, return its current state directly
            future = concurrent.futures.Future()
            future.set_result(job.state)
            return future

        return asyncio.run_coroutine_threadsafe(self.aio_getjobstate(job), self.loop)

    async def aio_getjobstate(self, job: Job):
        return job.state

    def submit(self, job: Job) -> Job | None:
        if self.exitmode:
            from experimaestro.exceptions import ExperimentStopped

            raise ExperimentStopped()

        # Wait for the future containing the submitted job
        logger.debug("Submit job %s to the scheduler", job)
        otherFuture = asyncio.run_coroutine_threadsafe(
            self.aio_registerJob(job), self.loop
        )
        other, restart = otherFuture.result()
        logger.debug(
            "Job %s already submitted" if other else "First submission of job %s", job
        )

        # Only returns if job was already submitted and doesn't need reprocessing
        if other is not None:
            # aio_registerJob is the only one that knows whether the job was
            # reset for a re-run: the state alone cannot tell a job that was
            # just reset to WAITING from one that is already in flight and
            # waiting for its dependencies (re-submitting the latter would
            # start it a second time).
            if not restart:
                return other
            # Use 'other' for resubmission since it has the correct experiments list
            job = other

        async def submit():
            try:
                state = await self.aio_submit(job)
                # UNSCHEDULED is valid for transient jobs that weren't needed
                if job.scheduler_state == JobState.WAITING:
                    logger.error("Job ended with unexpected state: %s", state)
                elif job.scheduler_state.is_unscheduled():
                    if job.transient.is_transient:
                        logger.debug(
                            "Transient job ended unscheduled (not needed): %s", state
                        )
                    else:
                        logger.error("Job ended with unexpected state: %s", state)
                else:
                    logger.debug("Job ended: %s", state)
                return state
            except Exception:
                logger.exception("Exception in aio_submit for job %s", job)

        job._future = asyncio.run_coroutine_threadsafe(submit(), self.loop)

        return other

    def prepare(self, job: Job):
        """Prepares the job for running"""
        logger.info("Preparing job %s", job.path)
        job.prepare(overwrite=True)

    async def aio_registerJob(self, job: Job) -> "tuple[Job | None, bool]":
        """Register a job by adding it to the list, and checks
        whether the job has already been submitted

        :return: a tuple ``(other, restart)`` where ``other`` is the already
            registered job (``None`` for a first submission) and ``restart``
            tells whether that job was reset and must be processed again
        """
        logger.debug("Registering job %s", job)

        if self.exitmode:
            from experimaestro.exceptions import ExperimentStopped

            raise ExperimentStopped()

        # Job was already submitted
        if job.identifier in self.jobs:
            other = self.jobs[job.identifier]
            assert job.type == other.type

            # Add current experiment to the existing job's experiments list
            xp = experiment.current()
            xp.add_job(other)

            # Merge transient modes: more conservative mode wins
            # NONE(0) > TRANSIENT(1) > REMOVE(2) - lower value wins
            was_transient = other.transient.is_transient
            if job.transient < other.transient:
                other.transient = job.transient
                # If job was transient and is now non-transient, mark it as needed
                # This flag tells aio_submit not to skip the job
                if was_transient and not other.transient.is_transient:
                    other._needed_transient = True

            # Update max_retries if the new job has a higher value
            # This allows restarting failed jobs by increasing max_retries
            if job.max_retries > other.max_retries:
                other.max_retries = job.max_retries

            # Check if job needs to be re-started
            need_restart = False
            if other.scheduler_state.is_error():
                if (
                    other.resumable
                    and other.scheduler_state.failure_reason == JobFailureStatus.TIMEOUT
                    and not other.reset_retries
                    and other.retry_count >= other.max_retries
                ):
                    # Timed out with no retry left: stays failed (decided
                    # here, from the scheduler state: once reset to WAITING,
                    # aio_submit_inner could only tell from the state read
                    # back from disk, which may not be there yet)
                    self._retries_exhausted(other)
                else:
                    need_restart = True
            elif (
                was_transient
                and not other.transient.is_transient
                and other.scheduler_state.is_unscheduled()
            ):
                # Job was transient and skipped, but now is non-transient - restart it
                logger.info("Re-submitting job (was transient, now non-transient)")
                need_restart = True

            if need_restart:
                # Clean up old process info so it will be re-started
                other._process = None
                if other.pidpath.is_file():
                    other.pidpath.unlink()
                # The job runs again after the dependencies of this submission
                # (they may differ from those of the previous one)
                for dependency in job.dependencies:
                    if any(
                        type(known) is type(dependency)
                        and known.origin is dependency.origin
                        for known in other.dependencies
                    ):
                        continue
                    dependency.target = other
                    other.dependencies.add(dependency)
                    if dependency.origin is not None:
                        dependency.origin.dependents.add(dependency)
                # Use set_state to handle experiment statistics updates
                other.set_scheduler_state(JobState.WAITING)
                other.begin_run()
                self.notify_job_state(other)  # Notify listeners of re-submit
                # The calling aio_submit will continue with this job and start it
            else:
                logger.warning("Job %s already submitted", job.identifier)
                # The run submitting it again (e.g. an experiment relaunched in
                # the same process) records its state: a done job counts as
                # finished there (written once per run, see notify_job_state)
                if not other.scheduler_state.is_unscheduled():
                    self.notify_job_state(other)

            # Watched outputs, callbacks... of this submission
            for hook in self.hooks:
                hook.on_submitted(other, xp, job)

            # Returns the previous job
            return other, need_restart

        # Register this job
        xp = experiment.current()
        self.jobs[job.identifier] = job
        job.begin_run()
        xp.add_job(job)

        # Get tags from config (tags are experiment-specific, not stored on Job)
        job_tags = dict(job.config.tags()) if job.config.tags() else {}

        # Update per-run info
        exp_run_key = (xp.name, xp.run_id)
        run_info = self._run_infos.setdefault(exp_run_key, SchedulerExperimentRunInfo())

        if job_tags:
            run_info.tags[job.identifier] = job_tags

        depends_on_ids = [
            dep.origin.identifier
            for dep in job.dependencies
            if isinstance(dep, JobDependency)
        ]
        if depends_on_ids:
            run_info.dependencies[job.identifier] = depends_on_ids

        from experimaestro.scheduler.interfaces import ExperimentJobInformation
        import time as _time

        run_info.job_infos[job.identifier] = ExperimentJobInformation(
            job_id=job.identifier,
            task_id=str(job.type.identifier),
            tags=job_tags,
            timestamp=_time.time(),
        )

        # Set up dependencies
        for dependency in job.dependencies:
            dependency.target = job
            # Some dependencies (like PartialDependency) don't have an origin resource
            if dependency.origin is not None:
                dependency.origin.dependents.add(dependency)

        for hook in self.hooks:
            hook.on_submitted(job, xp, job)

        return None, True

    def _start_job_event_reader(self, workspace_path: Path) -> None:
        """Start watching job events in a workspace

        Uses EventReader to watch .events/jobs/ for job progress events.
        Job state events are emitted by the job process itself.
        Only starts one reader per workspace.

        Args:
            workspace_path: Path to the workspace directory
        """
        with self._job_event_readers_lock:
            # Already watching this workspace
            if workspace_path in self._job_event_readers:
                return

            jobs_dir = workspace_path / ".events" / "jobs"

            # Create new reader for this workspace
            reader = EventReader(
                WatchedDirectory(
                    path=jobs_dir,
                    glob_pattern="*-*-*.jsonl",
                    entity_id_extractor=job_entity_id_extractor,
                    on_should_follow=self._should_follow_job,
                    on_created=self._on_job_created,
                    on_event=self._on_job_event,
                )
            )
            reader.start_watching()
            self._job_event_readers[workspace_path] = reader
            logger.debug("Started job event reader for %s", jobs_dir)

    def _stop_job_event_reader(self, workspace_path: Path | None = None) -> None:
        """Stop watching job events

        Args:
            workspace_path: If provided, stop only this workspace's reader.
                           If None, stop all readers.
        """
        with self._job_event_readers_lock:
            if workspace_path is not None:
                reader = self._job_event_readers.pop(workspace_path, None)
                if reader is not None:
                    reader.stop_watching()
                    logger.debug("Stopped job event reader for %s", workspace_path)
            else:
                # Stop all readers
                for path, reader in self._job_event_readers.items():
                    reader.stop_watching()
                    logger.debug("Stopped job event reader for %s", path)
                self._job_event_readers.clear()

    def _should_follow_job(self, entity_id: str) -> bool:
        """Cheap filter: check if a job is managed by this scheduler (no file I/O)."""
        _task_id, job_id = BaseJob.parse_full_id(entity_id)
        return job_id in self.jobs

    def _on_job_created(self, entity_id: str, events: list) -> bool:
        """Handle new job discovery from EventReader.

        Only follow jobs that this scheduler knows about (was submitted to it).
        Applies historical events in bulk and emits a single notification.

        Args:
            entity_id: Job entity ID in format "{task_id}:{job_id}"
            events: Historical events collected during catch-up

        Returns:
            True if this scheduler should follow the job's events
        """
        # Parse entity_id (full_id) to get job_id
        _task_id, job_id = BaseJob.parse_full_id(entity_id)
        # Only follow jobs that this scheduler is managing
        job = self.jobs.get(job_id)
        if job is None:
            logger.debug(
                "Job created event for %s (job_id=%s): rejected (not in scheduler)",
                entity_id,
                job_id[:8] if job_id else "",
            )
            return False

        logger.debug(
            "Job created event for %s (job_id=%s): accepted (%d events)",
            entity_id,
            job_id[:8] if job_id else "",
            len(events),
        )

        if events:
            job.apply_events(events)
            self.notify_job_state(job)

        return True

    def _on_job_event(self, entity_id: str, event) -> None:
        """Handle job events from EventReader

        Updates job state from file-based events and notifies listeners.

        Args:
            entity_id: Job entity ID in format "{task_id}:{job_id}" (same as full_id)
            event: The event (JobProgressEvent, JobStateChangedEvent, CarbonMetricsEvent)
        """
        # Parse entity_id (full_id) to get job_id
        _task_id, job_id = BaseJob.parse_full_id(entity_id)
        job = self.jobs.get(job_id)
        if job is None:
            logger.debug(
                "Job event for unknown job %s",
                entity_id,
            )
            return
        logger.debug("Received event for job %s: %s", job, event)

        if isinstance(event, JobProgressEvent):
            # Update job's in-memory progress and notify legacy listeners
            job.set_progress(event.level, event.progress, event.desc)
            self.notify_job_state(job)
            # Forward the original progress event to state listeners (TUI/WebUI)
            # so they can handle it specifically, and also send a state changed
            # event so that a refresh picks up the updated job state
            self._notify_state_listeners_async(event)
            self._notify_state_listeners_async(
                JobStateChangedEvent(
                    job_id=job.identifier,
                    state=job.state.name.lower(),
                )
            )

        elif isinstance(event, JobStateChangedEvent):
            # Update execution state from event (e.g., SCHEDULED→RUNNING from job process)
            # NOTE: Only update execution state (_state), NOT scheduler_state.
            # scheduler_state is managed by the scheduler itself (aio_start/finalize).
            # Calling set_scheduler_state here from the FileWatcher thread would race
            # with finalize_status and corrupt experiment stats.
            new_state = STATE_NAME_TO_JOBSTATE.get(event.state)
            if new_state is not None:
                job.set_state(new_state, loading=True)
                self.notify_job_state(job)
            # Update job timestamps from event
            if event.started_time and job.starttime is None:
                job.starttime = deserialize_to_datetime(event.started_time)
            if event.ended_time and job.endtime is None:
                job.endtime = deserialize_to_datetime(event.ended_time)
            job.apply_execution(event.execution)
            # Forward to state listeners
            self._notify_state_listeners_async(event)

        elif isinstance(event, CarbonMetricsEvent):
            # Update job's carbon metrics and notify listeners
            job.carbon_metrics = CarbonMetricsData(
                co2_kg=event.co2_kg,
                energy_kwh=event.energy_kwh,
                cpu_power_w=event.cpu_power_w,
                gpu_power_w=event.gpu_power_w,
                ram_power_w=event.ram_power_w,
                duration_s=event.duration_s,
                region=event.region,
                is_final=event.is_final,
            )
            logger.debug(
                "Updated carbon metrics for job %s: %.4f kg CO2",
                job.identifier,
                event.co2_kg,
            )
            # Notify StateProvider-style listeners (TUI/WebUI)
            self._notify_state_listeners_async(event)

    def _follow_job_events(self, job: Job) -> None:
        """Tell the EventReader to follow this job's events and consolidate existing ones.

        Called after a job is registered in self.jobs so that event files
        created before the EventReader started (or before the job was known)
        are applied in bulk. This ensures progress/carbon/start_time are up to
        date when picking up an already-running job on restart, without flooding
        listeners with individual notifications.
        """
        workspace_path = job.workspace.path if job.workspace else None
        if workspace_path is None:
            return

        with self._job_event_readers_lock:
            reader = self._job_event_readers.get(workspace_path)
            if reader is None:
                return

        # Build the entity_id in the same format as job_entity_id_extractor
        entity_id = BaseJob.make_full_id(job.task_id, job.identifier)

        # Get the WatchedDirectory config from the reader and collect events
        # without triggering callbacks (replay=False)
        dir_config = None
        for dc in reader.directories:
            if dc.on_event == self._on_job_event:
                dir_config = dc
                events = reader.follow(entity_id, dc)
                break
        else:
            return

        # Always ensure the expected event file is polled. This is needed
        # because: (1) on NFS/shared filesystems, watchdog doesn't detect
        # remote file creation; (2) if the job is restarted, the old event
        # file gets deleted (removing it from polling), but follow() returns
        # early since the entity is already registered.
        expected_file = (
            dir_config.path / f"{task_id_hash(job.task_id)}-{job.identifier}-0.jsonl"
        )
        reader.ensure_file_polled(expected_file)

        if not events:
            return

        # Apply events in bulk to the job (no notifications per event)
        job.apply_events(events)

        # Single notification after consolidation
        self.notify_job_state(job)
        self._notify_state_listeners_async(
            JobStateChangedEvent(
                job_id=job.identifier,
                state=job.state.name.lower(),
            )
        )

    def _auto_recover_from_folders(self, job: Job) -> None:
        """Pull a missing job directory back from a folder, if available.

        Called from :meth:`aio_submit_inner` before reading state from
        disk. If the primary job path is missing (or has no
        ``.done``/``.failed`` marker) and any attached folder contains
        a copy, restore it. **Beta**: behaviour may change.
        """
        if job.workspace is None:
            return
        folders = job.workspace.folders
        if not folders:
            return

        # Skip if we already have a usable directory locally
        if job.path.exists() and (job.donepath.exists() or job.failedpath.exists()):
            return

        from experimaestro.scheduler.folders import recover_from_folders

        rel = Path(job.relpath)
        try:
            dest = recover_from_folders(rel, job.workspace.jobspath, folders)
        except Exception:
            logger.exception("Auto-recovery from folders failed for %s", job)
            return
        if dest is not None:
            logger.info("Auto-recovered job %s from folder into %s", job, dest)

    async def _clean_job_directory(self, job: Job) -> None:
        """Remove what a previous run left in the directory of a job

        Called with the job lock held, when the job is about to start. The job
        lock file and the ``.experimaestro`` folder (status) are kept. Nothing
        is removed if:

        - the task is resumable;
        - the job was never started (no ``status.json``);
        - the directory is a symbolic link (its content is elsewhere, e.g. in
          an archive folder);
        - the job was started by another experiment while this one was waiting
          for the lock, and is done or still running.
        """
        directory = job.path
        if job.resumable or directory.is_symlink() or not job.status_path.exists():
            return

        if job.donepath.exists() or await self._has_live_process(job):
            logger.warning(
                "Job %s was run by another process: its directory is not cleaned", job
            )
            return

        # In a thread: there can be many files to remove
        kept = {job.lockpath.name, job.xpm_dir.name}
        await asyncio.to_thread(self._remove_content, directory, kept)

    @staticmethod
    async def _has_live_process(job: Job) -> bool:
        """Whether the process of the PID file is running"""
        from experimaestro.connectors import Process

        try:
            pinfo = json.loads(job.pidpath.read_text())
            process = Process.fromDefinition(job.launcher.connector, pinfo)
            return process is not None and await process.aio_isrunning()
        except FileNotFoundError:
            return False
        except Exception:
            # No such process
            logger.debug("No process for job %s", job, exc_info=True)
            return False

    @staticmethod
    def _remove_content(directory: Path, kept: set[str]) -> None:
        """Remove the content of a directory (symbolic links are not followed)"""
        for path in directory.iterdir():
            if path.name in kept:
                continue
            try:
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path)
                else:
                    path.unlink()
            except OSError as e:
                logger.warning("Could not remove %s of a previous run: %s", path, e)

    def _cleanup_job_marker_files(self, job: Job) -> None:
        """Clean up old marker files (.done/.failed) from previous runs

        Called when a job is about to start to ensure clean state.
        This is necessary when resubmitting a failed job.

        Args:
            job: The job being started
        """
        logger.debug("Cleaning up marker files for job %s", job.identifier[:8])
        for marker_file in [job.donepath, job.failedpath]:
            logger.debug(
                "  Checking marker file: %s (exists=%s)",
                marker_file,
                marker_file.exists(),
            )
            if marker_file.exists():
                try:
                    marker_file.unlink()
                    logger.debug("  Removed old marker file: %s", marker_file)
                except OSError as e:
                    logger.warning(
                        "Failed to remove marker file %s: %s", marker_file, e
                    )

    def _notify_listeners(self, notification_func, job: Job):
        """Execute notification in thread pool with error isolation.

        This runs notifications in a dedicated thread pool to avoid blocking
        the scheduler and to isolate errors from affecting other listeners.
        """

        def _do_notify():
            # Get a snapshot of listeners with the lock
            with self._listeners_lock:
                listeners_snapshot = list(self._listeners)

            for listener in listeners_snapshot:
                try:
                    notification_func(listener, job)
                except Exception:
                    logger.exception("Got an error with listener %s", listener)

        self._notification_executor.submit(_do_notify)

    def _notify_state_listeners_async(self, event):
        """Notify StateProvider-style listeners asynchronously with error isolation.

        This runs notifications in the same thread pool as _notify_listeners
        to avoid blocking the scheduler and isolate errors.
        """

        def _do_notify():
            # Get a snapshot of listeners with the lock
            with self._state_listener_lock:
                listeners_snapshot = list(self._state_listeners)

            for listener in listeners_snapshot:
                try:
                    listener(event)
                except Exception:
                    logger.exception("Got an error with state listener %s", listener)

        self._notification_executor.submit(_do_notify)

    def notify_job_submitted(self, job: Job):
        """Notify the listeners that a job has been submitted"""
        self._notify_listeners(lambda lst, j: lst.on_job_submitted(j), job)

        # Also notify StateProvider-style listeners (for TUI etc.)
        from experimaestro.scheduler.state_status import ExperimentJobStateEvent, JobTag

        # Get experiment info from job's experiments list
        for exp in job.experiments:
            experiment_id = exp.experiment_id
            run_id = exp.run_id

            # Get tags and dependencies for this job
            exp_run_key = (experiment_id, run_id)
            run_info = self._run_infos.get(exp_run_key)
            tags_dict = run_info.tags.get(job.identifier, {}) if run_info else {}
            tags = [JobTag(key=k, value=v) for k, v in tags_dict.items()]
            depends_on = (
                run_info.dependencies.get(job.identifier, []) if run_info else []
            )

            job_info = run_info.job_infos.get(job.identifier) if run_info else None
            event = ExperimentJobStateEvent(
                experiment_id=experiment_id,
                run_id=run_id,
                job_id=job.identifier,
                task_id=str(job.type.identifier),
                scheduler_state="submitted",
                tags=tags,
                depends_on=depends_on,
                submitted_time=serialize_timestamp(job_info.timestamp)
                if job_info
                else None,
            )
            self._notify_state_listeners_async(event)

    def notify_job_state(self, job: Job):
        """Notify the listeners that a job has changed state

        Note: This does NOT write to job event files. Job events are written
        by the job process itself. The scheduler only forwards notifications
        to listeners.
        """
        # Listener notification (per-experiment)
        self._notify_listeners(lambda lst, j: lst.on_job_state_changed(j), job)

        # Emit ExperimentJobStateEvent for scheduler lifecycle tracking
        failure_reason = None
        if job.scheduler_state.failure_reason is not None:
            failure_reason = job.scheduler_state.failure_reason.name

        # Why the launcher still queues the job
        pending = None
        if job.pending is not None and job.scheduler_state == JobState.SCHEDULED:
            pending = job.pending.state_dict()

        for xp in job.experiments:
            event = ExperimentJobStateEvent(
                experiment_id=xp.experiment_id,
                run_id=xp.run_id,
                job_id=job.identifier,
                task_id=job.task_id,
                scheduler_state=job.scheduler_state.name.lower(),
                failure_reason=failure_reason,
                pending=pending,
            )
            self._notify_state_listeners_async(event)

            # Write to experiment event file for offline monitoring,
            # but only when the scheduler_state (or the reason why the job is
            # queued) actually changed for this job.
            # notify_job_state may be called many times for the same job
            # (e.g. on every progress event from the job process); without
            # this dedup we would append a duplicate ExperimentJobStateEvent
            # to the experiment event log every time.
            last_key = (xp.experiment_id, xp.run_id, job.identifier)
            last = self._last_written_scheduler_state.get(last_key)
            current = (event.scheduler_state, failure_reason, job.pending)
            if last == current:
                continue
            self._last_written_scheduler_state[last_key] = current

            # (a finalized run is not written anymore: the job is now
            # followed by the experiment that submitted it again)
            if xp._event_writer is not None and not xp._run_finalized:
                try:
                    xp._event_writer.write_event(event)
                except Exception as e:
                    logger.warning(
                        "Failed to write scheduler state event to experiment %s: %s",
                        xp.name,
                        e,
                    )

    def notify_service_add(
        self, service: Service, experiment_id: str = "", run_id: str = ""
    ):
        """Notify the listeners that a service has been added"""
        self._notify_listeners(lambda lst, s: lst.on_service_added(s), service)

        # Store experiment info on the service for later retrieval
        if experiment_id:
            service._experiment_id = experiment_id
            service._run_id = run_id or ""

        # Store service in scheduler's services dict (persists after experiment ends)
        if experiment_id:
            key = (experiment_id, run_id or "")
            if key not in self.services:
                self.services[key] = {}
            self.services[key][service.id] = service
            logger.debug(
                "Added service %s to scheduler (experiment=%s, run=%s). Total services: %d",
                service.id,
                experiment_id,
                run_id,
                len(self.services[key]),
            )

        # Also notify StateProvider-style listeners (for TUI etc.)
        from experimaestro.scheduler.state_status import ServiceAddedEvent

        if experiment_id:
            event = ServiceAddedEvent(
                experiment_id=experiment_id,
                run_id=run_id or "",
                service_id=service.id,
            )
            self._notify_state_listeners_async(event)

    async def aio_submit(self, job: Job) -> JobState:
        """Main scheduler function: submit a job, run it (if needed), and returns
        the status code
        """
        logger.info("Submitting job %s", job)
        job.scheduler = self
        self.waitingjobs.add(job)

        # Note: Job metadata will be written after directory is created in aio_start

        # Creates a link into the experiment folder
        path = experiment.current().jobspath / job.relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_symlink():
            path.unlink()
        path.symlink_to(job.path)

        # Now, notify that the job has been submitted
        self.notify_job_submitted(job)

        try:
            # Run the job and handle retries
            while True:
                try:
                    await self.aio_submit_inner(job)
                    break
                except GracefulTimeout:
                    # If timeout we just start again the loop to start the job
                    # again if needed
                    logger.info(
                        "GracefulTimeout caught for job %s, restarting",
                        job.identifier[:8],
                    )
                except RunSuperseded:
                    # Another scheduler started a run of the job: follow it
                    logger.info(
                        "Job %s was started by another scheduler, following it",
                        job.identifier[:8],
                    )

            logger.debug("Current job scheduler_state is %s", job.scheduler_state)

            # Process job completion: final status write, then hooks
            return await self.aio_final_state(job)
        except BaseException:
            # Whatever happened, this run is over
            job.settle()
            raise

    async def aio_submit_inner(self, job: Job) -> None:
        """Inner job submission logic: load state, check for running process, start if needed.

        This method handles:
        1. Loading existing job state from disk
        2. Checking for already-done or exhausted-retries jobs
        3. Checking for running processes
        4. Starting the job with retry loop for GracefulTimeout

        Args:
            job: The job to submit
        """
        # Try to recover the job directory from any attached folder
        # (backup/move/use) before reading state from disk. If the job
        # ran successfully in a prior experiment and was archived, this
        # lets us reuse the result instead of re-running.
        self._auto_recover_from_folders(job)

        # Load existing job status if available (from previous run)
        # set_state(loading=True) properly handles experiment statistics
        job.load_from_disk()

        # Replay any existing event files for this job (e.g., from a previous
        # scheduler run). Must be AFTER load_from_disk() since that resets
        # progress/carbon from status.json which may be stale.
        self._follow_job_events(job)
        logger.debug("Job state after load_from_disk + events: %s", job.state_dict())

        # Sync scheduler_state from execution state if disk shows a final result
        # (e.g., replaying completed experiment, or scheduler restart after job finished).
        # _load_scheduler_state is a no-op for live Jobs, so scheduler_state may
        # still be WAITING while execution state is DONE/ERROR from disk.
        if job.state.finished() and not job.scheduler_state.finished():
            job.set_scheduler_state(job.state)

        # The last run may have ended with no experiment following it: its end
        # is then recorded now
        if job.state != JobState.DONE:
            await self._recover_run_end(job)

        # Output-validity hook, for jobs whose real output lives outside their
        # directory: there the marker files are only a cache of the answer.
        # Evaluated lazily and at most once, so a transient job nobody needs
        # costs nothing at all.
        _validity: list = []

        def output_valid() -> bool | None:
            if not _validity:
                try:
                    _validity.append(job.is_output_valid())
                except Exception:
                    logger.exception("Error while checking the output of job %s", job)
                    _validity.append(None)
            return _validity[0]

        # Check if job is already done (e.g., replaying a completed experiment)
        if job.state == JobState.DONE:
            if output_valid() is not False:
                return
            # Stale marker: fall through, but let the transient gate below
            # decide whether the job actually has to be re-run.
            job.clear_done_marker()

        # A resumable job is retried after a timeout, at most max_retries
        # times: past that it is not restarted (the user can retry it from the
        # warning shown in the UIs, or by submitting it with a higher
        # max_retries). Any other failure is not a retry: the job runs again,
        # with a fresh retry count.
        if job.scheduler_state.is_error() and job.resumable:
            if (
                job.scheduler_state.failure_reason != JobFailureStatus.TIMEOUT
                or job.reset_retries
            ):
                job.retry_count = 0
            elif job.retry_count >= job.max_retries:
                self._retries_exhausted(job)
                return
        job.reset_retries = False

        # Check if we have a running process
        if not job.state.finished():
            process = await job.aio_process()

            if process is not None:
                logger.info(
                    "Got process %s for job %s - waiting to complete", process, job
                )

                # Just wait for the process to finish since it is already
                # running
                return await self._wait_for_job_process(job, process)

        # If not done or running, start the job (unless another scheduler
        # starts another run meanwhile, see aio_start)
        job._start_after_run = self._run_on_disk(job)
        if not job.state.finished() or job.scheduler_state.is_error():
            # OK, we can reset the job state to run afresh if needed (i.e.
            # error state)
            job._clear_transient_fields()

            # Check if this is a transient job that is not needed
            if job.transient.is_transient and not job._needed_transient:
                logger.debug("Job is transient and not needed, discarding for now")
                job.set_scheduler_state(JobState.TRANSIENT)
            elif output_valid() is True:
                # The output is already there (e.g. produced outside of this
                # workspace): adopt it rather than doing the work again.
                job.mark_done()
                return
            else:
                # Job needs to run, set in WAITING mode
                job.set_scheduler_state(JobState.WAITING)

            # Start the job if not skipped (scheduler_state is still WAITING)
            # Loop to handle GracefulTimeout for resumable tasks
            logger.debug(
                "No process for job %s (scheduler_state %s), starting",
                job,
                job.scheduler_state,
            )
            while job.scheduler_state == JobState.WAITING:
                try:
                    state = await self.aio_start(job)
                    logger.debug(
                        "aio_start returned %s for job %s", state, job.identifier[:8]
                    )
                    if state is not None:
                        job.set_scheduler_state(state)
                        logger.debug(
                            "Job %s state after set_state: %s",
                            job.identifier[:8],
                            job.state,
                        )
                    break  # Exit loop on success
                except (GracefulTimeout, RunSuperseded):
                    # Just re-raise
                    raise
                except Exception:
                    logger.exception("Got an exception while starting the job")
                    raise

    async def aio_final_state(self, job: Job) -> JobState:
        """Record the final state of a job run, and start settling it

        This method handles:
        1. Skip processing for UNSCHEDULED jobs (transient jobs not needed)
        2. Write final status file (if different from disk)
        3. Remove job from waiting jobs, and notify listeners
        4. Run the hooks in the background (see :meth:`aio_settle`): the
           state is recorded, so dependents need not wait for them

        Args:
            job: The job that has completed

        Returns:
            The final job state
        """
        logger.debug("Processing final state for job %s", job.identifier[:8])

        # Skip processing for UNSCHEDULED jobs (transient jobs that weren't needed)
        unscheduled = job.scheduler_state.is_unscheduled()
        if unscheduled:
            logger.debug(
                "Skipping final state for unscheduled job %s", job.identifier[:8]
            )

        else:
            # Finalize status: load from disk (carbon info), write if different
            # Preserve current scheduler_state since it was already set by aio_submit_inner
            # (load_from_disk would otherwise overwrite it with stale disk state).
            # Same for the exit code, which only the scheduler knows
            current_scheduler_state = job.scheduler_state
            exit_code = job.exit_code

            def preserve_state_callback(j: Job):
                j.set_scheduler_state(current_scheduler_state)
                if exit_code is not None:
                    j.exit_code = exit_code

            await job.finalize_status(callback=preserve_state_callback)

        # Remove from waiting jobs
        self.waitingjobs.discard(job)

        # Notify with final state
        self.notify_job_state(job)

        if unscheduled:
            job.settle()
        else:
            task = asyncio.create_task(self.aio_settle(job, job.settled))
            self._settling.add(task)
            task.add_done_callback(self._settling.discard)

        return job.scheduler_state

    async def aio_settle(self, job: Job, settled: asyncio.Future | None):
        """Run the hooks of a finished job run, then mark it as settled

        :param settled: the settled future of the run (the job may be
            resubmitted, and get a new one, while the hooks run)
        """
        try:
            results = await asyncio.gather(
                *(hook.on_finished(job) for hook in self.hooks),
                return_exceptions=True,
            )
            for hook, result in zip(self.hooks, results):
                if isinstance(result, BaseException):
                    logger.error(
                        "Error in hook %s for job %s",
                        hook,
                        job,
                        exc_info=result,
                    )
        finally:
            job.settle(settled)

    async def _follow_pending(self, job: Job, process: "Process") -> None:
        """Record why the launcher still queues a job, as its process tells it

        The reason is kept with the job, sent with its scheduler state and
        written in its status file (for the monitors started later).
        """
        # Moves the job to a fallback launcher if it stays stuck
        fallback: asyncio.Task | None = None
        stuck = False
        try:
            async for pending in process.aio_pending_updates():
                # A job that started is not queued (late answer of the launcher)
                if pending is not None and job.state != JobState.SCHEDULED:
                    continue

                stuck = pending is not None and pending.stuck
                if stuck:
                    if fallback is None and job.launcher_fallbacks:
                        fallback = asyncio.create_task(self._fallback(job, process))
                elif fallback is not None:
                    fallback.cancel()
                    fallback = None

                if pending == job.pending:
                    continue
                if stuck:
                    logger.warning(
                        "Job %s may not start by itself: %s",
                        job,
                        pending.detail or pending.reason,
                    )
                job.pending = pending
                self.notify_job_state(job)
                await asyncio.to_thread(job.write_pending_status)

            # The job left the queue: its launcher starts jobs, unless the
            # job was stuck (e.g. cancelled)
            if not stuck:
                self._launcher_started(job.launcher)
        except Exception:
            logger.warning(
                "Error while following why job %s is queued", job, exc_info=True
            )
        finally:
            if fallback is not None:
                fallback.cancel()

    def _launcher_stuck(self, launcher: "Launcher") -> None:
        """Remembers that one more job stayed stuck in the queue of a launcher"""
        if (key := launcher.availability_key()) is not None:
            count, _ = self._stuck_launchers.get(key, (0, 0.0))
            self._stuck_launchers[key] = (count + 1, time.monotonic())

    def _launcher_started(self, launcher: "Launcher") -> None:
        """A job left the queue of a launcher: forgets the stuck ones"""
        if (key := launcher.availability_key()) is not None:
            self._stuck_launchers.pop(key, None)

    def _skipped(self, launcher: "Launcher") -> bool:
        """Whether the fallbacks of a launcher should be used instead of it:
        ``fallback_threshold`` jobs in a row stayed stuck in the queue of a
        launcher with the same availability, the last one less than
        ``fallback_retry_delay`` seconds ago"""
        if launcher.fallback_threshold is None:
            return False
        if (key := launcher.availability_key()) is None:
            return False
        count, last = self._stuck_launchers.get(key, (0, 0.0))
        return (
            count >= launcher.fallback_threshold
            and time.monotonic() - last < launcher.fallback_retry_delay
        )

    def _choose_launcher(self, job: Job) -> None:
        """Before launching a job: skips the launchers that left the last
        jobs stuck (see :meth:`_skipped`), when the job has fallback launchers

        The preferred launcher is tried again after its retry delay.
        """
        candidates = [job.launcher, *job.launcher_fallbacks]
        for ix, launcher in enumerate(candidates):
            if not self._skipped(launcher):
                if ix > 0:
                    logger.warning(
                        "Job %s: using fallback launcher %s (jobs may not start with %s)",
                        job,
                        launcher,
                        job.launcher,
                    )
                    job.launcher = launcher
                    job.launcher_fallbacks = candidates[ix + 1 :]
                return

    async def _fallback(self, job: Job, process: "Process") -> None:
        """Moves a job that stays stuck in the queue of its launcher to its
        fallback launchers, one after the other

        Cancelled when the job is not stuck anymore.
        """
        try:
            while job.launcher_fallbacks:
                await asyncio.sleep(job.fallback_delay)
                self._launcher_stuck(job.launcher)

                while job.launcher_fallbacks:
                    target = job.launcher_fallbacks.pop(0)
                    if self._skipped(target):
                        logger.info(
                            "Job %s: not moved to %s (jobs may not start with it)",
                            job,
                            target,
                        )
                        continue
                    # (not interrupted: once moved, the job has a new launcher)
                    if await asyncio.shield(self._move(job, process, target)):
                        break
        except Exception:
            logger.warning(
                "Error while moving job %s to a fallback launcher", job, exc_info=True
            )

    @staticmethod
    async def _move(job: Job, process: "Process", target: "Launcher") -> bool:
        """Moves a queued job to another launcher, if its process can be"""
        reason = job.pending.reason if job.pending else "?"
        change = await process.aio_move(job.launcher, target)
        if change is None:
            return False
        logger.warning(
            "Job %s was stuck in the queue (%s): moved to fallback launcher %s (%s)",
            job,
            reason,
            target,
            change,
        )
        # (also used if the job is launched again)
        job.launcher = target
        return True

    async def _wait_for_job_process(self, job: Job, process: "Process") -> None:
        """Wait for a running job process to complete and update state.

        Args:
            job: The job with a running process
            process: The process to wait for
        """

        # And now, we wait...
        follower = asyncio.create_task(self._follow_pending(job, process))
        try:
            code = await process.aio_code()
        finally:
            follower.cancel()
        logger.info("Job %s completed with code %s", job, code)

        # Record exit code if available
        if code is not None:
            job.exit_code = code

        await self._aio_run_ended(job, process, self._final_state(job, process, code))

    async def _aio_run_ended(
        self, job: Job, process: "Process", state: JobState
    ) -> JobState:
        """End of a run of the job, in ``state``

        Whether this scheduler started the process or re-attached to it, several
        schedulers can wait for it (experiments sharing the job, a run of an
        experiment re-attaching to the jobs of a previous one). Under the job
        lock, the first one records the end of the run (and counts a timeout
        as a retry); the others find it recorded. A resumable task that timed
        out is then restarted (by one of them, see :meth:`aio_start`).

        Raises:
            GracefulTimeout: the job is restarted
            RunSuperseded: another run of the job was started meanwhile
        """
        run = self._process_spec(process)
        if await self._record_run_end(job, run, state) is None:
            job._process = None
            raise RunSuperseded()

        job.set_scheduler_state(state)
        if self._restarts_after(job, state):
            self._restart_after_timeout(job)

        self.notify_job_state(job)
        return state

    async def _recover_run_end(self, job: Job) -> None:
        """Records the end of the last run of the job, if no scheduler did

        This is the case when no experiment followed the job when its run ended
        (they had all stopped). As when following it, the launcher is asked
        how the run ended (SLURM terminates a job at its time limit, the job
        then writes that it was cancelled), and the end is recorded under the
        job lock — once, whatever the number of schedulers doing it — with a
        timeout counted as a retry.
        """
        from experimaestro.connectors import Process

        run = self._run_on_disk(job)
        if run is None or _same_process(job.finalized_process, run):
            return
        if await job.aio_process() is not None:
            # Still running: followed as usual
            return

        marker = JobState.from_path(job.path, job.name)
        details = FailureDetails.from_path(job.path, job.name)
        code = details.code if details is not None else None
        ended = await Process.aio_ended(job.launcher.connector, run)
        if ended is not None:
            process, launcher_code = ended
            if code is None:
                code = launcher_code
            state = self._final_state(job, process, code)
        elif marker is not None:
            state = marker
        else:
            # Nothing is known about how the run ended
            return

        logger.info(
            "The run of job %s ended with no experiment following it (%s)",
            job,
            state,
        )
        job.exit_code = code
        outcome = await self._record_run_end(job, run, state)
        if outcome is None:
            # Another run was started meanwhile: followed as usual
            return
        # Recorded by this scheduler or another one (the status and markers
        # were then read again)
        job.set_scheduler_state(state if outcome else job.state)

    #: Delay (seconds) between two attempts to take the job lock to record the
    #: end of a run (the run on disk is checked in between)
    RUN_END_LOCK_POLL = 1.0

    async def _record_run_end(
        self, job: Job, run: dict | None, state: JobState
    ) -> bool | None:
        """Records the end of the run ``run`` of the job, under the job lock

        The lock is taken with a timeout, the run on disk being checked between
        two attempts: the master process of a newer run holds the job lock
        while it runs.

        Returns:
            True if this scheduler recorded it, False if another one did, None
            if another run of the job was started meanwhile
        """
        code = job.exit_code
        while True:
            if not self._is_current_run(job, run):
                return None
            lock = create_async_file_lock(job.lockpath, timeout=self.RUN_END_LOCK_POLL)
            try:
                await lock.acquire()
            except filelock.Timeout:
                continue

            try:
                outcome: bool | None = None

                def record(j: Job) -> bool:
                    nonlocal outcome
                    if not self._is_current_run(j, run):
                        return False
                    if run is not None and _same_process(j.finalized_process, run):
                        outcome = False
                        return False

                    outcome = True
                    j.set_scheduler_state(state)
                    j.exit_code = code
                    # Only a timeout counts as a retry (it is the only
                    # failure that restarts the job)
                    if self._restarts_after(j, state):
                        j.retry_count += 1
                    j.finalized_process = run
                    self._write_launcher_failure(j, code, state)
                    return True

                logger.debug("[job ended] Finalizing")
                await job.finalize_status(callback=record, locked=True)
                return outcome
            finally:
                await lock.release()

    @staticmethod
    def _process_spec(process: "Process") -> dict | None:
        """Specification of a process (None if it has none)"""
        try:
            return process.tospec()
        except NotImplementedError:
            return None

    @staticmethod
    def _run_on_disk(job: Job) -> dict | None:
        """Process (specification) of the last run of the job started, as
        recorded in its status (None if none is)"""
        from experimaestro.utils.atomic import read_json

        try:
            status = read_json(job.status_path)
            # (status written before started_process existed: process is only
            # kept while the run is live)
            return status.get("started_process") or status.get("process")
        except (OSError, ValueError, AttributeError):
            return None

    @classmethod
    def _is_current_run(cls, job: Job, run: dict | None) -> bool:
        """Whether ``run`` is the last run of the job started (a status that
        records no run says nothing against it)"""
        on_disk = cls._run_on_disk(job)
        return on_disk is None or (run is not None and _same_process(on_disk, run))

    @staticmethod
    def _restarts_after(job: Job, state: JobState) -> bool:
        """Whether the job is restarted after its process ended in ``state``:
        only a resumable task that timed out is (aio_submit_inner reports the
        job when it has no retry left)"""
        return (
            state.is_error()
            and state.failure_reason == JobFailureStatus.TIMEOUT
            and job.resumable
        )

    @staticmethod
    def _restart_after_timeout(job: Job) -> NoReturn:
        """Restart a resumable task that timed out (its retry being counted)"""
        logger.info(
            "Resumable task %s timed out - restarting (attempt %d/%d)",
            job,
            job.retry_count,
            job.max_retries,
        )

        # Clear cached process so aio_run() will create a new one
        job._process = None

        # aio_submit loops to restart the job
        raise GracefulTimeout()

    async def aio_start(self, job: Job) -> JobState | None:  # noqa: C901
        """Start a job with full job starting logic

        This method handles job locking, dependency acquisition, directory setup,
        and job execution while using the scheduler's coordination lock to prevent
        race conditions between multiple jobs.

        :param job: The job to start
        :return: JobState.WAITING if dependencies could not be locked, JobState.DONE
            if job completed successfully, JobState.ERROR if job failed during execution,
            or None (should not occur in normal operation)
        :raises Exception: Various exceptions during job execution, dependency locking,
            or process creation
        """
        from experimaestro.locking import DynamicDependencyLocks, LockError

        # Separate static and dynamic dependencies
        static_deps = [d for d in job.dependencies if not d.is_dynamic()]
        dynamic_deps = [d for d in job.dependencies if d.is_dynamic()]

        logger.debug(
            "Starting job %s with %d dependencies (%d static, %d dynamic)",
            job,
            len(job.dependencies),
            len(static_deps),
            len(dynamic_deps),
        )

        # First, wait for all static dependencies (jobs) to complete
        # These don't need the dependency lock as they can't change state
        # Static dependency locks don't need to be added to locks list
        logger.debug("Waiting for %d static dependencies", len(static_deps))
        for dependency in static_deps:
            logger.debug("Waiting for static dependency %s", dependency)
            try:
                await dependency.aio_lock()
            except RuntimeError as e:
                # Dependency failed - mark job as failed due to dependency
                logger.warning("Job %s cannot start: dependency failed: %s", job, e)
                return JobStateError(JobFailureStatus.DEPENDENCY)

        # We first lock the job before proceeding
        self._check_start(job)
        async with DynamicDependencyLocks() as locks:
            logger.debug("[starting] Locking job %s", job)
            async with job.launcher.connector.async_lock(job.lockpath):
                logger.debug("[starting] Locked job %s", job)
                crashpoint("scheduler.job_lock_acquired")
                self._check_start(job)

                state = None
                try:
                    # Now handle dynamic dependencies (tokens) with retry logic
                    # CRITICAL: Only one task at a time can acquire dynamic dependencies
                    # to prevent deadlocks (e.g., Task A holds Token1 waiting for Token2,
                    # Task B holds Token2 waiting for Token1)
                    if dynamic_deps:
                        async with self.dependencyLock:
                            logger.debug(
                                "Locking %d dynamic dependencies (tokens)",
                                len(dynamic_deps),
                            )
                            while True:
                                all_locked = True
                                for idx, dependency in enumerate(dynamic_deps):
                                    try:
                                        # Use timeout=0 for first dependency, 0.1s for subsequent
                                        timeout = 0 if idx == 0 else 0.1
                                        # Acquire the lock (this might block on IPC locks)
                                        lock = await dependency.aio_lock(
                                            timeout=timeout
                                        )
                                        locks.append(lock)
                                    except LockError:
                                        logger.info(
                                            "Could not lock %s, retrying",
                                            dependency,
                                        )
                                        # Release all locks and restart
                                        for lock in locks.locks:
                                            await lock.aio_release()
                                        locks.locks.clear()
                                        # Put failed dependency first
                                        dynamic_deps.remove(dependency)
                                        dynamic_deps.insert(0, dependency)
                                        all_locked = False
                                        break
                                    except Exception as e:
                                        # Check if this is a StaleLockError
                                        from experimaestro.locking import StaleLockError

                                        if isinstance(e, StaleLockError):
                                            logger.warning(
                                                "Stale locks detected for %s: %s",
                                                dependency,
                                                e.description[:100],
                                            )
                                            # Create warning event to listeners
                                            from experimaestro.scheduler.state_status import (
                                                WarningEvent,
                                            )

                                            experiment_id, run_id = (
                                                self._job_experiment(job)
                                            )
                                            warning_event = WarningEvent(
                                                experiment_id=experiment_id,
                                                run_id=run_id,
                                                warning_key=e.warning_key,
                                                description=e.description,
                                                actions=e.actions,
                                                context=e.context,
                                            )

                                            # Register action callbacks and metadata
                                            self.register_warning_actions(
                                                e.warning_key,
                                                e.callbacks,
                                                warning_event,
                                            )

                                            # Emit warning event to listeners
                                            self._notify_state_listeners(warning_event)
                                            logger.info(
                                                "Emitted WarningEvent for stale locks: %s",
                                                e.warning_key,
                                            )
                                        # Re-raise to trigger retry logic
                                        raise LockError(f"Failed to acquire lock: {e}")

                                if all_locked:
                                    # All locks acquired successfully
                                    break

                    # Creates the main directory
                    directory = job.path
                    logger.debug("Making directories job %s...", directory)

                    # A task that is not resumable starts afresh
                    await self._clean_job_directory(job)

                    if not directory.is_dir():
                        directory.mkdir(parents=True, exist_ok=True)

                    # Clean up old job event files from previous runs
                    job._cleanup_event_files()

                    # Clean up old marker files (.done/.failed) from previous runs
                    self._cleanup_job_marker_files(job)
                    crashpoint("scheduler.markers_cleared")

                    # Generate run_group_id on first run (preserved across retries)
                    if job.run_group_id is None:
                        job.run_group_id = datetime.now().strftime("%Y%m%d-%H%M%S.%f")[
                            :18
                        ]

                    # Forget the exit code of the previous run
                    job.exit_code = None

                    # Write metadata with submit and start time (after directory creation)
                    job.status_path.parent.mkdir(parents=True, exist_ok=True)
                    atomic_write_json(job.status_path, job.state_dict())

                    # Notify locks before job starts (e.g., create symlinks)
                    await locks.aio_job_before_start(job)

                except Exception:
                    logger.warning(
                        "Error while locking job %s (path: %s), will retry",
                        job,
                        job.path,
                        exc_info=True,
                    )
                    return JobState.WAITING

                try:
                    # Rotate logs if this is a retry of a resumable task
                    if job.resumable and job.retry_count > 0:
                        job.rotate_logs()

                    # Runs the job (with a fallback launcher if jobs do not
                    # start with its launcher)
                    self._choose_launcher(job)
                    process = await job.aio_run()
                    crashpoint("scheduler.job_launched")

                    # Notify locks that job has started
                    await locks.aio_job_started(job, process)

                    # Write locks.json for job process (if there are dynamic locks)
                    if locks.locks:
                        atomic_write_json(
                            job.path / "locks.json",
                            {"dynamic_locks": locks.to_json()},
                        )
                except Exception:
                    logger.error(
                        "Error while starting job %s (path: %s)",
                        job,
                        job.path,
                        exc_info=True,
                    )
                    return JobState.ERROR

            # The job process will update this to RUNNING when it starts. We set
            # it to SCHEDULED here to reflect that the job has been launched and
            # is awaiting execution.
            job.set_scheduler_state(JobState.SCHEDULED)

            # Pre-register the job entity with the event reader so that
            # file watcher events are properly routed when the job process
            # starts writing event files.
            self._follow_job_events(job)

            # Wait for job to complete while holding locks
            follower = asyncio.create_task(self._follow_pending(job, process))
            try:
                logger.debug("Waiting for job %s process to end", job)

                code = await process.aio_code()
                crashpoint("scheduler.job_exited")
                logger.debug("Got return code %s for %s", code, job)

                # Record exit code if available
                if code is not None:
                    logger.info("Job %s ended with code %s", job, code)
                    job.exit_code = code
                else:
                    logger.info("Job %s ended, reading state from files", job)

                state = self._final_state(job, process, code)
                logger.debug(
                    "Final state of job %s: %s (code=%s)",
                    job.identifier[:8],
                    state,
                    code,
                )

            except JobError:
                logger.error(
                    "Error while running job %s (path: %s)",
                    job,
                    job.path,
                    exc_info=True,
                )
                state = JobState.ERROR

            except Exception:
                logger.error(
                    "Error while running job %s (in experimaestro, path: %s)",
                    job,
                    job.path,
                    exc_info=True,
                )
                state = JobState.ERROR

            finally:
                follower.cancel()

            # Notify locks that job has finished (before releasing)
            await locks.aio_job_finished(job)

        # Locks are released here after job completes
        return await self._aio_run_ended(job, process, state)

    def _check_start(self, job: Job) -> None:
        """Checks, before starting the job, that no other scheduler did since
        this one decided to (in :meth:`aio_submit_inner`)

        Raises:
            RunSuperseded: the job is done, or another run was started
        """
        run = getattr(job, "_start_after_run", _NO_RUN)
        if job.donepath.exists() or (
            run is not _NO_RUN and not _same_process(self._run_on_disk(job), run)
        ):
            raise RunSuperseded()

    @staticmethod
    def _job_experiment(job: Job) -> tuple[str, str]:
        """Experiment and run IDs a warning about a job belongs to: the last
        experiment the job was submitted in (empty if none)"""
        if not job.experiments:
            return "", ""
        xp = job.experiments[-1]
        return xp.experiment_id, xp.run_id

    def _retries_exhausted(self, job: Job) -> None:
        """Report a resumable job that timed out with no retry left

        The job is not restarted: a warning tells the user, with an action to
        retry it anyway (with a fresh retry count).
        """
        from experimaestro.scheduler.state_status import WarningEvent

        description = (
            f"Job {job.task_id} ({job.identifier[:8]}) timed out"
            f" {job.retry_count} time(s), the maximum number of retries"
            f" (max_retries={job.max_retries}): it is not restarted."
        )
        logger.warning("%s", description)

        experiment_id, run_id = self._job_experiment(job)
        warning_key = f"retries_exhausted_{job.identifier}"

        def retry():
            job.reset_retries = True
            self.submit(job)

        warning_event = WarningEvent(
            experiment_id=experiment_id,
            run_id=run_id,
            warning_key=warning_key,
            description=description,
            actions={"retry": "Retry anyway", "dismiss": "Dismiss"},
            context={
                "title": "Retries exhausted",
                "task_id": job.task_id,
                "job_id": job.identifier,
                "retry_count": job.retry_count,
                "max_retries": job.max_retries,
            },
        )
        self.register_warning_actions(
            warning_key, {"retry": retry, "dismiss": lambda: None}, warning_event
        )
        self._notify_state_listeners(warning_event)

    @staticmethod
    def _final_state(job: Job, process: "Process", code: int | None) -> JobState:
        """State of a job whose process ended

        The ``.done``/``.failed`` markers written by the job process give the
        state, unless the launcher knows better: a job that failed or was
        cancelled may have been stopped by the launcher (e.g. SLURM sends
        SIGTERM when the time limit is reached, so the job writes that it was
        cancelled while it timed out).
        """
        state = JobState.from_path(job.path, job.name)

        if (
            state is not None
            and state.is_error()
            and state.failure_reason
            in (JobFailureStatus.FAILED, JobFailureStatus.CANCELLED)
            and code is not None
        ):
            process_state = process.get_job_state(code)
            if (
                process_state.is_error()
                and process_state.failure_reason is not None
                and process_state.failure_reason != JobFailureStatus.FAILED
            ):
                # The launcher detected a more specific failure reason
                state = process_state

        if state is None:
            if code is not None:
                # Fall back to process-specific state detection
                state = process.get_job_state(code)
            else:
                logger.error("No .done or .failed file found for job %s", job)
                state = JobState.ERROR
        return state

    @staticmethod
    def _write_launcher_failure(job: Job, code: int | None, state: JobState) -> None:
        """Record a failure explained by the launcher in the ``.failed`` marker

        Called while the job lock is held, when the launcher explains the
        failure (``state.message``): for a job SLURM refused to start (which
        wrote no marker) or terminated at its time limit (which wrote that it
        was cancelled). The marker then keeps the reason after the experiment
        ends, and its message is shown in the job details; what the job wrote
        is kept under ``job``.
        """
        if not (state.is_error() and state.message) or state.failure_reason is None:
            return
        reason = state.failure_reason.name.lower()
        try:
            previous = json.loads(job.failedpath.read_text())
        except (OSError, ValueError):
            previous = None
        if isinstance(previous, dict) and previous.get("reason") == reason:
            # Already recorded (by the job itself or an earlier call)
            return

        marker: dict[str, Any] = {
            "code": code,
            "reason": reason,
            "message": state.message,
        }
        if isinstance(previous, dict):
            marker["job"] = previous
        try:
            atomic_write_json(job.failedpath, marker, fsync=True)
        except OSError:
            logger.warning(
                "Could not write the failure marker of %s", job, exc_info=True
            )

    # =========================================================================
    # StateProvider abstract method implementations
    # =========================================================================

    def get_experiments(
        self,
        since: datetime | None = None,  # noqa: ARG002
        *,
        refresh: bool = False,  # noqa: ARG002 - live state is never stale
    ) -> list[BaseExperiment]:
        """Get list of all live experiments"""
        # Note: 'since' filter not applicable for live scheduler
        return list(self.experiments.values())

    def get_experiment(
        self,
        experiment_id: str,
        *,
        refresh: bool = False,  # noqa: ARG002 - live state is never stale
    ) -> BaseExperiment | None:
        """Get a specific experiment by ID"""
        return self.experiments.get(experiment_id)

    def get_experiment_runs(
        self,
        experiment_id: str,
        *,
        refresh: bool = False,  # noqa: ARG002 - live state is never stale
    ) -> list[BaseExperiment]:
        """Get all runs for an experiment

        For a live scheduler, returns the live experiment directly.
        """
        exp = self.experiments.get(experiment_id)
        if not exp:
            return []

        # Return the live experiment (it already implements BaseExperiment)
        return [exp]

    def get_current_run(
        self,
        experiment_id: str,
        *,
        refresh: bool = False,  # noqa: ARG002 - live state is never stale
    ) -> str | None:
        """Get the current run ID for an experiment"""
        exp = self.experiments.get(experiment_id)
        return exp.run_id if exp else None

    def get_jobs(
        self,
        experiment_id: str | None = None,
        run_id: str | None = None,  # noqa: ARG002 - not used in live scheduler
        task_id: str | None = None,
        state: str | None = None,
        tags: dict[str, str] | None = None,
        since: datetime | None = None,  # noqa: ARG002 - not used in live scheduler
        *,
        refresh: bool = False,  # noqa: ARG002 - live state is never stale
    ) -> list[BaseJob]:
        """Query jobs with optional filters"""
        jobs: list[BaseJob] = list(self.jobs.values())

        # Filter by experiment
        if experiment_id:
            exp = self.experiments.get(experiment_id)
            if exp:
                jobs = [j for j in jobs if j.experiments and exp in j.experiments]
            else:
                jobs = []

        # Filter by task_id
        if task_id:
            jobs = [j for j in jobs if j.task_id == task_id]

        # Filter by state (uses scheduler_state for live scheduler)
        if state:
            jobs = [j for j in jobs if j.scheduler_state.name.lower() == state.lower()]

        # Filter by tags (all tags must match)
        if tags:
            jobs = [j for j in jobs if all(j.tags.get(k) == v for k, v in tags.items())]

        return jobs

    def get_job(
        self,
        task_id: str,  # noqa: ARG002 - job_id is sufficient in live scheduler
        job_id: str,
        *,
        refresh: bool = False,  # noqa: ARG002 - live state is never stale
    ) -> BaseJob | None:
        """Get a specific job"""
        return self.jobs.get(job_id)

    def get_all_jobs(
        self,
        state: str | None = None,
        tags: dict[str, str] | None = None,
        since: datetime | None = None,  # noqa: ARG002 - not used in live scheduler
        *,
        refresh: bool = False,  # noqa: ARG002 - live state is never stale
    ) -> list[BaseJob]:
        """Get all jobs across all experiments"""
        jobs: list[BaseJob] = list(self.jobs.values())

        if state:
            jobs = [j for j in jobs if j.scheduler_state.name.lower() == state.lower()]

        if tags:
            jobs = [j for j in jobs if all(j.tags.get(k) == v for k, v in tags.items())]

        return jobs

    def get_services(
        self,
        experiment_id: str | None = None,
        run_id: str | None = None,
        *,
        refresh: bool = False,  # noqa: ARG002 - live state is never stale
    ) -> list[BaseService]:
        """Get services for an experiment

        Services are stored in the scheduler and persist after experiments finish.
        """
        if experiment_id is None:
            # Return all services from all experiments
            services = []
            for services_dict in self.services.values():
                services.extend(services_dict.values())
            return services

        # Get services for specific experiment
        services = []
        if run_id is not None:
            # Specific run requested
            key = (experiment_id, run_id)
            services_dict = self.services.get(key, {})
            services = list(services_dict.values())
        else:
            # No run_id specified - return services from all runs of this experiment
            for (exp_id, _run_id), services_dict in self.services.items():
                if exp_id == experiment_id:
                    services.extend(services_dict.values())

        logger.debug(
            "get_services(%s, %s): returning %d services",
            experiment_id,
            run_id,
            len(services),
        )
        return services

    def _get_run_info(
        self, experiment_id: str, run_id: str | None = None
    ) -> SchedulerExperimentRunInfo | None:
        """Get the run info for an experiment/run, or None if not found."""
        exp = self.experiments.get(experiment_id)
        if not exp:
            return None
        if run_id is None:
            run_id = exp.run_id
        return self._run_infos.get((experiment_id, run_id))

    def get_tags_map(
        self,
        experiment_id: str,
        run_id: str | None = None,
        *,
        refresh: bool = False,  # noqa: ARG002 - live state is never stale
    ) -> dict[str, dict[str, str]]:
        info = self._get_run_info(experiment_id, run_id)
        return info.tags if info else {}

    def get_dependencies_map(
        self,
        experiment_id: str,
        run_id: str | None = None,
        *,
        refresh: bool = False,  # noqa: ARG002 - live state is never stale
    ) -> dict[str, list[str]]:
        info = self._get_run_info(experiment_id, run_id)
        return info.dependencies if info else {}

    def get_experiment_job_info(
        self,
        experiment_id: str,
        run_id: str | None = None,
        *,
        refresh: bool = False,  # noqa: ARG002 - live state is never stale
    ) -> dict[str, "ExperimentJobInformation"]:
        info = self._get_run_info(experiment_id, run_id)
        return info.job_infos if info else {}

    def get_run_objects(
        self,
        experiment_id: str,
        run_id: str | None = None,
        *,
        refresh: bool = False,  # noqa: ARG002 - live state is never stale
    ) -> list[dict]:
        from experimaestro.scheduler.objects_writer import read_objects

        # objects.jsonl is written as jobs are submitted
        exp = self.experiments.get(experiment_id)
        if exp is None or exp.workdir is None or run_id not in (None, exp.run_id):
            raise FileNotFoundError(f"No live run {run_id} for {experiment_id}")
        return read_objects(exp.workdir / "objects.jsonl")

    def kill_job(self, job: BaseJob, perform: bool = False) -> bool:
        """Kill a running or scheduled job.

        For the scheduler, this is a live operation. Works for both:
        - RUNNING jobs: actively executing
        - SCHEDULED jobs: submitted to launcher (e.g., SLURM pending queue)

        Raises:
            RuntimeError: If the job cannot be killed.
        """
        if not perform:
            # Just check if the job can be killed
            return job.scheduler_state.running()

        if not job.scheduler_state.running():
            raise RuntimeError("Job is not running or scheduled")

        # Get the actual Job from our jobs dict
        actual_job = self.jobs.get(job.identifier)
        if actual_job is None:
            raise RuntimeError("Job not found in scheduler")

        # The process handle, or the one recorded in the PID file (job
        # re-attached from an earlier run)
        try:
            in_loop = asyncio.get_running_loop() is self.loop
        except RuntimeError:
            in_loop = False
        if in_loop:
            raise RuntimeError("kill_job cannot be called from the scheduler loop")
        process = asyncio.run_coroutine_threadsafe(
            actual_job.aio_process(), self.loop
        ).result()
        if process is None:
            raise RuntimeError("No process found for job")

        try:
            process.kill()
            return True
        except Exception as e:
            logger.exception("Failed to kill job %s", job.identifier)
            raise RuntimeError(f"Failed to kill process: {e}") from e

    def clean_job(
        self,
        job: BaseJob,  # noqa: ARG002
        perform: bool = False,  # noqa: ARG002
    ) -> bool:
        """Clean a finished job

        For the scheduler, jobs are automatically cleaned when they finish.
        """
        # Live scheduler doesn't support cleaning jobs
        return False

    def get_process_info(self, job: BaseJob):
        """Get process information for a job

        For the scheduler, we can access the actual Job and read its PID file.
        """
        from experimaestro.scheduler.state_provider import ProcessInfo
        from experimaestro.connectors import Process as ProcessHandler

        # Get the actual Job from our jobs dict
        actual_job = self.jobs.get(job.identifier)
        if actual_job is None:
            return None

        # Try to read the PID file
        try:
            pidpath = getattr(actual_job, "pidpath", None)
            if pidpath is None or not pidpath.exists():
                return None

            pinfo = json.loads(pidpath.read_text())
            pid = pinfo.get("pid")
            proc_type = pinfo.get("type", "unknown")

            if pid is None:
                return None

            # Check if running based on scheduler state
            running = actual_job.scheduler_state == JobState.RUNNING

            return ProcessInfo(
                pid=pid,
                type=proc_type,
                running=running,
                detail=ProcessHandler.describe_definition(pinfo),
            )
        except Exception:
            return None

    def close(self) -> None:
        """Close the state provider and clean up resources"""
        # Stop all job event readers
        self._stop_job_event_reader()

    @property
    def read_only(self) -> bool:
        """Live scheduler is read-write"""
        return False

    @property
    def is_remote(self) -> bool:
        """Live scheduler is local"""
        return False
