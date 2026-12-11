"""Base interfaces for job and experiment data

This module defines abstract interfaces that represent job and experiment information.
These interfaces provide a common API between live jobs/experiments and those
loaded from the database.

- JobState: Base class for job states with singleton instances
- JobFailureStatus: Enum for failure reasons
- BaseJob: Interface defining job attributes and metadata operations
- BaseExperiment: Interface defining experiment attributes

The existing Job and experiment classes should provide these same attributes
to enable unified access in the TUI and other monitoring tools.
"""

import enum
import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional
from collections.abc import Callable, Mapping, Sequence
from experimaestro.locking import create_file_lock
from experimaestro.utils.atomic import atomic_write_json

if TYPE_CHECKING:
    from collections.abc import Iterable

    from experimaestro.connectors import Process
    from experimaestro.scheduler.execution import ExecutionInfo
    from experimaestro.scheduler.state_provider import CarbonMetricsData
    from experimaestro.scheduler.state_status import EventBase, JobStateChangedEvent
    from experimaestro.carbon.base import CarbonAggregateData, CarbonImpactData

logger = logging.getLogger("xpm.interfaces")


#: Value of a tag (as given to ``Config.tag``)
TagValue = str | int | float | bool


@dataclass
class ExperimentJobInformation:
    """Lightweight job information for experiment state serialization

    This class contains the minimal job metadata stored in status.json and jobs.jsonl.
    Full job state (progress, state changes, etc.) comes from events.jsonl replay
    or from the state provider.
    """

    job_id: str
    task_id: str
    tags: dict[str, str] = field(default_factory=dict)
    timestamp: float | None = None
    transient: int = 0
    #: Identifiers of the jobs this job depends on (in this experiment)
    depends_on: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary for JSON"""
        result = {
            "job_id": self.job_id,
            "task_id": self.task_id,
            "tags": self.tags,
            "timestamp": self.timestamp,
        }
        if self.transient:
            result["transient"] = self.transient
        if self.depends_on:
            result["depends_on"] = self.depends_on
        return result

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ExperimentJobInformation":
        """Create from dictionary"""
        return cls(
            job_id=d["job_id"],
            task_id=d["task_id"],
            tags=d.get("tags", {}),
            timestamp=d.get("timestamp"),
            depends_on=d.get("depends_on", []),
        )


def serialize_timestamp(ts: float | datetime | str | None) -> str | None:
    """Serialize timestamp to ISO format string for DB/network storage

    Handles:
    - None: returns None
    - float/int: Unix timestamp, converts to ISO format
    - datetime: converts to ISO format
    - str: returns as-is (already serialized)
    """
    if ts is None:
        return None
    if isinstance(ts, str):
        return ts  # Already serialized
    if isinstance(ts, (int, float)):
        return datetime.fromtimestamp(ts).isoformat()
    if isinstance(ts, datetime):
        return ts.isoformat()
    return str(ts)


def deserialize_timestamp(ts: float | str | None) -> float | None:
    """Deserialize timestamp from ISO format string to Unix timestamp

    Handles:
    - None: returns None
    - float/int: returns as-is (already a Unix timestamp)
    - str: parses ISO format and converts to Unix timestamp
    """
    if ts is None:
        return None
    if isinstance(ts, (int, float)):
        return float(ts)
    if isinstance(ts, str):
        try:
            return datetime.fromisoformat(ts).timestamp()
        except ValueError:
            return None
    return None


def deserialize_to_datetime(
    ts: float | int | str | datetime | None,
) -> datetime | None:
    """Deserialize timestamp to datetime object (backward-compatible)

    Handles:
    - None: returns None
    - datetime: returns as-is
    - float/int: Unix timestamp, converts to datetime
    - str: parses ISO format to datetime
    """
    if ts is None:
        return None
    if isinstance(ts, datetime):
        return ts
    if isinstance(ts, (int, float)):
        return datetime.fromtimestamp(ts)
    if isinstance(ts, str):
        try:
            return datetime.fromisoformat(ts)
        except ValueError:
            return None
    return None


# =============================================================================
# Job State Classes
# =============================================================================


class JobState:
    """Base class for job states

    Job states are represented as instances of JobState subclasses.
    Singleton instances are available as class attributes (e.g., JobState.DONE)
    for backward compatibility.

    Subclasses override notstarted(), running(), finished() to define behavior.
    """

    name: str  # Readable name
    icon: str = "❓"  # Display icon for TUI and other interfaces
    # Lifecycle progression order for resolution (higher = more progressed)
    _lifecycle_order: int = 0
    failure_reason: Optional["JobFailureStatus"] = (
        None  # Failure reason (for error states)
    )
    #: What happened (for error states, when the launcher knows it)
    message: str | None = None

    # Singleton instances (assigned after subclass definitions)
    UNSCHEDULED: "JobStateUnscheduled"
    WAITING: "JobStateWaiting"
    READY: "JobStateReady"
    SCHEDULED: "JobStateScheduled"
    RUNNING: "JobStateRunning"
    DONE: "JobStateDone"
    ERROR: "JobStateError"
    TRANSIENT: "JobStateTransient"

    def is_unscheduled(self):
        """Returns True if the job is unscheduled (including transient)"""
        return False

    def notstarted(self):
        """Returns True if the job hasn't started yet"""
        return False

    def running(self):
        """Returns True if the job is currently running"""
        return False

    def finished(self):
        """Returns True if the job has finished (success or error)"""
        return False

    def is_error(self) -> bool:
        return False

    def resolve(
        self, exec_state: "JobState", scheduler_ts=None, exec_ts=None
    ) -> "JobState | None":
        """Resolve display state given self (experiment/scheduler state) and exec_state.

        Returns a JobState when a definitive display state can be determined,
        or None when there's a genuine conflict that can't be resolved.

        The more progressed state wins (e.g., RUNNING beats SCHEDULED,
        DONE beats RUNNING). Conflict only when both finished but disagree
        (DONE vs ERROR).

        Args:
            exec_state: The execution state (ground truth from disk/events)
            scheduler_ts: Timestamp of the scheduler state
            exec_ts: Timestamp of the execution state
        """
        if self == exec_state:
            return self

        # More progressed state wins
        if self._lifecycle_order != exec_state._lifecycle_order:
            if self._lifecycle_order > exec_state._lifecycle_order:
                return self
            return exec_state

        # Same lifecycle order but different states (e.g., DONE vs ERROR)
        # Use timestamps if available, otherwise conflict
        if scheduler_ts and exec_ts:
            return self if scheduler_ts > exec_ts else exec_state
        return None  # Can't resolve → conflict

    def __eq__(self, other):
        """Compare job states by class identity"""
        if isinstance(other, JobState):
            return type(self) is type(other)
        return False

    def __hash__(self):
        """Allow JobState instances to be used as dict keys"""
        return hash(type(self))

    def __repr__(self):
        """String representation of the job state"""
        return f"{self.__class__.__name__}()"

    @staticmethod
    def from_path(basepath: Path, scriptname: str) -> "JobState":
        """Read job state from .done or .failed files

        Args:
            basepath: The job directory path
            scriptname: The script name (used for file naming)

        Returns:
            JobState.DONE if .done exists, JobStateError with details if .failed exists,
            or None if neither exists.
        """
        donepath = basepath / f"{scriptname}.done"
        failedpath = basepath / f"{scriptname}.failed"

        if donepath.is_file():
            return JobState.DONE

        if failedpath.is_file():
            content = failedpath.read_text().strip()

            # Try JSON first
            try:
                data = json.loads(content)
                if isinstance(data, dict):
                    # New format: failure_status field
                    failure_status_str = data.get("failure_status")
                    if failure_status_str:
                        try:
                            failure_status = JobFailureStatus[
                                failure_status_str.upper()
                            ]
                            return JobStateError(failure_status)
                        except KeyError:
                            pass
                    # Legacy format: reason field
                    reason = data.get("reason")
                    if reason:
                        try:
                            failure_status = JobFailureStatus[reason.upper()]
                            return JobStateError(failure_status)
                        except KeyError:
                            pass
                    return JobStateError(JobFailureStatus.FAILED)
            except json.JSONDecodeError:
                pass

            # Fall back to legacy integer format
            try:
                code = int(content)
                if code == 0:
                    return JobState.DONE
                return JobStateError(JobFailureStatus.FAILED)
            except ValueError:
                logger.warning(
                    "Could not parse failed file %s: %s", failedpath, content
                )
                return JobStateError(JobFailureStatus.FAILED)

        return None


@dataclass
class FailureDetails:
    """Details of a job failure, read from its ``.failed`` marker

    The marker is written by the job process (the exception raised by the
    task, a timeout or a cancellation), by the scheduler (the reason given by
    the launcher, e.g. a SLURM pending reason or time limit, keeping what the
    job wrote under ``job``) or by the cleanup of crashed jobs.
    """

    #: Exit code of the job process
    code: int | None = None
    #: What happened, e.g. ``ValueError: bad input`` (None if not recorded)
    message: str | None = None
    #: Where the exception was raised, e.g. ``task.py:12 in execute``
    location: str | None = None
    #: What the job itself recorded, when the launcher explained the failure
    #: better (e.g. "Job terminated by SIGTERM" for a SLURM timeout)
    job_message: str | None = None

    @staticmethod
    def from_path(basepath: Path, scriptname: str) -> "FailureDetails | None":
        """Read the failure details of a job (None if it has no readable
        ``.failed`` marker)"""
        failedpath = basepath / f"{scriptname}.failed"
        try:
            content = failedpath.read_text().strip()
        except OSError:
            return None
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            return None
        if isinstance(data, int):
            # Legacy format: the exit code only
            return FailureDetails(code=data)
        if not isinstance(data, dict):
            return None
        code = data.get("code")
        # What the job wrote, when the scheduler recorded the launcher's reason
        job = data.get("job")
        job = job if isinstance(job, dict) else {}
        return FailureDetails(
            code=code if isinstance(code, int) else None,
            message=data.get("message") or None,
            location=data.get("location") or job.get("location") or None,
            job_message=job.get("message") or None,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "location": self.location,
            "job_message": self.job_message,
        }

    @staticmethod
    def from_state_dict(data: dict[str, Any]) -> "FailureDetails":
        return FailureDetails(
            code=data.get("code"),
            message=data.get("message"),
            location=data.get("location"),
            job_message=data.get("job_message"),
        )


@dataclass(frozen=True)
class PendingInfo:
    """Why a job launched by the scheduler is still queued by its launcher

    Given by the process of the job (e.g. the SLURM pending reason), and
    recorded with the job state by the experiment that runs it.
    """

    #: The reason given by the launcher (e.g. ``Priority``, ``PartitionDown``)
    reason: str
    #: Whether the job may not start by itself (e.g. the nodes are down)
    stuck: bool = False
    #: The full text given by the launcher, when it says more than the reason
    detail: str | None = None

    def state_dict(self) -> dict[str, Any]:
        return {"reason": self.reason, "stuck": self.stuck, "detail": self.detail}

    @staticmethod
    def from_state_dict(data: dict[str, Any] | None) -> "PendingInfo | None":
        if not isinstance(data, dict) or not data.get("reason"):
            return None
        return PendingInfo(
            reason=str(data["reason"]),
            stuck=bool(data.get("stuck", False)),
            detail=data.get("detail") or None,
        )


class JobStateUnscheduled(JobState):
    """Job is not yet scheduled"""

    name = "unscheduled"
    icon = "👻"
    _lifecycle_order = 0

    def is_unscheduled(self):
        return True

    def notstarted(self):
        return True

    def resolve(self, exec_state, scheduler_ts=None, exec_ts=None):
        # Phantom: no scheduler info, trust execution
        return exec_state


class JobStateTransient(JobStateUnscheduled):
    """Transient job that was not needed (dormant)"""

    name = "transient"
    icon = "💤"


class JobStateWaiting(JobState):
    """Job is waiting for dependencies to be done"""

    name = "waiting"
    icon = "⌛"
    _lifecycle_order = 1

    def notstarted(self):
        return True


class JobStateReady(JobState):
    """Job is ready to run"""

    name = "ready"
    icon = "⏳"
    _lifecycle_order = 2

    def notstarted(self):
        return True


class JobStateScheduled(JobState):
    """Job is scheduled (e.g., in SLURM queue)"""

    name = "scheduled"
    icon = "🕐"
    _lifecycle_order = 3

    def running(self):
        return True


class JobStateRunning(JobState):
    """Job is currently running"""

    name = "running"
    icon = "🏃"
    _lifecycle_order = 4

    def running(self):
        return True


class JobStateDone(JobState):
    """Job has completed successfully"""

    name = "done"
    icon = "✅"
    _lifecycle_order = 5

    def finished(self):
        return True


class JobFailureStatus(enum.Enum):
    """Reasons for job failure"""

    #: Job dependency failed
    DEPENDENCY = 0

    #: Job failed
    FAILED = 1

    #: Memory
    MEMORY = 2

    #: Timeout (can retry for resumable tasks)
    TIMEOUT = 3

    #: Job was cancelled (e.g., via scancel or SIGTERM)
    CANCELLED = 4

    #: Job rejected due to time limit (e.g., requested time exceeds partition max)
    REJECTED_TIMELIMIT = 5

    #: Job output marker missing (probably purged by cluster)
    MISSING_OUTPUTS = 7

    #: Job rejected for other reasons (e.g., invalid partition, resource constraints)
    REJECTED_OTHER = 6

    #: Job data was deleted by the user
    DELETED = 8


class ExperimentStatus(enum.Enum):
    """Status of an experiment run"""

    #: Experiment is currently running
    RUNNING = "running"

    #: Experiment completed successfully
    DONE = "done"

    #: Experiment failed
    FAILED = "failed"

    #: The run is recorded as running, but its process is gone (crashed or
    #: killed). Derived by the readers from the experiment lock, never
    #: written to ``status.json`` (where the run stays ``running``).
    ABORTED = "aborted"


class JobStateError(JobState):
    """Job has failed

    This state carries information about the failure reason via JobFailureStatus enum.
    """

    name = "error"
    _lifecycle_order = 5

    # Icon map for different failure reasons
    _FAILURE_ICONS: dict = {
        "DEPENDENCY": "🔗",
        "TIMEOUT": "⏱",
        "MEMORY": "💾",
        "REJECTED_TIMELIMIT": "🚫",
        "REJECTED_OTHER": "🚫",
        "DELETED": "🗑",
    }

    def __init__(
        self,
        failure_reason: JobFailureStatus | None = None,
        message: str | None = None,
    ):
        """Create an error state, optionally with failure details

        Args:
            failure_reason: Optional reason for the failure (JobFailureStatus enum value)
            message: What happened, when the launcher knows it (e.g. the SLURM
                pending reason of a rejected job); the scheduler writes it in
                the ``.failed`` marker of a job that ended without one
        """
        self.failure_reason = failure_reason
        self.message = message

    @property
    def icon(self) -> str:
        if self.failure_reason is not None:
            return self._FAILURE_ICONS.get(self.failure_reason.name, "❌")
        return "❌"

    def __repr__(self):
        if self.failure_reason:
            return f"JobStateError(failure_reason={self.failure_reason})"
        return "JobStateError()"

    def __eq__(self, other):
        """Error states are equal regardless of failure_reason

        Note: We intentionally ignore failure_reason in equality comparison
        to maintain backward compatibility with code that does:
        if job.state == JobState.ERROR: ...
        """
        if isinstance(other, JobState):
            return type(other) is JobStateError
        return False

    def finished(self):
        return True

    def is_error(self):
        return True

    def resolve(self, exec_state, scheduler_ts=None, exec_ts=None):
        """When both states are errors, prefer the one with a failure reason."""
        if isinstance(exec_state, JobStateError):
            # Both are errors — prefer whichever has a failure reason,
            # with exec_state (from disk) taking priority
            if exec_state.failure_reason is not None:
                return exec_state
            return self
        return super().resolve(exec_state, scheduler_ts, exec_ts)


# NOTE: Consider removing these singleton instances in a future refactor
# Create singleton instances for backward compatibility
# These can be used in comparisons: if state == JobState.DONE: ...
JobState.UNSCHEDULED = JobStateUnscheduled()
JobState.TRANSIENT = JobStateTransient()
JobState.WAITING = JobStateWaiting()
JobState.READY = JobStateReady()
JobState.SCHEDULED = JobStateScheduled()
JobState.RUNNING = JobStateRunning()
JobState.DONE = JobStateDone()
JobState.ERROR = JobStateError()  # default error without failure details


# Mapping from state name string to JobState singleton
STATE_NAME_TO_JOBSTATE = {
    "unscheduled": JobState.UNSCHEDULED,
    "transient": JobState.TRANSIENT,
    "waiting": JobState.WAITING,
    "ready": JobState.READY,
    "scheduled": JobState.SCHEDULED,
    "running": JobState.RUNNING,
    "done": JobState.DONE,
    "error": JobState.ERROR,
}


# =============================================================================
# Base Job Interface
# =============================================================================


class BaseJob:
    """Base interface for job information and metadata operations

    This class defines the interface for job data and provides methods for
    reading/writing job metadata files. Both live Job instances and
    database-loaded MockJob instances should provide these attributes.

    Attributes:
        identifier: Unique identifier for the job (hash)
        task_id: Task class identifier (string)
        path: Path to job directory
        state: Current job state (JobState object or compatible)
        starttime: When job started running (datetime or None)
        endtime: When job finished (datetime or None)
        progress: List of progress updates
        exit_code: Process exit code (optional)
        retry_count: Number of retries (timeouts of a resumable task)
        max_retries: Maximum number of retries (None if unknown)
        execution: Where the last run of the job runs or ran (None if unknown)
        started_process: Process (specification) of the last run started,
            kept after it ends (unlike ``process``)
        finalized_process: Process (specification) of the last run whose end
            a scheduler recorded: the end of a run is recorded once, by one of
            the schedulers waiting for it (or, if none was, by the next one
            loading the job)
    """

    @classmethod
    def __get_pydantic_core_schema__(cls, source, handler):
        """Encoded by remote methods as the side of the connection decides
        (see :mod:`~experimaestro.scheduler.remote.codec`)"""
        from experimaestro.scheduler.remote.codec import Entity, entity_schema

        return entity_schema(Entity.JOB)

    identifier: str
    task_id: str
    path: Path
    _state: JobState
    starttime: datetime | None
    endtime: datetime | None
    exit_code: int | None
    retry_count: int
    max_retries: int | None
    resumable: bool
    carbon_metrics: Optional["CarbonMetricsData"]
    execution: Optional["ExecutionInfo"]
    #: Why the job is still queued by its launcher (scheduled jobs only)
    pending: PendingInfo | None
    run_group_id: str | None
    started_process: dict | None
    finalized_process: dict | None
    _previous_carbon_metrics: Optional["CarbonMetricsData"]
    _progress: list
    events_count: int | None  # None = all events processed

    #: The process
    _process: Optional["Process"]

    #: The process definition from JSON
    _process_dict: Optional["Process"]

    def __init__(self):
        super().__init__()
        self._state = JobState.UNSCHEDULED
        self.starttime: datetime | None = None
        self.endtime: datetime | None = None
        self.exit_code: int | None = None
        self.retry_count: int = 0
        self.max_retries: int | None = None
        self.resumable: bool = False
        self.carbon_metrics: "CarbonMetricsData | None" = None
        self.execution: "ExecutionInfo | None" = None
        self.pending: PendingInfo | None = None
        self._progress: list = []
        self._process = None
        self._process_dict = None
        self.events_count: int | None = None
        self.run_group_id: str | None = None
        self.started_process: dict | None = None
        self.finalized_process: dict | None = None
        self._previous_carbon_metrics: "CarbonMetricsData | None" = None

    @property
    def progress(self):
        return self._progress

    @progress.setter
    def progress(self, value):
        self._progress = value

    @property
    def state(self) -> JobState:
        """Access to execution state (ground truth from events/disk)"""
        return self._state

    @state.setter
    def state(self, new_state: JobState):
        """Set state via set_state() to ensure proper handling"""
        self.set_state(new_state)

    @property
    def scheduler_state(self) -> JobState:
        """Scheduler lifecycle state.

        For offline jobs (BaseJob, MockJob), this defaults to the execution state.
        For live jobs (Job), this is an independent state tracking scheduler lifecycle
        (UNSCHEDULED → WAITING → READY → SCHEDULED → RUNNING → DONE → ERROR).
        """
        return self.state

    def set_state(
        self,
        new_state: JobState,
        *,
        loading: bool = False,
    ):
        """Set job state and update timestamps

        Args:
            new_state: The new job state
            loading: If True, timestamps are not modified (loading from disk)

        Timestamp rules (when loading=False):
        - WAITING: clears starttime and endtime
        - RUNNING: sets starttime
        - DONE/ERROR: sets endtime
        """
        old_state = self._state
        if old_state == new_state:
            return

        if not loading:
            ts = datetime.now()

            # Transitioning to WAITING clears later timestamps (for restarts)
            if new_state == JobState.WAITING:
                self.starttime = None
                self.endtime = None

            # Set starttime when entering RUNNING
            elif new_state == JobState.RUNNING:
                self.starttime = ts

            # Set endtime when finishing (DONE or ERROR)
            elif new_state.finished():
                self.endtime = ts

        # A job is only pending while it is queued by its launcher
        if new_state != JobState.SCHEDULED:
            self.pending = None

        self._state = new_state

    @property
    def locator(self) -> str:
        """Full task locator (identifier): {task_id}/{identifier}"""
        return f"{self.task_id}/{self.identifier}"

    @property
    def full_id(self) -> str:
        """Full job identifier: {task_id}:{identifier}

        This is used as a unique key for jobs across the entire workspace,
        combining the task identifier and job hash.
        """
        return f"{self.task_id}:{self.identifier}"

    @staticmethod
    def make_full_id(task_id: str, job_id: str) -> str:
        """Create full job identifier from components.

        This is a static helper for computing full_id when you don't have
        a job instance yet (e.g., for cache lookups).

        Args:
            task_id: Task identifier
            job_id: Job identifier (hash)

        Returns:
            Full job identifier in format "{task_id}:{job_id}"
        """
        return f"{task_id}:{job_id}"

    @staticmethod
    def parse_full_id(full_id: str) -> tuple[str, str]:
        """Parse full job identifier into components.

        Args:
            full_id: Full job identifier in format "{task_id}:{job_id}"

        Returns:
            Tuple of (task_id, job_id)
        """
        parts = full_id.split(":", 1)
        if len(parts) == 2:
            return parts[0], parts[1]
        return "", full_id

    # -------------------------------------------------------------------------
    # Static path computation (for use without a job instance)
    # -------------------------------------------------------------------------

    @staticmethod
    def get_scriptname(task_id: str) -> str:
        """Extract script name from task_id (last component after '.')"""
        return task_id.rsplit(".", 1)[-1]

    @staticmethod
    def get_xpm_dir(job_path: Path) -> Path:
        """Get .experimaestro directory path for a job path"""
        return job_path / ".experimaestro"

    @staticmethod
    def get_status_path(job_path: Path) -> Path:
        """Get status file path for a job path"""
        return job_path / ".experimaestro" / "status.json"

    @staticmethod
    def get_pidfile(job_path: Path, scriptname: str) -> Path:
        """Get PID file path"""
        return job_path / f"{scriptname}.pid"

    @staticmethod
    def get_lockfile(job_path: Path, scriptname: str) -> Path:
        """Get the job lock path (held by the scheduler while starting the
        job, and by the job's master process while it runs)"""
        return job_path / f"{scriptname}.lock"

    @staticmethod
    def get_donefile(job_path: Path, scriptname: str) -> Path:
        """Get done marker file path"""
        return job_path / f"{scriptname}.done"

    @staticmethod
    def get_failedfile(job_path: Path, scriptname: str) -> Path:
        """Get failed marker file path"""
        return job_path / f"{scriptname}.failed"

    # -------------------------------------------------------------------------
    # Instance properties (using static methods for consistency)
    # -------------------------------------------------------------------------

    @property
    def scriptname(self) -> str:
        """The script name derived from task_id"""
        return BaseJob.get_scriptname(self.task_id)

    @property
    def xpm_dir(self) -> Path:
        """Path to the .experimaestro directory within job path"""
        return BaseJob.get_xpm_dir(self.path)

    @property
    def status_path(self) -> Path:
        """Path to the job status file"""
        return BaseJob.get_status_path(self.path)

    @property
    def pidfile(self) -> Path:
        """Path to the .pid file"""
        return BaseJob.get_pidfile(self.path, self.scriptname)

    @property
    def donefile(self) -> Path:
        """Path to the .done file"""
        return BaseJob.get_donefile(self.path, self.scriptname)

    @property
    def failedfile(self) -> Path:
        """Path to the .failed file"""
        return BaseJob.get_failedfile(self.path, self.scriptname)

    @property
    def lockpath(self) -> Path:
        """Path to the job lock (see :meth:`get_lockfile`)"""
        return BaseJob.get_lockfile(self.path, self.scriptname)

    # -------------------------------------------------------------------------
    # State I/O (unified state_dict pattern)
    # -------------------------------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        """Get job state as dictionary (single source of truth)

        This is the canonical representation of job state used for both
        serialization to status files and network communication.

        Returns:
            Dictionary with all job state fields
        """
        failure_reason = None
        if self.state and self.state.failure_reason is not None:
            failure_reason = self.state.failure_reason.name

        scheduler_failure_reason = None
        if self.scheduler_state and self.scheduler_state.failure_reason is not None:
            scheduler_failure_reason = self.scheduler_state.failure_reason.name

        result = {
            "job_id": self.identifier,
            "task_id": self.task_id,
            "path": str(self.path) if self.path else None,
            "state": self.state.name if self.state else None,
            "failure_reason": failure_reason,
            "scheduler_state": self.scheduler_state.name
            if self.scheduler_state
            else None,
            "scheduler_failure_reason": scheduler_failure_reason,
            "started_time": serialize_timestamp(self.starttime),
            "ended_time": serialize_timestamp(self.endtime),
            "exit_code": self.exit_code,
            "retry_count": self.retry_count,
            "max_retries": self.max_retries,
            "resumable": self.resumable,
            "progress": [
                p.to_dict() if hasattr(p, "to_dict") else p
                for p in (self.progress or [])
            ],
            "process": self.process_state_dict(),
        }
        for key in ("started_process", "finalized_process"):
            if (value := getattr(self, key, None)) is not None:
                result[key] = value
        # Include carbon_metrics if available
        carbon_metrics = getattr(self, "carbon_metrics", None)
        if carbon_metrics is not None:
            # CarbonMetricsData is a dataclass, convert to dict
            result["carbon_metrics"] = {
                "co2_kg": carbon_metrics.co2_kg,
                "energy_kwh": carbon_metrics.energy_kwh,
                "cpu_power_w": carbon_metrics.cpu_power_w,
                "gpu_power_w": carbon_metrics.gpu_power_w,
                "ram_power_w": carbon_metrics.ram_power_w,
                "duration_s": carbon_metrics.duration_s,
                "region": carbon_metrics.region,
                "is_final": carbon_metrics.is_final,
                "written": carbon_metrics.written,
            }
        # Include previous_carbon_metrics if available (for retry accumulation)
        prev_carbon = getattr(self, "_previous_carbon_metrics", None)
        if prev_carbon is not None:
            result["previous_carbon_metrics"] = {
                "co2_kg": prev_carbon.co2_kg,
                "energy_kwh": prev_carbon.energy_kwh,
                "cpu_power_w": prev_carbon.cpu_power_w,
                "gpu_power_w": prev_carbon.gpu_power_w,
                "ram_power_w": prev_carbon.ram_power_w,
                "duration_s": prev_carbon.duration_s,
                "region": prev_carbon.region,
                "is_final": prev_carbon.is_final,
                "written": prev_carbon.written,
            }
        # Where the job runs (hosts, allocated resources)
        if self.execution is not None:
            result["execution"] = self.execution.state_dict()
        # Why the job is still queued by its launcher
        if self.pending is not None:
            result["pending"] = self.pending.state_dict()
        # Include run_group_id if set
        if self.run_group_id is not None:
            result["run_group_id"] = self.run_group_id
        # Include events_count only if not None (None = all events processed)
        if self.events_count is not None:
            result["events_count"] = self.events_count
        return result

    def process_state_dict(self) -> dict | None:
        """Get process state as dictionary. Override in subclasses."""
        return None

    def state_changed_event(self) -> "JobStateChangedEvent":
        """Create a JobStateChangedEvent from the current job state.

        This centralizes event creation logic by using state_dict() to avoid
        duplication across the codebase (e.g., in StateListener, finalize_status).

        Returns:
            JobStateChangedEvent with current job state and metadata
        """
        from experimaestro.scheduler.state_status import JobStateChangedEvent

        state_data = self.state_dict()

        # Extract progress from state_dict
        progress = state_data.get("progress", [])

        return JobStateChangedEvent(
            job_id=state_data["job_id"],
            state=state_data["state"],
            failure_reason=state_data.get("failure_reason"),
            started_time=state_data.get("started_time"),
            ended_time=state_data.get("ended_time"),
            exit_code=state_data.get("exit_code"),
            retry_count=state_data.get("retry_count", 0),
            progress=progress,
            execution=state_data.get("execution"),
        )

    def apply_execution(self, data: dict[str, Any] | None) -> None:
        """Set where the job runs from the record of a state event (events
        without a record leave it unchanged)"""
        from experimaestro.scheduler.execution import ExecutionInfo

        if (execution := ExecutionInfo.from_state_dict(data)) is not None:
            self.execution = execution

    def write_status(self) -> None:
        """Write job state to status.json file.

        This is a sync method for writing the canonical state_dict() to disk.
        Call this while holding the job lock to ensure atomic status updates.
        """

        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(self.status_path, self.state_dict())

    def write_pending_status(self) -> None:
        """Record why the job is queued (or that it is not anymore) in its
        status file, so that a monitor started later shows it

        Only the ``pending`` field of the file is changed, and only while the
        file says that the job is scheduled: once the job process started, it
        owns the status file.
        """
        try:
            status = json.loads(self.status_path.read_text())
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(status, dict) or status.get("state") != "scheduled":
            return
        pending = self.pending
        if pending is None:
            if "pending" not in status:
                return
            del status["pending"]
        else:
            status["pending"] = pending.state_dict()
        atomic_write_json(self.status_path, status)

    def apply_event(self, event: "EventBase") -> None:
        """Apply a job event to update this job's state.

        Handles CarbonMetricsEvent, JobStateChangedEvent, and JobProgressEvent.
        """
        from experimaestro.scheduler.state_status import (
            JobStateChangedEvent,
            JobProgressEvent,
            CarbonMetricsEvent,
        )
        from experimaestro.scheduler.state_provider import CarbonMetricsData
        from experimaestro.notifications import LevelInformation

        if isinstance(event, CarbonMetricsEvent):
            self.carbon_metrics = CarbonMetricsData(
                co2_kg=event.co2_kg,
                energy_kwh=event.energy_kwh,
                cpu_power_w=event.cpu_power_w,
                gpu_power_w=event.gpu_power_w,
                ram_power_w=event.ram_power_w,
                duration_s=event.duration_s,
                region=event.region,
                is_final=event.is_final,
                written=event.written,
            )
            if event.run_group_id:
                self.run_group_id = event.run_group_id
            logger.debug(
                "Applied carbon metrics to job %s: %.4f kg CO2",
                self.identifier,
                event.co2_kg,
            )

        elif isinstance(event, JobStateChangedEvent):
            new_state = STATE_NAME_TO_JOBSTATE.get(event.state)
            if new_state is not None:
                if event.failure_reason:
                    try:
                        new_state = JobStateError(
                            JobFailureStatus[event.failure_reason]
                        )
                    except KeyError:
                        pass
                self.set_state(new_state, loading=True)
            # Convert ISO string timestamps to datetime
            if event.started_time is not None:
                self.starttime = deserialize_to_datetime(event.started_time)
            if event.ended_time is not None:
                self.endtime = deserialize_to_datetime(event.ended_time)
            if event.exit_code is not None:
                self.exit_code = event.exit_code
            if event.retry_count:
                self.retry_count = event.retry_count
            self.apply_execution(event.execution)
            logger.debug(
                "Applied state change to job %s: %s", self.identifier, self.state
            )

        elif isinstance(event, JobProgressEvent):
            level = event.level
            # Truncate to level + 1 entries
            self.progress = self.progress[: (level + 1)]
            # Extend if needed
            while len(self.progress) <= level:
                self.progress.append(LevelInformation(len(self.progress), None, 0.0))
            # Update the level's progress and description
            if event.desc:
                self.progress[-1].desc = event.desc
            self.progress[-1].progress = event.progress
            logger.debug(
                "Applied progress to job %s level %d: %.2f",
                self.identifier,
                level,
                event.progress,
            )

    def apply_events(self, events: "Iterable[EventBase]") -> None:
        """Apply multiple events in bulk without per-event notifications."""
        for event in events:
            self.apply_event(event)

    def _cleanup_event_files(self) -> None:
        """Clean up job event files, applying pending events first.

        1. If events_count is set, reads and applies events from that count onwards
        2. Removes event files at .events/jobs/{hash8}-{job_id}-*.jsonl
        3. Sets events_count to None (all events processed)

        Called when a job is about to restart to ensure clean state while
        preserving carbon metrics and other event-based data.
        """
        import json
        from experimaestro.scheduler.state_status import EventBase, task_id_hash

        # Get paths for event files
        # job.path is workspace/jobs/task_id/job_id
        workspace_path = self.path.parent.parent.parent
        events_dir = workspace_path / ".events" / "jobs"
        h = task_id_hash(self.task_id)

        # Apply pending events if events_count is set
        if self.events_count is not None and events_dir.exists():
            try:
                count = self.events_count
                while True:
                    event_file = events_dir / f"{h}-{self.identifier}-{count}.jsonl"
                    if not event_file.exists():
                        break

                    # Read events from this file
                    with event_file.open("r") as f:
                        for line in f:
                            line = line.strip()
                            if line:
                                try:
                                    event_dict = json.loads(line)
                                    event = EventBase.from_dict(event_dict)
                                    self.apply_event(event)
                                    logger.debug(
                                        "Applied event %s to job %s",
                                        type(event).__name__,
                                        self.identifier,
                                    )
                                except (ValueError, KeyError) as e:
                                    logger.warning(
                                        "Failed to parse event from %s: %s",
                                        event_file,
                                        e,
                                    )
                    count += 1
            except Exception as e:
                logger.warning(
                    "Failed to apply pending events for job %s: %s",
                    self.identifier,
                    e,
                )

        # Mark all events as processed
        self.events_count = None

        # Find and delete new-format event files for this job
        if events_dir.exists():
            pattern = f"{h}-{self.identifier}-*.jsonl"
            for event_file in events_dir.glob(pattern):
                try:
                    event_file.unlink()
                    logger.debug("Removed old job event file: %s", event_file)
                except OSError as e:
                    logger.warning(
                        "Failed to remove job event file %s: %s", event_file, e
                    )

            # Backwards compat: also clean up old nested format
            old_events_dir = events_dir / self.task_id
            if old_events_dir.exists():
                old_pattern = f"event-{self.identifier}-*.jsonl"
                for event_file in old_events_dir.glob(old_pattern):
                    try:
                        event_file.unlink()
                        logger.debug(
                            "Removed old nested job event file: %s", event_file
                        )
                    except OSError as e:
                        logger.warning(
                            "Failed to remove job event file %s: %s",
                            event_file,
                            e,
                        )
                # Remove empty subdirectory
                try:
                    old_events_dir.rmdir()
                except OSError:
                    pass

        # Also delete permanent event files so they can be re-created
        # (with hardlinks) by the new run
        permanent_dir = self.path / ".experimaestro" / "events"
        if permanent_dir.exists():
            for event_file in permanent_dir.glob("event-*.jsonl"):
                try:
                    event_file.unlink()
                    logger.debug("Removed old permanent event file: %s", event_file)
                except OSError as e:
                    logger.warning(
                        "Failed to remove permanent event file %s: %s",
                        event_file,
                        e,
                    )

    async def finalize_status(
        self,
        callback: "Callable[[BaseJob], bool | None] | None" = None,
        cleanup_events: bool = False,
        *,
        locked: bool = False,
    ) -> bool:
        """Finalize job status: load from disk, apply callback, cleanup, and write.

        This method:
        1. Acquires the job lock
        2. Loads state from disk (to get carbon info, etc.)
        3. Calls the callback to modify job state (e.g., set state, increment retry_count)
        4. Optionally cleans up event files (for non-done jobs being restarted)
        5. Writes status if different from disk

        Args:
            callback: Optional function to modify job state after loading from disk.
                      Called with the job as argument; when it returns False,
                      the status is left as it is on disk.
            cleanup_events: If True, cleanup event files (for job restart scenarios).
            locked: True if the caller holds the job lock

        Returns:
            True if the status was written, False if unchanged.
        """
        from experimaestro.locking import create_async_file_lock

        if locked:
            return self._finalize_status_locked(callback, cleanup_events)
        async with create_async_file_lock(self.lockpath):
            return self._finalize_status_locked(callback, cleanup_events)

    def _finalize_status_locked(
        self,
        callback: "Callable[[BaseJob], bool | None] | None",
        cleanup_events: bool,
    ) -> bool:
        """Body of :meth:`finalize_status`, the job lock being held"""
        import json

        # Load state from disk (gets carbon info, timestamps, etc.)
        self.load_from_disk()
        logger.debug("finalization: reading dict for %s: %s", self, self.state_dict())

        # Apply callback to modify job state
        if callback is not None and callback(self) is False:
            return False

        # Cleanup event files if requested (for restart scenarios)
        if cleanup_events:
            self._cleanup_event_files()

            # Write carbon record if we have metrics but not yet written
            if self.carbon_metrics is not None and not self.carbon_metrics.written:
                try:
                    from experimaestro.carbon.storage import (
                        CarbonRecord,
                        CarbonStorage,
                    )

                    workspace_path = self.path.parent.parent.parent
                    record = CarbonRecord(
                        job_id=self.identifier,
                        task_id=self.task_id,
                        started_at=serialize_timestamp(self.starttime) or "",
                        ended_at=serialize_timestamp(self.endtime) or "",
                        co2_kg=self.carbon_metrics.co2_kg,
                        energy_kwh=self.carbon_metrics.energy_kwh,
                        cpu_power_w=self.carbon_metrics.cpu_power_w,
                        gpu_power_w=self.carbon_metrics.gpu_power_w,
                        ram_power_w=self.carbon_metrics.ram_power_w,
                        duration_s=self.carbon_metrics.duration_s,
                        region=self.carbon_metrics.region,
                    )
                    storage = CarbonStorage(workspace_path)
                    storage.write_record(record)
                    self.carbon_metrics.written = True
                    logger.debug(
                        "Wrote carbon record for job %s from events",
                        self.identifier,
                    )
                except Exception as e:
                    logger.warning(
                        "Failed to write carbon record for job %s: %s",
                        self.identifier,
                        e,
                    )

        # Read current state from disk for comparison
        current_dict = None
        if self.status_path.exists():
            try:
                current_dict = json.loads(self.status_path.read_text())
            except (json.JSONDecodeError, OSError):
                pass

        # Get new state
        new_dict = self.state_dict()

        # Compare and write only if different
        status_written = False
        if current_dict != new_dict:
            self.status_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(self.status_path, new_dict)
            status_written = True

        return status_written

    def load_from_disk(self):
        """Load job state from disk, prioritizing marker files over status.json

        This method is resilient - it returns False on any error instead of raising.

        Priority for state:
        1. Check .done/.failed marker files (most reliable, written atomically by job)
        2. Fall back to status.json for state info
        3. Check PID file for running state
        4. Default to current state

        Additional fields are loaded from status.json:
        - timestamps (submittime, starttime, endtime)
        - exit_code, retry_count
        - progress, carbon_metrics
        """
        # Load from status.json
        status_dict = None
        if self.status_path.exists():
            try:
                with self.status_path.open() as f:
                    status_dict = json.load(f)
                    self._load_from_status_dict(status_dict)
            except Exception as e:
                logger.debug("Failed to load status.json: %s", e)

        # If no state from any source, use directory mtime as fallback for timestamps
        if status_dict is None:
            self._load_fallback_timestamps()

        # Marker files (.done/.failed) overrides stored state
        if marker_state := JobState.from_path(self.path, self.scriptname):
            # Use marker file's mtime as endtime
            marker_file = (
                self.donefile if marker_state == JobState.DONE else self.failedfile
            )
            try:
                self.endtime = datetime.fromtimestamp(marker_file.stat().st_mtime)
            except OSError:
                pass

            # Load starttime from params.json if not already set
            if self.starttime is None:
                self._load_starttime_from_params()

            self.set_state(marker_state, loading=True)
            self._process_dict = None

        # Check PID file for running state using launcher-independent
        # Process abstraction (handles local, SSH, SLURM, etc.)
        # ONLY check if the job is not already finished, to avoid zombie pidfiles
        elif self.pidfile.exists() and not self.state.finished():
            try:
                from experimaestro.connectors import Process
                from experimaestro.connectors.local import LocalConnector

                self._process_dict = json.loads(self.pidfile.read_text())
                connector = LocalConnector.instance()
                process = Process.fromDefinition(connector, self._process_dict)
                if process is not None:
                    self.set_state(JobState.RUNNING, loading=True)
            except Exception:
                pass
        else:
            # If status.json says it's finished but marker files and PID files are missing,
            # the job directory is likely corrupted/purged. Override to ERROR.
            if self.state.finished():
                logger.warning(
                    "Job %s marked as %s in status.json but marker files are missing. Resetting to ERROR.",
                    self.identifier,
                    self.state,
                )
                self.set_state(
                    JobStateError(JobFailureStatus.MISSING_OUTPUTS), loading=True
                )

    def _load_from_status_dict(self, status_dict: dict[str, Any]) -> None:
        """Load fields from status.json dictionary

        Timestamps are loaded and preserved when calling set_state() with the
        appropriate timestamp parameter based on the target state.
        """
        # Load timestamps
        self.starttime = (
            deserialize_to_datetime(status_dict["started_time"])
            if status_dict.get("started_time")
            else None
        )
        self.endtime = (
            deserialize_to_datetime(status_dict["ended_time"])
            if status_dict.get("ended_time")
            else None
        )

        # Always override fields from status_dict (None if not existent)
        self.exit_code = status_dict.get("exit_code")
        self.retry_count = status_dict.get("retry_count", 0)
        self.events_count = status_dict.get(
            "events_count"
        )  # None = all events processed

        # Determine state from status dict
        state_str = status_dict.get("state", "").lower()
        new_state = STATE_NAME_TO_JOBSTATE.get(state_str)

        # Handle error state with failure reason
        if state_str in ("error", "failed"):
            failure_reason = status_dict.get("failure_reason")
            if failure_reason:
                try:
                    new_state = JobStateError(JobFailureStatus[failure_reason])
                except (KeyError, ValueError):
                    new_state = JobStateError(JobFailureStatus.FAILED)
            else:
                new_state = JobStateError(JobFailureStatus.FAILED)

        # Set state without modifying timestamps (loading from disk)
        if new_state is not None:
            self.set_state(new_state, loading=True)

        # Why the job is queued (cleared by set_state when it is not anymore)
        self.pending = (
            PendingInfo.from_state_dict(status_dict.get("pending"))
            if self._state == JobState.SCHEDULED
            else None
        )

        # Load process information
        self._process_dict = status_dict.get("process", None)
        self.started_process = status_dict.get("started_process")
        self.finalized_process = status_dict.get("finalized_process")

        # Load progress
        progress_list = status_dict.get("progress", [])
        self._set_progress(progress_list)

        # Load carbon metrics
        carbon_dict = status_dict.get("carbon_metrics")
        if carbon_dict is None:
            self.carbon_metrics = None
        else:
            from experimaestro.carbon.utils import to_float
            from experimaestro.scheduler.state_provider import CarbonMetricsData

            self.carbon_metrics = CarbonMetricsData(
                co2_kg=to_float(carbon_dict.get("co2_kg", 0.0)),
                energy_kwh=to_float(carbon_dict.get("energy_kwh", 0.0)),
                cpu_power_w=to_float(carbon_dict.get("cpu_power_w", 0.0)),
                gpu_power_w=to_float(carbon_dict.get("gpu_power_w", 0.0)),
                ram_power_w=to_float(carbon_dict.get("ram_power_w", 0.0)),
                duration_s=to_float(carbon_dict.get("duration_s", 0.0)),
                region=carbon_dict.get("region", ""),
                is_final=carbon_dict.get("is_final", False),
                written=carbon_dict.get("written", False),
            )

        # Load previous carbon metrics (for retry accumulation)
        prev_carbon_dict = status_dict.get("previous_carbon_metrics")
        if prev_carbon_dict is not None:
            from experimaestro.carbon.utils import to_float
            from experimaestro.scheduler.state_provider import CarbonMetricsData

            self._previous_carbon_metrics = CarbonMetricsData(
                co2_kg=to_float(prev_carbon_dict.get("co2_kg", 0.0)),
                energy_kwh=to_float(prev_carbon_dict.get("energy_kwh", 0.0)),
                cpu_power_w=to_float(prev_carbon_dict.get("cpu_power_w", 0.0)),
                gpu_power_w=to_float(prev_carbon_dict.get("gpu_power_w", 0.0)),
                ram_power_w=to_float(prev_carbon_dict.get("ram_power_w", 0.0)),
                duration_s=to_float(prev_carbon_dict.get("duration_s", 0.0)),
                region=prev_carbon_dict.get("region", ""),
                is_final=prev_carbon_dict.get("is_final", False),
                written=prev_carbon_dict.get("written", False),
            )

        # Load where the job runs
        from experimaestro.scheduler.execution import ExecutionInfo

        self.execution = ExecutionInfo.from_state_dict(status_dict.get("execution"))

        # Load run_group_id
        self.run_group_id = status_dict.get("run_group_id")

        # Load resumable flag
        self.resumable = status_dict.get("resumable", False)

        # Note: scheduler_state is NOT loaded from status.json here.
        # For live Jobs, the scheduler manages _scheduler_state directly.
        # For MockJobs (monitoring), _experiment_status is set from experiment events.
        # Loading stale scheduler_state from disk would corrupt experiment stats.

    def _load_fallback_timestamps(self) -> None:
        """Load timestamps from directory mtime as fallback"""
        try:
            mtime = datetime.fromtimestamp(self.path.stat().st_mtime)
            if self.starttime is None:
                self.starttime = mtime
            if (
                self.state is not None
                and self.state.finished()
                and self.endtime is None
            ):
                self.endtime = mtime
        except OSError:
            pass

    def _load_starttime_from_params(self) -> None:
        """Load starttime from params.json mtime as fallback"""
        params_path = self.path / "params.json"
        try:
            if params_path.exists():
                self.starttime = datetime.fromtimestamp(params_path.stat().st_mtime)
        except OSError:
            pass

    def _clear_transient_fields(self) -> None:
        """Clear transient fields when job will run. Override in subclasses.

        Note: run_group_id is NOT cleared — it persists across retries.
        """
        self._progress = []
        # Preserve current carbon metrics for accumulation across retries
        if self.carbon_metrics is not None:
            prev = self._previous_carbon_metrics
            if prev is not None:
                # Accumulate: add current to existing previous
                from experimaestro.scheduler.state_provider import CarbonMetricsData

                self._previous_carbon_metrics = CarbonMetricsData(
                    co2_kg=prev.co2_kg + self.carbon_metrics.co2_kg,
                    energy_kwh=prev.energy_kwh + self.carbon_metrics.energy_kwh,
                    cpu_power_w=self.carbon_metrics.cpu_power_w,
                    gpu_power_w=self.carbon_metrics.gpu_power_w,
                    ram_power_w=self.carbon_metrics.ram_power_w,
                    duration_s=prev.duration_s + self.carbon_metrics.duration_s,
                    region=self.carbon_metrics.region,
                    is_final=False,
                    written=False,
                )
            else:
                self._previous_carbon_metrics = self.carbon_metrics
        self.carbon_metrics = None
        # Only the last run is described
        self.execution = None
        self.endtime = None
        self.starttime = None

    def _set_progress(self, progress_list: list) -> None:
        """Set progress from a list. Override in subclasses if needed."""
        from experimaestro.notifications import get_progress_information_from_dict

        # Convert dicts to LevelInformation objects
        progress_list = get_progress_information_from_dict(progress_list)

        # Handle different attribute names (_progress vs progress)
        if hasattr(self, "_progress"):
            self._progress = progress_list
        elif hasattr(self, "progress") and not isinstance(
            getattr(type(self), "progress", None), property
        ):
            self.progress = progress_list

    async def aio_process(self) -> Optional["Process"]:
        """Returns the process if there is one"""
        if self._process:
            return self._process

        if self.pidpath.is_file():
            # Get from pidpath file
            from experimaestro.connectors import Process

            pinfo = json.loads(self.pidpath.read_text())
            process = Process.fromDefinition(self.launcher.connector, pinfo)
            if process is None:
                return None

            if await process.aio_isrunning():
                self._process = process
                return self._process

            return None

        return None


def _action_to_dict(action_id: str, action) -> dict[str, Any]:
    """Convert an action to dict for status.json serialization.

    Handles both BaseAction instances (have to_dict) and live Action
    instances (Config subclasses that need special handling).
    """
    if isinstance(action, BaseAction):
        return action.to_dict()
    # Live Action (Config subclass) — extract metadata
    action_class = f"{action.__class__.__module__}.{action.__class__.__name__}"
    description = action.describe() if hasattr(type(action), "describe") else ""
    return {
        "action_id": action_id,
        "description": description,
        "class": action_class,
    }


# =============================================================================
# Base Experiment Interface
# =============================================================================


#: Runtime fields of a service, not stored: they only make sense in the
#: process running the service
_SERVICE_RUNTIME_FIELDS = ("state", "url")


def _stored_service(service: "BaseService") -> dict:
    """Stored view of a service (without its runtime state)"""
    data = {
        k: v
        for k, v in service.full_state_dict().items()
        if k not in _SERVICE_RUNTIME_FIELDS
    }
    if data.get("subservices"):
        data["subservices"] = [
            {k: v for k, v in sub.items() if k not in _SERVICE_RUNTIME_FIELDS}
            for sub in data["subservices"]
        ]
    return data


class BaseExperiment:
    """Base interface for experiment information

    This class defines the interface for experiment data. Both live experiment
    instances and MockExperiment instances should provide these attributes.

    Core attributes:
        workdir: Path to run directory (experiments/{exp-id}/{run-id}/)
        run_id: Run identifier

    State tracking (replaces StatusData):
        jobs: Dict mapping job_id to BaseJob
        services: Dict mapping service_id to BaseService
        tags: Dict mapping job_id to tag dict
        dependencies: Dict mapping job_id to list of dependency job_ids
        events_count: Number of events processed
        hostname: Hostname where experiment runs
        started_at: Start datetime
        ended_at: End datetime (None if running)
    """

    @classmethod
    def __get_pydantic_core_schema__(cls, source, handler):
        """Encoded by remote methods as the side of the connection decides
        (see :mod:`~experimaestro.scheduler.remote.codec`)"""
        from experimaestro.scheduler.remote.codec import Entity, entity_schema

        return entity_schema(Entity.EXPERIMENT)

    # Status file version
    STATUS_VERSION = 1

    workdir: Path
    run_id: str

    @property
    def job_infos(self) -> Mapping[str, ExperimentJobInformation]:
        """Experiment-level information of the jobs of the run, by job
        identifier (empty when not known, e.g. for a live experiment)"""
        return {}

    @property
    def experiment_id(self) -> str:
        """Experiment identifier derived from workdir structure"""
        # workdir is experiments/{exp-id}/{run-id}, so parent.name is exp-id
        return self.workdir.parent.name

    @property
    def run_dir(self) -> Path:
        """Path to run directory (same as workdir)"""
        return self.workdir

    @property
    def status(self) -> "ExperimentStatus":
        """Experiment status - override in subclasses"""
        raise NotImplementedError

    # State tracking properties (abstract - must be implemented by subclasses)

    @property
    def jobs(self) -> dict[str, "BaseJob"]:
        """Jobs in this experiment"""
        raise NotImplementedError

    @property
    def services(self) -> dict[str, "BaseService"]:
        """Services in this experiment"""
        raise NotImplementedError

    @property
    def actions(self) -> dict[str, "BaseAction"]:
        """Actions in this experiment"""
        return {}

    @property
    def tags(self) -> dict[str, dict[str, str]]:
        """Tags for jobs"""
        raise NotImplementedError

    @property
    def dependencies(self) -> dict[str, list[str]]:
        """Job dependencies"""
        raise NotImplementedError

    @property
    def events_count(self) -> int:
        """Number of events processed"""
        raise NotImplementedError

    @property
    def hostname(self) -> str | None:
        """Hostname where experiment runs"""
        raise NotImplementedError

    @property
    def started_at(self) -> datetime | None:
        """Start datetime"""
        raise NotImplementedError

    @property
    def ended_at(self) -> datetime | None:
        """End datetime (None if running)"""
        raise NotImplementedError

    @property
    def carbon_impact(self) -> Optional["CarbonImpactData"]:
        """Carbon impact metrics for this experiment (sum and latest aggregations)"""
        return None  # Default: no carbon metrics

    @property
    def runs_count(self) -> int | None:
        """Number of runs in this experiment, if known"""
        return None

    # Run tags - concrete implementation at base level (set for efficient lookup)
    _run_tags: set[str]

    @property
    def run_tags(self) -> list[str]:
        """Tags assigned to this run (as sorted list for JSON serialization)"""
        return sorted(self._run_tags)

    # Tags of the experiment (stored with each run), to group experiments
    _experiment_tags: list[str]

    @property
    def experiment_tags(self) -> list[str]:
        """Tags of the experiment (``experiment(..., tags=[...])``), used to
        group and search experiments in the UIs"""
        return self._experiment_tags

    # Computed properties

    @property
    def total_jobs(self) -> int:
        """Total number of jobs"""
        return len(self.jobs)

    @property
    def finished_jobs(self) -> int:
        """Number of finished jobs"""
        return sum(1 for j in self.jobs.values() if j.state == JobState.DONE)

    @property
    def failed_jobs(self) -> int:
        """Number of failed jobs"""
        return sum(1 for j in self.jobs.values() if j.state.is_error())

    @property
    def status_category(self) -> str:
        """Status shown by the TUI and the web UI

        One of ``failed`` (some job failed), ``running``, ``done`` (all jobs
        done), ``stopped`` (not running, with unfinished jobs) or ``empty``.
        """
        if self.failed_jobs > 0:
            return "failed"
        if self.status == ExperimentStatus.RUNNING:
            return "running"
        if self.total_jobs == 0:
            return "empty"
        if self.finished_jobs == self.total_jobs:
            return "done"
        return "stopped"

    @property
    def carbon_summary(self) -> "CarbonAggregateData | None":
        """Carbon impact shown by the UIs: the latest run of each job if known,
        otherwise all the runs"""
        impact = self.carbon_impact
        if impact is None:
            return None
        return impact.latest or impact.sum

    def get_job_state(self, job_id: str) -> "JobState | None":
        """Get experiment/scheduler state for a job.

        Returns the scheduler lifecycle state for the given job, which may
        differ from the job's execution state (job.state).

        Args:
            job_id: The job identifier

        Returns:
            JobState if tracked, None otherwise
        """
        raise NotImplementedError

    def get_services(self) -> list["BaseService"]:
        """Get services for this experiment as a list"""
        return list(self.services.values())

    @staticmethod
    def get_status_path(run_dir: Path) -> Path:
        """Get status file path for a run directory"""
        return run_dir / "status.json"

    def state_dict(self) -> dict[str, Any]:
        """Get experiment state as dictionary (single source of truth)

        This is the canonical representation of experiment state used for both
        serialization to status files and network communication.

        Note: Jobs are not included here - they are stored in jobs.jsonl.
        """
        try:
            status_value = self.status.value
        except NotImplementedError:
            status_value = None

        result = {
            "version": self.STATUS_VERSION,
            "experiment_id": self.experiment_id,
            "run_id": self.run_id,
            "status": status_value,
            "hostname": self.hostname,
            "started_at": serialize_timestamp(self.started_at),
            "ended_at": serialize_timestamp(self.ended_at),
            "job_states": self._serialize_job_states(),
            "services": {k: _stored_service(v) for k, v in self.services.items()},
            "actions": {k: _action_to_dict(k, v) for k, v in self.actions.items()},
            "run_tags": self.run_tags,
            "experiment_tags": self.experiment_tags,
        }
        if self.runs_count is not None:
            result["runs_count"] = self.runs_count
        # Include carbon_impact if available
        if self.carbon_impact:
            result["carbon_impact"] = self.carbon_impact.to_dict()
        return result

    def _serialize_job_states(self) -> dict[str, str]:
        """Serialize per-job states for status.json.

        Error states include the failure reason (e.g., "error:DEPENDENCY").
        The live experiment derives this from self.jobs; MockExperiment
        overrides to use _job_states directly.

        This is the state of the job in the run, as the experiment events
        give it: the scheduler state once final (a job not run because a
        dependency failed has no execution state of its own, or that of a
        previous run), otherwise resolved against the execution state.
        """
        result = {}
        for job_id, job in self.jobs.items():
            state = job.scheduler_state
            if not state.finished():
                state = state.resolve(job.state) or job.state
            if state.is_error() and state.failure_reason is not None:
                result[job_id] = f"error:{state.failure_reason.name}"
            else:
                result[job_id] = state.name
        return result

    def write_status(self) -> None:
        """Write status.json to disk (calls state_dict internally)

        Uses file locking to ensure atomic writes across processes.
        """

        run_dir = self.run_dir
        if run_dir is None:
            return

        status_path = run_dir / "status.json"
        status_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = status_path.parent / f".{status_path.name}.lock"

        data = self.state_dict()
        data["last_updated"] = datetime.now().isoformat()
        if data["status"] == ExperimentStatus.ABORTED.value:
            # Derived by the readers, never stored
            data["status"] = ExperimentStatus.RUNNING.value

        with create_file_lock(lock_path):
            atomic_write_json(status_path, data, indent=2)

    def apply_event(self, event: "EventBase", merge_mode: bool = False) -> None:
        """Apply an event to update experiment state.

        This is a stub method - concrete implementations (MockExperiment)
        should override this to handle specific event types.

        Args:
            event: Event to apply
            merge_mode: If True, don't overwrite fields that are already set
                       (except for timestamps which should use the latest value)
        """
        # Default implementation does nothing
        # MockExperiment overrides this with actual event handling
        pass

    def apply_events(self, events: "Iterable[EventBase]") -> None:
        """Apply multiple events in bulk without per-event notifications."""
        for event in events:
            self.apply_event(event)

    def _raise_orphaned_events_warning(
        self, events_dir: Path, event_files: list[Path]
    ) -> None:
        """Raise OrphanedEventsError for user confirmation.

        Args:
            events_dir: Directory containing orphaned events
            event_files: List of event file paths

        Raises:
            OrphanedEventsError: Always raises to request user confirmation
        """
        from experimaestro.scheduler.state_status import EventReader, WatchedDirectory
        from experimaestro.locking import OrphanedEventsError

        # Count total events
        event_count = 0
        for event_file in event_files:
            with open(event_file) as f:
                event_count += sum(1 for _ in f)

        description = (
            f"Found {event_count} orphaned events for experiment '{self.experiment_id}' (run: {self.run_id}).\n\n"
            f"The experiment status file exists but doesn't track which events have been processed.\n"
            f"This can happen if:\n"
            f"  • The experiment finished before event tracking was implemented\n"
            f"  • Files were manually modified or copied\n\n"
            f"Action options:\n"
            f"  • Merge Events: Replay all {event_count} events in merge mode (won't overwrite existing fields)\n"
            f"  • Skip & Archive: Archive events without replaying (safe, preserves current state)\n"
            f"  • Cancel: Leave events as-is for manual review"
        )

        # Create callbacks
        def merge_events():
            """Replay all events in merge mode"""
            reader = EventReader(WatchedDirectory(path=events_dir))
            events = reader.read_events_since_count(self.experiment_id, 0)
            for event in events:
                self.apply_event(event, merge_mode=True)
            logger.info(
                "Merged %d orphaned events into experiment %s",
                event_count,
                self.experiment_id,
            )

        def skip_events():
            """Just mark as processed without applying"""
            logger.info(
                "Skipping %d orphaned events for experiment %s",
                event_count,
                self.experiment_id,
            )
            # Do nothing - events will be archived below

        warning_key = f"orphaned_events_{self.experiment_id}_{self.run_id}"
        context = {
            "title": "Orphaned Events Detected",
            "experiment_id": self.experiment_id,
            "run_id": self.run_id,
            "event_count": event_count,
            "event_files": [str(f) for f in event_files],
            "events_dir": str(events_dir),
        }

        actions = {
            "merge": "Merge Events",
            "skip": "Skip & Archive",
            "cancel": "Cancel",
        }

        callbacks = {
            "merge": merge_events,
            "skip": skip_events,
            "cancel": lambda: None,  # Raising the exception will stop processing
        }

        raise OrphanedEventsError(
            warning_key=warning_key,
            description=description,
            actions=actions,
            context=context,
            callbacks=callbacks,
        )

    def _cleanup_experiment_event_files(self) -> None:
        """Clean up experiment event files, applying pending events first.

        1. If events_count is set, reads and applies events from that count onwards
        2. If events_count is None but events exist, raises OrphanedEventsError for user confirmation
        3. Archives event files to permanent storage
        4. Sets events_count to None (all events processed)

        Supports both flat format (.events/experiments/{exp_id}-{count}.jsonl)
        and old subdir format (.events/experiments/{exp_id}/events-{count}.jsonl).

        Called when consolidating experiment state after completion or when cleaning up
        orphaned events.

        Raises:
            OrphanedEventsError: When status.json has no events_count but orphaned events exist
        """
        from experimaestro.scheduler.state_status import EventReader, WatchedDirectory

        # Get workspace path
        # workdir is {workspace}/experiments/{exp-id}/{run-id}, so parent.parent.parent is workspace
        workspace_path = self.workdir.parent.parent.parent
        events_base_dir = workspace_path / ".events" / "experiments"
        old_events_dir = events_base_dir / self.experiment_id

        def _collect_event_files() -> list[Path]:
            """Collect event files from both flat and old subdir formats"""
            files = []
            # Flat format: {experiment_id}-{count}.jsonl
            if events_base_dir.exists():
                files.extend(events_base_dir.glob(f"{self.experiment_id}-*.jsonl"))
            # Old subdir format: {experiment_id}/events-{count}.jsonl
            if old_events_dir.exists():
                files.extend(old_events_dir.glob("events-*.jsonl"))
            return files

        # Apply pending events if events_count is set
        try:
            current_events_count = self.events_count
        except NotImplementedError:
            current_events_count = None

        # Check for orphaned events (events exist but no events_count)
        if current_events_count is None:
            event_files = _collect_event_files()
            if event_files:
                # Edge case: status.json exists without events_count, but events remain
                # Ask user for confirmation before merging
                self._raise_orphaned_events_warning(events_base_dir, event_files)

        if current_events_count is not None:
            try:
                reader = EventReader(WatchedDirectory(path=events_base_dir))
                events = reader.read_events_since_count(
                    self.experiment_id, current_events_count
                )
                for event in events:
                    self.apply_event(event)
                    logger.debug(
                        "Applied event %s to experiment %s",
                        type(event).__name__,
                        self.experiment_id,
                    )
            except Exception as e:
                logger.warning(
                    "Failed to apply pending events for experiment %s: %s",
                    self.experiment_id,
                    e,
                )

        # Mark all events as processed (set events_count to None)
        # For MockExperiment, this sets _events_count
        if hasattr(self, "_events_count"):
            self._events_count = None

        # Archive event files to permanent storage
        event_files = _collect_event_files()
        if event_files:
            perm_events_dir = self.run_dir / "events"
            perm_events_dir.mkdir(parents=True, exist_ok=True)

            for event_file in event_files:
                try:
                    # Extract count from filename
                    # Flat: "{exp_id}-{count}.jsonl" or old: "events-{count}.jsonl"
                    count_str = event_file.stem.rsplit("-", 1)[1]
                    perm_file = perm_events_dir / f"event-{count_str}.jsonl"
                    # If perm_file already exists and refers to the same inode
                    # (e.g., previously hardlinked), skip copying.
                    already_linked = perm_file.exists() and perm_file.samefile(
                        event_file
                    )
                    if not already_linked:
                        # Try hardlink first, copy if that fails
                        try:
                            perm_file.hardlink_to(event_file)
                        except (OSError, NotImplementedError):
                            import shutil

                            shutil.copy2(event_file, perm_file)

                    # Delete temp event file
                    event_file.unlink()
                    logger.debug("Archived experiment event file: %s", event_file)
                except OSError as e:
                    logger.warning(
                        "Failed to archive experiment event file %s: %s",
                        event_file,
                        e,
                    )

            # Clean up old subdir if now empty
            if old_events_dir.is_dir():
                try:
                    old_events_dir.rmdir()
                except OSError:
                    pass

    async def finalize_status(
        self,
        callback: "Callable[[BaseExperiment], None] | None" = None,
        cleanup_events: bool = False,
    ) -> bool:
        """Finalize experiment status: load from disk, apply callback, cleanup, and write.

        This method:
        1. Acquires the experiment lock
        2. Loads state from disk (to get latest event-based updates)
        3. Calls the callback to modify experiment state (e.g., set status, mark completed)
        4. Optionally cleans up event files (consolidates orphaned events)
        5. Writes status if different from disk

        Args:
            callback: Optional function to modify experiment state after loading from disk.
                      Called with the experiment as argument.
            cleanup_events: If True, cleanup event files (consolidates orphaned events).

        Returns:
            True if the status was written, False if unchanged.
        """
        import json
        from experimaestro.locking import create_async_file_lock

        # Get experiment lock path (experiments/{exp-id}/lock)
        experiment_base = self.workdir.parent
        lock_path = experiment_base / "lock"

        async with create_async_file_lock(lock_path):
            # Get status path
            status_path = self.run_dir / "status.json"

            # Load current state from disk for comparison
            current_dict = None
            if status_path.exists():
                try:
                    current_dict = json.loads(status_path.read_text())
                except (json.JSONDecodeError, OSError):
                    pass

            # Apply callback to modify experiment state
            if callback is not None:
                callback(self)

            # Cleanup event files if requested
            if cleanup_events:
                self._cleanup_experiment_event_files()

            # Get new state
            new_dict = self.state_dict()

            # Compare and write only if different
            status_written = False
            if current_dict != new_dict:
                status_path.parent.mkdir(parents=True, exist_ok=True)
                # Write without events_count field when cleanup_events=True
                if cleanup_events and "events_count" in new_dict:
                    new_dict = {
                        k: v for k, v in new_dict.items() if k != "events_count"
                    }
                atomic_write_json(status_path, new_dict, indent=2)
                status_written = True

            return status_written


class BaseService(ABC):
    """Base interface for service information

    This class defines the interface for service data. Both live Service instances
    and MockService instances should provide these attributes and methods.

    Attributes:
        id: Unique identifier for the service
        experiment_id: Experiment this service belongs to
        run_id: Run ID (timestamp format YYYYMMDD_HHMMSS)
        state: Current service state (ServiceState enum or compatible)
    """

    @classmethod
    def __get_pydantic_core_schema__(cls, source, handler):
        """Encoded by remote methods as the side of the connection decides
        (see :mod:`~experimaestro.scheduler.remote.codec`)"""
        from experimaestro.scheduler.remote.codec import Entity, entity_schema

        return entity_schema(Entity.SERVICE)

    id: str

    @property
    @abstractmethod
    def experiment_id(self) -> str:
        """Experiment this service belongs to"""
        ...

    @property
    @abstractmethod
    def run_id(self) -> str:
        """Run ID (timestamp format YYYYMMDD_HHMMSS)"""
        ...

    @property
    @abstractmethod
    def state(self):
        """Current service state"""
        ...

    @abstractmethod
    def description(self) -> str:
        """Human-readable description of the service"""
        ...

    def state_dict(self) -> dict:
        """Return service state for serialization/recreation"""
        return {}

    @property
    def sync_include_patterns(self) -> list[str] | None:
        """Optional list of glob patterns to include when syncing files for this service"""
        if getattr(self, "id", None) == "tensorboard":
            return ["*events.out.tfevents*"]
        return None

    def sync_files(self) -> list[Path]:
        """Files the service reads outside of its own paths

        Called while the service runs (e.g. each time its paths have been
        synchronized), so that the list can grow: when monitoring a remote
        workspace, these files (given by their local cache path) are
        synchronized along with the service paths. For instance, a service
        whose directory lists files of jobs returns those files.
        """
        return []

    def full_state_dict(self) -> dict[str, Any]:
        """Get service state as dictionary for JSON serialization.

        This method properly serializes Path objects and other non-JSON types.
        """
        return {
            "service_id": self.id,
            "description": self.description(),
            "class": f"{self.__class__.__module__}.{self.__class__.__name__}",
            "state_dict": self.state_dict(),
            "experiment_id": self.experiment_id,
            "run_id": self.run_id,
            "state": self.state.name
            if hasattr(self.state, "name")
            else str(self.state),
            "url": getattr(self, "url", None),
        }

    def to_service(self) -> "BaseService":
        """Convert to a live Service instance.

        For live Service instances, returns self.
        For MockService instances, tries to recreate the service from config.

        Returns:
            A live Service instance, or self if conversion is not possible
        """
        return self  # Default: return self (for live services)

    def subservices(self) -> Sequence["BaseService"]:
        """Startable sub-services, addressed as ``<service id>/<sub id>``

        The sub-service that is the service itself (by default, the only one)
        keeps the bare service id.
        """
        return [self]

    @property
    def sync_status(self) -> str | None:
        """Return sync status for display.

        Override in subclasses that manage file synchronization (e.g., SSHLocalService).

        Returns:
            Sync status string (e.g., "⟳ Syncing", "✓ 30s") or None if not applicable
        """
        return None

    @property
    def error(self) -> str | None:
        """Return error message if service failed to start.

        Override in subclasses to provide error information.

        Returns:
            Error message string or None if no error
        """
        return None

    def set_error(self, error: str | None) -> None:
        """Record why the service could not start (ignored by services that
        do not keep an error)"""

    def set_status_change_callback(self, callback: Callable[[], None] | None) -> None:
        """Callback invoked when the service status changes outside of its state
        (e.g. the synchronization of its files when monitoring over SSH)"""


# =============================================================================
# Base Action Interface
# =============================================================================


class BaseAction:
    """Base interface for action information.

    Both live Action instances and MockAction instances should provide
    these attributes. Actions are lightweight metadata — the full Config
    state is stored in objects.jsonl.
    """

    action_id: str
    _description: str
    action_class: str

    def __init__(self, action_id: str, description: str, action_class: str):
        self.action_id = action_id
        self._description = description
        self.action_class = action_class

    def description(self) -> str:
        """Human-readable description of this action"""
        return self._description

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary for status.json"""
        return {
            "action_id": self.action_id,
            "description": self._description,
            "class": self.action_class,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BaseAction":
        """Create from dictionary"""
        return cls(
            action_id=d["action_id"],
            description=d.get("description", ""),
            action_class=d.get("class", ""),
        )
