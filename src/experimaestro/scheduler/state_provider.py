"""State provider interfaces for accessing experiment and job information

This module provides the abstract StateProvider interface and related data classes.
The concrete implementations are in workspace_state_provider.py (WorkspaceStateProvider)
and remote/client.py (SSHStateProviderClient).

Key features:
- StateProvider ABC: Abstract base class for all state providers
- OfflineStateProvider: Base class for cached/persistent state providers
- Mock classes: Concrete implementations for database-loaded state objects
- StateListener: Type alias for listener callbacks

Note: Event classes are defined in state_status.py (EventBase and subclasses).
"""

import json
import logging
import threading
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
from pathlib import Path
from abc import ABC, abstractmethod
from types import MappingProxyType
from typing import Any, Optional, TYPE_CHECKING
from collections.abc import Callable, Collection, Hashable, Mapping

if TYPE_CHECKING:
    from experimaestro.carbon.base import CarbonAggregateData
    from experimaestro.core.serialization import ExperimentInfo
    from experimaestro.logs.source import LogSource
    from experimaestro.scheduler.state_status import (
        ExperimentEventBase,
        ServiceAddedEvent,
        ServiceEventBase,
        ServiceStateChangedEvent,
        WarningEvent,
    )

from experimaestro.scheduler.interfaces import (
    BaseAction,
    BaseJob,
    BaseExperiment,
    BaseService,
    ExperimentJobInformation,
    ExperimentStatus,
    FailureDetails,
    JobState,
    JobStateError,
    JobFailureStatus,
    STATE_NAME_TO_JOBSTATE,
    deserialize_to_datetime,
)
from experimaestro.notifications import (
    ProgressInformation,
    get_progress_information_from_dict,
)
from experimaestro.scheduler.execution import ExecutionInfo
from experimaestro.scheduler.query_cache import MISSING, QueryCache, freeze
from experimaestro.scheduler.state_status import ConnectionState, EventBase

logger = logging.getLogger("xpm.state")


# =============================================================================
# Process Information
# =============================================================================


@dataclass
class ProcessInfo:
    """Information about a running or completed process"""

    pid: int
    """Process ID"""

    type: str
    """Process type (e.g., 'local', 'slurm')"""

    running: bool = False
    """Whether the process is currently running"""

    cpu_percent: float | None = None
    """CPU usage percentage (if available)"""

    memory_mb: float | None = None
    """Memory usage in MB (if available)"""

    num_threads: int | None = None
    """Number of threads (if available)"""

    detail: str | None = None
    """Details given by the process type (e.g. the pilot running a job)"""


# Type alias for listener callbacks (uses EventBase from state_status)
StateListener = Callable[[EventBase], None]


# =============================================================================
# State Provider ABC
# =============================================================================


class StateProvider(ABC):
    """Abstract base class for state providers

    Defines the interface that all state providers must implement.
    This enables both local (WorkspaceStateProvider), remote (SSHStateProviderClient),
    and live (Scheduler) providers to be used interchangeably.

    Concrete implementations:

    - Scheduler: Live in-memory state from running experiments
    - OfflineStateProvider: Base for cached/persistent state (WorkspaceStateProvider,
      SSHStateProviderClient)

    State listener management is provided by the base class with default implementations.
    """

    #: Whether this provider is connected to a live scheduler
    is_live: bool = False

    def __init__(self) -> None:
        """Initialize state listener management and warning action cache"""
        self._state_listeners: set[StateListener] = set()
        self._state_listener_lock = threading.Lock()
        # Cache for warning action callbacks: warning_key -> {action_key -> callback}
        self._warning_actions: dict[str, dict[str, Callable[[], None]]] = {}
        # Cache for warning metadata: warning_key -> WarningEvent
        self._warning_metadata: dict[str, "WarningEvent"] = {}
        self._warning_actions_lock = threading.Lock()
        # What each UI watches (see watch); None watches every experiment
        self._watchers: dict[Any, frozenset[str] | None] = {}
        self._watchers_lock = threading.Lock()

    def watch(self, owner: Any, experiments: set[str] | None) -> None:
        """Declare the experiments whose job events a UI needs

        Experiment-level events (experiment list, runs, warnings) are always
        delivered; job, service and action events are only needed for the
        experiments that are shown. A provider may then stop delivering the
        events of the other experiments — the remote (SSH) provider asks the
        server not to send them.

        Args:
            owner: The watching UI (one declaration per owner, replaced by
                the next call)
            experiments: Watched experiment IDs, or None for all of them
        """
        with self._watchers_lock:
            before = self._watched()
            self._watchers[owner] = (
                None if experiments is None else frozenset(experiments)
            )
            after = self._watched()
        if after != before:
            self._watched_changed(before, after)

    def unwatch(self, owner: Any) -> None:
        """Withdraw the declaration of an owner (see :meth:`watch`)"""
        with self._watchers_lock:
            before = self._watched()
            self._watchers.pop(owner, None)
            after = self._watched()
        if after != before:
            self._watched_changed(before, after)

    def _watched(self) -> frozenset[str] | None:
        """Union of the watched experiments (None: all of them)

        Without any declaration, everything is watched: listeners that do not
        declare what they need still get every event.
        """
        if not self._watchers or None in self._watchers.values():
            return None
        return frozenset().union(*self._watchers.values())

    def _watched_changed(
        self, before: frozenset[str] | None, after: frozenset[str] | None
    ) -> None:
        """Called when the watched experiments change (local providers deliver
        every event anyway)"""

    def add_listener(self, listener: StateListener) -> None:
        """Register a listener for state change events

        Args:
            listener: Callback function that receives StateEvent objects
        """
        with self._state_listener_lock:
            self._state_listeners.add(listener)

    def remove_listener(self, listener: StateListener) -> None:
        """Unregister a listener

        Args:
            listener: Previously registered callback function
        """
        with self._state_listener_lock:
            self._state_listeners.discard(listener)

    def _notify_state_listeners(self, event: EventBase) -> None:
        """Notify all state listeners of an event

        Args:
            event: State change event to broadcast
        """
        with self._state_listener_lock:
            listeners = list(self._state_listeners)

        logger.debug(
            "Notifying %d listeners of %s", len(listeners), type(event).__name__
        )
        for listener in listeners:
            try:
                listener(event)
            except Exception as e:
                logger.exception("Error in state listener: %s", e)

    def service_state_changed(self, service) -> None:
        """Called when a service's state changes - emit event to listeners

        StateProvider registers itself as a listener on services it returns,
        so this method is called when those services' states change.
        """
        from experimaestro.scheduler.state_status import ServiceStateChangedEvent

        experiment_id = getattr(service, "_experiment_id", "") or ""
        run_id = getattr(service, "_run_id", "") or ""
        state_name = service.state.name if hasattr(service.state, "name") else "UNKNOWN"

        logger.debug(
            "Service %s state changed to %s (experiment=%s)",
            service.id,
            state_name,
            experiment_id,
        )

        event = ServiceStateChangedEvent(
            experiment_id=experiment_id,
            run_id=run_id,
            service_id=service.id,
            state=state_name,
        )
        self._notify_state_listeners(event)

    def register_warning_actions(
        self,
        warning_key: str,
        actions: dict[str, Callable[[], None]],
        warning_event: Optional["WarningEvent"] = None,
    ) -> None:
        """Register action callbacks for a warning

        Args:
            warning_key: Unique identifier for the warning
            actions: Dict mapping action_key to callback function
            warning_event: Optional WarningEvent with full metadata for display
        """
        with self._warning_actions_lock:
            self._warning_actions[warning_key] = actions
            if warning_event is not None:
                self._warning_metadata[warning_key] = warning_event
            logger.debug(
                "Registered %d actions for warning '%s'", len(actions), warning_key
            )

    def execute_warning_action(
        self,
        warning_key: str,
        action_key: str,
        experiment_id: str = "",
        run_id: str = "",
    ) -> None:
        """Execute a warning action and emit error event if it fails

        Args:
            warning_key: The warning identifier
            action_key: The action to execute
            experiment_id: Experiment ID for error events
            run_id: Run ID for error events

        Raises:
            KeyError: If warning_key or action_key not found
        """
        from experimaestro.scheduler.state_status import ErrorEvent

        with self._warning_actions_lock:
            if warning_key not in self._warning_actions:
                error_msg = f"Warning '{warning_key}' not found"
                logger.error(error_msg)
                self._notify_state_listeners(
                    ErrorEvent(
                        experiment_id=experiment_id,
                        run_id=run_id,
                        warning_key=warning_key,
                        action_key=action_key,
                        error_message=error_msg,
                    )
                )
                raise KeyError(error_msg)

            actions = self._warning_actions[warning_key]
            if action_key not in actions:
                error_msg = (
                    f"Action '{action_key}' not found for warning '{warning_key}'"
                )
                logger.error(error_msg)
                self._notify_state_listeners(
                    ErrorEvent(
                        experiment_id=experiment_id,
                        run_id=run_id,
                        warning_key=warning_key,
                        action_key=action_key,
                        error_message=error_msg,
                    )
                )
                raise KeyError(error_msg)

            callback = actions[action_key]

        # Execute callback outside the lock
        try:
            logger.info(
                "Executing action '%s' for warning '%s'", action_key, warning_key
            )
            callback()
            logger.info("Action '%s' completed successfully", action_key)

            # Remove warning from metadata and actions (it's been resolved)
            with self._warning_actions_lock:
                self._warning_actions.pop(warning_key, None)
                self._warning_metadata.pop(warning_key, None)
        except Exception as e:
            error_msg = f"Action '{action_key}' failed: {e}"
            logger.error(error_msg, exc_info=True)
            self._notify_state_listeners(
                ErrorEvent(
                    experiment_id=experiment_id,
                    run_id=run_id,
                    warning_key=warning_key,
                    action_key=action_key,
                    error_message=error_msg,
                )
            )
            raise

    def get_unresolved_warnings(self) -> list["WarningEvent"]:
        """Get all unresolved warnings

        Returns:
            List of WarningEvent objects with metadata for all pending warnings
        """
        with self._warning_actions_lock:
            return list(self._warning_metadata.values())

    @staticmethod
    def get_resolved_state(
        job: BaseJob, experiment: BaseExperiment | None
    ) -> tuple[JobState, JobState | None]:
        """Resolve display state from experiment and execution states.

        Returns (resolved_state, scheduler_state_or_none).
        - When there's no conflict: (resolved_state, None)
        - When there's a conflict: (exec_state, exp_state) — caller shows both icons

        Uses JobState.resolve() for dispatch to subclass-specific logic.
        """
        exec_state = job.state
        exp_state = experiment.get_job_state(job.identifier) if experiment else None

        if exp_state is None:
            return exec_state, None

        if StateProvider._is_previous_result(job, experiment, exp_state):
            return exp_state, None

        # The run deleted the job, but another run (possibly of another
        # experiment) has submitted it again since: its folder is back
        if (
            exp_state.is_error()
            and exp_state.failure_reason == JobFailureStatus.DELETED
            and not exec_state.is_unscheduled()
        ):
            return exec_state, None

        resolved = exp_state.resolve(exec_state)
        if resolved is not None:
            return resolved, None

        # Conflict: resolve() returned None
        return exec_state, exp_state

    @staticmethod
    def _is_previous_result(
        job: BaseJob, experiment: BaseExperiment, exp_state: JobState
    ) -> bool:
        """Whether the final state of a job comes from before its run

        A job that the run starts again (e.g. after a failure) is waiting,
        ready or scheduled there, while the outcome of its previous execution
        (markers, status) is only reset when it starts: the run state is then
        the one to show. The same goes for a job that the run did not start
        because a dependency failed. A final state reached after the run
        submitted the job is not stale (the run state may only lag behind).
        """
        not_run = (
            exp_state.is_error()
            and exp_state.failure_reason == JobFailureStatus.DEPENDENCY
        )
        if not not_run and exp_state not in (
            JobState.WAITING,
            JobState.READY,
            JobState.SCHEDULED,
        ):
            return False
        if not job.state.finished() or job.endtime is None:
            return False
        job_infos = getattr(experiment, "job_infos", None) or {}
        info = job_infos.get(job.identifier)
        if info is None or info.timestamp is None:
            return False
        return job.endtime.timestamp() < info.timestamp

    def get_run_objects(
        self,
        experiment_id: str,
        run_id: str | None = None,
        *,
        refresh: bool = False,
    ) -> list[dict[str, Any]]:
        """Serialized objects (configurations, tasks, actions) of a run

        These are the records of the run's objects.jsonl, read as they are:
        unlike :meth:`load_xp_info`, the experiment code is not imported.

        Args:
            experiment_id: Experiment identifier
            run_id: Run identifier (None = current run)

        Raises:
            FileNotFoundError: If the run or its objects.jsonl does not exist
            NotImplementedError: If the provider doesn't support this
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support get_run_objects"
        )

    def load_xp_info(
        self, experiment_id: str, run_id: str | None = None
    ) -> "ExperimentInfo":
        """Load all serialized objects from a past experiment run.

        Returns an ExperimentInfo with .jobs and .actions dictionaries.

        Args:
            experiment_id: Experiment identifier
            run_id: Run identifier (None = current/latest run)

        Returns:
            ExperimentInfo with jobs and actions

        Raises:
            FileNotFoundError: If objects.jsonl/configs.json doesn't exist
            NotImplementedError: If the provider doesn't support this
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support load_xp_info"
        )

    def load_configs(
        self, experiment_id: str, run_id: str | None = None
    ) -> dict[str, Any]:
        """Load all job configs from a past experiment run.

        .. deprecated::
            Use :meth:`load_xp_info` instead.
        """
        import warnings

        warnings.warn(
            "load_configs() is deprecated, use load_xp_info() instead",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.load_xp_info(experiment_id, run_id).jobs

    # -------------------------------------------------------------------------
    # Read queries
    #
    # Providers may cache the answers to these (see OfflineStateProvider);
    # ``refresh=True`` asks for a full re-read, bypassing any cache.
    # -------------------------------------------------------------------------

    @abstractmethod
    def get_experiments(
        self, since: datetime | None = None, *, refresh: bool = False
    ) -> list[BaseExperiment]:
        """Get list of all experiments"""
        ...

    @abstractmethod
    def get_experiment(
        self, experiment_id: str, *, refresh: bool = False
    ) -> BaseExperiment | None:
        """Get a specific experiment by ID"""
        ...

    @abstractmethod
    def get_experiment_runs(
        self, experiment_id: str, *, refresh: bool = False
    ) -> list[BaseExperiment]:
        """Get all runs for an experiment

        Returns:
            List of BaseExperiment instances (MockExperiment for past runs,
            or live experiment for the current run in Scheduler)
        """
        ...

    @abstractmethod
    def get_current_run(
        self, experiment_id: str, *, refresh: bool = False
    ) -> str | None:
        """Get the current run ID for an experiment"""
        ...

    @abstractmethod
    def get_jobs(
        self,
        experiment_id: str | None = None,
        run_id: str | None = None,
        task_id: str | None = None,
        state: str | None = None,
        tags: dict[str, str] | None = None,
        since: datetime | None = None,
        *,
        refresh: bool = False,
    ) -> list[BaseJob]:
        """Query jobs with optional filters"""
        ...

    @abstractmethod
    def get_job(
        self, task_id: str, job_id: str, *, refresh: bool = False
    ) -> BaseJob | None:
        """Get a job directly by task_id and job_id

        Jobs are stored independently in workspace/jobs/task_id/job_id/,
        so they can be retrieved without knowing which experiment they belong to.

        Args:
            task_id: The task identifier
            job_id: The job identifier (hash)
            refresh: Bypass the cache and re-read the job

        Returns:
            The job if found, None otherwise
        """
        ...

    @abstractmethod
    def get_all_jobs(
        self,
        state: str | None = None,
        tags: dict[str, str] | None = None,
        since: datetime | None = None,
        *,
        refresh: bool = False,
    ) -> list[BaseJob]:
        """Get all jobs across all experiments"""
        ...

    @abstractmethod
    def get_tags_map(
        self,
        experiment_id: str,
        run_id: str | None = None,
        *,
        refresh: bool = False,
    ) -> dict[str, dict[str, str]]:
        """Get tags map for jobs in an experiment/run

        Tags are stored per (job_id, experiment_id, run_id) in JobTagModel.
        This method returns a map from job_id to {tag_key: tag_value}.

        Args:
            experiment_id: Experiment identifier
            run_id: Run identifier (None = current run)

        Returns:
            Dictionary mapping job identifiers to their tags dict
        """
        ...

    @abstractmethod
    def get_dependencies_map(
        self,
        experiment_id: str,
        run_id: str | None = None,
        *,
        refresh: bool = False,
    ) -> dict[str, list[str]]:
        """Get dependencies map for jobs in an experiment/run

        Dependencies are stored per (job_id, experiment_id, run_id) in JobDependenciesModel.
        This method returns a map from job_id to list of job_ids it depends on.

        Args:
            experiment_id: Experiment identifier
            run_id: Run identifier (None = current run)

        Returns:
            Dictionary mapping job identifiers to list of job IDs they depend on
        """
        ...

    @abstractmethod
    def get_experiment_job_info(
        self,
        experiment_id: str,
        run_id: str | None = None,
        *,
        refresh: bool = False,
    ) -> dict[str, ExperimentJobInformation]:
        """Get experiment-level job info (submittime, transient) for jobs

        Returns:
            Dictionary mapping job_id to ExperimentJobInformation
        """
        ...

    @abstractmethod
    def get_services(
        self,
        experiment_id: str | None = None,
        run_id: str | None = None,
        *,
        refresh: bool = False,
    ) -> list[BaseService]:
        """Get services for an experiment"""
        ...

    def get_started_services(self) -> list[BaseService]:
        """The started services (starting, running or stopping), of all the
        experiments — shown by the UIs on every page"""
        from experimaestro.scheduler.event_filter import STARTED_SERVICE_STATES

        return [
            service
            for service in self.get_services()
            if service.state.name in STARTED_SERVICE_STATES
        ]

    # add_listener and remove_listener are implemented in base class

    @abstractmethod
    def kill_job(self, job: BaseJob, perform: bool = False) -> bool:
        """Kill a running job"""
        ...

    @abstractmethod
    def clean_job(self, job: BaseJob, perform: bool = False) -> bool:
        """Clean a finished job"""
        ...

    @abstractmethod
    def close(self) -> None:
        """Close the state provider and release resources"""
        ...

    # Optional methods with default implementations

    def get_scheduler_log_path(self) -> Path | None:
        """Return the path to the experimaestro scheduler log, if available.

        Returns None when the provider cannot locate a scheduler log.
        """
        return None

    def log_source(self, path: Path) -> "LogSource":
        """Source of a log file (see :mod:`~experimaestro.logs.source`),
        given by its local path (in the local cache for remote workspaces)"""
        from experimaestro.logs.source import LocalLogSource

        return LocalLogSource(path)

    def sync_path(self, path: str, include: list[str] | None = None) -> Path | None:
        """Sync a specific path from remote (remote providers only)

        Returns None for local providers or if sync fails.
        """
        return None

    def has_job_params(self, job: BaseJob) -> bool:
        """Check if parameter definitions exist for a job."""
        if not job or not job.path:
            return False
        if self.is_remote:
            return True
        return (job.path / "params.json").is_file() or (
            job.path / "experimaestro.json"
        ).is_file()

    def get_job_params_file(self, job: BaseJob) -> Path | None:
        """Get the local path to a job's parameters file (params.json or experimaestro.json).

        Checks the job directory on disk first (for remote providers, the job
        path is in the local cache). Otherwise, remote providers synchronize
        params.json or experimaestro.json to the local cache directory using
        sync_path and return the local Path.
        """
        if not job or not job.path:
            return None

        # Local job, or remote job already in the local cache (the parameters
        # of a job never change, so the cached copy does not go stale)
        for filename in ("params.json", "experimaestro.json"):
            cand = job.path / filename
            if cand.is_file():
                return cand

        if self.is_remote:
            local_dir = self.sync_path(
                str(job.path), include=["params.json", "experimaestro.json"]
            )
            if local_dir:
                for filename in ("params.json", "experimaestro.json"):
                    cand = local_dir / filename
                    if cand.is_file():
                        return cand
        return None

    def get_orphan_jobs(self, *, refresh: bool = False) -> list[BaseJob]:
        """Get orphan jobs (jobs not associated with any experiment run)"""
        return []

    def get_stray_jobs(self, *, refresh: bool = False) -> list[BaseJob]:
        """Get stray jobs (running jobs not associated with any active experiment)

        Stray jobs are a subset of orphan jobs - they are orphan jobs that are
        currently running or scheduled. These represent jobs where the experimental
        plan changed but the job process is still running.

        Returns:
            List of running/scheduled jobs not in any active experiment
        """
        # Default implementation: filter orphan jobs to running ones
        return [
            j
            for j in self.get_orphan_jobs(refresh=refresh)
            if j.state and j.state.running()
        ]

    def delete_job_safely(self, job: BaseJob, perform: bool = True) -> tuple[bool, str]:
        """Safely delete a job and its data

        Only deletes jobs that are finished (not running). Uses clean_job
        for the actual deletion.

        Args:
            job: The job to delete
            perform: If True, actually perform deletion; if False, just check

        Returns:
            Tuple of (success, message)
        """
        # Only allow deletion of finished or unscheduled jobs
        if job.state and not (job.state.finished() or job.state.is_unscheduled()):
            return (
                False,
                f"Cannot delete job {job.identifier} (state: {job.state.name})",
            )

        # Use clean_job for the actual deletion
        try:
            if self.clean_job(job, perform=perform):
                if perform:
                    return True, f"Deleted job {job.identifier}"
                else:
                    return True, f"Job {job.identifier} can be deleted"
            else:
                state_name = job.state.name if job.state else "unknown"
                return (
                    False,
                    f"Failed to delete job {job.identifier} (state: {state_name})",
                )
        except Exception as e:
            return False, f"Failed to delete job {job.identifier}: {e}"

    def delete_experiment(
        self, experiment_id: str, delete_jobs: bool = False, perform: bool = True
    ) -> tuple[bool, str]:
        """Delete an experiment and optionally its job data

        Args:
            experiment_id: Experiment identifier to delete
            delete_jobs: If True, also delete job directories (default: False)
            perform: If True, actually perform deletion; if False, just check

        Returns:
            Tuple of (success, message)
        """
        return False, "Not implemented"

    # Experiment-level queries (see also scheduler/job_operations.py)

    def is_experiment_running(self, experiment_id: str) -> bool:
        """Whether the current run of an experiment is still running"""
        exp = self.get_experiment(experiment_id)
        if exp is None:
            return False
        try:
            return exp.status == ExperimentStatus.RUNNING
        except (NotImplementedError, AttributeError):
            return False

    def get_running_jobs(self, experiment_id: str) -> list[BaseJob]:
        """Jobs of an experiment that are currently running"""
        return [
            job
            for job in self.get_jobs(experiment_id)
            if job.state and job.state.running()
        ]

    def cleanup_orphan_partials(self, perform: bool = False) -> list[str]:
        """Clean up orphan partial directories"""
        return []

    def get_process_info(self, job: BaseJob) -> ProcessInfo | None:
        """Get process information for a job

        Returns a ProcessInfo dataclass or None if not available.
        """
        return None

    def get_failure_details(self, job: BaseJob) -> FailureDetails | None:
        """Details of the failure of a job (None if it did not fail or nothing
        was recorded), read from its ``.failed`` marker

        Read when the job details are shown, not with the job state.
        """
        if job.path is None:
            return None
        return FailureDetails.from_path(Path(job.path), job.scriptname)

    def get_carbon_totals(
        self, groups: Mapping[str, Collection[str]]
    ) -> dict[str, "CarbonAggregateData"]:
        """Carbon totals of groups of experiments: all the runs of their jobs,
        a job shared by several experiments of a group being counted once

        Args:
            groups: Group name -> IDs of its experiments.

        Returns:
            Group name -> totals; empty when the provider cannot read the carbon
            records (e.g. an older remote server).
        """
        return {}

    def get_last_sync_time(self) -> datetime | None:
        """Get the last sync time (for incremental updates)"""
        return None

    @property
    def read_only(self) -> bool:
        """Whether this provider is read-only"""
        return True

    @property
    def connection_state(self) -> ConnectionState:
        """State of the connection to the source of the state

        Local providers are always connected. A remote one (SSH) reconnects
        when its connection drops; its changes are notified to the listeners
        with a :class:`~experimaestro.scheduler.state_status.ConnectionStateEvent`.
        """
        return ConnectionState.CONNECTED

    @property
    def is_remote(self) -> bool:
        """Whether this is a remote provider (e.g., SSH)

        Remote providers use periodic refresh instead of push notifications
        and support sync_path for on-demand file synchronization.
        """
        return False

    def translate_path(self, path: Path) -> str:
        """Translate a local path to a display path (e.g. remote path)

        Args:
            path: Local path to translate

        Returns:
            Path string suitable for display and copying
        """
        return str(path)

    def get_display_path(self, job: BaseJob) -> str:
        """Get the path to display/copy for a job

        For local providers, returns the local path.
        For remote providers, returns the remote path.

        Args:
            job: Job to get display path for

        Returns:
            Path string suitable for display and copying
        """
        return self.translate_path(job.path) if job.path else ""


# =============================================================================
# Offline State Provider (with service caching)
# =============================================================================


class OfflineStateProvider(StateProvider):
    """State provider for offline/cached state access

    Provides state listener management, job/experiment/service caching shared by
    WorkspaceStateProvider and SSHStateProviderClient.

    This is an intermediate class between StateProvider (the ABC) and concrete
    implementations that need state listener support and caching.

    Caching strategy:

    - Jobs and experiments are cached by their identifiers
    - Events update cached objects in-place to maintain consistency
    - Read queries (get_jobs, get_experiments, get_tags_map, ...) are cached
      as well: the concrete providers implement the _fetch_* hooks, which are
      called only on a cache miss, on a forced refresh (``refresh=True``), or
      after an event invalidated the corresponding entries

    Concrete providers therefore implement ``_fetch_experiments()``,
    ``_fetch_jobs()``, ... rather than the public ``get_*`` methods.
    """

    def __init__(self):
        """Initialize offline state provider with caches and listener management"""
        super().__init__()  # Initialize state listener management
        # Guards the cached jobs and experiments (the caches, and what the
        # events and the answers read again change in the cached objects):
        # an event and an answer about the same object are applied one after
        # the other. Never held while a query is answered (see _cached_query)
        # nor while the listeners are notified.
        self._cache_lock = threading.RLock()
        self._init_job_cache()
        self._init_experiment_cache()
        self._query_cache = QueryCache()
        # One lock per query key, so that concurrent misses fetch only once
        self._fetch_locks: dict[tuple, threading.RLock] = {}
        self._fetch_locks_lock = threading.Lock()

    # =========================================================================
    # Cached read queries
    # =========================================================================

    def _cached_query(
        self,
        key: tuple,
        fetch: Callable[[], Any],
        *,
        refresh: bool,
        experiment_id: str | None = None,
        copy: Callable[[Any], Any] | None = None,
    ) -> Any:
        """Answer a read query from the cache, calling `fetch` when needed

        Args:
            key: Cache key (query name and its arguments)
            fetch: Called on a miss to compute the value
            refresh: When True, discard what is cached and re-read the state
            experiment_id: Experiment the value derives from, so that events
                about that experiment invalidate it (None for workspace-wide
                queries)
            copy: Applied to the value before returning it — mutable results
                (lists, dicts) must be copied so that callers sorting or
                filtering them in place do not corrupt the cache
        """
        if refresh:
            self.invalidate_caches(experiment_id)
        else:
            value = self._query_cache.get(key, copy)
            if value is not MISSING:
                return value

        with self._fetch_locks_lock:
            fetch_lock = self._fetch_locks.setdefault(key, threading.RLock())
        with fetch_lock:
            # Answered while waiting for another thread fetching it
            if not refresh:
                value = self._query_cache.get(key, copy)
                if value is not MISSING:
                    return value
            # Not stored if the state changed while fetching: the events
            # applied meanwhile could not update an answer that was not
            # cached yet, which might miss them
            generation = self._query_cache.generation
            value = fetch()
            return self._query_cache.put(
                key,
                value,
                experiment_id=experiment_id,
                generation=generation,
                copy=copy,
            )

    def invalidate_caches(self, experiment_id: str | None = None) -> None:
        """Drop cached queries, and the cached objects they are built from

        Called on a forced refresh, and by mutating operations. Subclasses
        override to drop their own bookkeeping as well.

        Args:
            experiment_id: Restrict to one experiment (workspace-wide queries
                are always dropped); None drops everything
        """
        if experiment_id is None:
            # _clear_experiment_cache* also drop the queries built from them
            self._clear_experiment_cache_all()
            self._clear_job_cache()
        else:
            self._clear_experiment_cache(experiment_id)

    def get_experiments(
        self, since: datetime | None = None, *, refresh: bool = False
    ) -> list[BaseExperiment]:
        return self._cached_query(
            ("experiments", since),
            lambda: self._fetch_experiments(since, refresh=refresh),
            refresh=refresh,
            copy=list,
        )

    def get_carbon_totals(
        self, groups: Mapping[str, Collection[str]]
    ) -> dict[str, "CarbonAggregateData"]:
        groups = {name: sorted(ids) for name, ids in groups.items()}
        return self._cached_query(
            ("carbon_totals", freeze(groups)),
            lambda: self._fetch_carbon_totals(groups),
            refresh=False,
            copy=dict,
        )

    def _fetch_carbon_totals(
        self, groups: Mapping[str, list[str]]
    ) -> dict[str, "CarbonAggregateData"]:
        """Read the carbon totals of groups of experiments from storage"""
        return {}

    def get_experiment(
        self, experiment_id: str, *, refresh: bool = False
    ) -> BaseExperiment | None:
        return self._cached_query(
            ("experiment", experiment_id),
            lambda: self._fetch_experiment(experiment_id, refresh=refresh),
            refresh=refresh,
            experiment_id=experiment_id,
        )

    def get_experiment_runs(
        self, experiment_id: str, *, refresh: bool = False
    ) -> list[BaseExperiment]:
        return self._cached_query(
            ("experiment_runs", experiment_id),
            lambda: self._fetch_experiment_runs(experiment_id, refresh=refresh),
            refresh=refresh,
            experiment_id=experiment_id,
            copy=list,
        )

    def get_current_run(
        self, experiment_id: str, *, refresh: bool = False
    ) -> str | None:
        return self._cached_query(
            ("current_run", experiment_id),
            lambda: self._fetch_current_run(experiment_id, refresh=refresh),
            refresh=refresh,
            experiment_id=experiment_id,
        )

    def _resolve_run_id(
        self, experiment_id: str | None, run_id: str | None, *, refresh: bool = False
    ) -> str | None:
        """Resolve ``run_id=None`` to the experiment's current run ID so that
        ``current`` queries share the exact same cache key as explicit run IDs
        and never collide across relaunches."""
        if experiment_id is not None and not run_id:
            return self.get_current_run(experiment_id, refresh=refresh)
        return run_id

    def get_jobs(
        self,
        experiment_id: str | None = None,
        run_id: str | None = None,
        task_id: str | None = None,
        state: str | None = None,
        tags: dict[str, str] | None = None,
        since: datetime | None = None,
        *,
        refresh: bool = False,
    ) -> list[BaseJob]:
        run_id = self._resolve_run_id(experiment_id, run_id, refresh=refresh)
        return self._cached_query(
            ("jobs", experiment_id, run_id, task_id, state, freeze(tags), since),
            lambda: self._fetch_jobs(
                experiment_id, run_id, task_id, state, tags, since, refresh=refresh
            ),
            refresh=refresh,
            experiment_id=experiment_id,
            copy=list,
        )

    def get_job(
        self, task_id: str, job_id: str, *, refresh: bool = False
    ) -> BaseJob | None:
        from experimaestro.scheduler.state_status import task_id_hash

        def _fetch() -> BaseJob | None:
            job = self._fetch_job(task_id, job_id, refresh=refresh)
            if job is None:
                # A newly submitted job may not have its directory on disk yet,
                # while _add_submitted_job already created a MockJob in _job_cache
                job = self._get_cached_job(f"{task_id_hash(task_id)}:{job_id}")
            return job

        return self._cached_query(
            ("job", task_id, job_id),
            _fetch,
            refresh=refresh,
        )

    def get_all_jobs(
        self,
        state: str | None = None,
        tags: dict[str, str] | None = None,
        since: datetime | None = None,
        *,
        refresh: bool = False,
    ) -> list[BaseJob]:
        return self._cached_query(
            ("all_jobs", state, freeze(tags), since),
            lambda: self._fetch_all_jobs(state, tags, since, refresh=refresh),
            refresh=refresh,
            copy=list,
        )

    def get_tags_map(
        self,
        experiment_id: str,
        run_id: str | None = None,
        *,
        refresh: bool = False,
    ) -> dict[str, dict[str, str]]:
        run_id = self._resolve_run_id(experiment_id, run_id, refresh=refresh)
        return self._cached_query(
            ("tags_map", experiment_id, run_id),
            lambda: self._fetch_tags_map(experiment_id, run_id, refresh=refresh),
            refresh=refresh,
            experiment_id=experiment_id,
            copy=dict,
        )

    def get_dependencies_map(
        self,
        experiment_id: str,
        run_id: str | None = None,
        *,
        refresh: bool = False,
    ) -> dict[str, list[str]]:
        run_id = self._resolve_run_id(experiment_id, run_id, refresh=refresh)
        return self._cached_query(
            ("dependencies_map", experiment_id, run_id),
            lambda: self._fetch_dependencies_map(
                experiment_id, run_id, refresh=refresh
            ),
            refresh=refresh,
            experiment_id=experiment_id,
            copy=dict,
        )

    def get_experiment_job_info(
        self,
        experiment_id: str,
        run_id: str | None = None,
        *,
        refresh: bool = False,
    ) -> dict[str, ExperimentJobInformation]:
        run_id = self._resolve_run_id(experiment_id, run_id, refresh=refresh)
        return self._cached_query(
            ("experiment_job_info", experiment_id, run_id),
            lambda: self._fetch_experiment_job_info(
                experiment_id, run_id, refresh=refresh
            ),
            refresh=refresh,
            experiment_id=experiment_id,
            copy=dict,
        )

    def get_run_objects(
        self,
        experiment_id: str,
        run_id: str | None = None,
        *,
        refresh: bool = False,
    ) -> list[dict[str, Any]]:
        run_id = self._resolve_run_id(experiment_id, run_id, refresh=refresh)
        return self._cached_query(
            ("run_objects", experiment_id, run_id),
            lambda: self._fetch_run_objects(experiment_id, run_id),
            refresh=refresh,
            experiment_id=experiment_id,
            copy=list,
        )

    def get_orphan_jobs(self, *, refresh: bool = False, **kwargs) -> list[BaseJob]:
        return self._cached_query(
            ("orphan_jobs", freeze(kwargs)),
            lambda: self._fetch_orphan_jobs(refresh=refresh, **kwargs),
            refresh=refresh,
            copy=list,
        )

    @abstractmethod
    def _fetch_experiments(
        self, since: datetime | None, *, refresh: bool = False
    ) -> list[BaseExperiment]:
        """Read the experiment list from storage (filesystem or remote)"""
        ...

    @abstractmethod
    def _fetch_experiment(
        self, experiment_id: str, *, refresh: bool = False
    ) -> BaseExperiment | None:
        """Read one experiment from storage"""
        ...

    @abstractmethod
    def _fetch_experiment_runs(
        self, experiment_id: str, *, refresh: bool = False
    ) -> list[BaseExperiment]:
        """Read the runs of an experiment from storage"""
        ...

    @abstractmethod
    def _fetch_current_run(
        self, experiment_id: str, *, refresh: bool = False
    ) -> str | None:
        """Read the current run identifier from storage"""
        ...

    @abstractmethod
    def _fetch_jobs(
        self,
        experiment_id: str | None,
        run_id: str | None,
        task_id: str | None,
        state: str | None,
        tags: dict[str, str] | None,
        since: datetime | None,
        *,
        refresh: bool = False,
    ) -> list[BaseJob]:
        """Read the jobs of an experiment from storage"""
        ...

    @abstractmethod
    def _fetch_job(
        self, task_id: str, job_id: str, *, refresh: bool = False
    ) -> BaseJob | None:
        """Read one job from storage"""
        ...

    @abstractmethod
    def _fetch_all_jobs(
        self,
        state: str | None,
        tags: dict[str, str] | None,
        since: datetime | None,
        *,
        refresh: bool = False,
    ) -> list[BaseJob]:
        """Read all the jobs of the workspace from storage"""
        ...

    @abstractmethod
    def _fetch_tags_map(
        self, experiment_id: str, run_id: str | None, *, refresh: bool = False
    ) -> dict[str, dict[str, str]]:
        """Read the job tags of an experiment from storage"""
        ...

    @abstractmethod
    def _fetch_dependencies_map(
        self, experiment_id: str, run_id: str | None, *, refresh: bool = False
    ) -> dict[str, list[str]]:
        """Read the job dependencies of an experiment from storage"""
        ...

    @abstractmethod
    def _fetch_experiment_job_info(
        self, experiment_id: str, run_id: str | None, *, refresh: bool = False
    ) -> dict[str, ExperimentJobInformation]:
        """Read the experiment-level job information from storage"""
        ...

    def _fetch_run_objects(
        self, experiment_id: str, run_id: str | None
    ) -> list[dict[str, Any]]:
        """Read the serialized objects of a run (providers that support it)"""
        raise NotImplementedError(
            f"{type(self).__name__} does not support get_run_objects"
        )

    def _fetch_orphan_jobs(self, *, refresh: bool = False, **kwargs) -> list[BaseJob]:
        """Read the orphan jobs from storage (providers that support it)"""
        return []

    def get_stray_jobs(self, *, refresh: bool = False) -> list[BaseJob]:
        return self._cached_query(
            ("stray_jobs",),
            lambda: self._fetch_stray_jobs(refresh=refresh),
            refresh=refresh,
            copy=list,
        )

    def _fetch_stray_jobs(self, *, refresh: bool = False) -> list[BaseJob]:
        """Read the stray jobs from storage

        The default derives them from the orphan jobs; providers that can
        answer directly (e.g. over RPC) override this.
        """
        return [
            j
            for j in self.get_orphan_jobs(refresh=refresh)
            if j.state and j.state.running()
        ]

    # =========================================================================
    # Job caching methods
    # =========================================================================

    def _init_job_cache(self) -> None:
        """Initialize job cache - call from subclass __init__"""
        # Job cache: keyed by "{hash8}:{job_id}" where hash8 = task_id_hash(task_id)
        # This matches the entity_id format from job_entity_id_extractor / EventReader
        self._job_cache: dict[str, "MockJob"] = {}

    def _clear_job_cache(self) -> None:
        """Clear the job cache"""
        with self._cache_lock:
            self._job_cache.clear()

    def _get_cached_job(self, full_id: str) -> Optional["MockJob"]:
        """Get a job from cache by full_id"""
        with self._cache_lock:
            return self._job_cache.get(full_id)

    def _cache_job(self, full_id: str, job: "MockJob") -> None:
        """Add a job to the cache"""
        with self._cache_lock:
            self._job_cache[full_id] = job

    def _get_or_load_job(self, full_id: str, *args, **kwargs) -> "MockJob":
        """Get job from cache or load/create it

        Checks cache first. If found, calls _on_cached_job_found (for updates).
        If not found, calls _create_job to create it and caches the result.

        Args:
            full_id: Job full identifier (task_id:job_id)
            *args, **kwargs: Passed to _create_job and _on_cached_job_found
        """
        with self._cache_lock:
            cached = self._job_cache.get(full_id)
            if cached is not None:
                self._on_cached_job_found(cached, *args, **kwargs)
                return cached

            job = self._create_job(full_id, *args, **kwargs)
            self._job_cache[full_id] = job
            return job

    def _on_cached_job_found(self, job: "MockJob", *args, **kwargs) -> None:
        """Called when a cached job is found - override to update it"""
        pass

    @abstractmethod
    def _create_job(self, full_id: str, *args, **kwargs) -> "MockJob":
        """Create a job instance - subclasses implement this"""
        ...

    # =========================================================================
    # Experiment caching methods
    # =========================================================================

    def _init_experiment_cache(self) -> None:
        """Initialize experiment cache - call from subclass __init__"""
        # Experiment cache: (experiment_id, run_id) -> MockExperiment
        self._experiment_cache: dict[tuple[str, str], "MockExperiment"] = {}
        # Service entity cache: (experiment_id, run_id, service_id) -> service
        # The services listed by the cached services queries are those of this
        # cache: the services this process started (which own their live
        # service, and manage their own state) outlive the cached queries
        # (kill, relaunch, refresh), the others are dropped with them.
        self._service_cache: dict[tuple[str, str, str], "BaseService"] = {}

    @staticmethod
    def _started_locally(service: "BaseService") -> bool:
        return isinstance(service, MockService) and service.started_locally

    def _prune_service_cache(self, experiment_id: str | None) -> None:
        """Drop the cached services (of an experiment, or all) that this
        process did not start — called with ``_cache_lock`` held"""
        for key, service in list(self._service_cache.items()):
            if (
                experiment_id is None or key[0] == experiment_id
            ) and not self._started_locally(service):
                del self._service_cache[key]

    def _clear_experiment_cache_all(self) -> None:
        """Clear the entire experiment cache (and the queries built from it)"""
        self._query_cache.clear()
        with self._cache_lock:
            self._experiment_cache.clear()
            self._prune_service_cache(None)

    def _clear_experiment_cache(self, experiment_id: str) -> None:
        """Clear cached experiments for a specific experiment ID

        Removes all cache entries where the experiment_id matches,
        regardless of run_id. The queries derived from that experiment are
        dropped as well.
        """
        self._query_cache.invalidate(experiment_id)
        with self._cache_lock:
            keys_to_remove = [
                k for k in self._experiment_cache if k[0] == experiment_id
            ]
            for key in keys_to_remove:
                del self._experiment_cache[key]
            self._prune_service_cache(experiment_id)

    def _get_cached_experiment(
        self, experiment_id: str, run_id: str
    ) -> Optional["MockExperiment"]:
        """Get an experiment from cache"""
        with self._cache_lock:
            return self._experiment_cache.get((experiment_id, run_id))

    def _cache_experiment(
        self, experiment_id: str, run_id: str, exp: "MockExperiment"
    ) -> None:
        """Add an experiment to the cache"""
        with self._cache_lock:
            self._experiment_cache[(experiment_id, run_id)] = exp

    def _get_or_load_experiment(
        self, experiment_id: str, run_id: str, *args, **kwargs
    ) -> "MockExperiment":
        """Get experiment from cache or load/create it

        Checks cache first. If found, calls _on_cached_experiment_found (for updates).
        If not found, calls _create_experiment to create it and caches the result.

        Args:
            experiment_id: Experiment identifier
            run_id: Run identifier
            *args, **kwargs: Passed to _create_experiment and _on_cached_experiment_found
        """
        cache_key = (experiment_id, run_id)

        with self._cache_lock:
            cached = self._experiment_cache.get(cache_key)
            if cached is not None:
                self._on_cached_experiment_found(cached, *args, **kwargs)
                return cached

            exp = self._create_experiment(experiment_id, run_id, *args, **kwargs)
            self._experiment_cache[cache_key] = exp
            return exp

    def _on_cached_experiment_found(
        self, exp: "MockExperiment", *args, **kwargs
    ) -> None:
        """Called when a cached experiment is found - override to update it"""
        pass

    @abstractmethod
    def _create_experiment(
        self, experiment_id: str, run_id: str, *args, **kwargs
    ) -> "MockExperiment":
        """Create an experiment instance - subclasses implement this"""
        ...

    # =========================================================================
    # Event handling methods
    # =========================================================================

    def apply_event(self, event: "EventBase") -> None:
        """Apply an event to cached jobs and experiments

        This method is called when events are received (from event files
        or via notifications). It updates the cached objects in-place
        to maintain state consistency.

        Handles:

        - JobStateChangedEvent: Updates job state in cache
        - JobProgressEvent: Updates job progress in cache
        - CarbonMetricsEvent: Updates job carbon metrics in cache
        - JobSubmittedEvent: Adds new job to cache
        - ExperimentJobStateEvent / JobSubmittedEvent: also applied to the
          cached experiments (job counts)
        - ActionAddedEvent: applied to the cached experiments, drops the
          cached objects of the run
        - ExperimentUpdatedEvent / RunUpdatedEvent / RunCompletedEvent:
          invalidate the experiment cache (the current run may change)
        - ServiceStateChangedEvent: updates the cached services in place
        - ServiceAddedEvent: drops the cached services lists of its run

        Cached queries are invalidated for the events that change *which*
        entities exist: state/progress/carbon events update the cached job
        objects in place, so the query results that contain them stay valid.

        The events that update the cached answers in place (a submitted job
        is appended to the job lists, ...) cannot update the answers being
        computed: the query cache is told (:meth:`QueryCache.touch`), and
        does not store them.

        Subclasses may override this for additional logic.
        """
        from experimaestro.scheduler.state_status import (
            ActionAddedEvent,
            CarbonMetricsEvent,
            ExperimentJobStateEvent,
            JobStateChangedEvent,
            JobProgressEvent,
            JobSubmittedEvent,
            ExperimentUpdatedEvent,
            RunUpdatedEvent,
            RunCompletedEvent,
            ServiceAddedEvent,
            ServiceStateChangedEvent,
        )

        # Handle job state/progress/carbon events
        if isinstance(
            event, (JobStateChangedEvent, JobProgressEvent, CarbonMetricsEvent)
        ):
            job_id = event.job_id
            with self._cache_lock:
                # Find job in cache by job_id
                for full_id, job in self._job_cache.items():
                    if job.identifier == job_id:
                        job.apply_event(event)
                        logger.debug(
                            "Applied %s to cached job %s",
                            type(event).__name__,
                            full_id,
                        )
                        break
            # A carbon record was written: the totals are read from the records
            if isinstance(event, CarbonMetricsEvent) and event.is_final:
                self._query_cache.drop_if(
                    lambda key, _: key[0] == "carbon_totals",
                )

        # Job submissions (ExperimentJobStateEvent with
        # scheduler_state="submitted", or the legacy JobSubmittedEvent) and
        # actions change the run's content
        elif isinstance(
            event, (ExperimentJobStateEvent, JobSubmittedEvent, ActionAddedEvent)
        ):
            self._apply_to_cached_experiments(event)
            self._update_cached_queries(event)

        # Experiment/run events (a new run, a run that ended): which run is
        # current and the runs themselves change, so the experiment is re-read
        elif isinstance(
            event, (ExperimentUpdatedEvent, RunUpdatedEvent, RunCompletedEvent)
        ):
            self._clear_experiment_cache(event.experiment_id)

        # Service events: the cached experiments are updated in place (state
        # of their services); a new service changes the membership of the
        # cached services lists of its run, which are dropped (and only them,
        # to keep the started service instances of the other runs)
        elif isinstance(event, (ServiceStateChangedEvent, ServiceAddedEvent)):
            self._apply_to_cached_experiments(event)
            self._update_cached_queries(event)

    def _cached_services_of(
        self, event: "ServiceEventBase"
    ) -> list[tuple[Hashable, list["BaseService"]]]:
        """Cached services lists (key, services) of the run of a service event

        Events without a run id match every run of the experiment.
        """
        return [
            (key, entry.value)
            for key, entry in self._query_cache.entries()
            if key[0] == "services"
            and key[1] == event.experiment_id
            and (not event.run_id or key[2] == event.run_id)
        ]

    def _update_cached_service_state(self, event: "ServiceStateChangedEvent") -> None:
        """Update the state of the cached (read-only) services in place

        Only the services read from storage follow the events: the services
        started by this process manage their own state. The cached services
        lists hold the services of :attr:`_service_cache`, which is updated
        (it may also hold services whose lists were dropped).
        """
        with self._cache_lock:
            for (exp_id, run_id, service_id), service in self._service_cache.items():
                if (
                    exp_id == event.experiment_id
                    and (not event.run_id or run_id == event.run_id)
                    and service_id == event.service_id
                    and isinstance(service, MockService)
                ):
                    service._state_name = event.state

    def _drop_cached_services(self, event: "ServiceAddedEvent") -> None:
        """Drop the cached services lists that miss the added service"""
        for key, services in self._cached_services_of(event):
            if all(service.id != event.service_id for service in services):
                self._query_cache.drop(key)

    def _apply_to_cached_experiments(self, event: "ExperimentEventBase") -> None:
        """Apply an experiment event to the cached runs of its experiment

        The cached experiments are those referenced by the cached experiment
        queries: updating them in place keeps the job counts of the
        experiment list current. Each run ignores the events of the other
        runs (see :meth:`MockExperiment.apply_event`).
        """
        with self._cache_lock:
            experiments = [
                exp
                for (experiment_id, _), exp in self._experiment_cache.items()
                if experiment_id == event.experiment_id
            ]
            for exp in experiments:
                exp.apply_event(event)

    def _update_cached_queries(self, event: "EventBase") -> None:
        """Update the cached answers that a run event changes

        Called for the job submissions and the actions added to a run (see
        :meth:`apply_event`), and by the providers that update their cached
        experiments themselves.

        The answers being computed are not cached yet, and miss the update:
        they are not stored (:meth:`QueryCache.touch`).
        """
        from experimaestro.scheduler.state_status import (
            ActionAddedEvent,
            ExperimentJobStateEvent,
            JobSubmittedEvent,
            ServiceAddedEvent,
            ServiceStateChangedEvent,
        )

        match event:
            case ExperimentJobStateEvent(scheduler_state="submitted", task_id=task_id):
                self._query_cache.touch()
                if task_id:
                    self._add_submitted_job(event)
            case JobSubmittedEvent(task_id=task_id):
                self._query_cache.touch()
                if task_id:
                    self._add_submitted_job(event)
            case ActionAddedEvent():
                self._query_cache.touch()
                self._drop_run_objects(event.experiment_id, event.run_id or None)
            case ServiceStateChangedEvent():
                self._query_cache.touch()
                self._update_cached_service_state(event)
            case ServiceAddedEvent():
                self._query_cache.touch()
                self._drop_cached_services(event)

    def _drop_run_objects(self, experiment_id: str, run_id: str | None) -> None:
        """Drop the cached objects of a run, which got new ones

        The new objects are only in the run's ``objects.jsonl``: they are read
        again on the next request.
        """
        for key, _ in self._query_cache.entries():
            if key[0] != "run_objects":
                continue
            _, exp_id, cached_run_id = key
            if exp_id == experiment_id and (
                cached_run_id is None or run_id is None or cached_run_id == run_id
            ):
                self._query_cache.drop(key)

    def _add_submitted_job(self, event: "EventBase") -> None:
        """Register a newly submitted job in the caches

        The event carries everything the affected queries need (task, tags,
        dependencies, submission time), so the cached job lists and maps are
        extended in place rather than dropped and read from storage again.
        Queries that cannot be decided (a `since` filter) are dropped, and
        those the job cannot belong to are left alone.
        """
        from experimaestro.scheduler.state_status import task_id_hash

        cache_key = f"{task_id_hash(event.task_id)}:{event.job_id}"
        with self._cache_lock:
            job = self._job_cache.get(cache_key)
            if job is None:
                job = MockJob(
                    identifier=event.job_id,
                    task_id=event.task_id,
                    path=None,
                    state="scheduled",
                    starttime=None,
                    endtime=None,
                    progress=[],
                    updated_at="",
                )
                self._job_cache[cache_key] = job
                logger.debug("Added job %s to cache from event", cache_key)
        # Drop any cached None for this job so get_job() sees the newly submitted job
        self._query_cache.drop(("job", event.task_id, event.job_id))

        tags = {tag.key: tag.value for tag in getattr(event, "tags", [])}
        depends_on = list(getattr(event, "depends_on", []))
        job_info = ExperimentJobInformation(
            job_id=event.job_id,
            task_id=event.task_id,
            tags=tags,
            timestamp=self._event_timestamp(getattr(event, "submitted_time", None)),
        )
        event_run_id = getattr(event, "run_id", "") or None

        def append(jobs: list[BaseJob]) -> None:
            if not any(j.identifier == job.identifier for j in jobs):
                jobs.append(job)

        for key, entry in self._query_cache.entries():
            name = key[0]

            if name in ("jobs", "all_jobs"):
                if name == "jobs":
                    _, exp_id, run_id, task_id, state, tags_filter, since = key
                    if exp_id != event.experiment_id:
                        continue
                    if run_id is not None and event_run_id and run_id != event_run_id:
                        continue
                else:
                    _, state, tags_filter, since = key
                    task_id = None

                belongs = self._job_matches_query(
                    job, tags, task_id=task_id, state=state, tags_filter=tags_filter
                )
                if since is not None or belongs is None:
                    self._query_cache.drop(key)
                elif belongs:
                    self._query_cache.update(key, append)

            elif name in ("tags_map", "dependencies_map", "experiment_job_info"):
                _, exp_id, run_id = key
                if exp_id != event.experiment_id:
                    continue
                if run_id is not None and event_run_id and run_id != event_run_id:
                    continue

                value = {
                    "tags_map": tags,
                    "dependencies_map": depends_on,
                    "experiment_job_info": job_info,
                }[name]
                self._query_cache.update(
                    key, lambda mapping, v=value: mapping.setdefault(event.job_id, v)
                )

            # Experiment queries are unaffected: a new job does not change the
            # experiment list, and the counts come from the cached experiment
            # objects, which the event updates in place

        self._drop_run_objects(event.experiment_id, event_run_id)

    @staticmethod
    def _event_timestamp(value: str | None) -> float | None:
        """Convert an ISO timestamp carried by an event to a POSIX timestamp"""
        if not value:
            return None
        dt = deserialize_to_datetime(value)
        return dt.timestamp() if dt is not None else None

    @staticmethod
    def _job_matches_query(
        job: "MockJob",
        tags: dict[str, str],
        *,
        task_id: str | None,
        state: str | None,
        tags_filter: tuple | None,
    ) -> bool | None:
        """Whether a newly submitted job belongs to a cached job query

        Returns None when the answer cannot be determined.
        """
        if task_id is not None and task_id != job.task_id:
            return False

        if state is not None:
            expected = STATE_NAME_TO_JOBSTATE.get(state)
            if expected is None:
                return None
            if expected != job.state:
                return False

        if tags_filter:
            if not all(tags.get(k) == v for k, v in tags_filter):
                return False

        return True

    def _apply_event_to_cache(self, event: "EventBase") -> None:
        """Apply an event to cached jobs/experiments

        Convenience method that delegates to apply_event.
        Used by subclasses when handling notifications.
        """
        self.apply_event(event)

    # =========================================================================
    # Service caching methods
    # =========================================================================

    def get_services(
        self,
        experiment_id: str | None = None,
        run_id: str | None = None,
        *,
        refresh: bool = False,
    ) -> list["BaseService"]:
        """Get services for an experiment

        Uses caching to preserve service instances (and their URLs) across calls.
        Subclasses can override _get_live_services() for live service support
        and must implement _fetch_services_from_storage() for persistent storage.

        If experiment_id is None, returns services from all experiments.
        """
        # Handle "get all services" case
        if experiment_id is None:
            all_services = []
            for exp in self.get_experiments(refresh=refresh):
                exp_services = self.get_services(exp.experiment_id, refresh=refresh)
                all_services.extend(exp_services)
            return all_services

        # Resolve run_id if needed (events without a run give an empty one)
        if not run_id:
            run_id = self.get_current_run(experiment_id, refresh=refresh)
            if run_id is None:
                return []

        # Live services (scheduler, etc.) are always current: never cached
        live_services = self._get_live_services(experiment_id, run_id)
        if live_services is not None:
            return live_services

        def _fetch() -> list["BaseService"]:
            # The services started by this process are kept (they own their
            # live service): the ones read again replace the others
            fetched = self._fetch_services_from_storage(experiment_id, run_id)
            with self._cache_lock:
                result: list[BaseService] = []
                for service in fetched:
                    key = (experiment_id, run_id, service.id)
                    existing = self._service_cache.get(key)
                    if existing is not None and self._started_locally(existing):
                        service = existing
                    else:
                        self._service_cache[key] = service
                    result.append(service)
                return result

        return self._cached_query(
            ("services", experiment_id, run_id),
            _fetch,
            refresh=refresh,
            experiment_id=experiment_id,
            copy=list,
        )

    def get_started_services(self) -> list["BaseService"]:
        """The started services, among the cached ones

        Without reading the services of every experiment: the services are
        started from the UIs (and run locally), on services they have read.
        """
        from experimaestro.scheduler.event_filter import STARTED_SERVICE_STATES

        with self._cache_lock:
            return [
                service
                for service in self._service_cache.values()
                if service.state.name in STARTED_SERVICE_STATES
            ]

    def _get_live_services(
        self, experiment_id: str | None, run_id: str | None
    ) -> list["BaseService"] | None:
        """Get live services if available (e.g., from scheduler).

        Returns None if no live services are available (default).
        Subclasses may override to check for live services.
        """
        return None

    @abstractmethod
    def _fetch_services_from_storage(
        self, experiment_id: str | None, run_id: str | None
    ) -> list["BaseService"]:
        """Fetch services from persistent storage (filesystem or remote).

        Called when no live services and cache is empty.
        """
        ...

    # State listener methods (add_listener, remove_listener, _notify_state_listeners)
    # are inherited from StateProvider base class


# =============================================================================
# Mock Classes for Database-Loaded State
# =============================================================================


@dataclass
class CarbonMetricsData:
    """Carbon metrics data for a job."""

    co2_kg: float = 0.0
    energy_kwh: float = 0.0
    cpu_power_w: float = 0.0
    gpu_power_w: float = 0.0
    ram_power_w: float = 0.0
    duration_s: float = 0.0
    region: str = ""
    is_final: bool = False
    written: bool = False
    """True if the carbon record was successfully written to CarbonStorage."""


# Re-export aggregate data classes from carbon module
from experimaestro.carbon.base import CarbonAggregateData, CarbonImpactData  # noqa: E402


class MockJob(BaseJob):
    """Concrete implementation of BaseJob for database-loaded jobs

    This class is used when loading job information from the database,
    as opposed to live Job instances which are created during experiment runs.

    ``state`` is the execution state; ``scheduler_state`` the state in the
    run that last reported it (``_experiment_status``, from the experiment
    events), the execution state otherwise.
    """

    def __init__(
        self,
        identifier: str,
        task_id: str,
        path: Path,
        state: str,  # State name string from DB
        starttime: datetime | None,
        endtime: datetime | None,
        progress: ProgressInformation,
        updated_at: str,
        exit_code: int | None = None,
        retry_count: int = 0,
        failure_reason: JobFailureStatus | None = None,
        process: dict | None = None,
        carbon_metrics: CarbonMetricsData | None = None,
        run_group_id: str | None = None,
        previous_carbon_metrics: CarbonMetricsData | None = None,
    ):
        super().__init__()
        self.identifier = identifier
        self.task_id = task_id
        self.path = path

        # Experiment-provided status (fallback when no job events)
        self._experiment_status: JobState | None = None
        # Track if state was set from job events (takes priority)
        self._has_event_state: bool = False

        # Convert state name to JobState instance
        initial_state = STATE_NAME_TO_JOBSTATE.get(state, JobState.UNSCHEDULED)
        if failure_reason is not None:
            # Create a new JobStateError with the specific failure reason
            # (don't mutate the singleton)
            initial_state = JobStateError(failure_reason)
        if not initial_state.is_unscheduled():
            # State was explicitly provided (from disk), mark as having state
            self._state = initial_state
            self._has_event_state = True
        self.starttime = starttime
        self.endtime = endtime
        self.progress = progress
        self.updated_at = updated_at
        self.exit_code = exit_code
        self.retry_count = retry_count
        self._process_dict = process
        self._process = None  # Cached Process handle (avoids repeated fromDefinition)
        # Whether _process_dict must be read again from the pid file: set when
        # the state changes, as the pid file may describe a new run (set_state)
        self._process_dict_stale = False
        self.carbon_metrics = carbon_metrics
        self.run_group_id = run_group_id
        self._previous_carbon_metrics = previous_carbon_metrics

    @property
    def state(self) -> JobState:
        """Execution state of the job (from its events, markers or status)

        The state of the job in a run (``_experiment_status``, set by the
        experiment events) is not used: the job is shared by the experiments
        that submitted it, each with its own run state (see
        :attr:`scheduler_state` and :meth:`StateProvider.get_resolved_state`).
        """
        return self._state

    @state.setter
    def state(self, new_state: JobState):
        """Set state and mark as having event state."""
        self._has_event_state = True
        self.set_state(new_state)

    @cached_property
    def cache_key(self) -> str:
        """Cache key: {hash8_task_id}:{job_id}

        Matches the entity_id format from job_entity_id_extractor / EventReader.
        """
        from experimaestro.scheduler.state_status import task_id_hash

        return f"{task_id_hash(self.task_id)}:{self.identifier}"

    @property
    def scheduler_state(self) -> JobState:
        """Scheduler lifecycle state for offline jobs.

        Returns _experiment_status (from experiment events) if available,
        otherwise falls back to execution state.
        """
        if self._experiment_status is not None:
            return self._experiment_status
        return self.state

    def set_state(
        self,
        new_state: JobState,
        *,
        loading: bool = False,
    ):
        """Override to track when state comes from a reliable source.

        _has_event_state is NOT set here — it is set explicitly by:
        - apply_event() for job events (highest priority)
        - load_from_disk() for marker files and PID file (reliable on-disk state)

        State loaded from status.json (via _load_from_status_dict) is NOT
        considered reliable since it may be stale from a previous run.
        This ensures experiment events can override stale status.json state.

        A state change can mean a new run (a failed job resubmitted, a
        resumable job retried): the cached process handle is dropped, and
        the process definition of an unfinished job is read again from the
        pid file the next time it is needed.
        """
        if new_state != self._state:
            self._process = None
            self._process_dict_stale = not new_state.finished()
        super().set_state(new_state, loading=loading)

    def load_from_disk(self):
        """Override to skip expensive Process.fromDefinition() calls.

        In the monitoring context (TUI/web), we trust marker files and
        status.json for state. We still read PID file content for metadata
        but don't check if the process is actually alive — cleanup handles
        stale PID files instead.

        Marker files (.done/.failed) and PID files are reliable indicators
        of actual job state. status.json may be stale from a previous run.
        """
        # Load from status.json (same as parent)
        status_dict = None
        if self.status_path.exists():
            try:
                with self.status_path.open() as f:
                    status_dict = json.load(f)
                    self._load_from_status_dict(status_dict)
            except Exception as e:
                logger.debug("Failed to load status.json: %s", e)

        if status_dict is None:
            self._load_fallback_timestamps()

        # Marker files (.done/.failed) override stored state (same as parent)
        if marker_state := JobState.from_path(self.path, self.scriptname):
            marker_file = (
                self.donefile if marker_state == JobState.DONE else self.failedfile
            )
            try:
                self.endtime = datetime.fromtimestamp(marker_file.stat().st_mtime)
            except OSError:
                pass

            if self.starttime is None:
                self._load_starttime_from_params()

            self.set_state(marker_state, loading=True)
            self._process_dict = None

        # PID file exists — job is SCHEDULED or RUNNING.
        # Trust status.json for the specific state; only infer RUNNING
        # as fallback when status.json didn't provide a state.
        elif self.pidfile.exists():
            try:
                process_dict = json.loads(self.pidfile.read_text())
                if self._state.is_unscheduled():
                    self.set_state(JobState.RUNNING, loading=True)
                self._process_dict = process_dict
                self._process_dict_stale = False
            except Exception:
                pass

        # Set _has_event_state for reliable on-disk sources
        if self.donefile.exists() or self.failedfile.exists() or self.pidfile.exists():
            self._has_event_state = True

    def apply_event(self, event: "EventBase") -> None:
        """Apply a job event to update this job's state.

        All events here come from job event files (.events/jobs/).
        """
        from experimaestro.scheduler.state_status import JobStateChangedEvent

        if isinstance(event, JobStateChangedEvent):
            self._has_event_state = True

        super().apply_event(event)

    def process_state_dict(self) -> dict | None:
        """Get process state as dictionary."""
        if self._process_dict_stale:
            self._reload_process_dict()
        return self._process_dict

    def _reload_process_dict(self) -> None:
        """Read the process definition of the current run from the pid file

        Until the pid file is read, the previous definition is kept (e.g. the
        pid file is not written yet, or the job directory is a remote one).
        """
        if self.path is None or not self.pidfile.exists():
            return
        try:
            self._process_dict = json.loads(self.pidfile.read_text())
            self._process_dict_stale = False
        except (OSError, json.JSONDecodeError) as e:
            logger.debug("Could not read the pid file of %s: %s", self.path, e)

    def getprocess(self):
        """Get process handle for running job

        This method is used for compatibility with filter expressions and
        for killing running jobs. The result is cached to avoid repeated
        Process.fromDefinition() calls (which can be expensive for SLURM).

        Returns:
            Process instance or None if process info not available
        """
        if self._process is not None:
            return self._process

        from experimaestro.connectors import Process
        from experimaestro.connectors.local import LocalConnector

        # Get script name from task_id (last component after the last dot)
        scriptname = self.task_id.rsplit(".", 1)[-1]
        pid_file = self.path / f"{scriptname}.pid"

        if not pid_file.exists():
            return None

        try:
            connector = LocalConnector.instance()
            pinfo = json.loads(pid_file.read_text())
            self._process = Process.fromDefinition(connector, pinfo)
            return self._process
        except Exception as e:
            logger.warning("Could not get process for job at %s: %s", self.path, e)
            return None

    @classmethod
    def from_state_dict(cls, d: dict, workspace_path: Path) -> "MockJob":
        """Create MockJob from state dictionary

        Args:
            d: Dictionary from state_dict()
            workspace_path: Workspace path to compute job path if not provided

        Returns:
            MockJob instance
        """
        task_id = d["task_id"]
        identifier = d["job_id"]

        # Use path from dict if it's already a Path, otherwise compute it
        path = d.get("path")
        if path is None:
            path = workspace_path / "jobs" / task_id / identifier
        elif isinstance(path, str):
            path = Path(path)

        failure_reason = None
        if d.get("failure_reason"):
            failure_reason = JobFailureStatus[d["failure_reason"]]

        # Convert progress dicts to LevelInformation objects
        progress_list = get_progress_information_from_dict(d.get("progress", []))

        # Restore carbon metrics if present
        carbon_metrics = None
        carbon_dict = d.get("carbon_metrics")
        if carbon_dict:
            carbon_metrics = CarbonMetricsData(**carbon_dict)

        # Restore previous carbon metrics if present
        previous_carbon_metrics = None
        prev_carbon_dict = d.get("previous_carbon_metrics")
        if prev_carbon_dict:
            previous_carbon_metrics = CarbonMetricsData(**prev_carbon_dict)

        job = cls(
            identifier=identifier,
            task_id=task_id,
            path=path,
            state=d["state"],
            starttime=deserialize_to_datetime(d.get("started_time")),
            endtime=deserialize_to_datetime(d.get("ended_time")),
            progress=progress_list,
            updated_at=d.get("updated_at", ""),
            exit_code=d.get("exit_code"),
            retry_count=d.get("retry_count", 0),
            failure_reason=failure_reason,
            process=d.get("process"),
            carbon_metrics=carbon_metrics,
            run_group_id=d.get("run_group_id"),
            previous_carbon_metrics=previous_carbon_metrics,
        )
        job.resumable = d.get("resumable", False)
        job.max_retries = d.get("max_retries")
        job.apply_execution(d.get("execution"))
        return job

    def update_from_state_dict(self, d: dict) -> None:
        """Update this job from a fresher state dictionary

        Used to update a cached job with a snapshot read again (e.g. by the
        SSH client after a reconnection, or when a query is answered again):
        the snapshot is the current state, possibly of a new run of the job
        (a failed job resubmitted), so it replaces the state, the progress
        and the process.

        Args:
            d: Dictionary from state_dict() (path already translated)
        """
        state = STATE_NAME_TO_JOBSTATE.get(d.get("state") or "", self._state)
        if d.get("failure_reason"):
            state = JobStateError(JobFailureStatus[d["failure_reason"]])
        self._has_event_state = not state.is_unscheduled()
        self.set_state(state, loading=True)

        self.starttime = deserialize_to_datetime(d.get("started_time"))
        self.endtime = deserialize_to_datetime(d.get("ended_time"))
        self.exit_code = d.get("exit_code")
        self.retry_count = d.get("retry_count", 0)
        self.max_retries = d.get("max_retries", self.max_retries)
        self.resumable = d.get("resumable", self.resumable)
        self.progress = get_progress_information_from_dict(d.get("progress", []))

        if (process := d.get("process")) != self._process_dict:
            self._process = None
        self._process_dict = process
        self._process_dict_stale = False

        if carbon_dict := d.get("carbon_metrics"):
            self.carbon_metrics = CarbonMetricsData(**carbon_dict)
        self.execution = ExecutionInfo.from_state_dict(d.get("execution"))
        if run_group_id := d.get("run_group_id"):
            self.run_group_id = run_group_id
        if self.path is None and (path := d.get("path")) is not None:
            self.path = Path(path)

    def _load_from_status_dict(self, status_dict: dict[str, Any]) -> None:
        super()._load_from_status_dict(status_dict)
        # A live job has its own (from the submission); a job read from disk
        # only knows the one of its last run
        self.max_retries = status_dict.get("max_retries")

    @classmethod
    def from_disk(
        cls,
        job_path: Path,
        task_id: str,
        job_id: str,
        workspace_path: Path | None = None,  # noqa: ARG003 - kept for API compatibility
    ) -> "MockJob":
        """Create MockJob from job directory on disk

        Creates a minimal instance and calls load_from_disk() to populate it.

        Args:
            job_path: Path to the job directory
            task_id: Task identifier
            job_id: Job identifier
            workspace_path: Workspace path (unused, kept for compatibility)

        Returns:
            MockJob instance with state loaded from disk
        """
        # Create minimal instance with required fields
        job = cls(
            identifier=job_id,
            task_id=task_id,
            path=job_path,
            state="unscheduled",
            starttime=None,
            endtime=None,
            progress=[],
            updated_at="",
        )

        # Load state from disk
        job.load_from_disk()

        return job


class MockExperiment(BaseExperiment):
    """Concrete implementation of BaseExperiment for loaded experiments

    This class is used when loading experiment information from disk,
    as opposed to live experiment instances which are created during runs.

    It stores all experiment state including jobs, services, tags,
    dependencies, and event tracking (replaces StatusData).

    Job state tracking:
    - _job_states: Dict[str, JobState] tracks the latest known state of each job
      from experiment events (ExperimentJobStateEvent). This is used to provide
      _experiment_status to MockJob instances when they are loaded.

    Thread safety: an experiment is updated by the events (file watcher or
    connection thread) while the UIs and the queries read it from other
    threads. Its dictionaries are only changed with ``_lock`` held, and the
    properties return copies made with it held (``job_infos``: a read-only
    snapshot, made again only after a job is added), never the dictionaries
    themselves -- iterating over those would fail when a job, a service or an
    action is added meanwhile.
    """

    def __init__(
        self,
        workdir: Path,
        run_id: str,
        *,
        status: ExperimentStatus = ExperimentStatus.RUNNING,
        events_count: int = 0,
        hostname: str | None = None,
        started_at: datetime | None = None,
        ended_at: datetime | None = None,
        job_infos: dict[str, "ExperimentJobInformation"] | None = None,
        services: dict[str, "MockService"] | None = None,
        dependencies: dict[str, list[str]] | None = None,
        experiment_id_override: str | None = None,
        finished_jobs: int = 0,
        failed_jobs: int = 0,
        run_tags: set[str] | None = None,
        experiment_tags: list[str] | None = None,
        carbon_impact: Optional["CarbonImpactData"] = None,
        job_states: dict[str, JobState] | None = None,
        total_jobs: int = 0,
    ):
        self.workdir = workdir
        self.run_id = run_id
        # Held while the dictionaries below are read as a whole or changed
        self._lock = threading.RLock()
        self._status = status
        self._events_count = events_count
        self._hostname = hostname
        self._started_at = started_at
        self._ended_at = ended_at
        self._job_infos = job_infos or {}
        # Read-only copy of _job_infos given by job_infos (None: to be made)
        self._job_infos_snapshot: Mapping[str, "ExperimentJobInformation"] | None = None
        self._services = services or {}
        self._actions: dict[str, "BaseAction"] = {}
        self._dependencies = dependencies or {}
        self._experiment_id_override = experiment_id_override
        self._finished_jobs = finished_jobs
        self._failed_jobs = failed_jobs
        self._run_tags = run_tags or set()
        self._experiment_tags = experiment_tags or []
        self._carbon_impact = carbon_impact
        # Track job states from experiment events
        self._job_states: dict[str, JobState] = job_states or {}
        # total_jobs from status.json (0 means use len(_job_infos) fallback)
        self._total_jobs = total_jobs
        # Lazy loading support for jobs.jsonl
        self._jobs_jsonl_path: Path | None = None
        self._jobs_jsonl_loaded: bool = True

    @property
    def runs_count(self) -> int | None:
        """Return number of runs for this experiment if known"""
        return getattr(self, "_runs_count", None)

    @runs_count.setter
    def runs_count(self, value: int | None) -> None:
        self._runs_count = value

    @property
    def experiment_id(self) -> str:
        """Return experiment_id (overriding base class if needed for v1 layout)"""
        if self._experiment_id_override:
            return self._experiment_id_override
        return super().experiment_id

    # Implement abstract properties from BaseExperiment

    @property
    def status(self) -> ExperimentStatus:
        return self._status

    @status.setter
    def status(self, value: ExperimentStatus) -> None:
        self._status = value

    @property
    def job_infos(self) -> Mapping[str, "ExperimentJobInformation"]:
        """Lightweight job info from jobs.jsonl (job_id, task_id, tags, timestamp)

        A read-only snapshot, safe to iterate over while events add jobs (use
        :meth:`add_job_info` to add one).

        Lazy-loaded: when created from from_disk() with status.json, the
        jobs.jsonl is not read until this property is first accessed.
        """
        with self._lock:
            if not self._jobs_jsonl_loaded:
                self._load_jobs_jsonl()
            if self._job_infos_snapshot is None:
                self._job_infos_snapshot = MappingProxyType(dict(self._job_infos))
            return self._job_infos_snapshot

    def add_job_info(
        self, job_info: "ExperimentJobInformation", *, replace: bool = True
    ) -> bool:
        """Add the information about a job of the run

        Args:
            replace: Whether to replace the information already known about
                the job

        Returns:
            Whether the information was stored
        """
        with self._lock:
            if not self._jobs_jsonl_loaded:
                self._load_jobs_jsonl()
            if not replace and job_info.job_id in self._job_infos:
                return False
            self._job_infos[job_info.job_id] = job_info
            self._job_infos_snapshot = None
            return True

    @property
    def job_states(self) -> dict[str, JobState]:
        """The states of the jobs in the run (a copy)"""
        with self._lock:
            return dict(self._job_states)

    @property
    def services(self) -> Mapping[str, "BaseService"]:
        """The services of the run (a read-only copy)"""
        with self._lock:
            return MappingProxyType(dict(self._services))

    @property
    def actions(self) -> Mapping[str, "BaseAction"]:
        """The actions of the run (a read-only copy)"""
        with self._lock:
            return MappingProxyType(dict(self._actions))

    @property
    def tags(self) -> dict[str, dict[str, str]]:
        """Build tags dict from job_infos"""
        return {
            job_id: job_info.tags
            for job_id, job_info in self.job_infos.items()
            if job_info.tags
        }

    @property
    def dependencies(self) -> dict[str, list[str]]:
        """Job dependencies, from jobs.jsonl and the replayed events"""
        dependencies = {
            job_id: job_info.depends_on
            for job_id, job_info in self.job_infos.items()
            if job_info.depends_on
        }
        with self._lock:
            dependencies.update(self._dependencies)
        return dependencies

    @property
    def events_count(self) -> int:
        return self._events_count

    @property
    def hostname(self) -> str | None:
        return self._hostname

    @property
    def started_at(self) -> datetime | None:
        return self._started_at

    @property
    def ended_at(self) -> datetime | None:
        return self._ended_at

    @property
    def total_jobs(self) -> int:
        with self._lock:
            if self._total_jobs > 0:
                return self._total_jobs
            # Jobs can be known by their information, their state, or both
            return len(self.job_infos.keys() | self._job_states.keys())

    @property
    def finished_jobs(self) -> int:
        return self._finished_jobs

    @property
    def carbon_impact(self) -> Optional["CarbonImpactData"]:
        """Carbon impact metrics for this experiment"""
        return self._carbon_impact

    @property
    def failed_jobs(self) -> int:
        return self._failed_jobs

    def _serialize_job_states(self) -> dict[str, str]:
        result = {}
        for job_id, state in self.job_states.items():
            if state.is_error() and state.failure_reason is not None:
                result[job_id] = f"error:{state.failure_reason.name}"
            else:
                result[job_id] = state.name
        return result

    def get_job_state(self, job_id: str) -> JobState | None:
        """Get the tracked state of a job from experiment events.

        Args:
            job_id: The job identifier

        Returns:
            JobState if tracked, None otherwise
        """
        return self._job_states.get(job_id)

    def mark_job_deleted(self, job_id: str) -> bool:
        """Mark a tracked job as deleted (its data has been removed).

        Sets the job's tracked state to ``JobStateError(DELETED)`` and updates
        the finished/failed counters so the experiment summary stays consistent.

        Args:
            job_id: The job identifier

        Returns:
            True if a tracked state existed and was updated, False otherwise.
        """
        with self._lock:
            if job_id not in self._job_states and job_id not in self.job_infos:
                return False

            previous_state = self._job_states.get(job_id)
            new_state = JobStateError(JobFailureStatus.DELETED)
            self._job_states[job_id] = new_state

            if previous_state == JobState.DONE:
                self._finished_jobs = max(0, self._finished_jobs - 1)
                self._failed_jobs += 1
            elif previous_state is None or not previous_state.is_error():
                self._failed_jobs += 1
            return True

    # state_dict() is inherited from BaseExperiment

    def _load_jobs_jsonl(self) -> None:
        """Load job infos from jobs.jsonl (deferred loading, ``_lock`` held)"""
        self._jobs_jsonl_loaded = True
        self._job_infos_snapshot = None
        if self._jobs_jsonl_path is None:
            return
        jobs_jsonl_path = self._jobs_jsonl_path
        if not jobs_jsonl_path.exists():
            return
        try:
            with jobs_jsonl_path.open("r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                        job_info = ExperimentJobInformation.from_dict(record)
                        self._job_infos[job_info.job_id] = job_info
                    except (json.JSONDecodeError, KeyError):
                        continue
        except OSError as e:
            logger.warning("Failed to read %s: %s", jobs_jsonl_path, e)

    @classmethod
    def from_disk(
        cls, run_dir: Path, workspace_path: Path
    ) -> Optional["MockExperiment"]:
        """Load MockExperiment from status.json and jobs.jsonl on disk

        If status.json doesn't exist, attempts to recover experiment state from:
        - Event files in .events/experiments/{experiment_id}/
        - Jobs directory (jobs/ symlinks)
        - Disk state (job status files)

        Args:
            run_dir: Path to the run directory containing status.json
            workspace_path: Workspace path for resolving relative paths

        Returns:
            MockExperiment instance or None if recovery fails
        """
        from experimaestro.locking import create_file_lock

        status_path = run_dir / "status.json"

        # Try to load from status.json first
        if status_path.exists():
            lock_path = status_path.parent / f".{status_path.name}.lock"
            with create_file_lock(lock_path):
                try:
                    with status_path.open("r") as f:
                        data = json.load(f)
                except (json.JSONDecodeError, OSError) as e:
                    logger.warning("Failed to read %s: %s", status_path, e)
                    return None

            # Create experiment from status.json
            exp = cls.from_state_dict(data, workspace_path)

            # Defer jobs.jsonl loading until job_infos is accessed
            jobs_jsonl_path = run_dir / "jobs.jsonl"
            exp._jobs_jsonl_path = jobs_jsonl_path
            exp._jobs_jsonl_loaded = False

            return exp

        # status.json doesn't exist - try to recover from disk
        logger.info(
            "status.json not found at %s, attempting recovery from disk", status_path
        )

        # Get experiment_id and run_id from path
        run_id = run_dir.name
        experiment_id = run_dir.parent.name

        # Create minimal experiment instance
        exp = cls(
            workdir=run_dir,
            run_id=run_id,
            status=ExperimentStatus.RUNNING,
            started_at=None,
            ended_at=None,
            services={},
            experiment_id_override=experiment_id,
        )

        # Try to recover jobs from jobs directory
        jobs_dir = run_dir / "jobs"
        if jobs_dir.exists():
            logger.debug("Recovering jobs from %s", jobs_dir)
            for task_dir in jobs_dir.iterdir():
                if not task_dir.is_dir():
                    continue
                task_id = task_dir.name

                for job_link in task_dir.iterdir():
                    if not job_link.is_symlink():
                        continue

                    job_id = job_link.name
                    try:
                        # Resolve symlink to get actual job path
                        job_path = job_link.resolve()

                        # Load job from disk (validates it exists and is loadable)
                        MockJob.from_disk(job_path, task_id, job_id, workspace_path)

                        # Add job info to experiment
                        job_info = ExperimentJobInformation(
                            task_id=task_id,
                            job_id=job_id,
                            tags={},
                        )
                        exp._job_infos[job_id] = job_info
                        logger.debug("Recovered job %s/%s", task_id, job_id)
                    except Exception as e:
                        logger.warning(
                            "Failed to recover job %s/%s: %s", task_id, job_id, e
                        )

        # Assume experiment is done since we're recovering from a crash
        # The events will update the status if needed
        if exp._job_infos:
            exp.status = ExperimentStatus.DONE

        # Set total_jobs from recovered job count
        exp._total_jobs = len(exp._job_infos)

        logger.info(
            "Recovered experiment %s/%s with %d job(s)",
            experiment_id,
            run_id,
            len(exp._job_infos),
        )

        # Not written to status.json: readers never write, and the run may
        # be being created (its status.json not written yet)
        return exp

    @classmethod
    def from_state_dict(cls, d: dict, workspace_path: Path) -> "MockExperiment":
        """Create MockExperiment from state dictionary

        Args:
            d: Dictionary from state_dict()
            workspace_path: Workspace path to compute experiment path if not provided

        Returns:
            MockExperiment instance
        """
        experiment_id = d.get("experiment_id", "")
        run_id = d.get("run_id", "")

        # Use workdir from dict if provided, otherwise compute it
        workdir = d.get("workdir")
        if workdir is None:
            # New layout: experiments/{experiment_id}/{run_id}/
            workdir = workspace_path / "experiments" / experiment_id / run_id
        elif isinstance(workdir, str):
            workdir = Path(workdir)

        # Parse status from string to enum
        status_str = d.get("status", "running")
        try:
            status = ExperimentStatus(status_str)
        except ValueError:
            # Handle legacy status values
            if status_str in ("active", "running"):
                status = ExperimentStatus.RUNNING
            elif status_str in ("completed", "done"):
                status = ExperimentStatus.DONE
            elif status_str == "failed":
                status = ExperimentStatus.FAILED
            else:
                status = ExperimentStatus.RUNNING

        # Parse services from dict (can be list or dict)
        services_data = d.get("services", {})
        if isinstance(services_data, list):
            services = {
                s.get("service_id", ""): MockService.from_full_state_dict(s)
                for s in services_data
            }
        else:
            services = {
                k: MockService.from_full_state_dict(v) for k, v in services_data.items()
            }

        # Parse job_infos (included in RPC responses, not in status.json)
        job_infos_data = d.get("job_infos", {})
        job_infos = {
            job_id: ExperimentJobInformation.from_dict(info)
            if isinstance(info, dict)
            else info
            for job_id, info in job_infos_data.items()
        } or None

        # Parse job_states from status.json and compute counters
        job_states = cls.parse_job_states(d.get("job_states", {}))
        if job_states:
            finished_jobs, failed_jobs = cls._count_job_states(job_states)
        else:
            # Backward compat: old status.json without job_states
            finished_jobs = d.get("finished_jobs", 0)
            failed_jobs = d.get("failed_jobs", 0)

        exp = cls(
            workdir=workdir,
            run_id=run_id,
            status=status,
            events_count=d.get("events_count", 0),
            hostname=d.get("hostname"),
            started_at=deserialize_to_datetime(d.get("started_at")),
            ended_at=deserialize_to_datetime(d.get("ended_at")),
            job_infos=job_infos,
            services=services,
            dependencies=d.get("dependencies", {}),
            finished_jobs=finished_jobs,
            failed_jobs=failed_jobs,
            run_tags=set(d.get("run_tags", [])),
            experiment_tags=d.get("experiment_tags", []),
            carbon_impact=CarbonImpactData.from_dict(d.get("carbon_impact")),
            total_jobs=d.get("total_jobs", 0),
            job_states=job_states,
        )

        # Parse actions from status.json
        actions_data = d.get("actions", {})
        for action_id, action_dict in actions_data.items():
            exp._actions[action_id] = BaseAction.from_dict(action_dict)

        if "runs_count" in d:
            exp._runs_count = d["runs_count"]

        return exp

    @staticmethod
    def parse_job_states(raw: dict[str, str]) -> dict[str, JobState]:
        """Parse the job states of a state dictionary (``job_states``)"""
        job_states = {}
        for job_id, state_str in raw.items():
            if state_str.startswith("error:"):
                reason_name = state_str[6:]
                try:
                    job_states[job_id] = JobStateError(JobFailureStatus[reason_name])
                except KeyError:
                    job_states[job_id] = JobStateError()
            else:
                job_states[job_id] = STATE_NAME_TO_JOBSTATE.get(
                    state_str, JobState.UNSCHEDULED
                )
        return job_states

    @staticmethod
    def _count_job_states(job_states: dict[str, JobState]) -> tuple[int, int]:
        """The numbers of finished and failed jobs"""
        finished = sum(1 for s in job_states.values() if s == JobState.DONE)
        failed = sum(1 for s in job_states.values() if s.is_error())
        return finished, failed

    def set_job_states(self, job_states: dict[str, JobState]) -> None:
        """Replace the tracked job states (and the counters derived from them)"""
        with self._lock:
            self._job_states = job_states
            self._finished_jobs, self._failed_jobs = self._count_job_states(job_states)

    def _count_new_job(self, job_id: str) -> None:
        """Count a job that was not known yet in the total

        Only needed when the total is given (``_total_jobs``, e.g. by a remote
        server): otherwise, it is derived from the known jobs.
        """
        if (
            self._total_jobs > 0
            and job_id not in self._job_states
            and job_id not in self._job_infos
        ):
            self._total_jobs += 1

    def _update_job_state(
        self, job_id: str, job_state: JobState, merge_mode: bool
    ) -> None:
        """Update _job_states and counters for a job state change"""
        if merge_mode and job_id in self._job_states:
            return

        if not merge_mode:
            self._count_new_job(job_id)
        previous_state = self._job_states.get(job_id)
        self._job_states[job_id] = job_state

        if not merge_mode and previous_state != job_state:
            if previous_state is not None:
                if previous_state == JobState.DONE:
                    self._finished_jobs = max(0, self._finished_jobs - 1)
                elif previous_state.is_error():
                    self._failed_jobs = max(0, self._failed_jobs - 1)

            if job_state == JobState.DONE:
                self._finished_jobs += 1
            elif job_state.is_error():
                self._failed_jobs += 1

    def settle_job_state(self, job: BaseJob) -> bool:
        """Take the final state of a job execution as its state in the run

        The run state of a job is written by the scheduler; when the
        scheduler is gone (killed run), a job still running then ends without
        the run knowing it. A final execution state reached after the run
        submitted the job is the state the run would have recorded (a live
        run records it soon anyway); one of a previous execution is ignored.

        Returns whether the run state changed.
        """
        with self._lock:
            run_state = self._job_states.get(job.identifier)
            if run_state is None or run_state.finished() or not job.state.finished():
                return False
            if StateProvider._is_previous_result(job, self, run_state):
                return False
            self._update_job_state(job.identifier, job.state, merge_mode=False)
            return True

    def apply_event(self, event: "EventBase", merge_mode: bool = False) -> None:
        """Apply an event to update experiment state

        Args:
            event: Event to apply
            merge_mode: If True, don't overwrite fields that are already set
                       (except for timestamps which should use the latest value)
        """
        with self._lock:
            self._apply_event(event, merge_mode)

    def _apply_event(self, event: "EventBase", merge_mode: bool) -> None:
        """Apply an event (``_lock`` held)"""
        from experimaestro.scheduler.state_status import (
            ActionAddedEvent,
            ExperimentJobStateEvent,
            JobSubmittedEvent,
            ServiceAddedEvent,
            ServiceStateChangedEvent,
            RunCompletedEvent,
        )

        # Ignore events that belong to a different run of the same experiment.
        # Experiment event files are flat (one stream per experiment id, shared
        # across all runs), so without this guard a previous run's jobs would
        # leak into the current run's view (e.g. an old failed job reappearing
        # after the experiment is relaunched with a different task set).
        event_run_id = getattr(event, "run_id", "") or ""
        if event_run_id and self.run_id and event_run_id != self.run_id:
            return

        if isinstance(event, JobSubmittedEvent):
            # Legacy event type — still supported for reading old event files
            if merge_mode and event.job_id in self._job_infos:
                return  # Already exists, skip

            if not merge_mode:
                self._count_new_job(event.job_id)
            self.add_job_info(
                ExperimentJobInformation(
                    job_id=event.job_id,
                    task_id=event.task_id,
                    tags=event.tags or {},
                    timestamp=event.timestamp,
                )
            )
            if event.depends_on:
                self._dependencies[event.job_id] = event.depends_on

        elif isinstance(event, ServiceAddedEvent):
            # In merge mode, only add if not already present
            if merge_mode and event.service_id in self._services:
                return  # Already exists, skip

            self._services[event.service_id] = MockService(
                service_id=event.service_id,
                description_text=event.description,
                state_dict_data=event.state_dict,
                service_class=event.service_class,
                experiment_id=self.experiment_id,
                run_id=self.run_id,
                subservices=event.subservices,
            )

        elif isinstance(event, ServiceStateChangedEvent):
            # Update service state when it changes
            if event.service_id in self._services:
                self._services[event.service_id]._state_name = event.state

        elif isinstance(event, ActionAddedEvent):
            if not (merge_mode and event.action_id in self._actions):
                self._actions[event.action_id] = BaseAction(
                    action_id=event.action_id,
                    description=event.description,
                    action_class=event.action_class,
                )

        elif isinstance(event, ExperimentJobStateEvent):
            # Track scheduler lifecycle state from the scheduler
            job_state = STATE_NAME_TO_JOBSTATE.get(
                event.scheduler_state, JobState.UNSCHEDULED
            )
            if event.failure_reason:
                try:
                    job_state = JobStateError(JobFailureStatus[event.failure_reason])
                except (KeyError, ValueError):
                    pass
            self._update_job_state(event.job_id, job_state, merge_mode)

            # Populate job info from ExperimentJobStateEvent (supersedes
            # JobSubmittedEvent): always on submission (even without tags/deps)
            # or whenever tags/depends are present
            if (
                event.scheduler_state == "submitted" or event.tags or event.depends_on
            ) and event.task_id:
                if not (merge_mode and event.job_id in self._job_infos):
                    self.add_job_info(
                        ExperimentJobInformation(
                            job_id=event.job_id,
                            task_id=event.task_id,
                            tags=(
                                {t.key: t.value for t in event.tags}
                                if event.tags
                                else {}
                            ),
                            timestamp=event.timestamp,
                        )
                    )
                    if event.depends_on:
                        self._dependencies[event.job_id] = event.depends_on

        elif isinstance(event, RunCompletedEvent):
            # Map status string to ExperimentStatus
            new_status = None
            if event.status in ("completed", "done"):
                new_status = ExperimentStatus.DONE
            elif event.status == "failed":
                new_status = ExperimentStatus.FAILED
            else:
                new_status = ExperimentStatus.RUNNING

            # In merge mode, only update if current status is less final
            if merge_mode:
                # Don't overwrite DONE or FAILED status with RUNNING
                if self._status in (ExperimentStatus.DONE, ExperimentStatus.FAILED):
                    if new_status == ExperimentStatus.RUNNING:
                        return  # Keep the more final status

            self._status = new_status

            # For timestamps, always use the latest (even in merge mode)
            ended_at = deserialize_to_datetime(event.ended_at)
            if ended_at is not None and (
                self._ended_at is None or ended_at > self._ended_at
            ):
                self._ended_at = ended_at


class MockService(BaseService):
    """Mock service object for offline/monitor mode.

    This class provides a service-like interface for services loaded from
    persistent storage. It mimics the Service class interface sufficiently
    for display in the TUI ServicesList widget.

    Live service recreation happens lazily via to_service() when needed.
    Subclasses (e.g., SSHMockService) can override to_service() for
    specialized behavior like path translation and sync management.
    """

    def __init__(
        self,
        service_id: str,
        description_text: str,
        state_dict_data: dict,
        service_class: str | None = None,
        experiment_id: str | None = None,
        run_id: str | None = None,
        url: str | None = None,
        state: str | None = None,
        subservices: list[dict] | None = None,
    ):
        self.id = service_id
        self._description = description_text
        # Default to STOPPED state (services start stopped)
        self._state_name = state or "STOPPED"
        self._state_dict_data = state_dict_data
        self._service_class = service_class
        self._experiment_id = experiment_id or ""
        self._run_id = run_id or ""
        self._url = url
        self._live_service: "BaseService" | None = None  # Cached live service
        self._error: str | None = None  # Error message if start failed
        # Stored sub-services (Service.subservices_state), None if unknown
        self._subservices_data = subservices
        self._subservices: list[BaseService] | None = None

    @property
    def started_locally(self) -> bool:
        """Whether this process started the service (its live service is
        starting, running or stopping), rather than only read its state"""
        from experimaestro.scheduler.event_filter import STARTED_SERVICE_STATES

        return (
            self._live_service is not None
            and self._live_service.state.name in STARTED_SERVICE_STATES
        )

    @property
    def experiment_id(self) -> str:
        """Return the experiment ID this service belongs to"""
        return self._experiment_id

    @property
    def run_id(self) -> str:
        """Return the run ID (timestamp format YYYYMMDD_HHMMSS)"""
        return self._run_id

    @property
    def url(self) -> str | None:
        """Return service URL.

        Delegates to live service if available (URL is set when service is started).
        """
        if self._live_service is not None:
            return getattr(self._live_service, "url", None)
        return self._url

    @property
    def state(self):
        """Return state as a ServiceState-like object with a name attribute

        If a live service has been created via to_service(), delegates to its state.
        """
        # If we have a live service, return its state (keeps in sync when started)
        if self._live_service is not None:
            return self._live_service.state

        from experimaestro.scheduler.services import ServiceState

        # Convert state name to ServiceState enum
        try:
            return ServiceState[self._state_name]
        except KeyError:
            # Return a mock object with name attribute for unknown states
            class MockState:
                def __init__(self, name):
                    self.name = name

            return MockState(self._state_name)

    def description(self) -> str:
        """Return service description"""
        return self._description

    @property
    def log_directory(self) -> Path | None:
        if self._live_service is not None:
            return self._live_service.log_directory
        return None

    @property
    def stdout(self) -> Path | None:
        if self._live_service is not None:
            return self._live_service.stdout
        return None

    @property
    def stderr(self) -> Path | None:
        if self._live_service is not None:
            return self._live_service.stderr
        return None

    @property
    def sync_status(self) -> str | None:
        """Return sync status for display.

        Delegates to live service if available.
        """
        if self._live_service is not None:
            return self._live_service.sync_status
        return None

    @property
    def error(self) -> str | None:
        """Return error message if service failed to start.

        Delegates to live service if available.
        """
        if self._live_service is not None:
            return self._live_service.error
        return self._error

    def set_error(self, error: str | None) -> None:
        """Set error message and update state to ERROR."""
        self._error = error
        if error:
            self._state_name = "ERROR"

    def set_starting(self) -> None:
        """Set state to STARTING and clear any previous error."""
        self._state_name = "STARTING"
        self._error = None

    def state_dict(self) -> dict:
        """Return service state for recreation"""
        return self._state_dict_data

    def full_state_dict(self) -> dict:
        """Get full state as dictionary for JSON serialization.

        Overrides BaseService.full_state_dict() to preserve the original
        service class name instead of using MockService's class name.
        """
        return {
            "service_id": self.id,
            "description": self._description,
            "class": self._service_class,
            "state_dict": self._state_dict_data,
            "experiment_id": self.experiment_id,
            "run_id": self.run_id,
            "state": self.state.name
            if hasattr(self.state, "name")
            else str(self.state),
            "url": self.url,
            "subservices": self._subservices_data,
        }

    @property
    def service_class(self) -> str | None:
        """Return service class name"""
        return self._service_class

    @classmethod
    def from_full_state_dict(cls, d: dict) -> "MockService":
        """Create MockService from full state dictionary

        Args:
            d: Dictionary from full_state_dict()

        Returns:
            MockService instance
        """
        return cls(
            service_id=d["service_id"],
            description_text=d.get("description", ""),
            state_dict_data=d.get("state_dict", {}),
            service_class=d.get("class"),
            experiment_id=d.get("experiment_id"),
            run_id=d.get("run_id"),
            # The stored state and URL (older experimaestro versions) are
            # ignored: the service ran in another process
            subservices=d.get("subservices"),
        )

    def subservices(self) -> list["BaseService"]:
        """Sub-services, listed from the stored data when available so that
        listing services does not import their modules"""
        if self._subservices is None:
            if self._subservices_data is not None:
                self._subservices = [
                    self if d["service_id"] == self.id else MockSubService(self, d)
                    for d in self._subservices_data
                ] or [self]
            else:
                # Stored before sub-services were: recreate the service
                live = self.to_service()
                if live is self:
                    return [self]
                self._subservices = [
                    self if sub is live else sub for sub in live.subservices()
                ]
        return self._subservices

    def to_service(self) -> "BaseService":
        """Try to recreate a live Service instance from this mock.

        Attempts to recreate the service using the stored configuration.
        The result is cached so subsequent calls return the same instance.
        If recreation fails, sets error and returns self.

        Returns:
            A live Service instance or self if recreation is not possible
        """
        # Return cached live service if available
        if self._live_service is not None:
            return self._live_service

        from experimaestro.scheduler.services import Service

        if not self._service_class:
            self.set_error("No service class stored")
            return self

        try:
            self._live_service = Service.from_state_dict(
                self._service_class, self._state_dict_data
            )
            return self._live_service
        except Exception as e:
            self.set_error(str(e))
            return self


class MockSubService(BaseService):
    """A sub-service of a :class:`MockService`, listed from the stored data

    Delegates to the live sub-service once the parent service is recreated
    (when this sub-service, or its parent, is started).
    """

    def __init__(self, parent: MockService, data: dict):
        self.parent = parent
        self.id = data["service_id"]
        self._description = data.get("description", "")
        # Not started (a stored state or URL comes from another process)
        self._state_name = "STOPPED"
        self._url: str | None = None
        self._error: str | None = None

    def _live(self) -> Optional["BaseService"]:
        if self.parent._live_service is None:
            return None
        return self.parent._live_service.get_subservice(self.id)

    @property
    def experiment_id(self) -> str:
        return self.parent.experiment_id

    @property
    def run_id(self) -> str:
        return self.parent.run_id

    @property
    def state(self):
        if (live := self._live()) is not None:
            return live.state
        from experimaestro.scheduler.services import ServiceState

        return ServiceState.__members__.get(self._state_name, ServiceState.STOPPED)

    def description(self) -> str:
        return self._description

    @property
    def url(self) -> str | None:
        if (live := self._live()) is not None:
            return getattr(live, "url", None)
        return self._url

    @property
    def log_directory(self) -> Path | None:
        return live.log_directory if (live := self._live()) is not None else None

    @property
    def stdout(self) -> Path | None:
        return live.stdout if (live := self._live()) is not None else None

    @property
    def stderr(self) -> Path | None:
        return live.stderr if (live := self._live()) is not None else None

    @property
    def sync_status(self) -> str | None:
        return live.sync_status if (live := self._live()) is not None else None

    @property
    def error(self) -> str | None:
        if (live := self._live()) is not None and live.error:
            return live.error
        return self._error

    def set_error(self, error: str | None) -> None:
        self._error = error
        if error:
            self._state_name = "ERROR"

    def set_starting(self) -> None:
        self._state_name = "STARTING"
        self._error = None

    def to_service(self) -> "BaseService":
        """The live sub-service (recreating the parent service)"""
        live = self.parent.to_service()
        if live is self.parent:
            self.set_error(self.parent.error or "Service cannot be recreated")
            return self
        try:
            return live.get_subservice(self.id)
        except (AttributeError, KeyError) as e:
            self.set_error(f"No sub-service {self.id}: {e}")
            return self


__all__ = [
    # Data classes
    "ProcessInfo",
    "CarbonMetricsData",
    "CarbonAggregateData",  # Re-exported from carbon.base
    "CarbonImpactData",  # Re-exported from carbon.base
    # Listener type alias
    "StateListener",
    # ABC
    "StateProvider",
    "OfflineStateProvider",
    # Mock classes
    "MockJob",
    "MockExperiment",
    "MockService",
    "MockSubService",
]
