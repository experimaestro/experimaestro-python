"""The interface of the state providers, in three layers

What the UIs (TUI, web UI, CLI) call on a state provider is declared by one of
these classes, which tells how it works for a remote workspace:

- :class:`RemoteAPI`: answered by the server (the methods declared with
  :func:`~experimaestro.scheduler.remote.remote_method.remote`, and the cached
  queries whose ``_fetch_*`` hook is);
- :class:`ClientSide`: runs where the UI is (listeners, watched experiments,
  connection, local paths, files synchronized from the remote host);
- :class:`Derived`: computed from the two others only.

Each layer derives from the previous ones: the type checker only lets
:class:`Derived` use what they declare (not the state of a provider), and the
tests check that every public method of
:class:`~experimaestro.scheduler.state_provider.StateProvider` is declared by
one of the layers, and that the remote client overrides none but its client
side ones (``tests/test_provider_api.py``). The implementations of the local
providers are in :mod:`~experimaestro.scheduler.state_provider`.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from experimaestro.scheduler.interfaces import (
    TagValue,
    BaseExperiment,
    BaseJob,
    BaseService,
    ExperimentJobInformation,
    ExperimentStatus,
    FailureDetails,
    JobFailureStatus,
    JobState,
)
from experimaestro.scheduler.remote.codec import WorkspacePath
from experimaestro.scheduler.remote.remote_method import remote
from experimaestro.scheduler.state_status import ConnectionState, EventBase
from experimaestro.utils.files import MAX_RANGE, FileEntry, FileRange

if TYPE_CHECKING:
    from experimaestro.carbon.base import CarbonAggregateData
    from experimaestro.core.serialization import ExperimentInfo
    from experimaestro.logs.source import LogSource
    from experimaestro.scheduler.state_status import WarningEvent

#: Listener of the state events
StateListener = Callable[[EventBase], None]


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


class RemoteAPI(ABC):
    """What the server answers for a remote workspace

    The actions are declared here with :func:`remote`; the cached queries
    (``get_X``) are requests through their ``_fetch_X`` hook (see
    :class:`~experimaestro.scheduler.state_provider.OfflineStateProvider`).
    """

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

    @abstractmethod
    def get_experiment(
        self, experiment_id: str, *, refresh: bool = False
    ) -> BaseExperiment | None:
        """Get a specific experiment by ID"""

    @abstractmethod
    def get_experiment_runs(
        self, experiment_id: str, *, refresh: bool = False
    ) -> list[BaseExperiment]:
        """Get all runs for an experiment

        Returns:
            List of BaseExperiment instances (MockExperiment for past runs,
            or live experiment for the current run in Scheduler)
        """

    @abstractmethod
    def get_jobs(
        self,
        experiment_id: str | None = None,
        run_id: str | None = None,
        task_id: str | None = None,
        state: str | None = None,
        tags: dict[str, TagValue] | None = None,
        since: datetime | None = None,
        *,
        refresh: bool = False,
    ) -> list[BaseJob]:
        """Query jobs with optional filters"""

    @abstractmethod
    def get_job(
        self, task_id: str, job_id: str, *, refresh: bool = False
    ) -> BaseJob | None:
        """Get a job directly by task_id and job_id

        Jobs are stored independently in workspace/jobs/task_id/job_id/,
        so they can be retrieved without knowing which experiment they belong to.

        Returns:
            The job if found, None otherwise
        """

    @abstractmethod
    def iter_jobs(
        self,
        experiment_id: str,
        run_id: str | None = None,
        *,
        refresh: bool = False,
    ) -> Iterator[list[BaseJob]]:
        """The jobs of an experiment run (None: the current run), by batches
        as they are read

        The same jobs as ``get_jobs(experiment_id, run_id)``, for the UIs
        showing them as they come: a cached answer comes in one batch; read
        from the workspace (or a remote one), the jobs come by batches while
        they are read.
        """

    @abstractmethod
    def get_all_jobs(
        self,
        state: str | None = None,
        tags: dict[str, TagValue] | None = None,
        since: datetime | None = None,
        *,
        refresh: bool = False,
    ) -> list[BaseJob]:
        """Get all jobs across all experiments"""

    @abstractmethod
    def get_tags_map(
        self,
        experiment_id: str,
        run_id: str | None = None,
        *,
        refresh: bool = False,
    ) -> dict[str, dict[str, TagValue]]:
        """Job identifier -> tags of the jobs of a run (None: current run)"""

    @abstractmethod
    def get_dependencies_map(
        self,
        experiment_id: str,
        run_id: str | None = None,
        *,
        refresh: bool = False,
    ) -> dict[str, list[str]]:
        """Job identifier -> identifiers of the jobs it depends on, for the
        jobs of a run (None: current run)"""

    @abstractmethod
    def get_services(
        self,
        experiment_id: str | None = None,
        run_id: str | None = None,
        *,
        refresh: bool = False,
    ) -> list[BaseService]:
        """Get services for an experiment"""

    @abstractmethod
    def get_run_objects(
        self,
        experiment_id: str,
        run_id: str | None = None,
        *,
        refresh: bool = False,
    ) -> list[dict[str, Any]]:
        """Serialized objects (configurations, tasks, actions) of a run

        These are the records of the run's objects.jsonl, read as they are:
        unlike :meth:`ClientSide.load_xp_info`, the experiment code is not
        imported.

        Raises:
            FileNotFoundError: If the run or its objects.jsonl does not exist
            NotImplementedError: If the provider doesn't support this
        """

    @abstractmethod
    def get_orphan_jobs(self, *, refresh: bool = False) -> list[BaseJob]:
        """Get orphan jobs (jobs not associated with any experiment run)"""

    @abstractmethod
    def get_stray_jobs(self, *, refresh: bool = False) -> list[BaseJob]:
        """Get stray jobs: the running or scheduled jobs that are not in the
        latest run of any experiment (those of former runs are not orphan jobs)

        The jobs of an experiment whose latest run is not closed are left out:
        it may still submit them."""

    @abstractmethod
    def get_carbon_totals(
        self, groups: Mapping[str, Collection[str]]
    ) -> dict[str, "CarbonAggregateData"]:
        """Carbon totals of groups of experiments: all the runs of their jobs,
        a job shared by several experiments of a group being counted once

        Args:
            groups: Group name -> IDs of its experiments.

        Returns:
            Group name -> totals; empty when the provider cannot read the
            carbon records.
        """

    # -------------------------------------------------------------------------
    # Requests
    # -------------------------------------------------------------------------

    @remote(mutates=True)
    @abstractmethod
    def kill_job(self, job: BaseJob, perform: bool = False) -> bool:
        """Kill a running job"""

    @remote(mutates=True)
    @abstractmethod
    def clean_job(self, job: BaseJob, perform: bool = False) -> bool:
        """Clean a finished job"""

    @remote(missing_job=(False, "Job not found"), mutates=True)
    @abstractmethod
    def delete_job_safely(self, job: BaseJob, perform: bool = True) -> tuple[bool, str]:
        """Safely delete a job and its data (only finished or unscheduled
        jobs); does nothing but check unless ``perform``

        Returns:
            Tuple of (success, message)
        """

    @remote(mutates=True)
    @abstractmethod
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

    @remote(missing_job=None)
    @abstractmethod
    def get_process_info(self, job: BaseJob) -> ProcessInfo | None:
        """Process information of a job (None if not available)"""

    @remote(missing_job=None)
    @abstractmethod
    def get_failure_details(self, job: BaseJob) -> FailureDetails | None:
        """Details of the failure of a job (None if it did not fail or nothing
        was recorded), read from its ``.failed`` marker

        Read when the job details are shown, not with the job state.
        """

    @remote
    @abstractmethod
    def read_log(
        self,
        path: WorkspacePath,
        offset: int | None = None,
        before: int | None = None,
        generation: int | None = None,
    ) -> dict[str, Any]:
        """A slice of a log file of the workspace, rendered as a terminal
        would show it (see :func:`~experimaestro.logs.reader.read_log_slice`)

        Remote workspaces render their logs on the server, so that only the
        lines shown cross the network.
        """

    @remote(mutates=True)
    @abstractmethod
    def execute_warning_action(
        self,
        warning_key: str,
        action_key: str,
        experiment_id: str = "",
        run_id: str = "",
    ) -> None:
        """Execute a warning action (an error event is sent if it fails)

        Raises:
            KeyError: If warning_key or action_key not found
        """

    @remote
    @abstractmethod
    def get_unresolved_warnings(self) -> list["WarningEvent"]:
        """The warnings not resolved yet"""

    @remote(mutates=True)
    @abstractmethod
    def cleanup_orphan_partials(self, perform: bool = False) -> list[str]:
        """Clean up orphan partial directories"""

    @remote
    @abstractmethod
    def get_folder_size(self, path: WorkspacePath) -> int:
        """Disk usage of a folder of the workspace, in bytes (0 when it does
        not exist)"""

    @remote
    @abstractmethod
    def list_dir(self, path: WorkspacePath) -> list[FileEntry]:
        """The files of a folder of the workspace, folders first, with their
        type (detected from their content where they are: on the remote host
        for a remote workspace)"""

    @remote
    @abstractmethod
    def read_file_range(
        self, path: WorkspacePath, offset: int = 0, length: int = MAX_RANGE
    ) -> FileRange:
        """Bytes of a file of the workspace (at most
        :data:`~experimaestro.utils.files.MAX_RANGE` at once; the type of the
        file is given when reading from its start)"""


class ClientSide(RemoteAPI):
    """What runs where the UI is (also for a remote workspace)"""

    #: Whether this provider is connected to a live scheduler
    is_live: bool = False

    @abstractmethod
    def watch(self, owner: Any, experiments: set[str] | None) -> None:
        """Declare the experiments whose job events a UI needs

        Experiment-level events (experiment list, runs, warnings) are always
        delivered; job, service and action events are only needed for the
        experiments that are shown. A provider may then stop delivering the
        events of the other experiments — the remote provider asks the
        server not to send them.

        Args:
            owner: The watching UI (one declaration per owner, replaced by
                the next call)
            experiments: Watched experiment IDs, or None for all of them
        """

    @abstractmethod
    def unwatch(self, owner: Any) -> None:
        """Withdraw the declaration of an owner (see :meth:`watch`)"""

    @abstractmethod
    def add_listener(self, listener: StateListener) -> None:
        """Register a listener for state change events"""

    @abstractmethod
    def remove_listener(self, listener: StateListener) -> None:
        """Unregister a listener"""

    @abstractmethod
    def service_state_changed(self, service) -> None:
        """Called when the state of a service changes (the services run
        where the UI is): notifies the listeners"""

    @abstractmethod
    def register_warning_actions(
        self,
        warning_key: str,
        actions: dict[str, Callable[[], None]],
        warning_event: "WarningEvent | None" = None,
    ) -> None:
        """Register action callbacks for a warning

        Args:
            warning_key: Unique identifier for the warning
            actions: Dict mapping action_key to callback function
            warning_event: Optional WarningEvent with full metadata for display
        """

    @abstractmethod
    def close(self) -> None:
        """Close the state provider and release resources"""

    @property
    def read_only(self) -> bool:
        """Whether this provider is read-only"""
        return True

    @property
    def connection_state(self) -> ConnectionState:
        """State of the connection to the source of the state

        Local providers are always connected. A remote one reconnects when its
        connection drops; its changes are notified to the listeners with a
        :class:`~experimaestro.scheduler.state_status.ConnectionStateEvent`.
        """
        return ConnectionState.CONNECTED

    @property
    def is_remote(self) -> bool:
        """Whether this is a remote provider: it supports :meth:`sync_path`
        for on-demand file synchronization"""
        return False

    def translate_path(self, path: Path) -> str:
        """The path to show (and copy) for a local path (e.g. the path on the
        remote host)"""
        return str(path)

    def log_source(self, path: Path) -> "LogSource":
        """Source of a log file (see :mod:`~experimaestro.logs.source`),
        given by its local path (in the local cache for remote workspaces)"""
        from experimaestro.logs.source import LocalLogSource

        return LocalLogSource(path)

    def sync_path(self, path: str, include: list[str] | None = None) -> Path | None:
        """Synchronize a path from the remote host (remote providers only)

        Returns None for local providers or if the synchronization fails.
        """
        return None

    def sync_file(self, path: Path) -> Path | None:
        """Copy a file from the remote host to the local cache (remote
        providers whose transport copies files only), e.g. to send it whole

        Returns None for local providers or if the copy fails.
        """
        return None

    def has_job_params(self, job: BaseJob) -> bool:
        """Whether the parameter definitions of a job may be read (for remote
        workspaces, they are synchronized when read)"""
        if not job or not job.path:
            return False
        if self.is_remote:
            return True
        return (job.path / "params.json").is_file() or (
            job.path / "experimaestro.json"
        ).is_file()

    def get_job_params_file(self, job: BaseJob) -> Path | None:
        """The local path to the parameters of a job (params.json or
        experimaestro.json), synchronized from the remote host when not in
        the local cache"""
        if not job or not job.path:
            return None

        # Local job, or remote job already in the local cache (the parameters
        # of a job never change, so the cached copy does not go stale)
        for filename in ("params.json", "experimaestro.json"):
            candidate = job.path / filename
            if candidate.is_file():
                return candidate

        if self.is_remote:
            local_dir = self.sync_path(
                str(job.path), include=["params.json", "experimaestro.json"]
            )
            if local_dir:
                for filename in ("params.json", "experimaestro.json"):
                    candidate = local_dir / filename
                    if candidate.is_file():
                        return candidate
        return None

    def get_scheduler_log_path(self) -> Path | None:
        """The local path to the experimaestro scheduler log, if available"""
        return None

    def load_xp_info(
        self, experiment_id: str, run_id: str | None = None
    ) -> "ExperimentInfo":
        """Load all serialized objects from a past experiment run (importing
        the experiment code, which is local)

        Raises:
            FileNotFoundError: If objects.jsonl/configs.json doesn't exist
            NotImplementedError: If the provider doesn't support this
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support load_xp_info"
        )

    def get_last_sync_time(self) -> datetime | None:
        """Get the last sync time (for incremental updates)"""
        return None


class Derived(ClientSide):
    """Computed from the requests and the client side only (the same for a
    remote workspace)

    The methods here only use the public methods of the layers above (the
    type checker sees nothing else); a provider may override them with a
    faster implementation of the same answer.
    """

    def get_current_run(
        self, experiment_id: str, *, refresh: bool = False
    ) -> str | None:
        """The current run ID of an experiment"""
        experiment = self.get_experiment(experiment_id, refresh=refresh)
        return experiment.run_id if experiment is not None else None

    def get_experiment_job_info(
        self,
        experiment_id: str,
        run_id: str | None = None,
        *,
        refresh: bool = False,
    ) -> dict[str, ExperimentJobInformation]:
        """Experiment-level job information (submission time, transient) of
        the jobs of a run (None: the current run)"""
        if run_id is None:
            experiment = self.get_experiment(experiment_id, refresh=refresh)
        else:
            runs = self.get_experiment_runs(experiment_id, refresh=refresh)
            experiment = next((run for run in runs if run.run_id == run_id), None)
        # A copy: cached answers are updated in place by the events
        return dict(experiment.job_infos) if experiment is not None else {}

    def get_started_services(self) -> list[BaseService]:
        """The started services (starting, running or stopping), of all the
        experiments — shown by the UIs on every page"""
        from experimaestro.scheduler.event_filter import STARTED_SERVICE_STATES

        return [
            service
            for service in self.get_services()
            if service.state.name in STARTED_SERVICE_STATES
        ]

    def is_experiment_running(self, experiment_id: str) -> bool:
        """Whether the current run of an experiment is still running"""
        experiment = self.get_experiment(experiment_id)
        if experiment is None:
            return False
        try:
            return experiment.status == ExperimentStatus.RUNNING
        except (NotImplementedError, AttributeError):
            return False

    def get_running_jobs(self, experiment_id: str) -> list[BaseJob]:
        """Jobs of an experiment that are currently running"""
        return [
            job
            for job in self.get_jobs(experiment_id)
            if job.state and job.state.running()
        ]

    def get_display_path(self, job: BaseJob) -> str:
        """The path to show (and copy) for a job: the local one, or the one
        on the remote host"""
        return self.translate_path(job.path) if job.path else ""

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

        if exp_state is None or experiment is None:
            return exec_state, None

        if Derived._is_previous_result(job, experiment, exp_state):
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
        info = experiment.job_infos.get(job.identifier)
        if info is None or info.timestamp is None:
            return False
        return job.endtime.timestamp() < info.timestamp
