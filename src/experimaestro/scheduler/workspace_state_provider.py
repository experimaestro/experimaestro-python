"""Filesystem-based state provider implementation

This module provides the concrete implementation of OfflineStateProvider that
uses the filesystem for persistent state storage.

Classes:
- WorkspaceStateProvider: Filesystem-backed state provider (read-only for monitoring)
"""

import json
import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from experimaestro.core.serialization import ExperimentInfo

from experimaestro.locking import LOCK_MODE_INHERIT, register_workspace_lock_mode
from experimaestro.utils.atomic import atomic_write_json
from experimaestro.scheduler.interfaces import (
    BaseExperiment,
    BaseJob,
    BaseService,
    ExperimentJobInformation,
    ExperimentStatus,
    JobFailureStatus,
    JobState,
    JobStateError,
    STATE_NAME_TO_JOBSTATE,
)
from experimaestro.scheduler.state_provider import (
    OfflineStateProvider,
    MockJob,
    MockExperiment,
    ProcessInfo,
    CarbonMetricsData,
)
from experimaestro.scheduler.state_status import (
    event_run_id,
    EventBase,
    JobEventBase,
    JobStateChangedEvent,
    ExperimentEventBase,
    ExperimentUpdatedEvent,
    RunUpdatedEvent,
    ServiceEventBase,
    EventReader,
    WatchedDirectory,
    job_entity_id_extractor,
    experiment_entity_id_extractor,
    task_id_hash,
)

from experimaestro.scheduler.liveness import (
    JobInUseError,
    experiment_is_live,
    is_removal_leftover,
    remove_job_directory,
    run_is_live,
)

logger = logging.getLogger("xpm.workspace_state")


def _mark_aborted(exp: MockExperiment, run_dir: Path) -> None:
    """A run recorded as running whose process is gone is shown as aborted
    (I5: liveness from the experiment lock, not from status.json)"""
    if exp.status == ExperimentStatus.RUNNING and not run_is_live(run_dir):
        exp.status = ExperimentStatus.ABORTED


class WorkspaceStateProvider(OfflineStateProvider):
    """Filesystem-based state provider for monitoring experiments

    This provider reads experiment state from status.json and events JSONL files.
    It is read-only and used by TUI/web monitors to observe running and past experiments.

    Singleton per workspace path - use get_instance() to obtain instances.

    On initialization, this provider performs crash recovery:
    - Consolidates orphaned event files from .events/ into status.json
    - Recovers job state from marker files (.done, .failed, .pid)
    """

    _instances: dict[Path, "WorkspaceStateProvider"] = {}
    _lock = threading.Lock()

    @classmethod
    def get_instance(
        cls,
        workspace_path: Path,
        no_cleanup: bool = False,
    ) -> "WorkspaceStateProvider":
        """Get or create singleton instance for workspace

        Args:
            workspace_path: Path to workspace directory
            no_cleanup: If True, skip automatic cleanup during initialization.
                       Useful when you want to control cleanup explicitly.

        Returns:
            WorkspaceStateProvider instance
        """
        workspace_path = Path(workspace_path).resolve()

        with cls._lock:
            instance = cls._instances.get(workspace_path)
            if instance is None:
                instance = cls(workspace_path, no_cleanup=no_cleanup)
                cls._instances[workspace_path] = instance
            return instance

    def __init__(self, workspace_path: Path, no_cleanup: bool = False):
        """Initialize workspace state provider

        Args:
            workspace_path: Path to workspace directory
            no_cleanup: If True, skip automatic cleanup during initialization
        """
        super().__init__()  # Initializes job/experiment/service caches
        self.workspace_path = Path(workspace_path).resolve()
        self._experiments_dir = self.workspace_path / ".events" / "experiments"

        # Register the lock file permissions of this workspace: monitoring
        # processes never build a Workspace, but still take job locks
        register_workspace_lock_mode(
            self.workspace_path, self._workspace_lock_mode_setting()
        )

        # Event reader (with built-in watching capability)
        self._event_reader: EventReader | None = None
        self._jobs_dir = self.workspace_path / ".events" / "jobs"

        # Cached sets of known experiment IDs: (v2_ids, v1_ids)
        # Avoids repeated iterdir() scans. Invalidated only when experiments
        # are created or deleted.
        self._known_experiment_ids: tuple[set[str], set[str]] | None = None
        self._known_experiment_ids_lock = threading.Lock()

        # Track jobs.jsonl mtime per experiment to avoid re-reading unchanged files
        self._jobs_jsonl_mtime: dict[str, float] = {}

        # Perform crash recovery: consolidate orphaned events (unless disabled)
        if not no_cleanup:
            self._consolidate_orphaned_events()

        # Remove legacy 'current' symlinks from .events/experiments/{id}/current
        # to prevent watchdog from following them into permanent storage
        self._cleanup_legacy_symlinks()

        self._start_watcher()

    def _workspace_lock_mode_setting(self) -> str:
        """Lock mode configured for this workspace in the settings"""
        from experimaestro.settings import get_workspace_by_path

        settings = get_workspace_by_path(self.workspace_path)
        return settings.lock_mode if settings is not None else LOCK_MODE_INHERIT

    def _find_current_symlink(self, experiment_id: str) -> Path | None:
        """Find the 'current' symlink for an experiment.

        Location: experiments/{id}/current
        """
        symlink = self.workspace_path / "experiments" / experiment_id / "current"
        if symlink.is_symlink():
            return symlink
        return None

    def _resolve_experiment_events_count(self, entity_id: str) -> int:
        """Resolve events_count for an experiment from its status.json"""
        symlink = self._find_current_symlink(entity_id)
        if symlink is None:
            return 0
        try:
            run_dir = symlink.resolve()
            status_path = run_dir / "status.json"
            if status_path.exists():
                with status_path.open("r") as f:
                    status = json.load(f)
                return status.get("events_count", 0)
        except (OSError, json.JSONDecodeError):
            pass
        return 0

    def _resolve_job_events_count(self, entity_id: str) -> int:
        """Resolve events_count for a job from its status.json

        entity_id format: "{hash8}:{job_id}"
        """
        parts = entity_id.split(":", 1)
        if len(parts) != 2:
            return 0
        hash8, job_id = parts

        # Find the task directory containing this job_id
        jobs_dir = self.workspace_path / "jobs"
        status_path = None
        if jobs_dir.exists():
            for task_dir in jobs_dir.iterdir():
                candidate = task_dir / job_id / ".experimaestro" / "status.json"
                if candidate.exists():
                    status_path = candidate
                    break

        if status_path is None:
            return 0
        try:
            if status_path.exists():
                with status_path.open("r") as f:
                    status = json.load(f)
                return status.get("events_count", 0)
        except (OSError, json.JSONDecodeError):
            pass
        return 0

    def _start_watcher(self) -> None:
        """Start the event file watcher for experiments and jobs"""
        if self._event_reader is None:
            self._event_reader = EventReader(
                WatchedDirectory(
                    path=self._experiments_dir,
                    glob_pattern="*.jsonl",
                    entity_id_extractor=experiment_entity_id_extractor,
                    events_count_resolver=self._resolve_experiment_events_count,
                    on_created=self._on_experiment_events_created,
                    on_event=self._on_experiment_event,
                    on_deleted=self._on_experiment_events_deleted,
                    on_directory_changed=self._on_experiment_events_dir_changed,
                ),
                WatchedDirectory(
                    path=self._jobs_dir,
                    glob_pattern="*-*-*.jsonl",
                    entity_id_extractor=job_entity_id_extractor,
                    events_count_resolver=self._resolve_job_events_count,
                    on_created=self._on_job_events_created,
                    on_event=self._on_job_event,
                    on_deleted=self._on_job_events_deleted,
                ),
            )
            # Always replay historical events on startup so caches are populated
            self._event_reader.start_watching()

    def _stop_watcher(self) -> None:
        """Stop the event file watcher"""
        if self._event_reader is not None:
            self._event_reader.stop_watching()
            self._event_reader = None

    def _invalidate_known_experiment_ids(self) -> None:
        """Invalidate the cached experiment ID set, forcing a directory re-scan

        The set of experiments changed, so the workspace-wide queries (the
        experiment list, the orphan/stray scans, ...) have to be answered
        again — what is cached per experiment stays valid.
        """
        with self._known_experiment_ids_lock:
            self._known_experiment_ids = None
        self._query_cache.invalidate_global()

    # =========================================================================
    # Crash recovery: Consolidate orphaned events
    # =========================================================================

    def _cleanup_legacy_symlinks(self) -> None:
        """Remove legacy 'current' symlinks and empty experiment event subdirs.

        Legacy symlinks in .events/experiments/{id}/ cause watchdog to follow
        into permanent storage. The 'current' symlink now lives at
        experiments/{id}/current.

        Also removes empty experiment event subdirectories left over from the
        old per-experiment subdirectory layout.
        """
        if not self._experiments_dir.exists():
            return

        for exp_dir in self._experiments_dir.iterdir():
            if not exp_dir.is_dir():
                continue
            legacy_current = exp_dir / "current"
            if legacy_current.is_symlink():
                try:
                    legacy_current.unlink()
                    logger.info("Removed legacy 'current' symlink: %s", legacy_current)
                except OSError as e:
                    logger.warning(
                        "Failed to remove legacy symlink %s: %s",
                        legacy_current,
                        e,
                    )
            # Remove empty experiment event subdirectories (old layout)
            try:
                exp_dir.rmdir()  # Only succeeds if empty
            except OSError:
                pass

    def _consolidate_orphaned_events(self) -> None:
        """Consolidate orphaned event files from crashed experiments/jobs

        This method is called during initialization to recover from crashes.
        It uses the unified cleanup function to detect and handle all cleanup scenarios.

        The unified cleanup function handles:
        1. Orphaned experiment events
        2. Orphaned job events
        3. Stray jobs (running jobs not in latest run)
        4. Orphan jobs (finished jobs not in any run)
        5. Orphan partials

        Auto-fix is enabled, so safe issues (events with events_count) are consolidated
        automatically. Issues requiring user confirmation generate WarningEvents.
        """
        from experimaestro.scheduler.cleanup import perform_workspace_cleanup

        # Use the unified cleanup function (no provider to avoid circular dep)
        warnings, callbacks = perform_workspace_cleanup(
            self.workspace_path, auto_fix=True, provider=None
        )

        # Register warnings and emit events for TUI/listeners to handle
        for warning in warnings:
            # Register callbacks and metadata with state provider
            self.register_warning_actions(
                warning.warning_key, callbacks.get(warning.warning_key, {}), warning
            )

            # Emit warning event for TUI/listeners to handle
            self._notify_state_listeners(warning)
            logger.info(
                "Cleanup warning detected: %s (key: %s)",
                warning.context.get("title", "Unknown"),
                warning.warning_key,
            )

    def perform_cleanup(self, auto_fix: bool = True) -> int:
        """Perform comprehensive workspace cleanup

        This method scans for and fixes various cleanup issues:
        - Orphaned experiment events
        - Orphaned job events
        - Stray jobs (running jobs not in latest run)
        - Orphan jobs (finished jobs not in any run)
        - Orphan partials

        Warnings are emitted as WarningEvent objects to state listeners (TUI).
        Safe issues are auto-fixed if auto_fix=True.

        Args:
            auto_fix: If True, automatically fix safe issues (events with events_count)

        Returns:
            Number of warnings detected
        """
        from experimaestro.scheduler.cleanup import perform_workspace_cleanup

        logger.info("Starting workspace cleanup (auto_fix=%s)", auto_fix)

        # Use the unified cleanup function with this provider instance
        warnings, callbacks = perform_workspace_cleanup(
            self.workspace_path, auto_fix=auto_fix, provider=self
        )

        # Register warnings and emit events for TUI/listeners to handle
        for warning in warnings:
            # Register callbacks and metadata with state provider
            self.register_warning_actions(
                warning.warning_key, callbacks.get(warning.warning_key, {}), warning
            )

            # Emit warning event for TUI/listeners to handle
            self._notify_state_listeners(warning)
            logger.info(
                "Cleanup warning: %s (key: %s)",
                warning.context.get("title", "Unknown"),
                warning.warning_key,
            )

        logger.info("Cleanup completed: %d warning(s) detected", len(warnings))
        return len(warnings)

    def _consolidate_job_events(
        self, task_id: str, job_id: str, event_files: list[Path]
    ) -> None:
        """Consolidate orphaned job event files

        Uses the job's own _cleanup_event_files() method to apply events and cleanup.

        Args:
            task_id: Task identifier
            job_id: Job identifier
            event_files: List of event file paths for this job
        """

        job_path = self.workspace_path / "jobs" / task_id / job_id
        if not job_path.exists():
            # Job directory doesn't exist, just delete orphaned event files
            for event_file in event_files:
                try:
                    event_file.unlink()
                    logger.debug(f"Deleted orphaned event file: {event_file}")
                except OSError:
                    pass
            return

        # Load job from disk
        from experimaestro.scheduler.state_provider import MockJob

        job = MockJob.from_disk(
            job_path=job_path,
            task_id=task_id,
            job_id=job_id,
            workspace_path=self.workspace_path,
        )

        # Check if job has events_count (needs consolidation)
        if job.events_count is None:
            # Already consolidated, just delete event files
            for event_file in event_files:
                try:
                    event_file.unlink()
                    logger.debug(
                        f"Deleted already-consolidated event file: {event_file}"
                    )
                except OSError:
                    pass
            return

        # Use the job's own cleanup method to apply events and delete files
        # This ensures we use the same logic as normal job consolidation
        job._cleanup_event_files()

        # Write updated status.json without events_count
        status_dict = job.state_dict()
        status_dict.pop("events_count", None)

        status_path = job_path / ".experimaestro" / "status.json"
        try:
            atomic_write_json(status_path, status_dict, indent=2)
            logger.debug(
                f"Consolidated and updated status.json for job {task_id}/{job_id}"
            )
        except OSError as e:
            logger.warning(f"Failed to write status.json for {task_id}/{job_id}: {e}")

    def _consolidate_experiment_events(
        self, experiment_id: str, exp_events_dir: Path
    ) -> None:
        """Consolidate orphaned event files for a specific experiment

        If there are event files in .events/experiments/{experiment_id}/ and
        status.json has an events_count field, apply the events to update status.json.

        If events_count is absent from status.json, all events have been processed
        and we just need to cleanup the orphaned event files.

        IMPORTANT: Only consolidate if we can acquire the experiment lock.
        If the lock is held (experiment is running), skip consolidation.

        This method now uses BaseExperiment.finalize_status() for consolidation.

        Args:
            experiment_id: The experiment identifier
            exp_events_dir: Path to .events/experiments/{experiment_id}/
        """
        import filelock

        from experimaestro.locking import create_file_lock

        # Find event files
        event_files = list(exp_events_dir.glob("events-*.jsonl"))
        if not event_files:
            return  # No orphaned events

        # Get current run_id from symlink
        symlink = self._find_current_symlink(experiment_id)
        if symlink is None:
            logger.debug(
                "No 'current' symlink for experiment %s, skipping consolidation",
                experiment_id,
            )
            return

        try:
            run_dir = symlink.resolve()
            run_id = run_dir.name
        except OSError:
            logger.warning(
                "Could not resolve 'current' symlink for experiment %s", experiment_id
            )
            return

        # Check if status.json exists and check for events_count
        status_path = run_dir / "status.json"
        exp_data = None
        events_count = None  # None means "already consolidated"

        if status_path.exists():
            try:
                with status_path.open("r") as f:
                    exp_data = json.load(f)
                # events_count absent means already consolidated
                events_count = exp_data.get("events_count")
            except (json.JSONDecodeError, OSError) as e:
                logger.warning(
                    "Failed to read status.json for %s: %s", experiment_id, e
                )

        # If events_count is None (absent), this might be:
        # 1. Already consolidated - just cleanup
        # 2. Orphaned events that need user confirmation
        # We'll let finalize_status() decide by checking if files exist
        if events_count is None:
            logger.debug(
                "Experiment %s has no events_count, will check for orphaned events",
                experiment_id,
            )

        # Log what we're doing
        if events_count is not None:
            logger.info(
                "Consolidating orphaned events for experiment %s (events_count=%d)",
                experiment_id,
                events_count,
            )
        else:
            logger.info(
                "Checking experiment %s for orphaned events",
                experiment_id,
            )

        # Load or create experiment
        from experimaestro.scheduler.interfaces import ExperimentStatus

        if exp_data:
            exp = MockExperiment.from_state_dict(exp_data, self.workspace_path)
        else:
            exp = MockExperiment(
                workdir=run_dir,
                run_id=run_id,
                status=ExperimentStatus.RUNNING,
            )

        # Try to acquire experiment lock with timeout
        # If locked (experiment is running), skip consolidation
        experiment_base = run_dir.parent
        lock_path = experiment_base / "lock"

        try:
            lock = create_file_lock(lock_path, timeout=0.1)
            lock.acquire()
        except filelock.Timeout:
            # Experiment is locked (running), skip consolidation
            logger.debug(
                "Experiment %s is locked (running), skipping consolidation",
                experiment_id,
            )
            return

        try:
            # If events_count is None, events are already consolidated
            # Just clean up orphaned event files without applying them
            if events_count is None:
                # Events already processed, just delete the orphaned files
                for event_file in event_files:
                    try:
                        event_file.unlink()
                        logger.debug(
                            "Deleted already-consolidated event file: %s", event_file
                        )
                    except OSError as e:
                        logger.warning(
                            "Failed to delete event file %s: %s", event_file, e
                        )
                logger.debug(
                    "Cleaned up %d already-consolidated event files for experiment %s",
                    len(event_files),
                    experiment_id,
                )
                return  # Done, no need to apply events or update status.json

            # Use the experiment's own cleanup method to apply events and archive files
            # This ensures we use the same logic as normal experiment consolidation
            try:
                exp._cleanup_experiment_event_files()
            except Exception as e:
                # Let OrphanedEventsError bubble up
                from experimaestro.locking import OrphanedEventsError

                if isinstance(e, OrphanedEventsError):
                    raise
                logger.warning(
                    "Failed to cleanup experiment event files for %s: %s",
                    experiment_id,
                    e,
                )
                return

            # Write status.json without events_count field
            status_dict = exp.state_dict()
            status_dict.pop("events_count", None)

            try:
                atomic_write_json(status_path, status_dict, indent=2)
                logger.info(
                    "Consolidated experiment %s, status=%s",
                    experiment_id,
                    exp.status.value,
                )
            except OSError as e:
                logger.warning(
                    "Failed to write status.json for experiment %s: %s",
                    experiment_id,
                    e,
                )
        finally:
            # Release the lock
            lock.release()

    def _write_experiment_status(
        self, exp: MockExperiment, status_path: Path, remove_events_count: bool = False
    ) -> None:
        """Write experiment status.json atomically

        Args:
            exp: MockExperiment with current state
            status_path: Path to status.json
            remove_events_count: If True, remove events_count from the output
                (indicates all events have been processed)
        """
        from experimaestro.locking import create_file_lock

        status_path.parent.mkdir(parents=True, exist_ok=True)

        # Use file lock for atomic writes
        lock_path = status_path.parent / f".{status_path.name}.lock"

        state = exp.state_dict()
        if remove_events_count:
            state.pop("events_count", None)

        with create_file_lock(lock_path):
            atomic_write_json(status_path, state, indent=2)

    def _cleanup_event_files(self, events_dir: Path, event_files: list[Path]) -> None:
        """Remove temporary event files after consolidation

        Args:
            events_dir: Directory containing event files
            event_files: List of event files to remove
        """
        for event_file in event_files:
            try:
                event_file.unlink()
                logger.debug("Removed event file %s", event_file)
            except OSError as e:
                logger.warning("Failed to remove event file %s: %s", event_file, e)

        # Remove empty events directory
        try:
            # Only remove if empty (may still have 'current' symlink)
            remaining = list(events_dir.iterdir())
            if not remaining or (
                len(remaining) == 1 and remaining[0].name == "current"
            ):
                # Remove symlink if present
                current = events_dir / "current"
                if current.is_symlink():
                    current.unlink()
                events_dir.rmdir()
                logger.debug("Removed empty events directory %s", events_dir)
        except OSError:
            pass  # Directory not empty or other error

    def _archive_event_files(
        self, temp_dir: Path, perm_dir: Path, event_files: list[Path]
    ) -> None:
        """Archive event files to permanent storage and clean up temp files

        Args:
            temp_dir: Temporary events directory (.events/experiments/{id}/)
            perm_dir: Permanent events directory (run_dir/events/)
            event_files: List of temporary event files
        """
        import shutil

        perm_dir.mkdir(parents=True, exist_ok=True)

        for temp_file in event_files:
            # Convert filename: events-N.jsonl -> event-N.jsonl
            perm_name = temp_file.name.replace("events-", "event-")
            perm_path = perm_dir / perm_name

            if perm_path.exists():
                # Already archived (hardlink case) - just remove temp
                try:
                    temp_file.unlink()
                except OSError:
                    pass
            else:
                # Move to permanent storage
                try:
                    shutil.move(str(temp_file), str(perm_path))
                    logger.debug("Archived %s -> %s", temp_file, perm_path)
                except OSError as e:
                    logger.warning("Failed to archive %s: %s", temp_file, e)

        # Clean up empty temp directory
        self._cleanup_event_files(temp_dir, [])

    # =========================================================================
    # Experiment event callbacks
    # =========================================================================

    def _on_experiment_events_created(self, experiment_id: str, events: list) -> bool:
        """Called when a new experiment is discovered. Pre-load into cache
        and apply historical events in bulk."""
        logger.debug(
            "Discovered experiment: %s (%d events)", experiment_id, len(events)
        )
        self._invalidate_known_experiment_ids()
        self._clear_experiment_cache(experiment_id)

        # Get current run and pre-load experiment into cache
        run_id = self.get_current_run(experiment_id)
        if run_id is not None:
            run_dir = self.workspace_path / "experiments" / experiment_id / run_id
            if run_dir.exists():
                # Through the cache (under its lock): a query answered in the
                # meantime has cached the experiment, which must remain the
                # one the events update
                exp = self._get_or_load_experiment(
                    experiment_id, run_id, run_dir=run_dir
                )
                if events:
                    exp.apply_events(events)
                    # A concurrent query between _get_or_load_experiment and
                    # apply_events may have cached pre-event service lists
                    for event in events:
                        if isinstance(event, ServiceEventBase):
                            self._update_cached_queries(event)
                    # (the events give back the run states of the jobs
                    # settled when loading it)
                    self._check_aborted(exp, run_dir)

        # Forward events to listeners and emit summary notification
        if events:
            for event in events:
                self._notify_state_listeners(event)
        self._notify_state_listeners(
            ExperimentUpdatedEvent(experiment_id=experiment_id)
        )

        return True  # Follow all experiments

    def _on_experiment_event(self, experiment_id: str, event: EventBase) -> None:
        """Handle experiment event

        Experiment events include ExperimentEventBase (experiment-level events
        like ExperimentJobStateEvent) and other events (services, etc.).
        """
        logger.debug("Received experiment event for %s: %s", experiment_id, event)

        # Update experiment status cache for all experiment events
        if isinstance(event, (ExperimentEventBase, JobEventBase)):
            self._handle_experiment_event(experiment_id, event)

        # Forward to listeners
        self._notify_state_listeners(event)

    def _on_experiment_events_deleted(self, experiment_id: str) -> None:
        """Handle experiment event files deletion (experiment finalized).

        Clears experiment cache (forces reload from consolidated status.json).
        """
        self._reload_experiment(experiment_id)

    def _on_experiment_events_dir_changed(self) -> None:
        """Experiment event files were created or deleted

        When polling, a run whose event file is created and deleted between
        two polls (e.g. a relaunch whose jobs are all done) gives no other
        notice: checks the current run of the experiments in cache, and looks
        for new experiments.
        """
        with self._cache_lock:
            cached = {experiment_id for experiment_id, _ in self._experiment_cache}
        changed = {
            experiment_id
            for experiment_id in cached
            if self._fetch_current_run(experiment_id)
            != self.get_current_run(experiment_id)
        }

        with self._known_experiment_ids_lock:
            known = self._known_experiment_ids
        if known is not None:
            try:
                names = {
                    path.name
                    for path in (self.workspace_path / "experiments").iterdir()
                    if path.is_dir()
                }
            except OSError:
                names = set()
            changed |= names - known[0]

        for experiment_id in changed:
            logger.debug("New run of %s found (missed events)", experiment_id)
            self._reload_experiment(experiment_id)

    def _reload_experiment(self, experiment_id: str) -> None:
        """Drops what is cached about an experiment, and notifies listeners"""
        self._invalidate_known_experiment_ids()
        self._clear_experiment_cache(experiment_id)
        run_id = self.get_current_run(experiment_id) or ""
        self._notify_state_listeners(
            ExperimentUpdatedEvent(experiment_id=experiment_id)
        )
        self._notify_state_listeners(
            RunUpdatedEvent(experiment_id=experiment_id, run_id=run_id)
        )

    # =========================================================================
    # Job event callbacks
    # =========================================================================

    def _on_job_events_created(self, entity_id: str, events: list) -> bool:
        """Called when a new job is discovered. Apply historical events in bulk.

        Args:
            entity_id: Job entity ID in format "{task_id}:{job_id}"
            events: Historical events collected during catch-up
        """
        from experimaestro.scheduler.state_status import JobEventBase

        task_id, job_id = BaseJob.parse_full_id(entity_id)
        logger.debug(
            "Discovered job: %s (task: %s, %d events)",
            job_id,
            task_id,
            len(events),
        )

        if events:
            cache_key = entity_id
            with self._cache_lock:
                job = self._job_cache.get(cache_key)
                if job is None:
                    # Try to get task_id from events
                    ev_task_id = task_id
                    for ev in events:
                        if isinstance(ev, JobEventBase) and ev.task_id:
                            ev_task_id = ev.task_id
                            break

                    if ev_task_id:
                        job_path = self.workspace_path / "jobs" / ev_task_id / job_id
                        if job_path.exists():
                            job = self._mock_job_from_disk(job_path, ev_task_id, job_id)
                        else:
                            job = MockJob(
                                identifier=job_id,
                                task_id=ev_task_id,
                                path=job_path,
                                state="unscheduled",
                                starttime=None,
                                endtime=None,
                                progress=[],
                                updated_at="",
                            )
                    else:
                        job = MockJob(
                            identifier=job_id,
                            task_id="",
                            path=None,
                            state="unscheduled",
                            starttime=None,
                            endtime=None,
                            progress=[],
                            updated_at="",
                        )
                    self._job_cache[cache_key] = job

                job.apply_events(events)

            logger.debug(
                "Job %s after on_created: state=%s, progress=%s, "
                "starttime=%s, carbon=%.4f kg CO2",
                entity_id,
                job.state,
                job.progress,
                job.starttime,
                getattr(job.carbon_metrics, "co2_kg", 0.0)
                if job.carbon_metrics
                else 0.0,
            )

            # Forward events to listeners
            for event in events:
                self._notify_state_listeners(event)

        return True  # Follow all jobs

    def _on_job_event(self, entity_id: str, event: EventBase) -> None:
        """Handle job event

        Args:
            entity_id: Job entity ID in format "{hash8}:{job_id}"
            event: The job event
        """
        cache_key = entity_id  # Already in cache key format
        logger.debug("Received job event for %s: %s", cache_key, event)

        if isinstance(event, JobEventBase):
            with self._cache_lock:
                job = self._job_cache.get(cache_key)

                if job is None:
                    # Job not in cache - use event.task_id for filesystem path
                    task_id = event.task_id
                    job_id = event.job_id

                    if task_id:
                        job_path = self.workspace_path / "jobs" / task_id / job_id
                        if job_path.exists():
                            job = self._mock_job_from_disk(job_path, task_id, job_id)
                        else:
                            job = MockJob(
                                identifier=job_id,
                                task_id=task_id,
                                path=job_path,
                                state="unscheduled",
                                starttime=None,
                                endtime=None,
                                progress=[],
                                updated_at="",
                            )
                    else:
                        # No task_id available - create minimal job
                        _, job_id = entity_id.split(":", 1)
                        job = MockJob(
                            identifier=job_id,
                            task_id="",
                            path=None,
                            state="unscheduled",
                            starttime=None,
                            endtime=None,
                            progress=[],
                            updated_at="",
                        )
                    self._job_cache[cache_key] = job

                # Apply the event to update job state
                job.apply_event(event)

            self._settle_runs(job)

        # Forward to listeners
        self._notify_state_listeners(event)

    def _on_job_events_deleted(self, entity_id: str) -> None:
        """Handle job event files deletion (consolidation by scheduler).

        When the scheduler consolidates events, it writes the final state
        to status.json and deletes the event files. We reload the job from
        disk so the cache reflects the consolidated state, and notify
        listeners so the TUI refreshes.

        Args:
            entity_id: Job entity ID in format "{hash8}:{job_id}"
        """
        from experimaestro.scheduler.state_status import JobStateChangedEvent

        logger.debug("Job events deleted for %s", entity_id)
        cache_key = entity_id
        with self._cache_lock:
            job = self._job_cache.get(cache_key)
            if job is None:
                logger.debug(
                    "Job %s not in cache (keys: %s)",
                    cache_key,
                    list(self._job_cache.keys())[:5],
                )
                return
            if job.path is None or not job.path.exists():
                logger.debug("Job %s path missing: %s", cache_key, job.path)
                return

            old_state = job.state
            job.load_from_disk()
            logger.debug("Job %s reloaded: %s -> %s", cache_key, old_state, job.state)
        self._settle_runs(job)
        # Notify listeners if state changed so TUI refreshes
        if job.state != old_state:
            self._notify_state_listeners(
                JobStateChangedEvent(
                    job_id=job.identifier,
                    task_id=job.task_id,
                    state=job.state.name,
                )
            )

    @property
    def read_only(self) -> bool:
        """This provider is always read-only"""
        return True

    @property
    def is_remote(self) -> bool:
        """This is a local provider"""
        return False

    # =========================================================================
    # Status cache methods
    # =========================================================================

    def _get_cached_v2_experiment(self, experiment_id: str) -> MockExperiment | None:
        """Try to get a v2 experiment from cache without triggering re-reads.

        Used by get_experiments() for listing, where we don't need to
        refresh jobs.jsonl for cached experiments.
        """
        current_run_id = self.get_current_run(experiment_id)
        if current_run_id is None:
            return None
        return self._get_cached_experiment(experiment_id, current_run_id)

    def _get_or_load_experiment(
        self, experiment_id: str, run_id: str, run_dir: Path
    ) -> MockExperiment:
        """Get experiment from cache or load from disk

        For active experiments (with event files), the cache is maintained by
        the EventReader callbacks (on_created and on_event).

        For non-active experiments (no event files), loads from disk directly.

        Args:
            experiment_id: Experiment identifier
            run_id: Run identifier
            run_dir: Path to run directory

        Returns:
            MockExperiment with current state
        """
        return super()._get_or_load_experiment(experiment_id, run_id, run_dir=run_dir)

    def _create_experiment(
        self, experiment_id: str, run_id: str, *, run_dir: Path
    ) -> MockExperiment:
        """Create an experiment by loading from disk or creating minimal instance.

        After loading from status.json, any pending event files are applied
        to bring the cache up to date.
        """
        exp = MockExperiment.from_disk(run_dir, self.workspace_path)
        if exp is None:
            exp = MockExperiment(
                workdir=run_dir,
                run_id=run_id,
            )
        self._apply_pending_experiment_events(exp, experiment_id)
        self._check_aborted(exp, run_dir)
        return exp

    def _check_aborted(self, exp: MockExperiment, run_dir: Path) -> None:
        """Marks a run whose process is gone as aborted (see
        :func:`_mark_aborted`), and settles the jobs that ran when it stopped:
        nothing records their end in the run"""
        _mark_aborted(exp, run_dir)
        if exp.status != ExperimentStatus.ABORTED:
            return
        job_infos = exp.job_infos
        for job_id, run_state in exp.job_states.items():
            info = job_infos.get(job_id)
            if info is not None and not run_state.finished():
                exp.settle_job_state(self._get_or_load_job(job_id, info.task_id))

    def _settle_runs(self, job: MockJob) -> None:
        """Take the final state of a job as its state in the cached runs (see
        :meth:`MockExperiment.settle_job_state`)"""
        if not job.state.finished():
            return
        with self._cache_lock:
            experiments = list(self._experiment_cache.values())
        for exp in experiments:
            if exp.settle_job_state(job):
                self._notify_state_listeners(
                    ExperimentUpdatedEvent(experiment_id=exp.experiment_id)
                )

    def _on_cached_experiment_found(
        self, exp: MockExperiment, *, run_dir: Path
    ) -> None:
        """Reload job_infos from disk if experiment has active events.

        When an experiment is relaunched, the cache may have been populated
        before all jobs were submitted. Reloading jobs.jsonl picks up new
        submissions that weren't captured by event processing.

        Tracks file mtime to skip re-reading unchanged files.
        """
        if self._has_event_files(exp.experiment_id):
            jobs_jsonl_path = run_dir / "jobs.jsonl"
            if jobs_jsonl_path.exists():
                try:
                    current_mtime = jobs_jsonl_path.stat().st_mtime
                except OSError:
                    return

                # Skip if file hasn't changed since last read
                last_mtime = self._jobs_jsonl_mtime.get(exp.experiment_id)
                if last_mtime is not None and current_mtime == last_mtime:
                    return

                try:
                    new_infos: dict[str, "ExperimentJobInformation"] = {}
                    with jobs_jsonl_path.open("r") as f:
                        for line in f:
                            line = line.strip()
                            if not line:
                                continue
                            record = json.loads(line)
                            job_info = ExperimentJobInformation.from_dict(record)
                            new_infos[job_info.job_id] = job_info
                    # Merge: add new jobs, keep existing state
                    for info in new_infos.values():
                        exp.add_job_info(info, replace=False)
                    self._jobs_jsonl_mtime[exp.experiment_id] = current_mtime
                except (OSError, json.JSONDecodeError):
                    pass

    def _apply_pending_experiment_events(
        self, exp: MockExperiment, experiment_id: str
    ) -> None:
        """Apply pending event files to a freshly loaded experiment.

        Reads events_count from the experiment.  Event files with a number
        >= events_count contain events not yet consolidated and are applied
        in order.
        """
        from experimaestro.scheduler.state_status import EventBase

        # events_count == 0 with no event files means fully consolidated.
        # events_count > 0 or event files present means pending events exist.
        events_count = exp.events_count

        # Collect event files from flat format and old subdir format
        event_files: list[tuple[int, Path]] = []

        # Flat format: {experiment_id}-{count}.jsonl
        for ef in self._experiments_dir.glob(f"{experiment_id}-*.jsonl"):
            try:
                num = int(ef.stem.rsplit("-", 1)[1])
                event_files.append((num, ef))
            except (ValueError, IndexError):
                continue

        # Old subdir format: {experiment_id}/events-{count}.jsonl
        exp_events_dir = self._experiments_dir / experiment_id
        if exp_events_dir.is_dir():
            for ef in exp_events_dir.glob("events-*.jsonl"):
                try:
                    num = int(ef.stem.rsplit("-", 1)[1])
                    event_files.append((num, ef))
                except (ValueError, IndexError):
                    continue

        if not event_files:
            return

        # Sort by count and process
        event_files.sort(key=lambda t: t[0])

        for num, event_file in event_files:
            if num < events_count:
                continue

            try:
                with event_file.open() as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            event = EventBase.from_dict(json.loads(line))
                            exp.apply_event(event)
                        except (json.JSONDecodeError, Exception):
                            pass
            except OSError:
                pass

    def _has_event_files(self, experiment_id: str) -> bool:
        """Check if experiment has any event files (is active)"""
        # Flat format: {experiment_id}-*.jsonl
        if any(self._experiments_dir.glob(f"{experiment_id}-*.jsonl")):
            return True
        # Old subdir format: {experiment_id}/events-*.jsonl
        exp_events_dir = self._experiments_dir / experiment_id
        return exp_events_dir.is_dir() and any(exp_events_dir.glob("events-*.jsonl"))

    def _handle_experiment_event(self, experiment_id: str, event: EventBase) -> None:
        """Update cached experiment from an experiment event

        Called by EventReader when experiment events are received.
        For ExperimentJobStateEvent, updates _experiment_status on the cached job.
        The cached answers about the run are updated as well (submitted jobs,
        objects of the new jobs and actions).
        """
        from experimaestro.scheduler.state_status import (
            ExperimentJobStateEvent,
        )

        run_id = self.get_current_run(experiment_id)
        run_of_event = event_run_id(event)
        if run_of_event and run_id and run_of_event != run_id:
            self._clear_experiment_cache(experiment_id)
            self._notify_state_listeners(
                ExperimentUpdatedEvent(experiment_id=experiment_id)
            )
            run_id = self.get_current_run(experiment_id)

        if run_id is None:
            return

        cache_key = (experiment_id, run_id)

        with self._cache_lock:
            if cache_key in self._experiment_cache:
                self._experiment_cache[cache_key].apply_event(event)

        # Apply ExperimentJobStateEvent to update _experiment_status on cached job
        if isinstance(event, ExperimentJobStateEvent):
            job_id = event.job_id
            task_id = event.task_id
            if task_id and job_id:
                if event.scheduler_state == "submitted":
                    # Cached from disk, so that the job queries get it
                    self._get_or_load_job(job_id, task_id)
                job_cache_key = f"{task_id_hash(task_id)}:{job_id}"
                new_state = STATE_NAME_TO_JOBSTATE.get(event.scheduler_state)
                if new_state is not None:
                    if event.failure_reason:
                        try:
                            new_state = JobStateError(
                                JobFailureStatus[event.failure_reason]
                            )
                        except (KeyError, ValueError):
                            pass
                    reset = None
                    with self._cache_lock:
                        job = self._job_cache.get(job_cache_key)
                        if job is not None:
                            job._experiment_status = new_state
                            if new_state == JobState.SCHEDULED:
                                reset = self._reload_restarted_job(job)
                    if reset is not None:
                        self._notify_state_listeners(reset)

        if isinstance(event, ExperimentEventBase):
            self._update_cached_queries(event)

    @staticmethod
    def _reload_restarted_job(job: MockJob) -> JobStateChangedEvent | None:
        """Reload a finished job that the scheduler starts again

        A job relaunched by a new run (e.g. after it failed) has its markers
        removed and its status rewritten when it is scheduled, but no job
        event says so (those of the previous run were consolidated): the
        cached job would keep its final state, which wins over the scheduler
        state when shown. Returns the state change to notify, if any.
        """
        if job.path is None or not job.state.finished():
            return None
        old_state = job.state
        job.load_from_disk()
        if job.state == old_state:
            return None
        logger.debug("Restarted job %s: %s -> %s", job, old_state, job.state)
        return JobStateChangedEvent(
            job_id=job.identifier, task_id=job.task_id, state=job.state.name
        )

    def _load_carbon_metrics_for_job(self, job_id: str) -> CarbonMetricsData | None:
        """Load carbon metrics from carbon storage for a job.

        Args:
            job_id: Job identifier

        Returns:
            CarbonMetricsData or None if not available
        """
        try:
            from experimaestro.carbon.storage import CarbonStorage

            storage = CarbonStorage(self.workspace_path)
            record = storage.get_latest_job_record(job_id)
            if record:
                return CarbonMetricsData(
                    co2_kg=record.co2_kg,
                    energy_kwh=record.energy_kwh,
                    cpu_power_w=record.cpu_power_w,
                    gpu_power_w=record.gpu_power_w,
                    ram_power_w=record.ram_power_w,
                    duration_s=record.duration_s,
                    region=record.region,
                    is_final=True,  # Data from storage is always final
                )
        except Exception as e:
            logger.debug("Failed to load carbon metrics for job %s: %s", job_id, e)
        return None

    def _get_or_load_job(self, job_id: str, task_id: str) -> MockJob:
        """Get job from cache or load from disk and cache it.

        This ensures that job events (progress, state changes) can be applied
        to cached jobs, keeping them up to date between get_jobs() calls.

        Args:
            job_id: Job identifier
            task_id: Task identifier (for job path)

        Returns:
            MockJob from cache or freshly loaded from disk
        """
        cache_key = f"{task_id_hash(task_id)}:{job_id}"
        return super()._get_or_load_job(cache_key, job_id=job_id, task_id=task_id)

    def _create_job(
        self,
        full_id: str,
        *,
        job_id: str,
        task_id: str,
    ) -> MockJob:
        """Create a job by loading from disk or creating minimal instance.

        After loading from status.json, any pending event files (events with
        file number >= events_count) are applied to bring the cache up to date.
        """
        job_path = self.workspace_path / "jobs" / task_id / job_id
        if job_path.exists():
            # _mock_job_from_disk handles carbon metrics loading
            job = self._mock_job_from_disk(job_path, task_id, job_id)
            self._apply_pending_job_events(job, task_id, job_id)
            return job

        # Job directory doesn't exist - create minimal MockJob
        return MockJob(
            identifier=job_id,
            task_id=task_id,
            path=job_path,
            state="unscheduled",
            starttime=None,
            endtime=None,
            progress=[],
            updated_at="",
            carbon_metrics=self._load_carbon_metrics_for_job(job_id),
        )

    def _apply_pending_job_events(
        self, job: MockJob, task_id: str, job_id: str
    ) -> None:
        """Apply pending event files to a freshly loaded job.

        Reads events_count from the job's status.json.  Event files with a
        number >= events_count contain events not yet consolidated and are
        applied to the job in order.
        """
        from experimaestro.scheduler.state_status import EventBase, task_id_hash

        if not self._jobs_dir.exists():
            return

        # Determine events_count from status.json
        # When events_count is absent, events are fully consolidated — nothing to do.
        # When events_count is present (even 0), files numbered >= events_count
        # contain pending events.
        status_path = job.path / ".experimaestro" / "status.json"
        events_count: int | None = None
        if status_path.exists():
            try:
                with status_path.open() as f:
                    status = json.load(f)
                events_count = status.get("events_count")
            except (OSError, json.JSONDecodeError):
                pass
        if events_count is None:
            return

        # Find pending event files (new flat format + old nested format)
        h = task_id_hash(task_id)
        new_prefix = f"{h}-{job_id}-"
        old_prefix = f"event-{job_id}-"

        event_files: list[Path] = []

        # New flat format
        event_files.extend(
            f
            for f in self._jobs_dir.iterdir()
            if f.name.startswith(new_prefix)
            and f.name.endswith(".jsonl")
            and f.is_file()
        )

        # Old nested format
        old_dir = self._jobs_dir / task_id
        if old_dir.exists():
            event_files.extend(
                f
                for f in old_dir.iterdir()
                if f.name.startswith(old_prefix) and f.name.endswith(".jsonl")
            )

        event_files.sort(key=lambda p: p.name)

        for event_file in event_files:
            try:
                num = int(event_file.stem.rsplit("-", 1)[1])
            except (ValueError, IndexError):
                continue
            if num < events_count:
                continue

            try:
                with event_file.open() as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            event = EventBase.from_dict(json.loads(line))
                            job.apply_event(event)
                        except (json.JSONDecodeError, Exception):
                            pass
            except OSError:
                pass

    # =========================================================================
    # Experiment methods
    # =========================================================================

    def _get_known_experiment_ids(self) -> tuple[set[str], set[str]]:
        """Return (v2_ids, v1_ids) using a cached directory listing.

        The cache is invalidated only when experiments are created or deleted,
        avoiding repeated iterdir() scans on every get_experiments() call.
        """
        with self._known_experiment_ids_lock:
            if self._known_experiment_ids is not None:
                return self._known_experiment_ids

        v2_ids: set[str] = set()
        v1_ids: set[str] = set()

        experiments_base = self.workspace_path / "experiments"
        if experiments_base.exists():
            for exp_dir in experiments_base.iterdir():
                if exp_dir.is_dir():
                    v2_ids.add(exp_dir.name)

        old_xp_dir = self.workspace_path / "xp"
        if old_xp_dir.exists():
            for exp_dir in old_xp_dir.iterdir():
                if exp_dir.is_dir() and exp_dir.name not in v2_ids:
                    v1_ids.add(exp_dir.name)

        result = (v2_ids, v1_ids)
        with self._known_experiment_ids_lock:
            self._known_experiment_ids = result
        return result

    def _fetch_experiments(
        self, since: datetime | None = None, *, refresh: bool = False
    ) -> list[MockExperiment]:
        """Get list of all experiments (v2 and v1 layouts)

        Uses a cached set of experiment IDs to avoid repeated directory scans.
        For listing, uses cached experiments directly (skipping _on_cached_experiment_found
        which re-reads jobs.jsonl). Only does a full load on cache miss.
        """
        v2_ids, v1_ids = self._get_known_experiment_ids()
        experiments = []

        for experiment_id in v2_ids:
            experiment = self._get_cached_v2_experiment(experiment_id)
            if experiment is None:
                # Cache miss — do full load (populates cache)
                experiment = self._load_experiment(experiment_id)
            if experiment is not None:
                if since is not None and experiment.updated_at:
                    try:
                        updated = datetime.fromisoformat(experiment.updated_at)
                        if updated < since:
                            continue
                    except ValueError:
                        pass
                if experiment.runs_count is None:
                    try:
                        exp_dir = self.workspace_path / "experiments" / experiment_id
                        experiment.runs_count = sum(
                            1
                            for p in exp_dir.iterdir()
                            if p.is_dir() and not p.name.startswith(".")
                        )
                    except Exception:
                        pass
                experiments.append(experiment)

        for experiment_id in v1_ids:
            exp_dir = self.workspace_path / "xp" / experiment_id
            experiment = self._load_v1_experiment(experiment_id, exp_dir)
            if experiment is not None:
                if since is not None and experiment.updated_at:
                    try:
                        updated = datetime.fromisoformat(experiment.updated_at)
                        if updated < since:
                            continue
                    except ValueError:
                        pass
                if experiment.runs_count is None:
                    experiment.runs_count = 1
                experiments.append(experiment)

        return experiments

    def _fetch_experiment(
        self, experiment_id: str, *, refresh: bool = False
    ) -> MockExperiment | None:
        """Get a specific experiment by ID (v2 or v1 layout)"""
        # Try v2 layout first
        experiment = self._load_experiment(experiment_id, refresh=refresh)
        if experiment is not None:
            return experiment

        # Try v1 layout
        old_exp_dir = self.workspace_path / "xp" / experiment_id
        if old_exp_dir.exists():
            return self._load_v1_experiment(experiment_id, old_exp_dir)

        return None

    def _load_experiment(
        self, experiment_id: str, *, refresh: bool = False
    ) -> MockExperiment | None:
        """Load experiment from filesystem"""
        exp_dir = self.workspace_path / "experiments" / experiment_id
        if not exp_dir.exists():
            return None

        # Find current run (latest by directory name or from symlink)
        current_run_id = self.get_current_run(experiment_id, refresh=refresh)
        if current_run_id is None:
            # No runs yet, return empty experiment
            return MockExperiment(
                workdir=exp_dir,
                run_id="",
            )

        run_dir = exp_dir / current_run_id
        if not run_dir.exists():
            return None

        # Get experiment from cache or load from disk
        return self._get_or_load_experiment(experiment_id, current_run_id, run_dir)

    def _load_v1_experiment(
        self, experiment_id: str, exp_dir: Path
    ) -> MockExperiment | None:
        """Load experiment from v1 layout (xp/{exp-id}/ with jobs/, jobs.bak/)"""
        from experimaestro.scheduler.interfaces import (
            ExperimentJobInformation,
            ExperimentStatus,
        )

        # Build job_infos from jobs/ and jobs.bak/ directories
        jobs_dir = exp_dir / "jobs"
        jobs_bak_dir = exp_dir / "jobs.bak"

        job_infos: dict[str, ExperimentJobInformation] = {}
        seen_jobs: set[str] = set()
        status = ExperimentStatus.DONE
        finished_count = 0
        failed_count = 0

        for jdir in [jobs_dir, jobs_bak_dir]:
            if not jdir.exists():
                continue

            for job_link in jdir.glob("*/*"):
                # Job key is task_id/job_id
                key = str(job_link.relative_to(jdir))
                if key in seen_jobs:
                    continue
                seen_jobs.add(key)

                # Resolve symlink to check if job exists
                try:
                    job_path = job_link.resolve()
                    if not job_path.is_dir():
                        continue
                except OSError:
                    # Broken symlink - skip
                    continue

                task_id = job_link.parent.name
                job_id = job_link.name

                # Create ExperimentJobInformation
                try:
                    mtime = job_path.stat().st_mtime
                except OSError:
                    mtime = None
                job_infos[job_id] = ExperimentJobInformation(
                    job_id=job_id,
                    task_id=task_id,
                    tags={},
                    timestamp=mtime,
                )

                # Check job state for experiment status and counting
                job = self._mock_job_from_disk(job_path, task_id, job_id)
                if job.state.is_error():
                    status = ExperimentStatus.FAILED
                    failed_count += 1
                elif job.state.finished():
                    finished_count += 1
                else:
                    status = ExperimentStatus.RUNNING

        # Get modification time for started_at
        try:
            mtime = datetime.fromtimestamp(exp_dir.stat().st_mtime)
        except OSError:
            mtime = None

        return MockExperiment(
            workdir=exp_dir,
            run_id="v1",  # Mark as v1 experiment
            status=status,
            job_infos=job_infos,
            started_at=mtime,
            experiment_id_override=experiment_id,
            finished_jobs=finished_count,
            failed_jobs=failed_count,
        )

    def _get_v1_jobs(self, experiment_id: str) -> list[MockJob]:
        """Get jobs from v1 experiment layout

        v1 layout: xp/{exp-id}/jobs/{task_id}/{job_hash} -> symlink to jobs/{task_id}/{job_hash}
        """

        exp_dir = self.workspace_path / "xp" / experiment_id
        if not exp_dir.exists():
            return []

        jobs = []
        jobs_dir = exp_dir / "jobs"
        jobs_bak_dir = exp_dir / "jobs.bak"

        for jdir in [jobs_dir, jobs_bak_dir]:
            if not jdir.exists():
                continue

            for job_link in jdir.glob("*/*"):
                # Resolve symlinks to get actual job path
                try:
                    job_path = job_link.resolve()
                    if not job_path.is_dir():
                        continue
                except OSError:
                    # Broken symlink
                    continue

                task_id = job_link.parent.name
                job_id = job_link.name

                # Create MockJob from filesystem state (done/failed files, etc.)
                job = self._mock_job_from_disk(job_path, task_id, job_id)
                jobs.append(job)

        return jobs

    def _fetch_experiment_runs(
        self, experiment_id: str, *, refresh: bool = False
    ) -> list[BaseExperiment]:
        """Get all runs for an experiment"""
        runs: list[BaseExperiment] = []
        exp_dir = self.workspace_path / "experiments" / experiment_id

        # Check for v1 layout first (xp/{exp-id}/ without separate runs)
        v1_exp_dir = self.workspace_path / "xp" / experiment_id
        if v1_exp_dir.exists() and not exp_dir.exists():
            # v1 experiment: return single synthetic run
            exp = self._load_v1_experiment(experiment_id, v1_exp_dir)
            if exp:
                runs.append(exp)
            return runs

        if not exp_dir.exists():
            return runs

        for run_dir in sorted(exp_dir.iterdir(), reverse=True):
            if (
                run_dir.is_symlink()
                or not run_dir.is_dir()
                or run_dir.name.startswith(".")
            ):
                continue

            # Use MockExperiment.from_disk to load the experiment
            mock_exp = MockExperiment.from_disk(run_dir, self.workspace_path)
            if mock_exp is not None:
                _mark_aborted(mock_exp, run_dir)
                runs.append(mock_exp)

        return runs

    def get_scheduler_log_path(self) -> Path | None:
        """Return the most recent experimaestro scheduler log in this workspace."""
        base = self.workspace_path / ".scheduler"
        if not base.is_dir():
            return None
        candidates = list(base.glob("*/experimaestro.log"))
        if not candidates:
            return None
        return max(candidates, key=lambda p: p.stat().st_mtime)

    def _fetch_current_run(
        self, experiment_id: str, *, refresh: bool = False
    ) -> str | None:
        """Get the current run ID for an experiment"""
        # Check symlink locations (new: experiments/{id}/current,
        # legacy: .events/experiments/{id}/current)
        symlink = self._find_current_symlink(experiment_id)
        if symlink is not None:
            try:
                target = symlink.resolve()
                return target.name
            except OSError:
                pass

        # Check oldest legacy symlink location (.experimaestro path)
        legacy_experiments_dir = self.workspace_path / ".experimaestro" / "experiments"
        legacy_symlink = legacy_experiments_dir / experiment_id
        if legacy_symlink.is_symlink():
            try:
                target = legacy_symlink.resolve()
                return target.name
            except OSError:
                pass

        # Fall back to finding latest run directory
        exp_dir = self.workspace_path / "experiments" / experiment_id
        if not exp_dir.exists():
            return None

        runs = sorted(
            [d for d in exp_dir.iterdir() if d.is_dir() and not d.name.startswith(".")],
            key=lambda d: d.name,
            reverse=True,
        )
        return runs[0].name if runs else None

    # =========================================================================
    # Job methods
    # =========================================================================

    def _fetch_jobs(
        self,
        experiment_id: str | None = None,
        run_id: str | None = None,
        task_id: str | None = None,
        state: str | None = None,
        tags: dict[str, str] | None = None,
        since: datetime | None = None,
        *,
        refresh: bool = False,
    ) -> list[MockJob]:
        """Query jobs with optional filters"""
        if experiment_id is None:
            return self.get_all_jobs(
                state=state, tags=tags, since=since, refresh=refresh
            )

        if run_id is None:
            run_id = self.get_current_run(experiment_id, refresh=refresh)

        # Check for v1 experiment
        if run_id == "v1" or run_id is None:
            v1_exp_dir = self.workspace_path / "xp" / experiment_id
            if v1_exp_dir.exists():
                return self._get_v1_jobs(experiment_id)
            if run_id is None:
                return []

        run_dir = self.workspace_path / "experiments" / experiment_id / run_id
        if not run_dir.exists():
            return []

        # Get experiment from cache or load from disk
        exp = self._get_or_load_experiment(experiment_id, run_id, run_dir)

        # Load jobs using job_infos
        jobs = []
        for job_id, job_info in exp.job_infos.items():
            # Apply task_id filter early
            if task_id and job_info.task_id != task_id:
                continue

            # Apply tags filter early using job_info.tags
            if tags:
                if not all(job_info.tags.get(k) == v for k, v in tags.items()):
                    continue

            # Get job from cache or load from disk
            job = self._get_or_load_job(job_id, job_info.task_id)

            # Set experiment status from tracked job states (with the lock
            # held: an event changing the state meanwhile is applied after)
            with self._cache_lock:
                exp_state = exp.get_job_state(job_id)
                if exp_state is not None:
                    job._experiment_status = exp_state

            # Apply state filter on loaded job
            if state:
                state_enum = STATE_NAME_TO_JOBSTATE.get(state)
                if state_enum and job.state != state_enum:
                    continue

            jobs.append(job)

        return jobs

    def _fetch_job(
        self, task_id: str, job_id: str, *, refresh: bool = False
    ) -> MockJob | None:
        """Get a job directly by task_id and job_id"""
        job_path = self.workspace_path / "jobs" / task_id / job_id
        if not job_path.exists():
            # A newly submitted job may not have its directory created on disk
            # yet, while _handle_experiment_event already cached a minimal MockJob
            return self._get_cached_job(f"{task_id_hash(task_id)}:{job_id}")

        return self._get_or_load_job(job_id, task_id)

    def _fetch_all_jobs(
        self,
        state: str | None = None,
        tags: dict[str, str] | None = None,
        since: datetime | None = None,
        *,
        refresh: bool = False,
    ) -> list[MockJob]:
        """Get all jobs across all experiments"""
        all_jobs = []
        experiments_base = self.workspace_path / "experiments"
        if not experiments_base.exists():
            return all_jobs

        for exp_dir in experiments_base.iterdir():
            if not exp_dir.is_dir():
                continue
            experiment_id = exp_dir.name
            jobs = self.get_jobs(
                experiment_id=experiment_id,
                state=state,
                tags=tags,
                since=since,
                refresh=refresh,
            )
            all_jobs.extend(jobs)

        return all_jobs

    # =========================================================================
    # Config loading
    # =========================================================================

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
        """
        from experimaestro.core.serialization import load_xp_info

        if run_id is None:
            run_id = self.get_current_run(experiment_id)
            if run_id is None:
                raise FileNotFoundError(f"No runs found for experiment {experiment_id}")

        run_dir = self.workspace_path / "experiments" / experiment_id / run_id
        return load_xp_info(run_dir)

    def _fetch_run_objects(self, experiment_id: str, run_id: str | None) -> list[dict]:
        from experimaestro.scheduler.objects_writer import read_objects

        if run_id is None:
            run_id = self.get_current_run(experiment_id)
            if run_id is None:
                raise FileNotFoundError(f"No runs found for experiment {experiment_id}")

        run_dir = self.workspace_path / "experiments" / experiment_id / run_id
        return read_objects(run_dir / "objects.jsonl")

    # =========================================================================
    # Tags and dependencies
    # =========================================================================

    def _fetch_tags_map(
        self, experiment_id: str, run_id: str | None = None, *, refresh: bool = False
    ) -> dict[str, dict[str, str]]:
        """Get tags map for jobs in an experiment/run"""
        if run_id is None:
            run_id = self.get_current_run(experiment_id, refresh=refresh)
            if run_id is None:
                return {}

        run_dir = self.workspace_path / "experiments" / experiment_id / run_id
        if not run_dir.exists():
            return {}

        # Get experiment from cache or load from disk
        exp = self._get_or_load_experiment(experiment_id, run_id, run_dir)

        return exp.tags

    def _fetch_dependencies_map(
        self, experiment_id: str, run_id: str | None = None, *, refresh: bool = False
    ) -> dict[str, list[str]]:
        """Get dependencies map for jobs in an experiment/run"""
        if run_id is None:
            run_id = self.get_current_run(experiment_id, refresh=refresh)
            if run_id is None:
                return {}

        run_dir = self.workspace_path / "experiments" / experiment_id / run_id
        if not run_dir.exists():
            return {}

        # Get experiment from cache or load from disk
        exp = self._get_or_load_experiment(experiment_id, run_id, run_dir)

        return exp.dependencies

    def _fetch_experiment_job_info(
        self, experiment_id: str, run_id: str | None = None, *, refresh: bool = False
    ) -> dict[str, ExperimentJobInformation]:
        """Get experiment-level job info for jobs in an experiment/run"""
        if run_id is None:
            run_id = self.get_current_run(experiment_id, refresh=refresh)
            if run_id is None:
                return {}

        run_dir = self.workspace_path / "experiments" / experiment_id / run_id
        if not run_dir.exists():
            return {}

        # Get experiment from cache or load from disk
        exp = self._get_or_load_experiment(experiment_id, run_id, run_dir)

        # A copy: the cached answer is updated in place by the events
        return dict(exp.job_infos)

    # =========================================================================
    # Services
    # =========================================================================

    def _fetch_services_from_storage(
        self, experiment_id: str | None, run_id: str | None
    ) -> list[BaseService]:
        """Fetch services from status.json

        Returns MockService objects directly from the cached experiment.
        These are updated when ServiceStateChangedEvent is applied.
        """
        if experiment_id is None or run_id is None:
            return []

        run_dir = self.workspace_path / "experiments" / experiment_id / run_id
        if not run_dir.exists():
            return []

        # Get experiment from cache or load from disk
        exp = self._get_or_load_experiment(experiment_id, run_id, run_dir)

        # Return MockService objects directly - they're updated by apply_event
        # experiment_id and run_id are already set when MockService is created
        return list(exp.services.values())

    # =========================================================================
    # Job operations
    # =========================================================================

    def is_experiment_running(self, experiment_id: str) -> bool:
        """Whether a run of the experiment is live (its lock is held)"""
        return experiment_is_live(self.workspace_path / "experiments" / experiment_id)

    def kill_job(self, job: MockJob, perform: bool = False) -> bool:
        """Kill a running job.

        Raises:
            RuntimeError: If the job cannot be killed (no process or kill failed).
        """
        if not perform:
            return job.state.running()

        process = job.getprocess()
        if process is None:
            raise RuntimeError("No process found for job")

        try:
            process.kill()
            return True
        except Exception as e:
            logger.warning("Failed to kill job %s: %s", job.identifier, e)
            raise RuntimeError(f"Failed to kill process: {e}") from e

    def clean_job(self, job: MockJob, perform: bool = False) -> bool:
        """Clean a finished or unscheduled job"""
        if job.state and not (job.state.finished() or job.state.is_unscheduled()):
            return False

        if not perform:
            return True

        try:
            try:
                remove_job_directory(job)
            except JobInUseError as e:
                logger.warning("Not deleting job %s: %s", job.identifier, e)
                return False

            # Clear job from cache — the job disappears from every query
            with self._cache_lock:
                self._job_cache.pop(job.cache_key, None)
            self._query_cache.invalidate()

            # Mark the job as deleted in any cached experiments that
            # reference it, so the UI reflects the deletion instead of the
            # stale finished/error state. Collect affected runs to also
            # persist the change to status.json on disk.
            affected_runs: list[tuple[str, str, MockExperiment]] = []
            with self._cache_lock:
                for (exp_id, run_id), exp in self._experiment_cache.items():
                    if exp.mark_job_deleted(job.identifier):
                        affected_runs.append((exp_id, run_id, exp))

            for exp_id, run_id, exp in affected_runs:
                self._persist_job_deletion(exp_id, run_id, exp, job.identifier)

            # Emit state change event so listeners refresh their view
            from experimaestro.scheduler.state_status import JobStateChangedEvent

            self._notify_state_listeners(
                JobStateChangedEvent(
                    job_id=job.identifier,
                    state="error",
                    failure_reason="DELETED",
                )
            )

            return True
        except Exception as e:
            logger.warning("Failed to clean job %s: %s", job.identifier, e)
            return False

    def _persist_job_deletion(
        self,
        experiment_id: str,
        run_id: str,
        exp: MockExperiment,
        job_id: str,
    ) -> None:
        """Persist the deleted job state for a single experiment run.

        Rewrites the status.json job_states map so the deletion survives a
        restart. Preserves the existing events_count field if present so
        pending-event handling is not disturbed.
        """
        run_dir = self.workspace_path / "experiments" / experiment_id / run_id
        status_path = run_dir / "status.json"
        if not status_path.exists():
            return

        try:
            with status_path.open("r") as f:
                existing = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning(
                "Failed to read status.json for %s/%s: %s",
                experiment_id,
                run_id,
                e,
            )
            return

        existing["job_states"] = exp._serialize_job_states()
        try:
            atomic_write_json(status_path, existing, indent=2)
        except OSError as e:
            logger.warning(
                "Failed to update status.json for %s/%s after deleting job %s: %s",
                experiment_id,
                run_id,
                job_id,
                e,
            )

    # =========================================================================
    # Orphan job detection
    # =========================================================================

    def _fetch_carbon_totals(self, groups):
        from experimaestro.carbon.storage import aggregate_experiment_groups

        return aggregate_experiment_groups(self.workspace_path, groups)

    def _fetch_orphan_jobs(
        self, *, refresh: bool = False, include_folders: bool = True
    ) -> list[MockJob]:
        """Get orphan jobs (jobs not associated with any experiment run).

        Scans workspace/jobs/ for all job directories and compares against
        jobs referenced by experiments (both v1 and v2 layouts).

        Args:
            include_folders: When True (default), a job that has been
                archived to a ``backup`` or ``move`` folder attached to
                the workspace is NOT reported as orphan (it's reachable
                via recovery). ``use`` folders are always excluded from
                this check — they may legitimately hold jobs that don't
                belong to this workspace.

        Returns:
            List of MockJob objects for jobs that exist on disk but are not
            referenced by any experiment.
        """
        jobs_base = self.workspace_path / "jobs"
        if not jobs_base.exists():
            return []

        # Collect all job paths referenced by experiments
        referenced_jobs = self._collect_referenced_job_paths()
        logger.debug(
            "Orphan detection: %d referenced job paths across all runs",
            len(referenced_jobs),
        )

        archive_rels: set[tuple[str, str]] = set()
        if include_folders:
            archive_rels = self._collect_archived_job_rels()

        # Scan workspace/jobs/ for all job directories
        orphan_jobs = []
        total_on_disk = 0
        for task_dir in jobs_base.iterdir():
            if not task_dir.is_dir():
                continue

            task_id = task_dir.name

            for job_dir in task_dir.iterdir():
                if not job_dir.is_dir() or is_removal_leftover(job_dir):
                    continue

                total_on_disk += 1
                job_id = job_dir.name

                # Resolve to canonical path for comparison
                try:
                    job_path = job_dir.resolve()
                except OSError:
                    continue

                # Check if this job is referenced by any experiment
                if job_path in referenced_jobs:
                    continue
                # Or by an archive folder (backup/move) — those are
                # recoverable, not orphan
                if (task_id, job_id) in archive_rels:
                    continue

                # This is an orphan job - create MockJob from filesystem state
                job = self._mock_job_from_disk(job_path, task_id, job_id)
                orphan_jobs.append(job)

        logger.debug(
            "Orphan detection: %d jobs on disk, %d orphans found",
            total_on_disk,
            len(orphan_jobs),
        )

        return orphan_jobs

    def _collect_archived_job_rels(self) -> set[tuple[str, str]]:
        """Return ``{(task_id, job_id)}`` covered by any backup/move folder.

        ``use`` folders are excluded: those are read-only attachments
        whose contents are not "this workspace's jobs".
        """
        from experimaestro.settings import FolderMode, get_settings

        rels: set[tuple[str, str]] = set()
        settings = get_settings()
        # Find the workspace this provider serves
        ws = next(
            (
                w
                for w in settings.workspaces
                if Path(w.path).expanduser().resolve() == self.workspace_path
            ),
            None,
        )
        if ws is None:
            return rels

        for folder in ws.folders:
            if folder.mode == FolderMode.USE:
                continue
            jobs_root = Path(folder.path).expanduser() / "jobs"
            if not jobs_root.is_dir():
                continue
            for task_dir in jobs_root.iterdir():
                if not task_dir.is_dir():
                    continue
                for job_dir in task_dir.iterdir():
                    if not job_dir.is_dir():
                        continue
                    rels.add((task_dir.name, job_dir.name))
        return rels

    def _fetch_stray_jobs(self, *, refresh: bool = False) -> list[MockJob]:
        """Get stray jobs (running jobs not in the latest run of any experiment)

        A stray job is a running job that was submitted by a previous run of an
        experiment, but the experiment has since been relaunched with different
        parameters (i.e., a new run was started).

        Uses the provider's loaded experiments to collect job full_ids from
        latest runs, then checks non-latest run jobs for running state on disk.

        Returns:
            List of MockJob objects for running jobs not in any current experiment
        """
        # Collect full_ids of jobs in the latest run of each experiment
        latest_run_full_ids: set[str] = set()
        v2_ids, v1_ids = self._get_known_experiment_ids()

        for experiment_id in v2_ids:
            current_run_id = self.get_current_run(experiment_id)
            if current_run_id is None:
                continue
            run_dir = (
                self.workspace_path / "experiments" / experiment_id / current_run_id
            )
            if not run_dir.is_dir():
                continue
            exp = self._get_or_load_experiment(experiment_id, current_run_id, run_dir)
            for job_info in exp.job_infos.values():
                latest_run_full_ids.add(
                    MockJob.make_full_id(job_info.task_id, job_info.job_id)
                )

        # For v1 experiments, all jobs are in the "current" run
        for experiment_id in v1_ids:
            for job in self._get_v1_jobs(experiment_id):
                latest_run_full_ids.add(job.full_id)

        logger.debug(
            "Stray detection: %d jobs in latest runs", len(latest_run_full_ids)
        )

        # Now scan all non-latest runs for running jobs
        stray_jobs: list[MockJob] = []
        seen_full_ids: set[str] = set()

        for experiment_id in v2_ids:
            for run in self.get_experiment_runs(experiment_id):
                for job_info in run.job_infos.values():
                    full_id = MockJob.make_full_id(job_info.task_id, job_info.job_id)
                    if full_id in latest_run_full_ids or full_id in seen_full_ids:
                        continue
                    seen_full_ids.add(full_id)

                    # Load job from disk to check its actual state
                    job = self._get_or_load_job(job_info.job_id, job_info.task_id)
                    if job.state and job.state.running():
                        logger.debug("Stray job found: %s", full_id)
                        stray_jobs.append(job)

        return stray_jobs

    def _collect_referenced_job_paths(self) -> set[Path]:
        """Collect all job paths referenced by experiments (v1 and v2 layouts)

        Returns:
            Set of resolved job paths that are referenced by at least one experiment
        """
        referenced = set()

        # v2 layout: experiments/{exp-id}/{run-id}/status.json
        experiments_base = self.workspace_path / "experiments"
        if experiments_base.exists():
            for exp_dir in experiments_base.iterdir():
                if not exp_dir.is_dir():
                    continue

                experiment_id = exp_dir.name
                current_run_id = self.get_current_run(experiment_id)

                for run_dir in exp_dir.iterdir():
                    if not run_dir.is_dir() or run_dir.name.startswith("."):
                        continue

                    run_id = run_dir.name

                    # Use cached experiment for current run (kept up to date by EventReader)
                    # For historical runs, load from disk (no pending events)
                    if run_id == current_run_id:
                        exp = self._get_or_load_experiment(
                            experiment_id, run_id, run_dir
                        )
                    else:
                        exp = MockExperiment.from_disk(run_dir, self.workspace_path)
                        if exp is None:
                            continue

                    # Add all job paths from this run
                    for job_info in exp.job_infos.values():
                        job_path = (
                            self.workspace_path
                            / "jobs"
                            / job_info.task_id
                            / job_info.job_id
                        )
                        try:
                            referenced.add(job_path.resolve())
                        except OSError:
                            pass

        # v1 layout: xp/{exp-id}/jobs/{task_id}/{job_hash} -> symlinks
        old_xp_dir = self.workspace_path / "xp"
        if old_xp_dir.exists():
            for exp_dir in old_xp_dir.iterdir():
                if not exp_dir.is_dir():
                    continue

                # Check jobs/ and jobs.bak/ directories
                for jdir_name in ["jobs", "jobs.bak"]:
                    jobs_dir = exp_dir / jdir_name
                    if not jobs_dir.exists():
                        continue

                    for job_link in jobs_dir.glob("*/*"):
                        try:
                            job_path = job_link.resolve()
                            referenced.add(job_path)
                        except OSError:
                            # Broken symlink - skip
                            pass

        return referenced

    def _mock_job_from_disk(self, job_path: Path, task_id: str, job_id: str) -> MockJob:
        """Create a MockJob from disk and load carbon metrics from storage"""
        job = MockJob.from_disk(
            job_path=job_path,
            task_id=task_id,
            job_id=job_id,
            workspace_path=self.workspace_path,
        )

        # Load carbon metrics from carbon storage (may be more recent than status.json)
        carbon_metrics = self._load_carbon_metrics_for_job(job_id)
        if carbon_metrics is not None:
            job.carbon_metrics = carbon_metrics

        return job

    # =========================================================================
    # Process information
    # =========================================================================

    def get_process_info(self, job: MockJob) -> ProcessInfo | None:
        """Get process information for a job

        Uses the cached Process handle from job.getprocess() to avoid
        repeated Process.fromDefinition() calls (expensive for SLURM).

        Returns a ProcessInfo dataclass or None if not available.
        """
        from experimaestro.connectors import Process

        if not job.path or not job.task_id:
            return None

        # Get script name from task_id
        scriptname = job.task_id.rsplit(".", 1)[-1]
        pid_file = job.path / f"{scriptname}.pid"

        if not pid_file.exists():
            return None

        try:
            pinfo = json.loads(pid_file.read_text())
            pid = pinfo.get("pid")
            proc_type = pinfo.get("type", "unknown")

            if pid is None:
                return None

            result = ProcessInfo(
                pid=pid,
                type=proc_type,
                running=False,
                detail=Process.describe_definition(pinfo),
            )

            # Try to get more info for running jobs using the process abstraction
            if job.state and job.state.running():
                try:
                    # Use cached process handle from MockJob
                    proc = job.getprocess()
                    if proc is not None:
                        result.running = True

                    # For local processes, try to get CPU/memory info via psutil
                    if proc_type == "local" and result.running:
                        try:
                            import psutil

                            local_pid = int(pid)
                            ps_proc = psutil.Process(local_pid)
                            if ps_proc.is_running():
                                result.cpu_percent = ps_proc.cpu_percent(interval=0.1)
                                mem_info = ps_proc.memory_info()
                                result.memory_mb = mem_info.rss / (1024 * 1024)
                                result.num_threads = ps_proc.num_threads()
                        except (
                            psutil.NoSuchProcess,
                            psutil.AccessDenied,
                            ImportError,
                            ValueError,
                        ):
                            pass
                except Exception:
                    pass  # Process abstraction not available or failed

            return result
        except (json.JSONDecodeError, OSError):
            return None

    # =========================================================================
    # Experiment deletion
    # =========================================================================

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
        import shutil

        # Check if experiment is still running
        if self.is_experiment_running(experiment_id):
            return False, "Cannot delete: experiment is still running"

        jobs = self.get_jobs(experiment_id=experiment_id)

        # Find experiment directories (v2 layout)
        exp_dir = self.workspace_path / "experiments" / experiment_id
        events_dir = self._experiments_dir / experiment_id

        # Check for v1 layout
        v1_exp_dir = self.workspace_path / "xp" / experiment_id

        if not exp_dir.exists() and not v1_exp_dir.exists():
            return False, f"Experiment {experiment_id} not found"

        if not perform:
            return True, f"Experiment {experiment_id} can be deleted"

        errors = []

        # Delete job directories if requested
        if delete_jobs:
            for job in jobs:
                if job.path and job.path.exists():
                    try:
                        remove_job_directory(job)
                    except (OSError, JobInUseError) as e:
                        errors.append(f"Failed to delete job {job.identifier}: {e}")

        # Delete v2 experiment directory
        if exp_dir.exists():
            try:
                shutil.rmtree(exp_dir)
            except OSError as e:
                errors.append(f"Failed to delete experiment dir: {e}")

        # Delete flat event files: {experiment_id}-*.jsonl
        for event_file in self._experiments_dir.glob(f"{experiment_id}-*.jsonl"):
            try:
                event_file.unlink()
            except OSError as e:
                errors.append(f"Failed to delete event file {event_file.name}: {e}")

        # Delete old subdir events directory
        if events_dir.exists():
            try:
                shutil.rmtree(events_dir)
            except OSError as e:
                errors.append(f"Failed to delete events dir: {e}")

        # Delete v1 experiment directory
        if v1_exp_dir.exists():
            try:
                shutil.rmtree(v1_exp_dir)
            except OSError as e:
                errors.append(f"Failed to delete v1 experiment dir: {e}")

        # Clear caches
        self._clear_experiment_cache(experiment_id)
        with self._cache_lock:
            for job in jobs:
                self._job_cache.pop(job.cache_key, None)

        if errors:
            return False, f"Partial deletion: {'; '.join(errors)}"

        return True, f"Deleted experiment {experiment_id}"

    # =========================================================================
    # Lifecycle
    # =========================================================================

    def close(self) -> None:
        """Close the state provider and release resources"""
        self._stop_watcher()

        # Clear caches (inherited from OfflineStateProvider)
        self._clear_job_cache()
        self._clear_experiment_cache_all()

        with self._lock:
            if self.workspace_path in self._instances:
                del self._instances[self.workspace_path]


__all__ = [
    "WorkspaceStateProvider",
]
