"""WebSocket handler for real-time communication

Manages WebSocket connections and message routing.
Uses native WebSocket with JSON protocol.

Serialization mirrors the remote SSH server (``scheduler/remote/server.py``):
jobs/experiments/services are serialized through the canonical
``state_dict()`` / ``full_state_dict()`` interface and the StateProvider query
methods, then transformed into the frontend (camelCase) format.
"""

import asyncio
import logging
import threading
from collections.abc import AsyncIterator, Iterator
from typing import Any

from fastapi import WebSocket

from experimaestro.scheduler import (
    action_operations,
    job_operations,
    service_operations,
)
from experimaestro.scheduler.event_filter import EventFilter
from experimaestro.scheduler.execution import ExecutionInfo
from experimaestro.scheduler.job_operations import Outcome
from experimaestro.scheduler.job_status import (
    display_state,
    failure_description,
    has_started,
    pending_description,
    retries_summary,
    shown_pending,
    status_rank,
)
from experimaestro.scheduler.remote.protocol import RemoteMethodNotSupported
from experimaestro.scheduler.state_provider import StateProvider
from experimaestro.scheduler.state_status import ConnectionStateEvent, EventBase
from experimaestro.scheduler.base import Scheduler, Job
from experimaestro.scheduler.jobs import JobDependency
from experimaestro.scheduler.interfaces import BaseJob, BaseExperiment, BaseService

logger = logging.getLogger("xpm.webui.websocket")

#: Ends the items read in a thread (see WebSocketHandler._iterate_in_thread)
_END = object()

#: Toast (Bootstrap) severity of each job operation outcome
_TOAST_SEVERITY = {"info": "success", "warning": "warning", "error": "danger"}


# =============================================================================
# Serialization helpers - Transform the canonical state_dict() schema to the
# frontend (camelCase) format.
#
# The single source of truth is ``state_dict()`` / ``full_state_dict()`` defined
# on BaseJob / BaseExperiment / BaseService (scheduler/interfaces.py). It already
# carries process info, full carbon metrics, failure reason, exit code and the
# scheduler lifecycle state, so the frontend gets all of those for free.
# =============================================================================


def serialize_progress(progress: list) -> list[dict[str, Any]]:
    """Convert progress list to JSON-serializable format.

    Handles both LevelInformation objects and plain dicts (state_dict() already
    converts progress entries via ``to_dict()``).
    """
    result = []
    for item in progress:
        if isinstance(item, dict):
            result.append(item)
        elif hasattr(item, "level"):
            result.append(
                {
                    "level": item.level,
                    "progress": item.progress,
                    "desc": item.desc,
                }
            )
    return result


def _carbon_to_frontend(carbon: dict[str, Any] | None) -> dict[str, Any] | None:
    """Map a carbon_metrics dict (from state_dict()) to the frontend format."""
    if not carbon:
        return None
    return {
        "co2kg": carbon.get("co2_kg"),
        "energyKwh": carbon.get("energy_kwh"),
        "cpuPowerW": carbon.get("cpu_power_w"),
        "gpuPowerW": carbon.get("gpu_power_w"),
        "ramPowerW": carbon.get("ram_power_w"),
        "durationS": carbon.get("duration_s"),
        "region": carbon.get("region") or None,
        "isFinal": carbon.get("is_final", False),
    }


def _process_to_frontend(process: dict[str, Any] | None) -> dict[str, Any] | None:
    """Map a process dict (from state_dict()/get_process_info) to frontend format."""
    if not process:
        return None
    return {
        "pid": process.get("pid"),
        "type": process.get("type"),
        # None when unknown: the process dict of state_dict() is the process
        # specification, only get_process_info() tells whether it runs
        "running": process.get("running"),
        "cpuPercent": process.get("cpu_percent"),
        "memoryMb": process.get("memory_mb"),
        "numThreads": process.get("num_threads"),
        "detail": process.get("detail"),
    }


def _execution_to_frontend(execution: Any) -> dict[str, Any] | None:
    """Where a job runs (``execution`` of state_dict()), with the description
    shown by the TUI (``summary``)"""
    info = ExecutionInfo.from_state_dict(execution)
    if info is None:
        return None
    return {**info.state_dict(), "summary": info.describe()}


def _job_dict_to_frontend(d: dict[str, Any]) -> dict[str, Any]:
    """Transform a job ``state_dict()`` into the frontend (camelCase) format.

    state_dict() schema (snake_case):
        job_id, task_id, path, state, scheduler_state, failure_reason,
        started_time, ended_time, exit_code, retry_count, progress, process,
        carbon_metrics, ...  (+ enriched: tags, depends_on, experiment_ids,
        submitted_time)
    """
    scheduler_state = d.get("scheduler_state")
    return {
        "jobId": d.get("job_id"),
        "taskId": d.get("task_id"),
        "locator": d.get("path") or "",
        "status": (d.get("state") or "unknown").lower(),
        "schedulerState": scheduler_state.lower() if scheduler_state else None,
        "start": d.get("started_time") or "",
        "end": d.get("ended_time") or "",
        "submitted": d.get("submitted_time") or "",
        "failureReason": d.get("failure_reason"),
        "exitCode": d.get("exit_code"),
        "retryCount": d.get("retry_count", 0),
        "tags": d.get("tags", []),
        "progress": serialize_progress(d.get("progress", []) or []),
        "experimentIds": d.get("experiment_ids", []),
        "dependsOn": d.get("depends_on", []),
        "carbon": _carbon_to_frontend(d.get("carbon_metrics")),
        "process": _process_to_frontend(d.get("process")),
        "execution": _execution_to_frontend(d.get("execution")),
    }


def serialize_job(
    job: BaseJob,
    tags: list = None,
    depends_on: list = None,
    experiment_ids: list = None,
    submitted: str = None,
    process_info: Any = None,
    experiment: BaseExperiment | None = None,
    provider: StateProvider | None = None,
) -> dict[str, Any]:
    """Serialize a job using ``state_dict()`` and transform to frontend format.

    Args:
        job: Job or MockJob instance
        tags: Optional tags list (experiment-specific, not part of state_dict)
        depends_on: Optional dependency job ids (experiment-specific)
        experiment_ids: Optional experiment IDs the job belongs to
        submitted: Optional submit-time ISO string (from ExperimentJobInformation)
        process_info: Optional live ProcessInfo (from get_process_info) used to
            enrich the static process dict with cpu/memory/threads
        experiment: Optional experiment the status is resolved against (see
            :func:`~experimaestro.scheduler.job_status.display_state`)
        provider: Optional state provider the job comes from, giving the path
            shown and copied (``locator``): for a remote workspace, the remote
            path and not the one of its local copy
    """
    d = job.state_dict()
    # Show the same (resolved) status as the TUI, with its shared sort rank
    state = display_state(job, experiment)
    d["state"] = state.name
    d["failure_reason"] = state.failure_reason.name if state.failure_reason else None

    if tags is not None:
        d["tags"] = tags
    if depends_on is not None:
        d["depends_on"] = depends_on
    if experiment_ids is not None:
        d["experiment_ids"] = experiment_ids
    if submitted is not None:
        d["submitted_time"] = submitted
    if process_info is not None:
        d["process"] = {
            "pid": process_info.pid,
            "type": process_info.type,
            "running": process_info.running,
            "cpu_percent": process_info.cpu_percent,
            "memory_mb": process_info.memory_mb,
            "num_threads": process_info.num_threads,
            "detail": process_info.detail,
        }

    payload = _job_dict_to_frontend(d)
    if provider is not None:
        payload["locator"] = provider.get_display_path(job)
    payload["statusRank"] = status_rank(state)
    # Jobs that have not started have no logs (see has_started)
    payload["started"] = has_started(state)
    # Failure reason as shown by the TUI (icon) with its description
    payload["failureIcon"] = state.icon if state.failure_reason else None
    payload["failureDescription"] = failure_description(state)
    # Retries of a resumable job (e.g. "3/3 — exhausted, not restarted")
    payload["retries"] = retries_summary(job, state)
    # Why the launcher still queues the job (always sent: an update without
    # it tells that the job is not pending anymore)
    pending = shown_pending(job, state)
    payload["pending"] = (
        None
        if pending is None
        else {
            "reason": pending.reason,
            "stuck": pending.stuck,
            "description": pending_description(pending),
        }
    )
    return payload


#: Frontend job fields that depend on the experiment, not on the job execution
_EXPERIMENT_JOB_FIELDS = ("tags", "dependsOn", "experimentIds", "submitted")


def serialize_job_update(
    job: BaseJob,
    process_info: Any = None,
    experiment: BaseExperiment | None = None,
    provider: StateProvider | None = None,
) -> dict[str, Any]:
    """Serialize the execution state of a job, for ``job.update`` messages

    Experiment-specific fields (tags, dependencies, experiments, submit time)
    are left out: the client merges updates into the job it received with
    ``job.add``, and empty values would overwrite the ones it has.
    """
    payload = serialize_job(
        job, process_info=process_info, experiment=experiment, provider=provider
    )
    for name in _EXPERIMENT_JOB_FIELDS:
        del payload[name]
    return payload


def serialize_live_job(job: Job, process_info: Any = None) -> dict[str, Any]:
    """Serialize a live Job from scheduler with full metadata

    Args:
        job: The scheduler job
        process_info: Optional live ProcessInfo (see :func:`serialize_job`)
    """
    # Get experiment IDs (must match serialize_experiment's experiment_id, which
    # is exp.experiment_id — NOT workdir.name, which is the run_id).
    experiment_ids = [xp.experiment_id for xp in job.experiments]

    # Get dependencies
    depends_on = [
        dep.origin.identifier
        for dep in job.dependencies
        if isinstance(dep, JobDependency)
    ]

    # Get tags from config (tags are experiment-specific)
    tags = list(job.config.tags().items())

    return serialize_job(
        job,
        tags=tags,
        depends_on=depends_on,
        experiment_ids=experiment_ids,
        process_info=process_info,
    )


def serialize_experiment(
    exp: BaseExperiment, provider: StateProvider | None = None
) -> dict[str, Any]:
    """Serialize an experiment using ``state_dict()`` plus aggregate counts.

    When ``provider`` is given, ``workdir`` is translated through
    ``provider.translate_path()`` so remote workspaces report the remote path
    rather than the local cache path.
    """
    d = exp.state_dict()

    def _count(attr: str) -> int:
        try:
            return int(getattr(exp, attr))
        except Exception:
            return 0

    # Same carbon impact as the TUI, in the shape the frontend uses for jobs
    summary = exp.carbon_summary
    carbon = (
        {"co2kg": summary.co2_kg, "energyKwh": summary.energy_kwh} if summary else None
    )

    workdir = getattr(exp, "workdir", None)
    if workdir and provider is not None:
        workdir_str = provider.translate_path(workdir)
    else:
        workdir_str = str(workdir) if workdir else None
    return {
        "experiment_id": d.get("experiment_id"),
        "workdir": workdir_str,
        "current_run_id": d.get("run_id"),
        "status": d.get("status"),
        # Displayed status, shared with the TUI (BaseExperiment.status_category)
        "statusCategory": exp.status_category,
        "hostname": d.get("hostname"),
        # Tags of the experiment (experiment(..., tags=[...]))
        "tags": exp.experiment_tags,
        "started_at": d.get("started_at"),
        "ended_at": d.get("ended_at"),
        "total_jobs": _count("total_jobs"),
        "finished_jobs": _count("finished_jobs"),
        "failed_jobs": _count("failed_jobs"),
        "carbon": carbon,
    }


def serialize_service(service: BaseService) -> dict[str, Any]:
    """Serialize a service using ``full_state_dict()`` to frontend format."""
    d = service.full_state_dict()
    run_id = service.run_id or ""
    return {
        # Service ids are unique per experiment and run
        "key": (
            f"{service.experiment_id}/{run_id}/{service.id}"
            if run_id
            else f"{service.experiment_id}/{service.id}"
        ),
        "experimentId": service.experiment_id,
        "runId": run_id,
        "id": d.get("service_id"),
        "description": d.get("description"),
        "state": d.get("state"),
        "url": d.get("url"),
        "syncStatus": _safe_attr(service, "sync_status"),
        "error": _safe_attr(service, "error"),
    }


def _safe_attr(obj: Any, name: str) -> Any:
    """Read an optional property that may raise NotImplementedError."""
    try:
        return getattr(obj, name, None)
    except Exception:
        return None


def serialize_warning(event: Any) -> dict[str, Any]:
    """Serialize a WarningEvent to the frontend format."""
    return {
        "warningKey": getattr(event, "warning_key", ""),
        "experimentId": getattr(event, "experiment_id", ""),
        "runId": getattr(event, "run_id", ""),
        "description": getattr(event, "description", ""),
        "severity": getattr(event, "severity", "warning"),
        # action_key -> label
        "actions": getattr(event, "actions", {}) or {},
        "context": getattr(event, "context", {}) or {},
    }


def serialize_connection_state(event: ConnectionStateEvent) -> dict[str, Any]:
    """Serialize the connection state of the state provider (remote ones
    reconnect when their connection drops)"""
    return {
        "state": event.state,
        "host": event.host,
        "attempt": event.attempt,
        "maxRetries": event.max_retries,
        "delay": event.delay,
        "error": event.error,
    }


def serialize_action(
    action: Any,
    experiment_id: str = "",
    run_id: str | None = None,
    past_run: bool = False,
) -> dict[str, Any]:
    """Serialize a BaseAction (live or mock) to the frontend format.

    ``pastRun`` is set for the actions of a former run, whose execution is
    confirmed first (with ``pastRunWarning``).
    """
    from experimaestro.scheduler.action_operations import PAST_RUN_WARNING

    return {
        "actionId": getattr(action, "action_id", ""),
        "experimentId": experiment_id,
        "runId": run_id or "",
        "pastRun": past_run,
        "pastRunWarning": PAST_RUN_WARNING.format(run_id=run_id) if past_run else "",
        "description": action.description() if hasattr(action, "description") else "",
        "actionClass": getattr(action, "action_class", ""),
    }


def serialize_run(
    run: BaseExperiment,
    current_run_id: str | None,
    provider: StateProvider | None = None,
) -> dict[str, Any]:
    """Serialize one experiment run for the run-history view."""
    payload = serialize_experiment(run, provider=provider)
    run_id = payload.get("current_run_id")
    payload["run_id"] = run_id
    payload["isCurrent"] = run_id is not None and run_id == current_run_id
    return payload


def serialize_orphan_job(
    job: BaseJob, is_stray: bool, provider: StateProvider
) -> dict[str, Any]:
    """Serialize an orphan/stray job with its on-disk size (computed where
    the workspace is)."""
    payload = serialize_job(job, provider=provider)
    payload["isStray"] = is_stray
    payload["sizeBytes"] = provider.get_folder_size(job.path) if job.path else 0
    return payload


# =============================================================================
# WebSocket Handler
# =============================================================================


class WebSocketHandler:
    """Manages WebSocket connections and message routing

    Message Protocol (JSON):
        Client -> Server:
            {"type": "jobs", "payload": {"experimentId": "...", "runId": "..."}}
                (from the cache; all experiments without experimentId)
            {"type": "refresh", "payload": {"experimentId": "..."}}  (re-read)
                Both set the experiment the connection watches: the job,
                action and service events of the other experiments are not
                sent (see EventFilter)
            {"type": "experiments"}
            {"type": "services", "payload": {"experimentId": "..."}}
                (the started services without experimentId)
            {"type": "job.details", "payload": {"jobId": "...", "experimentId": "..."}}
            {"type": "job.kill", "payload": {"jobId": "...", "experimentId": "..."}}
            {"type": "jobs.filter", "payload": {"query": "...", "experimentId": "...",
                                               "runId": "...", "requestId": 1}}
            {"type": "jobs.complete", "payload": {"query": "...", "cursor": 3,
                                                 "experimentId": "...", "runId": "...",
                                                 "requestId": 1}}
                (completions of the filter expression at the cursor)
            {"type": "experiment.kill", "payload": {"experimentId": "..."}}
            {"type": "experiment.delete", "payload": {"experimentId": "..."}}
            {"type": "orphans.kill"}  (all stray jobs)
            {"type": "orphans.delete"}  (all finished orphan jobs)
            {"type": "quit"}

        Server -> Client:
            {"type": "jobs.add", "payload": {"experimentId": "...", "runId": "...",
                                            "jobs": [{...}, ...]}}
                (answer to jobs/refresh, by batches as the jobs are read)
            {"type": "jobs.loaded", "payload": {"experimentId": "...",
                                               "runId": "..."}}
                (end of the answer to jobs/refresh; the ids as requested)
            {"type": "job.add", "payload": {...}}
            {"type": "job.update", "payload": {...}}
            {"type": "experiment.add", "payload": {...}}
            {"type": "experiments.loaded"}  (end of the experiments answer)
            {"type": "service.add", "payload": {...}}
            {"type": "service.update", "payload": {...}}
            {"type": "jobs.filter", "payload": {"requestId": 1, "query": "...",
                                               "jobIds": [...], "error": null}}
            {"type": "jobs.complete", "payload": {"requestId": 1, "start": 0, "end": 3,
                                                 "items": [{"label": "...",
                                                 "text": "...", "kind": "...",
                                                 "detail": "..."}]}}
            {"type": "experiment.removed", "payload": {"experimentId": "..."}}
            {"type": "notify", "payload": {"severity": "...", "message": "..."}}
            {"type": "error", "payload": {"message": "..."}}
            {"type": "connection.state", "payload": {"state": "...", ...}}
                (connection of the state provider: connected, reconnecting or
                disconnected; sent on connection and when it changes; the
                state must be requested again once reconnected)
    """

    def __init__(self, state_provider: StateProvider, token: str):
        """Initialize WebSocket handler

        Args:
            state_provider: StateProvider for data access
            token: Authentication token
        """
        self.state_provider = state_provider
        self.token = token
        self.connections: set[WebSocket] = set()
        #: Events each connection watches (set by its jobs requests)
        self.filters: dict[WebSocket, EventFilter] = {}
        self._lock = asyncio.Lock()
        #: Background tasks (kept so that they are not garbage collected)
        self._tasks: set[asyncio.Task] = set()

        # Check if we have a scheduler (active experiment mode)
        self._scheduler: Scheduler | None = None
        if isinstance(state_provider, Scheduler):
            self._scheduler = state_provider

        # Nothing is watched until a page asks for jobs
        state_provider.watch(self, set())

    async def connect(self, websocket: WebSocket):
        """Handle new WebSocket connection

        Args:
            websocket: FastAPI WebSocket connection
        """
        # Accept connection first
        await websocket.accept()

        # Validate token from query params or cookies
        token = websocket.query_params.get("token")
        if not token:
            # Try to get from cookies
            cookies = websocket.cookies
            token = cookies.get("experimaestro_token")

        if token != self.token:
            await websocket.send_json(
                {"type": "error", "payload": {"message": "Invalid token"}}
            )
            await websocket.close(code=1008, reason="Invalid token")
            return

        event_filter = EventFilter()
        event_filter.watch(set())
        async with self._lock:
            self.connections.add(websocket)
            self.filters[websocket] = event_filter

        # The connection state of the provider (remote ones can be reconnecting)
        await websocket.send_json(
            {
                "type": "connection.state",
                "payload": serialize_connection_state(
                    ConnectionStateEvent(
                        state=self.state_provider.connection_state.value
                    )
                ),
            }
        )

        logger.debug("WebSocket client connected (total: %d)", len(self.connections))

    async def disconnect(self, websocket: WebSocket):
        """Handle WebSocket disconnection"""
        async with self._lock:
            self.connections.discard(websocket)
            self.filters.pop(websocket, None)
        self._update_watch()

        logger.debug("WebSocket client disconnected (total: %d)", len(self.connections))

    async def handle_message(self, websocket: WebSocket, message: dict[str, Any]):
        """Route incoming message to appropriate handler

        Args:
            websocket: Source WebSocket connection
            message: Parsed JSON message with 'type' and optional 'payload'
        """
        msg_type = message.get("type")
        payload = message.get("payload", {})

        handlers = {
            "refresh": self._handle_refresh,
            "jobs": self._handle_jobs,
            "experiments": self._handle_experiments,
            "experiment.runs": self._handle_experiment_runs,
            "services": self._handle_services,
            "service.start": self._handle_service_start,
            "service.stop": self._handle_service_stop,
            "job.details": self._handle_job_details,
            "job.kill": self._handle_job_kill,
            "job.delete": self._handle_job_delete,
            "jobs.filter": self._handle_jobs_filter,
            "jobs.complete": self._handle_jobs_complete,
            "experiments.carbon": self._handle_experiments_carbon,
            "experiment.graph": self._handle_experiment_graph,
            "experiment.kill": self._handle_experiment_kill,
            "experiment.delete": self._handle_experiment_delete,
            "warnings": self._handle_warnings,
            "warning.action": self._handle_warning_action,
            "actions": self._handle_actions,
            "action.execute": self._handle_action_execute,
            "orphans": self._handle_orphans,
            "orphan.kill": self._handle_orphan_kill,
            "orphan.delete": self._handle_orphan_delete,
            "orphans.kill": self._handle_orphans_kill,
            "orphans.delete": self._handle_orphans_delete,
            "quit": self._handle_quit,
        }

        handler = handlers.get(msg_type)
        if handler:
            try:
                await handler(websocket, payload)
            except Exception as e:
                logger.error("Error handling message %s: %s", msg_type, e)
                await websocket.send_json(
                    {"type": "error", "payload": {"message": str(e)}}
                )
        else:
            logger.warning("Unknown message type: %s", msg_type)

    async def broadcast(self, msg_type: str, payload: dict[str, Any]):
        """Broadcast message to all connected clients

        Args:
            msg_type: Message type (e.g., "job.add", "job.update")
            payload: Message payload
        """
        message = {"type": msg_type, "payload": payload}
        disconnected = []

        async with self._lock:
            for websocket in self.connections:
                try:
                    await websocket.send_json(message)
                except Exception:
                    disconnected.append(websocket)

            # Clean up disconnected clients
            for ws in disconnected:
                self.connections.discard(ws)

    def recipients(self, event: EventBase) -> list[WebSocket]:
        """The connections that watch an event (see EventFilter)"""
        return [
            websocket
            for websocket, event_filter in list(self.filters.items())
            if event_filter.accepts(event)
        ]

    async def send_event(
        self,
        event: EventBase,
        msg_type: str,
        payload: dict[str, Any],
        recipients: list[WebSocket] | None = None,
    ):
        """Send the message of a state event to the connections watching it

        Args:
            recipients: The connections watching the event, when already
                computed (``recipients(event)`` must be called once per event)
        """
        if recipients is None:
            recipients = self.recipients(event)
        message = {"type": msg_type, "payload": payload}
        for websocket in recipients:
            try:
                await websocket.send_json(message)
            except Exception:
                async with self._lock:
                    self.connections.discard(websocket)
                    self.filters.pop(websocket, None)

    def _update_watch(self):
        """Tell the state provider what the connections watch

        A remote provider then only receives the events of these experiments.
        """
        watched: set[str] | None = set()
        for event_filter in list(self.filters.values()):
            if event_filter.experiments is None:
                watched = None
                break
            watched.update(event_filter.experiments)
        self.state_provider.watch(self, watched)

    def _experiment_job_batches(
        self,
        experiment_id: str,
        run_id: str | None = None,
        *,
        refresh: bool = False,
    ) -> Iterator[list[dict[str, Any]]]:
        """Serialized jobs of an experiment run, by batches as they are read,
        enriched with tags/deps/submit time.

        Used for offline (MockJob) providers, where the state_dict alone does not
        carry experiment-specific tags, dependencies or submit time.
        """
        from experimaestro.scheduler.interfaces import serialize_timestamp

        tags_map = (
            self.state_provider.get_tags_map(experiment_id, run_id, refresh=refresh)
            or {}
        )
        deps_map = (
            self.state_provider.get_dependencies_map(
                experiment_id, run_id, refresh=refresh
            )
            or {}
        )
        job_info = (
            self.state_provider.get_experiment_job_info(
                experiment_id, run_id, refresh=refresh
            )
            or {}
        )
        experiment = self.state_provider.get_experiment(experiment_id)

        def serialize(job: BaseJob) -> dict[str, Any]:
            jid = job.identifier
            info = job_info.get(jid)
            submitted = (
                serialize_timestamp(info.timestamp)
                if info and info.timestamp is not None
                else None
            )
            return serialize_job(
                job,
                tags=list(tags_map.get(jid, {}).items()),
                depends_on=deps_map.get(jid, []),
                experiment_ids=[experiment_id],
                submitted=submitted,
                experiment=experiment,
                provider=self.state_provider,
            )

        for jobs in self.state_provider.iter_jobs(
            experiment_id, run_id, refresh=refresh
        ):
            yield [serialize(job) for job in jobs]

    async def _in_thread(self, function, *args):
        """Run blocking state provider reads outside the event loop

        They can take a while (e.g. over SSH): the other connections, and the
        messages already sent on this one, are not held up meanwhile.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, function, *args)

    async def _iterate_in_thread(self, function, *args) -> AsyncIterator[Any]:
        """The items of the iterator returned by ``function(*args)``, read
        outside the event loop (see :meth:`_in_thread`) as they come

        The reading stops when the iteration does (e.g. the connection is
        closed).
        """
        loop = asyncio.get_running_loop()
        items: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()

        def put(item, error=None):
            try:
                loop.call_soon_threadsafe(items.put_nowait, (item, error))
            except RuntimeError:  # the event loop is closed
                stop.set()

        def produce():
            try:
                for item in function(*args):
                    if stop.is_set():
                        return
                    put(item)
            except Exception as e:
                put(_END, e)
            else:
                put(_END)

        loop.run_in_executor(None, produce)
        try:
            while True:
                item, error = await items.get()
                if item is _END:
                    if error is not None:
                        raise error
                    return
                yield item
        finally:
            stop.set()

    def _job_batches(
        self, experiment_id: str | None, run_id: str | None, refresh: bool
    ) -> Iterator[list[dict[str, Any]]]:
        """Jobs of an experiment run (or of all the experiments), by batches
        as they are read"""
        if experiment_id:
            yield from self._experiment_job_batches(
                experiment_id, run_id, refresh=refresh
            )
        elif self._scheduler:
            # Active mode: get jobs from scheduler (live Job objects)
            yield [serialize_live_job(job) for job in self._scheduler.jobs.values()]
        else:
            # Monitoring mode: get from state provider (MockJob objects)
            for exp in self.state_provider.get_experiments(refresh=refresh):
                yield from self._experiment_job_batches(
                    exp.experiment_id, refresh=refresh
                )

    async def _send_jobs(
        self, websocket: WebSocket, payload: dict[str, Any], *, refresh: bool
    ):
        """Send the jobs by batches as they are read (``jobs.add``), then
        ``jobs.loaded`` (also when reading them failed)"""
        # The connection now watches this experiment (all without one); set
        # first, so that a remote provider receives its events when reading
        experiment_id = payload.get("experimentId")
        run_id = payload.get("runId")
        event_filter = self.filters.get(websocket)
        if event_filter is not None:
            event_filter.watch(None if experiment_id is None else {experiment_id})
            await self._in_thread(self._update_watch)

        # The request, as sent by the client (which tells its answers apart)
        request = {"experimentId": experiment_id, "runId": run_id}
        try:
            async for jobs in self._iterate_in_thread(
                self._job_batches, experiment_id, run_id, refresh
            ):
                if event_filter is not None:
                    event_filter.add_jobs(job["jobId"] for job in jobs)
                await websocket.send_json(
                    {"type": "jobs.add", "payload": {**request, "jobs": jobs}}
                )
        finally:
            await websocket.send_json({"type": "jobs.loaded", "payload": request})

    async def _handle_jobs(self, websocket: WebSocket, payload: dict[str, Any]):
        """Send the jobs of an experiment run (all experiments by default)

        Answered from the state provider cache: the client asks for the jobs of
        the experiment it shows, when it shows it.
        """
        await self._send_jobs(websocket, payload, refresh=False)

    async def _handle_refresh(self, websocket: WebSocket, payload: dict[str, Any]):
        """Handle refresh request - send all jobs for experiment(s)

        This is an explicit client refresh: the state provider re-reads the
        state instead of answering from its cache.
        """
        await self._send_jobs(websocket, payload, refresh=True)

    async def _handle_experiments(self, websocket: WebSocket, payload: dict[str, Any]):
        """Handle experiments request - send all experiments

        The list ends with ``experiments.loaded``, so that the client can tell
        an empty workspace from a list still loading (slow over SSH).
        """

        def serialize():
            return [
                serialize_experiment(e, provider=self.state_provider)
                for e in self.state_provider.get_experiments()
            ]

        for experiment in await self._in_thread(serialize):
            await websocket.send_json({"type": "experiment.add", "payload": experiment})
        await websocket.send_json({"type": "experiments.loaded"})

    async def _handle_services(self, websocket: WebSocket, payload: dict[str, Any]):
        """Send the services of an experiment (the started ones by default)

        Read through the state provider, as the TUI does, so that services are
        listed (and can be started) without a running experiment. Without an
        experiment, only the started services (shown on every page) are sent.
        """
        experiment_id = payload.get("experimentId")
        run_id = payload.get("runId")
        if experiment_id:
            services = await self._in_thread(
                self.state_provider.get_services, experiment_id, run_id
            )
        else:
            services = await self._in_thread(self.state_provider.get_started_services)
        for service in services:
            await websocket.send_json(
                {"type": "service.add", "payload": serialize_service(service)}
            )

    async def _handle_job_details(self, websocket: WebSocket, payload: dict[str, Any]):
        """Handle job details request

        The details add to the job state what is only read when the job is
        shown: the live process information and the failure details.
        """
        job_id = payload.get("jobId")
        task_id = payload.get("taskId")

        def failure(job: BaseJob) -> dict[str, Any] | None:
            try:
                details = self.state_provider.get_failure_details(job)
            except Exception:
                logger.warning(
                    "Could not read the failure of %s", job_id, exc_info=True
                )
                return None
            return details.state_dict() if details is not None else None

        if self._scheduler and job_id in self._scheduler.jobs:
            # Get from scheduler (live Job)
            job = self._scheduler.jobs[job_id]

            def details():
                # Enrich with the process information (running or not)
                try:
                    process_info = self._scheduler.get_process_info(job)
                except Exception:
                    process_info = None
                update = serialize_live_job(job, process_info=process_info)
                update["failure"] = failure(job)
                return update

        elif task_id:
            # Get from state provider (MockJob)
            def details():
                job = self.state_provider.get_job(task_id, job_id)
                if job is None:
                    return None
                # Enrich with live process info (cpu/memory/threads) when
                # the provider supports it.
                try:
                    process_info = self.state_provider.get_process_info(job)
                except Exception:
                    process_info = None
                update = serialize_job_update(
                    job, process_info=process_info, provider=self.state_provider
                )
                update["failure"] = failure(job)
                return update

        else:
            return

        update = await self._in_thread(details)
        if update is not None:
            await websocket.send_json({"type": "job.update", "payload": update})

    async def _notify_outcome(self, websocket: WebSocket, operation) -> Outcome:
        """Run a job operation (blocking) and show its outcome as a toast"""
        loop = asyncio.get_running_loop()
        outcome = await loop.run_in_executor(None, operation)
        await self._notify(
            websocket, _TOAST_SEVERITY[outcome.severity], outcome.message
        )
        return outcome

    async def _handle_job_kill(self, websocket: WebSocket, payload: dict[str, Any]):
        """Kill a job"""
        job = self._lookup_job(payload)
        if job is None:
            await self._notify(websocket, "danger", "Job not found")
            return
        await self._notify_outcome(
            websocket, lambda: job_operations.kill_job(self.state_provider, job)
        )

    async def _handle_job_delete(self, websocket: WebSocket, payload: dict[str, Any]):
        """Delete a job (removes the job directory from disk)"""
        job = self._lookup_job(payload)
        if job is None:
            await self._notify(websocket, "danger", "Job not found")
            return
        outcome = await self._notify_outcome(
            websocket, lambda: job_operations.delete_job(self.state_provider, job)
        )
        if outcome.ok:
            await self.broadcast("job.removed", {"jobId": job.identifier})

    def _filter_scopes(
        self, experiment_id: str | None, run_id: str | None
    ) -> list[tuple[str, str | None]]:
        """(experiment, run) pairs a filter applies to: the displayed run, or
        the current run of every experiment"""
        if experiment_id:
            return [(experiment_id, run_id)]
        return [
            (exp.experiment_id, None) for exp in self.state_provider.get_experiments()
        ]

    def _filter_job_ids(
        self, query: str, experiment_id: str | None, run_id: str | None
    ) -> list[str]:
        """Identifiers of the jobs matching a filter expression

        Uses the same filter DSL (and the same per-run tags) as the TUI search
        bar, so that both interfaces select the same jobs. Without an
        experiment, a job matches if it matches within any experiment (tags are
        experiment-specific). Answers come from the provider's query cache.

        Raises:
            pyparsing.ParseException: if the query is invalid
        """
        from experimaestro.cli.filter import FilterContext, createFilter

        ctx = FilterContext()
        filter_fn = createFilter(query, ctx)

        matched: list[str] = []
        seen: set[str] = set()
        for exp_id, scope_run_id in self._filter_scopes(experiment_id, run_id):
            ctx.tags_map = self.state_provider.get_tags_map(exp_id, scope_run_id) or {}
            for job in self.state_provider.get_jobs(exp_id, run_id=scope_run_id):
                if job.identifier not in seen and filter_fn(job):
                    seen.add(job.identifier)
                    matched.append(job.identifier)
        return matched

    async def _handle_jobs_filter(self, websocket: WebSocket, payload: dict[str, Any]):
        """Evaluate a job filter expression server-side (shared DSL with the TUI)"""
        query = (payload.get("query") or "").strip()
        response: dict[str, Any] = {
            "requestId": payload.get("requestId"),
            "query": query,
            "jobIds": None,
            "error": None,
        }
        if query:
            loop = asyncio.get_running_loop()
            try:
                response["jobIds"] = await loop.run_in_executor(
                    None,
                    self._filter_job_ids,
                    query,
                    payload.get("experimentId"),
                    payload.get("runId"),
                )
            except Exception as e:
                response["error"] = f"Invalid query: {e}"
        await websocket.send_json({"type": "jobs.filter", "payload": response})

    def _complete_filter(
        self,
        query: str,
        cursor: int | None,
        experiment_id: str | None,
        run_id: str | None,
    ) -> dict[str, Any]:
        """Completions of a filter expression, with the task identifiers and
        tags of the displayed jobs (from the provider's query cache)"""
        from experimaestro.cli.filter import FilterVocabulary, complete_filter

        vocabulary = FilterVocabulary()
        for exp_id, scope_run_id in self._filter_scopes(experiment_id, run_id):
            vocabulary.add_jobs(
                self.state_provider.get_jobs(exp_id, run_id=scope_run_id),
                self.state_provider.get_tags_map(exp_id, scope_run_id) or {},
            )
        return complete_filter(query, cursor, vocabulary).to_dict()

    async def _handle_jobs_complete(
        self, websocket: WebSocket, payload: dict[str, Any]
    ):
        """Completions of a filter expression at the cursor position"""
        query = payload.get("query") or ""
        cursor = payload.get("cursor")
        response: dict[str, Any] = {
            "requestId": payload.get("requestId"),
            "start": cursor or 0,
            "end": cursor or 0,
            "items": [],
        }
        loop = asyncio.get_running_loop()
        try:
            response.update(
                await loop.run_in_executor(
                    None,
                    self._complete_filter,
                    query,
                    cursor if isinstance(cursor, int) else None,
                    payload.get("experimentId"),
                    payload.get("runId"),
                )
            )
        except Exception:
            logger.exception("Error while completing the filter %r", query)
        await websocket.send_json({"type": "jobs.complete", "payload": response})

    def _experiment_graph(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Graph of an experiment run with the requested view"""
        from experimaestro.ui.graph import load_experiment_graph

        graph = load_experiment_graph(
            self.state_provider, payload["experimentId"], payload.get("runId")
        )
        config = payload.get("config")
        if config is not None and not 0 <= config < len(graph.configs):
            config = None
        view = graph.view(
            config,
            tasks_only=bool(payload.get("tasksOnly")),
            stack=bool(payload.get("stack", True)),
        )
        return {"graph": graph.state_dict(), "view": view.state_dict(graph.index())}

    async def _handle_experiments_carbon(
        self, websocket: WebSocket, payload: dict[str, Any]
    ):
        """Carbon totals of the groups of experiments shown by the client (the
        grouping is done by the client; each job is counted once per group)"""
        loop = asyncio.get_running_loop()
        try:
            totals = await loop.run_in_executor(
                None,
                self.state_provider.get_carbon_totals,
                payload.get("groups") or {},
            )
        except Exception as e:
            logger.warning("Could not read the carbon totals: %s", e)
            totals = {}
        await websocket.send_json(
            {
                "type": "experiments.carbon",
                "payload": {
                    "requestId": payload.get("requestId"),
                    "totals": {
                        name: {
                            "co2kg": total.co2_kg,
                            "energyKwh": total.energy_kwh,
                            "jobCount": total.job_count,
                        }
                        for name, total in totals.items()
                    },
                },
            }
        )

    async def _handle_experiment_graph(
        self, websocket: WebSocket, payload: dict[str, Any]
    ):
        """Dependency graph of an experiment run (see experimaestro.ui.graph)"""
        response: dict[str, Any] = {"requestId": payload.get("requestId")}
        loop = asyncio.get_running_loop()
        try:
            response.update(
                await loop.run_in_executor(None, self._experiment_graph, payload)
            )
        except FileNotFoundError:
            response["error"] = "No dependency graph recorded for this run"
        except RemoteMethodNotSupported as e:
            # Expected with an older remote experimaestro: no traceback
            response["error"] = f"No dependency graph: {e}"
        except Exception as e:
            logger.exception("Could not build the experiment graph")
            response["error"] = f"Could not build the graph: {e}"
        await websocket.send_json({"type": "experiment.graph", "payload": response})

    async def _notify(self, websocket: WebSocket, severity: str, message: str):
        """Send a user-facing notification (shown as a toast)"""
        await websocket.send_json(
            {"type": "notify", "payload": {"severity": severity, "message": message}}
        )

    async def _handle_experiment_kill(
        self, websocket: WebSocket, payload: dict[str, Any]
    ):
        """Kill all the running jobs of an experiment"""
        experiment_id = payload.get("experimentId")
        if not experiment_id:
            return
        await self._notify_outcome(
            websocket,
            lambda: job_operations.kill_experiment(self.state_provider, experiment_id),
        )

    async def _handle_experiment_delete(
        self, websocket: WebSocket, payload: dict[str, Any]
    ):
        """Delete an experiment (its job directories are kept)"""
        experiment_id = payload.get("experimentId")
        if not experiment_id:
            return
        outcome = await self._notify_outcome(
            websocket,
            lambda: job_operations.delete_experiment(
                self.state_provider, experiment_id
            ),
        )
        if outcome.ok:
            await self.broadcast("experiment.removed", {"experimentId": experiment_id})

    async def _handle_experiment_runs(
        self, websocket: WebSocket, payload: dict[str, Any]
    ):
        """Handle run-history request for an experiment."""
        experiment_id = payload.get("experimentId")
        if not experiment_id:
            return

        def serialize():
            runs = self.state_provider.get_experiment_runs(experiment_id) or []
            current = self.state_provider.get_current_run(experiment_id)
            return [
                serialize_run(r, current, provider=self.state_provider) for r in runs
            ]

        runs = await self._in_thread(serialize)
        await websocket.send_json(
            {
                "type": "experiment.runs",
                "payload": {"experimentId": experiment_id, "runs": runs},
            }
        )

    async def _handle_service_start(
        self, websocket: WebSocket, payload: dict[str, Any]
    ):
        """Start a service (see scheduler/service_operations.py)"""
        service = await self._lookup_service(websocket, payload)
        if service is None:
            return
        if refusal := service_operations.check_start_service(service):
            await self._notify(
                websocket, _TOAST_SEVERITY[refusal.severity], refusal.message
            )
            return
        service.set_starting()
        await self.broadcast("service.update", serialize_service(service))

        # Updates while the files of the service are synchronized
        loop = asyncio.get_running_loop()

        def on_status_change():
            asyncio.run_coroutine_threadsafe(
                self.broadcast("service.update", serialize_service(service)), loop
            )

        service.set_status_change_callback(on_status_change)

        # Started in the background, so that the service can be stopped while
        # starting (messages of a connection are handled one at a time)
        task = asyncio.create_task(self._start_service(websocket, service))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _start_service(self, websocket: WebSocket, service: BaseService):
        try:
            await self._notify_outcome(
                websocket, lambda: service_operations.start_service(service)
            )
        except Exception as e:
            # E.g. the connection was closed while starting
            logger.warning("Service %s start: %s", service.id, e)
        await self.broadcast("service.update", serialize_service(service))

    async def _handle_service_stop(self, websocket: WebSocket, payload: dict[str, Any]):
        """Stop a service (see scheduler/service_operations.py)"""
        service = await self._lookup_service(websocket, payload)
        if service is None:
            return
        await self._notify_outcome(
            websocket, lambda: service_operations.stop_service(service)
        )
        await self.broadcast("service.update", serialize_service(service))

    async def _lookup_service(
        self, websocket: WebSocket, payload: dict[str, Any]
    ) -> BaseService | None:
        """Service designated by a request (``experimentId``, optional ``runId``, and ``id``)"""
        service = service_operations.find_service(
            self.state_provider,
            payload.get("experimentId"),
            payload.get("id"),
            run_id=payload.get("runId"),
        )
        if service is None:
            await self._notify(
                websocket, "danger", f"Service {payload.get('id')} not found"
            )
        return service

    async def _handle_warnings(self, websocket: WebSocket, payload: dict[str, Any]):
        """Send all unresolved warnings."""
        warnings = await self._in_thread(self.state_provider.get_unresolved_warnings)
        for warning in warnings:
            await websocket.send_json(
                {"type": "warning.add", "payload": serialize_warning(warning)}
            )

    async def _handle_warning_action(
        self, websocket: WebSocket, payload: dict[str, Any]
    ):
        """Execute a warning action."""
        await self._in_thread(
            self.state_provider.execute_warning_action,
            payload.get("warningKey", ""),
            payload.get("actionKey", ""),
            payload.get("experimentId", ""),
            payload.get("runId", ""),
        )
        await websocket.send_json(
            {
                "type": "warning.resolved",
                "payload": {"warningKey": payload.get("warningKey", "")},
            }
        )

    async def _handle_actions(self, websocket: WebSocket, payload: dict[str, Any]):
        """Send the actions declared by an experiment run (the current run by
        default), or by the current runs of all the experiments."""
        experiment_id = payload.get("experimentId")
        run_id = payload.get("runId") or None

        def gather() -> list[dict[str, Any]]:
            if experiment_id:
                scopes = [(experiment_id, run_id)]
            else:
                scopes = [
                    (exp.experiment_id, None)
                    for exp in self.state_provider.get_experiments()
                ]
            serialized = []
            for exp_id, scope_run_id in scopes:
                past = action_operations.is_past_run(
                    self.state_provider, exp_id, scope_run_id
                )
                run = action_operations.run_experiment(
                    self.state_provider, exp_id, scope_run_id
                )
                if run is None:
                    continue
                serialized.extend(
                    serialize_action(action, exp_id, run.run_id, past)
                    for action in run.actions.values()
                )
            return serialized

        for action in await self._in_thread(gather):
            await websocket.send_json({"type": "action.add", "payload": action})

    async def _handle_action_execute(
        self, websocket: WebSocket, payload: dict[str, Any]
    ):
        """Execute an action of an experiment run (the current run by default),
        prompting the frontend for any missing inputs.

        The client confirms the execution of the action of a former run before
        sending this request.
        """
        from experimaestro.webui.actions import WebInteraction, ActionInputRequired

        experiment_id = payload.get("experimentId")
        run_id = payload.get("runId") or None
        action_id = payload.get("actionId")
        inputs = payload.get("inputs") or {}

        if (
            not experiment_id
            or self.state_provider.get_experiment(experiment_id) is None
        ):
            await websocket.send_json(
                {"type": "error", "payload": {"message": "Experiment not found"}}
            )
            return

        def run():
            action = action_operations.load_action(
                self.state_provider, experiment_id, action_id, run_id
            )
            action.execute(WebInteraction(inputs))

        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(None, run)
            await websocket.send_json(
                {
                    "type": "action.result",
                    "payload": {"actionId": action_id, "ok": True},
                }
            )
        except ActionInputRequired as e:
            await websocket.send_json(
                {
                    "type": "action.prompt",
                    "payload": {
                        "actionId": action_id,
                        "experimentId": experiment_id,
                        "runId": run_id or "",
                        "field": e.field,
                        "inputs": inputs,
                    },
                }
            )
        except Exception as e:
            logger.warning("Action %s failed: %s", action_id, e)
            await websocket.send_json(
                {
                    "type": "action.result",
                    "payload": {"actionId": action_id, "ok": False, "error": str(e)},
                }
            )

    async def _handle_orphans(self, websocket: WebSocket, payload: dict[str, Any]):
        """Send orphan/stray jobs with their on-disk sizes."""
        loop = asyncio.get_running_loop()

        def gather():
            orphans = self.state_provider.get_orphan_jobs() or []
            stray_ids = {
                j.identifier for j in (self.state_provider.get_stray_jobs() or [])
            }
            return [
                serialize_orphan_job(
                    j, j.identifier in stray_ids, provider=self.state_provider
                )
                for j in orphans
            ]

        jobs = await loop.run_in_executor(None, gather)
        await websocket.send_json({"type": "orphans", "payload": {"jobs": jobs}})

    async def _handle_orphan_kill(self, websocket: WebSocket, payload: dict[str, Any]):
        """Kill an orphan/stray job"""
        await self._handle_job_kill(websocket, payload)

    async def _handle_orphan_delete(
        self, websocket: WebSocket, payload: dict[str, Any]
    ):
        """Delete an orphan job from disk"""
        job = self._lookup_job(payload)
        if job is None:
            await self._notify(websocket, "danger", "Job not found")
            return
        outcome = await self._notify_outcome(
            websocket, lambda: job_operations.delete_job(self.state_provider, job)
        )
        if outcome.ok:
            await websocket.send_json(
                {"type": "orphan.removed", "payload": {"jobId": job.identifier}}
            )

    async def _handle_orphans_kill(self, websocket: WebSocket, payload: dict[str, Any]):
        """Kill every stray (running orphan) job, then send the updated list"""
        await self._notify_outcome(
            websocket,
            lambda: job_operations.kill_stray_jobs(self.state_provider),
        )
        await self._handle_orphans(websocket, payload)

    async def _handle_orphans_delete(
        self, websocket: WebSocket, payload: dict[str, Any]
    ):
        """Delete every finished orphan job, then send the updated list"""
        await self._notify_outcome(
            websocket,
            lambda: job_operations.delete_jobs(
                self.state_provider,
                self.state_provider.get_orphan_jobs(),
                nothing="No deletable orphan jobs",
            ),
        )
        await self._handle_orphans(websocket, payload)

    def _lookup_job(self, payload: dict[str, Any]):
        task_id = payload.get("taskId")
        job_id = payload.get("jobId")
        if not task_id or not job_id:
            return None
        return self.state_provider.get_job(task_id, job_id)

    async def _handle_quit(self, websocket: WebSocket, payload: dict[str, Any]):
        """Handle quit request from web interface"""
        # Get server reference to trigger quit
        # This is called from app context where server is available
        from experimaestro.webui.server import WebUIServer

        if WebUIServer._instance:
            WebUIServer._instance.request_quit()
