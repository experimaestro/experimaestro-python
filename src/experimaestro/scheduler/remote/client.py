"""Remote state provider client

A :class:`RemoteStateProviderClient` implements the state provider interface
for a workspace read through a remote
:class:`~experimaestro.scheduler.remote.server.StateProviderServer`, reached
through a :class:`~experimaestro.scheduler.remote.transport.Transport` (SSH:
:class:`SSHStateProviderClient`).

Its remote methods (queries and actions) are generated from the declarations
of the providers (see :mod:`~experimaestro.scheduler.remote.remote_method`);
what is written here is the connection (reconnection included), the events
sent by the server (applied to the cached answers), and the reading of the
answers into the cached jobs and experiments.

Usage:
    client = SSHStateProviderClient(host="server", remote_workspace="/path/to/workspace")
    client.connect()
    experiments = client.get_experiments()
"""

import abc
import atexit
from collections import deque
import logging
import queue
import shutil
import threading
import time
from concurrent.futures import Future, TimeoutError as FutureTimeoutError
from importlib.metadata import version as get_package_version
from pathlib import Path
from typing import TYPE_CHECKING, Any
from collections.abc import Callable, Hashable

from experimaestro.scheduler.provider_api import Derived
from experimaestro.scheduler.state_provider import (
    OfflineStateProvider,
    StateListener,
    MockJob,
    MockExperiment,
    MockService,
)
from experimaestro.scheduler.state_status import (
    CarbonMetricsEvent,
    ConnectionState,
    ConnectionStateEvent,
    EventBase,
    ExperimentEventBase,
    ExperimentJobStateEvent,
    ExperimentUpdatedEvent,
    JobEventBase,
    JobProgressEvent,
    JobStateChangedEvent,
    RunUpdatedEvent,
    ServiceStateChangedEvent,
)
from experimaestro.logs.source import LocalLogSource, LogSource, ServerLogSource
from experimaestro.scheduler.remote.cache_dir import create_cache_dir
from experimaestro.scheduler.remote.codec import CodecContext, Entity
from experimaestro.scheduler.remote.reconnect import ReconnectPolicy
from experimaestro.scheduler.remote.remote_method import (
    RemoteMethodSpec,
    remote_methods,
)
from experimaestro.scheduler.remote.transport import SSHTransport, Transport
from experimaestro.settings import ReconnectSettings
from experimaestro.scheduler.interfaces import (
    BaseService,
    ExperimentJobInformation,
)
from experimaestro.scheduler.remote.protocol import (
    JobNotFoundError,
    RemoteError,
    RemoteMethodNotSupported,
    RPCError,
    RPCMethod,
    NotificationMethod,
    RPCResponse,
    RPCNotification,
    parse_message,
    create_request,
    PROTOCOL_VERSION,
    protocol_min_version,
    format_size,
    notification_kind,
    trace,
    trace_payload,
)

if TYPE_CHECKING:
    from experimaestro.scheduler.remote.adaptive_sync import AdaptiveSynchronizer


logger = logging.getLogger("xpm.remote.client")

# Default timeout for RPC requests (seconds)
DEFAULT_TIMEOUT = 30.0

# Default time (seconds) for the remote server to start and answer: starting
# Python can be slow on the shared file systems of clusters
DEFAULT_CONNECT_TIMEOUT = 60.0


def coalesce_key(event: EventBase) -> Hashable | None:
    """The entity whose state an event updates, if a later event supersedes it

    Two events with the same key tell the new state of the same entity: only
    the latest needs to be delivered (listeners read the state from the
    provider, whose cache all the events were applied to). Events that are not
    a state update (a job submitted, a service or action added, a warning, a
    run completed, ...) have no key: they are all delivered.
    """
    match event:
        case ExperimentJobStateEvent():
            # A submission tells the job joined the experiment (job.add)
            if event.scheduler_state == "submitted":
                return None
            return (
                ExperimentJobStateEvent,
                event.experiment_id,
                event.run_id,
                event.job_id,
            )
        case JobStateChangedEvent() | JobProgressEvent() | CarbonMetricsEvent():
            return (type(event), event.job_id)
        case ServiceStateChangedEvent():
            return (ServiceStateChangedEvent, event.experiment_id, event.service_id)
        case RunUpdatedEvent():
            return (RunUpdatedEvent, event.experiment_id, event.run_id)
        case ExperimentUpdatedEvent():
            return (ExperimentUpdatedEvent, event.experiment_id)
    return None


def coalesce_events(events: list[EventBase]) -> list[EventBase]:
    """Keep the latest event of each entity (see :func:`coalesce_key`)

    The events keep their relative order; a superseded event is removed, so
    the latest one stays after everything that was notified before it (e.g. a
    job state change after the job submission).
    """
    seen: set[Hashable] = set()
    kept: list[EventBase] = []
    for event in reversed(events):
        key = coalesce_key(event)
        if key is not None:
            if key in seen:
                continue
            seen.add(key)
        kept.append(event)
    kept.reverse()
    return kept


class SSHLocalService(BaseService):
    """Local service wrapper that manages sync lifecycle for SSH remote monitoring.

    Wraps a live Service instance and manages file synchronization:
    - get_url(): starts adaptive sync for service paths, then starts the inner service
    - stop(): stops the inner service, then stops the sync

    Supports an optional callback for sync status changes to enable dynamic UI updates.
    """

    def __init__(
        self,
        inner_service: "BaseService",
        state_provider: "RemoteStateProviderClient",
        remote_paths: list[str],
        on_status_change: Callable[[], None] | None = None,
    ):
        """Initialize SSH local service wrapper.

        Args:
            inner_service: The actual live Service instance
            state_provider: SSH state provider for sync operations
            remote_paths: List of remote paths to sync for this service
            on_status_change: Optional callback invoked when sync status changes
        """
        self._inner = inner_service
        self._state_provider = state_provider
        self._remote_paths = remote_paths
        self._synchronizers: list["AdaptiveSynchronizer"] = []
        #: Synchronizers of the files the service reads outside of its paths
        #: (see :meth:`BaseService.sync_files`): directory -> (file names,
        #: synchronizer)
        self._file_synchronizers: dict[
            Path, tuple[frozenset[str], "AdaptiveSynchronizer"]
        ] = {}
        self._file_sync_lock = threading.Lock()
        self._on_status_change = on_status_change
        self._start_lock = threading.Lock()
        self._starting = False

    @property
    def id(self) -> str:
        return self._inner.id

    @property
    def experiment_id(self) -> str:
        return self._inner.experiment_id

    @property
    def run_id(self) -> str:
        return self._inner.run_id

    @property
    def state(self):
        from experimaestro.scheduler.services import ServiceState

        if self._starting:
            return ServiceState.STARTING
        return self._inner.state

    @property
    def url(self) -> str | None:
        return getattr(self._inner, "url", None)

    @property
    def log_directory(self) -> Path | None:
        return self._inner.log_directory

    @property
    def stdout(self) -> Path | None:
        return self._inner.stdout

    @property
    def stderr(self) -> Path | None:
        return self._inner.stderr

    def description(self) -> str:
        return self._inner.description()

    def state_dict(self) -> dict:
        return self._inner.state_dict()

    @property
    def sync_include_patterns(self) -> list[str] | None:
        return self._inner.sync_include_patterns

    def sync_files(self) -> list[Path]:
        return self._inner.sync_files()

    def _on_paths_synced(self, local_path: Path) -> None:
        """Called after each sync of a service path"""
        self._update_file_syncs()
        self._notify_status_change()

    def _update_file_syncs(self) -> None:
        """Synchronize the files the service reads outside of its paths

        The files are grouped by directory: one synchronizer per directory,
        restricted to the files (the job directories they are in can be
        large). A directory synchronizer is recreated when its files change.
        """
        from experimaestro.scheduler.remote.adaptive_sync import (
            AdaptiveSynchronizer,
        )

        sync_files = getattr(self._inner, "sync_files", None)
        if sync_files is None:
            return
        try:
            files = [Path(f) for f in sync_files()]
        except Exception:
            logger.exception("Could not list the files of service %s", self.id)
            return

        local_cache = self._state_provider.local_cache_dir
        directories: dict[Path, set[str]] = {}
        for file in files:
            if local_cache is None or not file.is_relative_to(local_cache):
                logger.debug("Not synchronizing %s (not in the workspace)", file)
                continue
            directories.setdefault(file.parent, set()).add(file.name)

        replaced: list["AdaptiveSynchronizer"] = []
        with self._file_sync_lock:
            if not self._synchronizers:
                # The service has been stopped
                return
            for directory, names in directories.items():
                names = frozenset(names)
                current = self._file_synchronizers.get(directory)
                if current is not None:
                    if current[0] == names:
                        continue
                    old = current[1]
                    old.request_stop()
                    self._state_provider.cancel_sync(old.remote_path)
                    replaced.append(old)
                directory.mkdir(parents=True, exist_ok=True)
                sync = AdaptiveSynchronizer(
                    sync_func=self._state_provider.sync_path,
                    remote_path=self._state_provider.translate_path(directory),
                    name=f"service:{self._inner.id}:files",
                    # Anchored: only these files, not those of sub-directories
                    include=[f"/{name}" for name in sorted(names)],
                    # The job may not have started yet
                    max_retries=0,
                )
                self._file_synchronizers[directory] = (names, sync)
                sync.start()
        for sync in replaced:
            sync.stop()

    def _notify_status_change(self) -> None:
        """Notify that sync status has changed."""
        if self._on_status_change:
            try:
                self._on_status_change()
            except Exception as e:
                logger.debug(f"Error in status change callback: {e}")

    def get_url(self) -> str:
        """Start the inner service, synchronizing its paths in the background

        The service starts right away (e.g. TensorBoard shows the runs as their
        files arrive), and can be stopped while starting or synchronizing.
        """
        from experimaestro.scheduler.services import ServiceState

        # Fast path if already running
        if self._inner.state == ServiceState.RUNNING and getattr(
            self._inner, "url", None
        ):
            return self._inner.url

        with self._start_lock:
            # Re-check under lock
            if self._inner.state == ServiceState.RUNNING and getattr(
                self._inner, "url", None
            ):
                return self._inner.url

            self._starting = True
            self._notify_status_change()

            # Start the adaptive synchronizers (the first sync included) if
            # not already started
            if not self._synchronizers:
                from experimaestro.scheduler.remote.adaptive_sync import (
                    AdaptiveSynchronizer,
                )

                include = self.sync_include_patterns
                for remote_path in self._remote_paths:
                    # The service may need the directory before the first sync
                    self._state_provider.local_path(remote_path).mkdir(
                        parents=True, exist_ok=True
                    )
                    sync = AdaptiveSynchronizer(
                        sync_func=self._state_provider.sync_path,
                        remote_path=remote_path,
                        name=f"service:{self._inner.id}",
                        include=include,
                        on_sync_start=lambda: self._notify_status_change(),
                        on_sync_complete=self._on_paths_synced,
                    )
                    # Listed before starting: the sync callback checks it
                    self._synchronizers.append(sync)
                    sync.start()

        # Start the inner service out of the lock, so that it can be stopped
        # while starting
        try:
            url = self._inner.get_url()

            # Check if service ended up in error state (e.g. process exited)
            if self._inner.state == ServiceState.ERROR:
                self._stop_syncs()

            return url
        except Exception:
            self._stop_syncs()
            raise
        finally:
            self._starting = False
            self._notify_status_change()

    @property
    def sync_status(self) -> str | None:
        """Return sync status for display."""
        if not self._synchronizers:
            return None

        # Check if any sync is actively syncing
        syncing = any(s.syncing for s in self._synchronizers)
        if syncing:
            return "⟳ Syncing"

        # Return interval of first synchronizer
        if self._synchronizers:
            interval = self._synchronizers[0].interval
            return f"✓ in {interval:.0f}s"

        return None

    @property
    def error(self) -> str | None:
        """Return error message if service failed to start."""
        return self._inner.error

    def _stop_syncs(self) -> None:
        """Stop all adaptive synchronizers, killing the running syncs"""
        with self._file_sync_lock:
            synchronizers, self._synchronizers = self._synchronizers, []
            synchronizers.extend(sync for _, sync in self._file_synchronizers.values())
            self._file_synchronizers = {}
        for sync in synchronizers:
            sync.request_stop()
        for sync in synchronizers:
            self._state_provider.cancel_sync(sync.remote_path)
        for sync in synchronizers:
            sync.stop()

    def stop(self) -> None:
        """Stop the syncs and the inner service (also while starting)"""
        self._stop_syncs()
        if hasattr(self._inner, "stop"):
            self._inner.stop()
        self._starting = False
        self._notify_status_change()


class SSHMockService(MockService):
    """MockService specialized for SSH remote monitoring.

    Extends MockService to:
    - Store reference to SSH state provider
    - Create SSHLocalService via to_service() with sync management
    - Handle path translation for remote paths
    """

    def __init__(
        self,
        service_id: str,
        description_text: str,
        state_dict_data: dict,
        state_provider: "RemoteStateProviderClient",
        service_class: str | None = None,
        experiment_id: str | None = None,
        run_id: str | None = None,
        url: str | None = None,
        state: str | None = None,
    ):
        super().__init__(
            service_id=service_id,
            description_text=description_text,
            state_dict_data=state_dict_data,
            service_class=service_class,
            experiment_id=experiment_id,
            run_id=run_id,
            url=url,
            state=state,
        )
        self._state_provider = state_provider
        self._on_status_change: Callable[[], None] | None = None

    def subservices(self) -> list[BaseService]:
        # SSHLocalService does not expose sub-services (no import to list them)
        return [self]

    def set_status_change_callback(self, callback: Callable[[], None] | None) -> None:
        """Set callback to be invoked when sync status changes.

        This should be called before to_service() to enable dynamic UI updates.
        If to_service() was already called, updates the existing SSHLocalService.
        """
        self._on_status_change = callback
        # Update existing live service if already created
        if self._live_service is not None and hasattr(
            self._live_service, "_on_status_change"
        ):
            self._live_service._on_status_change = callback

    def _extract_paths(self) -> list[str]:
        """Extract path strings from state_dict for syncing

        The log directory of the service is left out: the live service writes
        its logs locally (see :meth:`to_service`)."""
        paths = []

        def find_paths(d):
            if isinstance(d, dict):
                if "__path__" in d:
                    paths.append(d["__path__"])
                else:
                    for v in d.values():
                        find_paths(v)
            elif isinstance(d, (list, tuple)):
                for item in d:
                    find_paths(item)

        find_paths(
            {k: v for k, v in self._state_dict_data.items() if k != "log_directory"}
        )
        return paths

    def to_service(self) -> "BaseService":
        """Create an SSHLocalService that manages sync lifecycle.

        Returns:
            SSHLocalService wrapping the live service, or self if creation fails
        """
        # Return cached live service if available
        if self._live_service is not None:
            return self._live_service

        from experimaestro.scheduler.services import Service

        if not self._service_class:
            return self

        # Create path translator using state provider
        def path_translator(remote_path: str) -> Path:
            """Translate remote path to local cache path without syncing.

            Syncing is handled asynchronously when the service is started in get_url().
            """
            remote_workspace = self._state_provider.remote_workspace
            local_cache = self._state_provider.local_cache_dir
            if local_cache and remote_path.startswith(remote_workspace):
                relative = remote_path[len(remote_workspace) :].lstrip("/")
                return local_cache / relative
            return Path(remote_path)

        try:
            # Create the actual service with path translation
            inner_service = Service.from_state_dict(
                self._service_class,
                self._state_dict_data,
                path_translator,
            )
            inner_service.id = self.id

            # Set local log directory for service output
            local_cache = self._state_provider.local_cache_dir
            if local_cache:
                inner_service.log_directory = local_cache / "services" / self.id

            # Extract remote paths for sync management
            remote_paths = self._extract_paths()

            # Wrap in SSHLocalService for sync lifecycle management
            self._live_service = SSHLocalService(
                inner_service=inner_service,
                state_provider=self._state_provider,
                remote_paths=remote_paths,
                on_status_change=self._on_status_change,
            )
            return self._live_service
        except Exception as e:
            logger.warning("Failed to create live service for %s: %s", self.id, e)
            self.set_error(str(e))
            return self


class _ClientCodec(CodecContext):
    """Encodes the requests of the client, and reads the answers into its
    caches (see :mod:`~experimaestro.scheduler.remote.codec`)"""

    def __init__(self, client: "RemoteStateProviderClient"):
        self.client = client
        #: Jobs and experiments read from the answer (see _replay_events)
        self.jobs: list[MockJob] = []
        self.experiments: list[MockExperiment] = []

    def encode_entity(self, kind: Entity, value: Any) -> Any:
        if kind != Entity.JOB:
            raise TypeError(f"A {kind.value} cannot be given to a remote method")
        return {"task_id": value.task_id, "job_id": value.identifier}

    def decode_entity(self, kind: Entity, raw: Any) -> Any:
        match kind:
            case Entity.JOB:
                job = self.client._get_or_load_job(raw)
                self.jobs.append(job)
                return job
            case Entity.EXPERIMENT:
                exp = self.client._get_or_load_experiment(raw)
                self.experiments.append(exp)
                return exp
            case Entity.SERVICE:
                return self.client._dict_to_service(raw)

    def encode_path(self, path: Path) -> str:
        return self.client.remote_relative_path(path)

    def decode_path(self, raw: str) -> Path:
        return self.client.local_path(raw)


class RemoteStateProviderClient(OfflineStateProvider):
    """State provider reading a workspace through a remote
    :class:`~experimaestro.scheduler.remote.server.StateProviderServer`

    The requests are the remote methods of the providers (see
    :mod:`~experimaestro.scheduler.remote.remote_method`): their methods are
    generated (see :func:`_remote_proxy`). The answers are cached as with any
    :class:`OfflineStateProvider`, and the events sent by the server update
    the cached answers.

    Features:
    - JSON-RPC over the streams of a :class:`Transport` (SSH: the standard
      input and output of the remote server)
    - Server push notifications converted to events, delivered by batches
    - Reconnection when the connection drops (see :class:`ReconnectPolicy`)
    - On-demand copy of remote files (used by services like TensorboardService)
    """

    def __init__(
        self,
        transport: Transport,
        request_timeout: float = DEFAULT_TIMEOUT,
        reconnect: ReconnectSettings | None = None,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
    ):
        """
        Args:
            transport: Streams to the server
            request_timeout: Time (in seconds) to wait for an answer
            reconnect: Reconnection policy when the connection drops
                (defaults to :class:`ReconnectSettings` defaults)
            connect_timeout: Time (in seconds) for the remote server to start
                and answer, for the connection and each reconnection
        """
        super().__init__()

        self.transport = transport
        self.remote_workspace = transport.remote_workspace
        self.request_timeout = request_timeout

        # Session-specific temporary cache directory (created on connect)
        self._temp_dir: str | None = None
        self.local_cache_dir: Path | None = None
        self.workspace_path: Path | None = None  # For compatibility

        self._writer = None

        self._listeners: set[StateListener] = set()
        self._listener_lock = threading.Lock()

        self._response_handlers: dict[int, Future] = {}
        #: How to read the answers of the pending requests into the caches
        #: (see _call): the decoder, and the number of events received when
        #: the request was sent
        self._response_decoders: dict[int, tuple[Callable[[Any, int], Any], int]] = {}
        #: Where the parts of the streamed answers go (see _call): the
        #: decoder, the number of events received when the request was sent,
        #: and the function receiving the decoded parts
        self._partial_handlers: dict[
            int, tuple[Callable[[Any, int], Any], int, Callable[[Any], None]]
        ] = {}
        #: Method and start time of the pending requests (for the trace)
        self._pending_calls: dict[int, tuple[str, float]] = {}
        self._response_lock = threading.Lock()
        self._request_id = 0

        self._read_thread: threading.Thread | None = None
        self._notify_thread: threading.Thread | None = None
        #: Between connect() and disconnect()
        self._running = False
        #: Whether the streams of the current session can be used
        self._session_open = False
        #: Session number (incremented each time the transport is opened)
        self._session = 0
        self._connection_state = ConnectionState.DISCONNECTED
        self._state_lock = threading.Lock()
        #: Set by disconnect(), to stop reconnecting
        self._closing = threading.Event()
        self._reconnect_thread: threading.Thread | None = None
        self._connect_timeout = connect_timeout
        self.reconnect_policy = ReconnectPolicy(reconnect)

        #: Methods the server handles, and its experimaestro version (sent by
        #: the server on connection)
        self._server_methods: frozenset[str] = frozenset()
        self.remote_version: str | None = None

        #: Log sources, by local path (see log_source)
        self._server_log_sources: dict[Path, LogSource] = {}

        # Throttled notification delivery to avoid flooding UI
        self._pending_events: list[EventBase] = []
        self._pending_events_lock = threading.Lock()

        # Events about the jobs and the experiments, numbered as received:
        # those received while a request is answered are applied again to
        # the answer (see _replay_events)
        self._recent_events: deque[tuple[int, EventBase]] = deque(maxlen=10_000)
        self._events_received = 0
        self._recent_events_lock = threading.Lock()
        self._notify_interval = 2.0  # Seconds between notification batches

    @property
    def host(self) -> str:
        """Where the server runs (for the messages)"""
        return self.transport.description

    @property
    def connection_state(self) -> ConnectionState:
        return self._connection_state

    # -------------------------------------------------------------------------
    # Connection
    # -------------------------------------------------------------------------

    def connect(self, timeout: float | None = None):
        """Start the remote server and check it answers

        When the connection drops afterwards, the client reconnects on its
        own (see :class:`ReconnectPolicy`).

        Args:
            timeout: Connection timeout in seconds (of each reconnection
                attempt as well), overrides the ``connect_timeout`` given at
                creation
        """
        if self._running:
            logger.warning("Already connected")
            return

        # Create session-specific temporary cache directory
        self.local_cache_dir = create_cache_dir()
        self._temp_dir = str(self.local_cache_dir)
        self.workspace_path = self.local_cache_dir
        logger.debug("Created temporary cache directory: %s", self._temp_dir)

        # Register cleanup on exit (in case disconnect isn't called)
        atexit.register(self._cleanup_temp_dir)

        if timeout is not None:
            self._connect_timeout = timeout
        self._closing.clear()
        self._running = True

        try:
            self._open_session(self._connect_timeout)
        except Exception:
            self.disconnect()
            raise

        # Start notification thread for throttled event delivery
        self._notify_thread = threading.Thread(
            target=self._notify_loop, daemon=True, name="RemoteClient-Notify"
        )
        self._notify_thread.start()

        with self._state_lock:
            lost = not self._session_open
            if not lost:
                self._connection_state = ConnectionState.CONNECTED
        if lost:
            self.disconnect()
            raise ConnectionError(f"Connection to {self.host} lost while connecting")

    def _open_session(self, timeout: float) -> None:
        """Open the transport and check the server answers

        The watched experiments are sent to the new server.

        Raises:
            ConnectionError: when the server cannot be started or reached
        """
        reader, writer = self.transport.open()

        with self._state_lock:
            self._session += 1
            session = self._session
            self._writer = writer
            self._session_open = True

        self._read_thread = threading.Thread(
            target=self._read_loop,
            args=(session, reader),
            daemon=True,
            name="RemoteClient-Read",
        )
        self._read_thread.start()

        try:
            sync_info = self._call_sync(
                RPCMethod.GET_SYNC_INFO.value, {}, timeout=timeout
            )
        except Exception as e:
            self._close_session()
            raise ConnectionError(f"Failed to establish connection: {e}")

        server_version = str(sync_info.get("protocol_version"))
        if server_version.split(".")[0] != PROTOCOL_VERSION.split(".")[0]:
            self._close_session()
            raise ConnectionError(
                protocol_mismatch_message(
                    server_version, sync_info.get("version") or "unknown"
                )
            )

        # The resolved path of the workspace (~/path, symbolic links)
        if resolved_workspace := sync_info.get("workspace_path"):
            self.remote_workspace = resolved_workspace
            # The files are synchronized from the paths the server sends
            self.transport.resolved_workspace = resolved_workspace

        self._server_methods = frozenset(sync_info.get("methods", ()))
        self.remote_version = sync_info.get("version")
        logger.info(
            "Connected to remote workspace: %s (protocol v%s, experimaestro %s)",
            self.remote_workspace,
            server_version,
            self.remote_version,
        )

        # What the UIs declared (before the connection, or before it dropped)
        watched = self._watched()
        if watched is not None:
            self._send_watch(watched)

    def _close_session(self) -> None:
        """Close the transport of the current session, failing the pending
        requests"""
        with self._state_lock:
            self._session_open = False
            writer, self._writer = self._writer, None

        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass
        self.transport.close()

        thread = self._read_thread
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=2.0)

        self._fail_pending(ConnectionError("Disconnected"))

    def _fail_pending(self, error: Exception) -> None:
        """Fail the requests waiting for an answer"""
        with self._response_lock:
            futures = list(self._response_handlers.values())
            self._response_handlers.clear()
            self._pending_calls.clear()
            self._response_decoders.clear()
            self._partial_handlers.clear()
        for future in futures:
            if not future.done():
                future.set_exception(error)

    def _connection_lost(self, session: int, error: str) -> None:
        """Called when the messages of a session end

        Starts reconnecting when the connection was up (and not closed on
        purpose).
        """
        with self._state_lock:
            if session != self._session or not self._session_open:
                # Closed on purpose, or an older session
                return
            self._session_open = False
            reconnect = (
                self._running and self._connection_state == ConnectionState.CONNECTED
            )

        # Requests sent to the lost server will not be answered
        self._fail_pending(ConnectionError(f"Connection to {self.host} lost"))
        if not reconnect:
            return

        logger.warning("Connection to %s lost: %s", self.host, error)
        self._reconnect_thread = threading.Thread(
            target=self._reconnect_loop,
            args=(error,),
            daemon=True,
            name="RemoteClient-Reconnect",
        )
        self._reconnect_thread.start()

    def _set_connection_state(self, state: ConnectionState, **details) -> None:
        """Changes the connection state and notifies the listeners (at once)"""
        with self._state_lock:
            self._connection_state = state
        self._notify_listeners(
            ConnectionStateEvent(
                state=state.value,
                host=self.host,
                max_retries=self.reconnect_policy.max_retries,
                **details,
            )
        )

    def _reconnect_loop(self, error: str) -> None:
        """Reconnects (in a dedicated thread), following the reconnect policy

        Once reconnected, the cached answers are dropped (events were missed
        while disconnected) and the listeners told: the UIs read the state
        again.
        """
        self._close_session()
        policy = self.reconnect_policy
        while self._running:
            delay = policy.next_delay(time.monotonic())
            if delay is None:
                logger.error(
                    "Could not reconnect to %s (%d attempts within %ss): %s",
                    self.host,
                    policy.max_retries,
                    policy.settings.window,
                    error,
                )
                self._set_connection_state(
                    ConnectionState.DISCONNECTED,
                    attempt=policy.attempts(time.monotonic()),
                    error=error,
                )
                return

            attempt = policy.attempts(time.monotonic()) + 1
            self._set_connection_state(
                ConnectionState.RECONNECTING,
                attempt=attempt,
                delay=delay,
                error=error,
            )
            logger.info(
                "Reconnecting to %s in %.1fs (attempt %d/%d)",
                self.host,
                delay,
                attempt,
                policy.max_retries,
            )
            if self._closing.wait(delay):
                return

            start = time.monotonic()
            self.transport.reset()
            try:
                self._open_session(self._connect_timeout)
            except Exception as e:
                policy.attempted(start, success=False)
                error = str(e)
                logger.warning("Reconnection to %s failed: %s", self.host, error)
                continue
            policy.attempted(start, success=True)

            with self._state_lock:
                lost = not self._session_open
            if not self._running:
                self._close_session()
                return
            if lost:
                error = "connection lost right after reconnecting"
                continue

            self._resync()
            logger.info("Reconnected to %s", self.host)
            self._set_connection_state(ConnectionState.CONNECTED, attempt=attempt)
            return

    def _resync(self) -> None:
        """Drop the cached answers after a reconnection (events were missed)

        The cached objects are kept, so that the UIs keep the same instances:
        they are updated when read again. The services are kept too (their
        cache owns the live, local, service instances).
        """
        self._query_cache.drop_if(lambda key, entry: key[0] != "services")

    def disconnect(self):
        """Disconnect from the remote server"""
        self._running = False
        self._closing.set()

        reconnect_thread = self._reconnect_thread
        if (
            reconnect_thread is not None
            and reconnect_thread.is_alive()
            and reconnect_thread is not threading.current_thread()
        ):
            reconnect_thread.join(timeout=5.0)

        self._close_session()
        with self._state_lock:
            self._connection_state = ConnectionState.DISCONNECTED

        if self._notify_thread and self._notify_thread.is_alive():
            self._notify_thread.join(timeout=2.0)

        self._clear_job_cache()
        self._clear_experiment_cache_all()
        self.transport.shutdown()
        self._cleanup_temp_dir()

        logger.info("Disconnected from %s", self.host)

    def _cleanup_temp_dir(self):
        """Clean up the temporary cache directory"""
        if self._temp_dir and Path(self._temp_dir).exists():
            try:
                shutil.rmtree(self._temp_dir)
                logger.debug("Cleaned up temporary cache directory: %s", self._temp_dir)
            except Exception as e:
                logger.warning("Failed to clean up temp dir %s: %s", self._temp_dir, e)
            finally:
                self._temp_dir = None
                self.local_cache_dir = None
                try:
                    atexit.unregister(self._cleanup_temp_dir)
                except Exception:
                    pass

    def close(self):
        """Alias for disconnect() for compatibility with WorkspaceStateProvider"""
        self.disconnect()

    # -------------------------------------------------------------------------
    # Messages
    # -------------------------------------------------------------------------

    def _read_loop(self, session: int, reader):
        """Read the answers and notifications of the server (of a session)"""
        error = f"the connection to {self.host} was closed"
        try:
            while True:
                try:
                    line = reader.readline()
                    if not line:
                        logger.debug("End of the server messages")
                        break

                    line_str = line.decode("utf-8").strip()
                    if not line_str:
                        continue

                    self._process_message(line_str)

                except Exception as e:
                    if self._session_open and session == self._session:
                        logger.exception("Error in read loop: %s", e)
                    error = str(e)
                    break
        finally:
            try:
                reader.close()
            except Exception:
                pass

        self._connection_lost(session, error)

    def _process_message(self, line: str):
        """Process a single message from the server"""
        trace_payload.debug("received %s", line)
        try:
            msg = parse_message(line)
        except ValueError as e:
            logger.warning("Failed to parse message: %s", e)
            return

        if isinstance(msg, RPCResponse):
            self._handle_response(msg)
        elif isinstance(msg, RPCNotification):
            trace.debug(
                "notification %s: %s",
                notification_kind(msg.method, msg.params or {}),
                format_size(len(line)),
            )
            self._handle_notification(msg)
        else:
            logger.debug("Unexpected message type: %s", type(msg).__name__)

    def _handle_response(self, response: RPCResponse):
        """Handle a response from the server"""
        with self._response_lock:
            future = self._response_handlers.pop(response.id, None)
            call = self._pending_calls.pop(response.id, None)
            decoder = self._response_decoders.pop(response.id, None)
            self._partial_handlers.pop(response.id, None)

        if call is not None:
            method, start = call
            trace.debug(
                "%s #%s: %.3fs round trip%s",
                method,
                response.id,
                time.perf_counter() - start,
                " (error)" if response.error else "",
            )

        if future is None:
            logger.warning("Received response for unknown request ID: %s", response.id)
            return

        if response.error:
            future.set_exception(_remote_exception(response.error))
        elif decoder is None:
            future.set_result(response.result)
        else:
            # Read into the caches here, in the order of the messages: the
            # events received next are applied after the answer, not before
            # (the caller reads the result later, from another thread)
            decode, received = decoder
            try:
                with self._cache_lock:
                    result = decode(response.result, received)
            except Exception as e:
                logger.exception("Error reading the answer #%s", response.id)
                future.set_exception(e)
            else:
                future.set_result(result)

    def _handle_notification(self, notification: RPCNotification):
        """Apply the event of a notification to the cache, and queue it for
        the listeners (delivered by batches, see _notify_loop)"""
        method = notification.method
        params = notification.params

        if method == NotificationMethod.PARTIAL_RESULT.value:
            self._handle_partial_result(params)
            return

        event = self._notification_to_event(method, params)
        if event:
            with self._recent_events_lock:
                self._events_received += 1
                if isinstance(event, self._REPLAYED_EVENTS):
                    self._recent_events.append((self._events_received, event))
            with self._cache_lock:
                self._apply_event_to_cache(event)

            with self._pending_events_lock:
                self._pending_events.append(event)

        if method == NotificationMethod.SHUTDOWN.value:
            # The connection is then closed (and the client reconnects)
            logger.info("Server shutdown: %s", params.get("reason", "unknown"))

    def _handle_partial_result(self, params: dict) -> None:
        """Read a part of a streamed answer into the caches (as the answers,
        see _handle_response), and give it to the caller"""
        with self._response_lock:
            handler = self._partial_handlers.get(params.get("id"))
        if handler is None:
            # (the request failed meanwhile)
            return
        decode, received, sink = handler
        try:
            with self._cache_lock:
                part = decode(params.get("result"), received)
        except Exception as e:
            logger.exception("Error reading a part of the answer #%s", params["id"])
            part = _StreamError(e)
        sink(part)

    def _notify_loop(self):
        """Deliver the events to the listeners by batches, so that the UIs
        are not flooded by rapid state changes"""
        while self._running:
            # Woken up at once by disconnect()
            self._closing.wait(self._notify_interval)
            if not self._running:
                break
            self._deliver_pending_events()

    def _deliver_pending_events(self) -> None:
        """Notify the listeners of the events received since the last batch

        Only the latest event about each entity is delivered (see
        :func:`coalesce_events`): the events were already applied to the cache
        on reception, the listeners only need to know what to redraw.
        """
        with self._pending_events_lock:
            if not self._pending_events:
                return
            events = self._pending_events
            self._pending_events = []

        for event in coalesce_events(events):
            self._notify_listeners(event)

    def _notification_to_event(self, method: str, params: dict) -> EventBase | None:
        """Convert a notification to an event"""
        if method != NotificationMethod.STATE_EVENT.value:
            if method not in (
                NotificationMethod.SHUTDOWN.value,
                NotificationMethod.FILE_CHANGED.value,
            ):
                logger.warning("Unhandled notification method: %s", method)
            return None

        event_type = params.get("event_type")
        data = params.get("data", {})
        if not event_type:
            logger.warning("Notification missing event_type: %s", params)
            return None

        if EventBase.get_class(event_type) is None:
            logger.warning("Unknown event type: %s", event_type)
            return None

        # Through from_dict: nested dataclasses (JobTag, ProgressLevel) arrive
        # as plain dicts and must be rebuilt
        try:
            return EventBase.from_dict({**data, "event_type": event_type})
        except Exception:
            logger.exception("Error deserializing event %s", event_type)
            return None

    def _notify_listeners(self, event: EventBase):
        """Notify all registered listeners of a state event"""
        with self._listener_lock:
            listeners = list(self._listeners)

        for listener in listeners:
            try:
                listener(event)
            except Exception as e:
                logger.exception("Error in listener: %s", e)

    def _call(
        self,
        method: str,
        params: dict,
        decode: Callable[[Any, int], Any] | None = None,
        partial: tuple[Callable[[Any, int], Any], Callable[[Any], None]] | None = None,
    ) -> Future:
        """Send a request and return a Future for its answer

        Args:
            method: Request name
            params: Request parameters
            decode: Reads the answer into the cached jobs and experiments:
                called with the answer and the number of events received
                when the request was sent (see :meth:`_replay_events`), by
                the thread reading the messages of the server -- so that the
                answer and the events are applied in the order they are
                received. It must not send requests.
            partial: For a streamed answer, how to decode its parts (as
                `decode`) and the function receiving them, both called by
                the thread reading the messages of the server

        Returns:
            Future that resolves to the answer (as returned by `decode`, if
            given)
        """
        if method != RPCMethod.GET_SYNC_INFO.value and not self.supports(method):
            future = Future()
            future.set_exception(RemoteMethodNotSupported(method, self.remote_version))
            return future

        with self._state_lock:
            writer = self._writer if self._session_open else None
        if writer is None:
            future = Future()
            future.set_exception(
                ConnectionError(
                    f"Not connected to {self.host} ({self._connection_state.value})"
                )
            )
            return future

        with self._response_lock:
            self._request_id += 1
            request_id = self._request_id
            future = Future()
            self._response_handlers[request_id] = future
            self._pending_calls[request_id] = (method, time.perf_counter())
            if decode is not None:
                self._response_decoders[request_id] = (decode, self._events_received)
            if partial is not None:
                self._partial_handlers[request_id] = (
                    partial[0],
                    self._events_received,
                    partial[1],
                )

        request_json = create_request(method, params, request_id)
        try:
            writer.write((request_json + "\n").encode("utf-8"))
            writer.flush()
        except Exception as e:
            with self._response_lock:
                self._response_handlers.pop(request_id, None)
                self._pending_calls.pop(request_id, None)
                self._response_decoders.pop(request_id, None)
                self._partial_handlers.pop(request_id, None)
            future.set_exception(e)

        return future

    def _call_sync(
        self,
        method: str,
        params: dict,
        timeout: float | None = None,
        decode: Callable[[Any, int], Any] | None = None,
    ):
        """Send a request and wait for its answer (see :meth:`_call`)

        Raises:
            TimeoutError: If the request times out
            RemoteError: If the server could not answer
        """
        if timeout is None:
            timeout = self.request_timeout
        future = self._call(method, params, decode)
        try:
            return future.result(timeout=timeout)
        except FutureTimeoutError:
            raise TimeoutError(f"Request {method} timed out after {timeout}s")

    def supports(self, method: str) -> bool:
        """Whether the remote server handles a request"""
        return method in self._server_methods

    # -------------------------------------------------------------------------
    # Watched experiments
    # -------------------------------------------------------------------------

    def _watched_changed(
        self, before: frozenset[str] | None, after: frozenset[str] | None
    ) -> None:
        """Ask the server for the events of the watched experiments only

        The cached job answers about the experiments no longer watched would
        go stale (their job events are not sent anymore): they are dropped,
        with the workspace-wide job queries, and read again when asked. The
        services are kept: their cache owns the live (local) service instances.
        """
        if after is not None:

            def unwatched(key, entry) -> bool:
                if key[0] not in self._JOB_QUERIES:
                    return False
                return entry.experiment_id is None or entry.experiment_id not in after

            self._query_cache.drop_if(unwatched)

        if self._session_open:
            # Sent again on reconnection otherwise
            self._send_watch(after)

    #: Queries whose answers depend on job events
    _JOB_QUERIES = frozenset(
        {
            "jobs",
            "job",
            "all_jobs",
            "orphan_jobs",
            "stray_jobs",
            "tags_map",
            "dependencies_map",
            "experiment_job_info",
            "run_objects",
        }
    )

    def _send_watch(self, experiments: frozenset[str] | None) -> None:
        """Send the watched experiments to the server

        Not waited for: the server handles the requests in order, so the ones
        sent next are answered once the watch is applied.
        """
        future = self._call(
            RPCMethod.WATCH.value,
            {"experiments": None if experiments is None else sorted(experiments)},
        )

        def done(future):
            if error := future.exception():
                logger.warning("Could not set the watched experiments: %s", error)

        future.add_done_callback(done)

    # -------------------------------------------------------------------------
    # StateProvider interface (besides the generated remote methods)
    # -------------------------------------------------------------------------

    def add_listener(self, listener: StateListener):
        """Register a listener for state change events"""
        with self._listener_lock:
            self._listeners.add(listener)

    def remove_listener(self, listener: StateListener):
        """Unregister a listener"""
        with self._listener_lock:
            self._listeners.discard(listener)

    def _fetch_current_run(
        self, experiment_id: str, *, refresh: bool = False
    ) -> str | None:
        """The current run of an experiment (read with the experiment)"""
        return Derived.get_current_run(self, experiment_id, refresh=refresh)

    def _fetch_experiment_job_info(
        self,
        experiment_id: str,
        run_id: str | None = None,
        *,
        refresh: bool = False,
    ) -> dict[str, "ExperimentJobInformation"]:
        """Experiment-level job information of an experiment run

        Read from the run (experiments are sent with their job_infos) — not from
        the list of all experiments, which is much larger.
        """
        return Derived.get_experiment_job_info(
            self, experiment_id, run_id, refresh=refresh
        )

    @property
    def read_only(self) -> bool:
        """Client is always read-only"""
        return True

    @property
    def is_remote(self) -> bool:
        """This is a remote provider"""
        return True

    # -------------------------------------------------------------------------
    # Answers read into the caches (called by the thread reading the
    # messages of the server, with the cache lock held)
    # -------------------------------------------------------------------------

    def _get_or_load_job(self, d: dict) -> MockJob:
        """Get or load job from dict (uses base class caching)

        Jobs are cached under the same key as the one the events and the job
        submissions use (:attr:`MockJob.cache_key`), so that the events
        received from the server update the instances the UIs hold.
        """
        from experimaestro.scheduler.state_status import task_id_hash

        job_id = d.get("job_id", "")
        task_id = d.get("task_id", "")
        if not task_id or not job_id:
            # Can't cache without identifiers, just create
            return self._create_job_from_dict(d)

        return super()._get_or_load_job(f"{task_id_hash(task_id)}:{job_id}", d=d)

    def _create_job(self, full_id: str, *, d: dict) -> MockJob:
        """Create job from server dict"""
        return self._create_job_from_dict(d)

    def _on_cached_job_found(self, job: MockJob, *, d: dict) -> None:
        """Update cached job with fresh data from server"""
        self._update_job_from_dict(job, d)

    def _translate_job_path(self, d: dict) -> None:
        """Translate the remote job path of a server dict to the local cache"""
        if remote_path := d.get("path"):
            if isinstance(remote_path, str) and remote_path.startswith(
                self.remote_workspace
            ):
                relative = remote_path[len(self.remote_workspace) :].lstrip("/")
                d["path"] = self.local_cache_dir / relative
            else:
                d["path"] = Path(remote_path)

    def _create_job_from_dict(self, d: dict) -> MockJob:
        """Create a MockJob from a server dict (with path translation)"""
        self._translate_job_path(d)
        return MockJob.from_state_dict(d, self.local_cache_dir)

    def _update_job_from_dict(self, job: MockJob, d: dict) -> None:
        """Update a cached MockJob with fresh data from server

        The answer of the server is the current state of the job (possibly a
        new run of it, e.g. a failed job submitted again): it replaces the
        state, the progress and the process of the cached instance.
        """
        self._translate_job_path(d)
        job.update_from_state_dict(d)

    def _get_or_load_experiment(self, d: dict) -> MockExperiment:
        """Get or load experiment from dict (uses base class caching)"""
        experiment_id = d.get("experiment_id", "")
        run_id = d.get("run_id", "")

        if not experiment_id or not run_id:
            # Can't cache without identifiers, just create
            return self._create_experiment_from_dict(d)

        return super()._get_or_load_experiment(experiment_id, run_id, d=d)

    #: Events applied again to the answers they may be missing from (see
    #: _replay_events): those updating the cached jobs and experiments
    _REPLAYED_EVENTS = (JobEventBase, ExperimentEventBase)

    def _replay_events(
        self,
        received: int,
        *,
        jobs: list[MockJob] | None = None,
        experiments: list[MockExperiment] | None = None,
    ) -> None:
        """Apply again, to the jobs and experiments of an answer, the events
        received since its request was sent (``received`` events then)

        The server answers with the state it had when handling the request,
        which replaces the state of the cached objects: the events it sent
        meanwhile, already applied, may be missing from the answer (and
        nothing would send them again). An event the answer already took
        into account is applied twice, which changes nothing; an event older
        than the answer is followed by the events that came after it.
        """
        with self._recent_events_lock:
            events = [
                event for number, event in self._recent_events if number > received
            ]
        if not events:
            return

        jobs_by_id: dict[str, list[MockJob]] = {}
        for job in jobs or []:
            jobs_by_id.setdefault(job.identifier, []).append(job)
        experiments_by_id: dict[str, list[MockExperiment]] = {}
        for exp in experiments or []:
            experiments_by_id.setdefault(exp.experiment_id, []).append(exp)

        for event in events:
            if isinstance(event, ExperimentEventBase):
                # (each run ignores the events of the other runs)
                for exp in experiments_by_id.get(event.experiment_id, ()):
                    exp.apply_event(event)
            if isinstance(
                event, (JobStateChangedEvent, JobProgressEvent, CarbonMetricsEvent)
            ):
                for job in jobs_by_id.get(event.job_id, ()):
                    job.apply_event(event)

    def _create_experiment(
        self, experiment_id: str, run_id: str, *, d: dict
    ) -> MockExperiment:
        """Create experiment from server dict"""
        return self._create_experiment_from_dict(d)

    def _on_cached_experiment_found(self, exp: MockExperiment, *, d: dict) -> None:
        """Update cached experiment with fresh data from server"""
        self._update_experiment_from_dict(exp, d)

    def _create_experiment_from_dict(self, d: dict) -> MockExperiment:
        """Create a MockExperiment from a server dict (with path translation)"""
        if d.get("workdir"):
            remote_path = d["workdir"]
            if remote_path.startswith(self.remote_workspace):
                relative = remote_path[len(self.remote_workspace) :].lstrip("/")
                d["workdir"] = self.local_cache_dir / relative
            else:
                d["workdir"] = Path(remote_path)

        return MockExperiment.from_state_dict(d, self.local_cache_dir)

    def _update_experiment_from_dict(self, exp: MockExperiment, d: dict) -> None:
        """Update a cached MockExperiment with fresh data from server"""
        from experimaestro.scheduler.interfaces import (
            ExperimentStatus,
            deserialize_to_datetime,
        )

        if d.get("status"):
            try:
                exp._status = ExperimentStatus(d["status"])
            except ValueError:
                pass

        # Update the job states and counts: the job events received next are
        # applied to them (see OfflineStateProvider.apply_event), so the
        # states must match the counts
        # An answer without job states (e.g. from an older server) never replaces
        # the counts of the job states already known: they would go back to
        # those of status.json, which does not have the jobs of a run that has
        # not ended
        if job_states := MockExperiment.parse_job_states(d.get("job_states", {})):
            exp.set_job_states(job_states)
        elif not exp.job_states:
            if "finished_jobs" in d:
                exp._finished_jobs = d["finished_jobs"]
            if "failed_jobs" in d:
                exp._failed_jobs = d["failed_jobs"]
        if "runs_count" in d:
            exp._runs_count = d["runs_count"]
        if "total_jobs" in d:
            exp._total_jobs = d["total_jobs"]

        if d.get("started_at"):
            exp._started_at = deserialize_to_datetime(d["started_at"])
        if d.get("ended_at"):
            exp._ended_at = deserialize_to_datetime(d["ended_at"])

        # Experiments sent in full (not summaries) have their job information
        if d.get("job_infos"):
            for job_id, info_dict in d["job_infos"].items():
                exp.add_job_info(
                    ExperimentJobInformation(
                        job_id=job_id,
                        task_id=info_dict.get("task_id", ""),
                        tags=info_dict.get("tags", {}),
                        timestamp=info_dict.get("timestamp"),
                    ),
                    replace=False,
                )

    def _dict_to_service(self, d: dict) -> "SSHMockService":
        """The service of a server dict

        Its live service runs locally, on the files of the service copied
        from the remote host (see :class:`SSHLocalService`).
        """
        state_dict = d.get("state_dict", {})
        description = d.get("description", "")
        if state_dict.get("__unserializable__"):
            reason = state_dict.get("__reason__", "Service cannot be recreated")
            description = f"[{reason}]"

        return SSHMockService(
            service_id=d.get("service_id", ""),
            description_text=description,
            state_dict_data=state_dict,
            state_provider=self,
            service_class=d.get("class", ""),
            experiment_id=d.get("experiment_id"),
            run_id=d.get("run_id"),
            # The remote state and URL are ignored: the service runs locally
        )

    # -------------------------------------------------------------------------
    # Paths and files
    # -------------------------------------------------------------------------

    def remote_relative_path(self, path: Path) -> str:
        """A path of the workspace as sent to the server: relative to the
        workspace when in the local cache, otherwise as it is (a remote path,
        which the server checks)"""
        if self.local_cache_dir is not None and path.is_relative_to(
            self.local_cache_dir
        ):
            return path.relative_to(self.local_cache_dir).as_posix()
        return path.as_posix()

    def local_path(self, remote_path: str) -> Path:
        """Local cache path of a remote path"""
        relative = remote_path
        if remote_path.startswith(self.remote_workspace):
            relative = remote_path[len(self.remote_workspace) :]
        return self.local_cache_dir / relative.lstrip("/")

    def translate_path(self, path: Path) -> str:
        """The remote path of a path in the local cache"""
        if not path:
            return ""

        path_str = str(path)
        local_cache_str = str(self.local_cache_dir)
        if path_str.startswith(local_cache_str):
            relative = path_str[len(local_cache_str) :].lstrip("/")
            return f"{self.remote_workspace}/{relative}"
        return path_str

    def log_source(self, path: Path) -> LogSource:
        """Source of a log file of the remote workspace (given by its path in
        the local cache, or remote), rendered by the remote server"""
        if self.local_cache_dir is None:
            return LocalLogSource(path)
        with self._log_sources_lock:
            if (source := self._server_log_sources.get(path)) is None:
                source = ServerLogSource(self, path)
                self._server_log_sources[path] = source
            return source

    def sync_path(self, path: str, include: list[str] | None = None) -> Path | None:
        """Copy a remote path to the local cache (on demand: used by the
        services, e.g. TensorboardService)

        Args:
            path: A remote path, a path in the local cache, or a path
                relative to the workspace
            include: Filename patterns to copy (e.g., ["*.out", "*.err"]),
                everything by default

        Returns:
            Where the files were copied to, or None if the copy failed
        """
        if (
            self._connection_state != ConnectionState.CONNECTED
            or not self.local_cache_dir
        ):
            logger.warning("Cannot sync: not connected")
            return None
        return self.transport.sync_path(
            self._remote_path(path), self.local_cache_dir, include
        )

    def sync_file(self, path: Path) -> Path | None:
        if (
            self._connection_state != ConnectionState.CONNECTED
            or not self.local_cache_dir
        ):
            return None
        return self.transport.sync_file(
            self._remote_path(str(path)), self.local_cache_dir
        )

    def _remote_path(self, path: str) -> str:
        """The remote path of a remote path, of a path in the local cache, or
        of a path relative to the workspace"""
        assert self.local_cache_dir is not None
        local_cache_str = str(self.local_cache_dir)
        if path.startswith(local_cache_str):
            relative = path[len(local_cache_str) :].lstrip("/")
            return f"{self.remote_workspace}/{relative}"
        if path.startswith(self.remote_workspace):
            return path
        return f"{self.remote_workspace}/{path.lstrip('/')}"

    def cancel_sync(self, remote_path: str) -> None:
        """Kill the running copy of a remote path, if any"""
        self.transport.cancel_sync(remote_path)


def _remote_exception(error: RPCError) -> Exception:
    """The exception raised for an error answer (the same type as raised by
    the server for the common ones, e.g. PermissionError)"""
    remote_type = error.data.get("type") if isinstance(error.data, dict) else None
    if (exception_class := _REMOTE_EXCEPTIONS.get(remote_type)) is not None:
        return exception_class(error.message)
    return RemoteError(error.message, remote_type)


#: Exceptions raised by the server that the client raises as well
_REMOTE_EXCEPTIONS: dict[str, type[Exception]] = {
    "PermissionError": PermissionError,
    "FileNotFoundError": FileNotFoundError,
    "NotADirectoryError": NotADirectoryError,
    "IsADirectoryError": IsADirectoryError,
    "JobNotFoundError": JobNotFoundError,
    "NotImplementedError": NotImplementedError,
    "KeyError": KeyError,
}


class _StreamError:
    """A part of a streamed answer that could not be read"""

    def __init__(self, error: Exception):
        self.error = error


#: Ends the parts of a streamed answer
_STREAM_END = object()


def _stream_proxy(spec: RemoteMethodSpec) -> Callable:
    """The method of the client sending the request of a streamed remote
    method: it yields the parts of the answer as they are received"""
    signature = spec.signature

    def proxy(self: RemoteStateProviderClient, *args, **kwargs):
        if not self.supports(spec.name):
            # An older server: the method body (through other requests)
            yield from spec.function(self, *args, **kwargs)
            return

        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        params = spec.encode_arguments(bound.arguments, _ClientCodec(self))

        def decode(raw: Any, received: int) -> Any:
            context = _ClientCodec(self)
            value = spec.decode_answer(raw, context)
            self._replay_events(
                received, jobs=context.jobs, experiments=context.experiments
            )
            return value

        parts: queue.SimpleQueue = queue.SimpleQueue()
        future = self._call(spec.name, params, partial=(decode, parts.put))
        # (called once the parts were received: they come before the answer)
        future.add_done_callback(lambda _: parts.put(_STREAM_END))
        while True:
            try:
                # The time to wait for each part, not for the whole answer
                part = parts.get(timeout=self.request_timeout)
            except queue.Empty:
                raise TimeoutError(
                    f"Request {spec.name} timed out after {self.request_timeout}s"
                )
            if part is _STREAM_END:
                future.result()  # raises the error, if any
                return
            if isinstance(part, _StreamError):
                raise part.error
            yield part

    return proxy


def _remote_proxy(spec: RemoteMethodSpec) -> Callable:
    """The method of the client sending the request of a remote method"""
    if spec.stream:
        proxy = _stream_proxy(spec)
    else:
        proxy = _request_proxy(spec)
    proxy.__name__ = spec.attr
    proxy.__qualname__ = f"RemoteStateProviderClient.{spec.attr}"
    proxy.__doc__ = spec.function.__doc__
    # Tells the generated methods (see tests/test_provider_api.py)
    setattr(proxy, "__remote_proxy__", spec)
    return proxy


def _request_proxy(spec: RemoteMethodSpec) -> Callable:
    """The method of the client sending the request of a remote method (with
    a single answer)"""
    signature = spec.signature

    def proxy(self: RemoteStateProviderClient, *args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        params = spec.encode_arguments(bound.arguments, _ClientCodec(self))

        if spec.returns_entities:

            def decode(raw: Any, received: int) -> Any:
                context = _ClientCodec(self)
                value = spec.decode_answer(raw, context)
                self._replay_events(
                    received, jobs=context.jobs, experiments=context.experiments
                )
                return value

            return self._call_sync(spec.name, params, decode=decode)

        try:
            return spec.decode_answer(
                self._call_sync(spec.name, params), _ClientCodec(self)
            )
        finally:
            if spec.mutates and bound.arguments.get("perform", True):
                # As the local providers: the answers may have changed (the
                # events, if any, update the cached objects)
                self._query_cache.invalidate()

    return proxy


def protocol_mismatch_message(server_protocol: str, server_version: str) -> str:
    """Tells which experimaestro to upgrade (the remote or the local one),
    and to which version"""
    local = get_package_version("experimaestro")
    mismatch = (
        f"Protocol version mismatch: this experimaestro ({local}) speaks "
        f"{PROTOCOL_VERSION}, the one of the remote host ({server_version}) "
        f"speaks {server_protocol}."
    )

    def major(version: str) -> int:
        try:
            return int(version.split(".")[0])
        except ValueError:
            return 0

    if major(server_protocol) < major(PROTOCOL_VERSION):
        minimum = protocol_min_version(PROTOCOL_VERSION) or local
        return f"{mismatch} Upgrade experimaestro on the remote host to >= {minimum}."
    minimum = protocol_min_version(server_protocol) or server_version
    return f"{mismatch} Upgrade the local experimaestro to >= {minimum}."


def _add_remote_methods(cls: type) -> None:
    """Give the client the methods sending the remote requests (those it does
    not implement itself)"""
    for spec in remote_methods().values():
        if spec.attr not in vars(cls):
            setattr(cls, spec.attr, _remote_proxy(spec))
    abc.update_abstractmethods(cls)


_add_remote_methods(RemoteStateProviderClient)


class SSHStateProviderClient(RemoteStateProviderClient):
    """Remote state provider of a workspace on a host reached by SSH (see
    :class:`SSHTransport`)"""

    def __init__(
        self,
        host: str,
        remote_workspace: str,
        ssh_options: list[str] | None = None,
        remote_xpm_path: str | None = None,
        output_callback: Callable[[str], None] | None = None,
        remote_shell_init: str | None = None,
        uv_offline: bool = False,
        remote_python: str | None = None,
        force_version: bool = False,
        request_timeout: float = DEFAULT_TIMEOUT,
        remote_log_levels: str | None = None,
        reconnect: ReconnectSettings | None = None,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
    ):
        """See :class:`SSHTransport` and :class:`RemoteStateProviderClient`
        for the arguments"""
        super().__init__(
            SSHTransport(
                host,
                remote_workspace,
                ssh_options=ssh_options,
                remote_xpm_path=remote_xpm_path,
                output_callback=output_callback,
                remote_shell_init=remote_shell_init,
                uv_offline=uv_offline,
                remote_python=remote_python,
                force_version=force_version,
                remote_log_levels=remote_log_levels,
            ),
            request_timeout=request_timeout,
            reconnect=reconnect,
            connect_timeout=connect_timeout,
        )
