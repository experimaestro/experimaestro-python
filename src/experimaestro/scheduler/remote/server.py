"""State provider server

JSON-RPC server answering the requests of a
:class:`~experimaestro.scheduler.remote.client.RemoteStateProviderClient`
about a workspace, on a byte stream (its standard input and output when run
over SSH), and sending it the events of the workspace.

The requests are the remote methods of the state providers (see
:mod:`~experimaestro.scheduler.remote.remote_method`), answered by the
server's provider; ``get_sync_info`` (the handshake) and ``watch`` are
handled here.

Usage:
    experimaestro experiments monitor-server --workdir /path/to/workspace
"""

import logging
import sys
import threading
import time
from importlib.metadata import version as get_package_version
from pathlib import Path, PurePosixPath
from typing import IO, TYPE_CHECKING, Any
from collections.abc import Callable

from experimaestro.scheduler.event_filter import EventFilter
from experimaestro.scheduler.state_status import EventBase
from experimaestro.scheduler.remote.codec import CodecContext, Entity
from experimaestro.scheduler.remote.remote_method import (
    RAISE,
    RemoteMethodSpec,
    remote_methods,
)
from experimaestro.scheduler.remote.protocol import (
    JobNotFoundError,
    RPCMethod,
    RPCRequest,
    NotificationMethod,
    parse_message,
    create_success_response,
    create_error_response,
    create_notification,
    PARSE_ERROR,
    METHOD_NOT_FOUND,
    INVALID_PARAMS,
    INTERNAL_ERROR,
    PERMISSION_DENIED,
    WORKSPACE_NOT_FOUND,
    PROTOCOL_VERSION,
    format_size,
    notification_kind,
    trace,
    trace_payload,
)

if TYPE_CHECKING:
    from experimaestro.scheduler.state_provider import StateProvider

logger = logging.getLogger("xpm.remote.server")


class _Answer(CodecContext):
    """Encodes the answer to a request (following the options of its method)"""

    def __init__(self, server: "StateProviderServer", spec: RemoteMethodSpec):
        self.server = server
        self.spec = spec

    def encode_entity(self, kind: Entity, value: Any) -> Any:
        match kind:
            case Entity.JOB:
                return value.state_dict()
            case Entity.EXPERIMENT:
                return self.server.experiment_to_dict(
                    value, summary=self.spec.options.get("experiments") == "summary"
                )
            case Entity.SERVICE:
                return value.full_state_dict()

    def decode_entity(self, kind: Entity, raw: Any) -> Any:
        if kind != Entity.JOB:
            raise TypeError(f"A {kind.value} cannot be given to a remote method")
        job = self.server.provider.get_job(raw["task_id"], raw["job_id"])
        if job is None:
            raise JobNotFoundError(f"Job {raw['task_id']}/{raw['job_id']} not found")
        return job

    def encode_path(self, path: Path) -> str:
        return str(path)

    def decode_path(self, raw: str) -> Path:
        return self.server.workspace_file(raw)


class StateProviderServer:
    """JSON-RPC server answering the requests about a workspace

    It reads the requests from ``stdin`` and writes the answers, and the
    events of the workspace (as notifications), to ``stdout``.

    Thread safety:
    - Writes to stdout are serialized with a lock
    - The requests are read and answered in the thread calling :meth:`start`
    - Event notifications may come from the state provider's threads
    """

    def __init__(
        self,
        workspace_path: Path,
        stdin: IO[bytes] = None,
        stdout: IO[bytes] = None,
        provider: "StateProvider | None" = None,
    ):
        """Initialize the server

        Args:
            workspace_path: Path to the workspace directory
            stdin: Input stream for reading requests (default: sys.stdin.buffer)
            stdout: Output stream for writing responses (default: sys.stdout.buffer)
            provider: Provider answering the requests (default: the
                workspace's :class:`WorkspaceStateProvider`, created on start)
        """
        self.workspace_path = workspace_path
        self.stdin = stdin if stdin is not None else sys.stdin.buffer
        self.stdout = stdout if stdout is not None else sys.stdout.buffer
        self.provider = provider
        self._running = False
        self._write_lock = threading.Lock()
        #: Events the client watches (all of them until it says otherwise);
        #: the client keeps the job counts of all the experiments up to date
        self._event_filter = EventFilter(job_counts=True)

        #: Request handlers, called with the parameters and the request id
        self._handlers: dict[str, Callable[[dict, int], Any]] = {
            name: self._remote_handler(spec) for name, spec in remote_methods().items()
        }
        self._handlers[RPCMethod.GET_SYNC_INFO.value] = lambda params, _: (
            self._handle_get_sync_info(params)
        )
        self._handlers[RPCMethod.WATCH.value] = lambda params, _: self._handle_watch(
            params
        )

    def start(self):
        """Start the server and begin processing requests

        This method blocks until the server is stopped or stdin is closed.
        """
        if self.provider is None:
            if not self.workspace_path.exists():
                logger.error("Workspace path does not exist: %s", self.workspace_path)
                self._send_error_and_exit(
                    WORKSPACE_NOT_FOUND,
                    f"Workspace path does not exist: {self.workspace_path}",
                )
                return

            from experimaestro.scheduler.workspace_state_provider import (
                WorkspaceStateProvider,
            )

            try:
                self.provider = WorkspaceStateProvider.get_instance(self.workspace_path)
            except Exception as e:
                logger.exception("Failed to initialize state provider")
                self._send_error_and_exit(INTERNAL_ERROR, f"Failed to initialize: {e}")
                return

        self.provider.add_listener(self._on_state_event)
        self._running = True
        logger.info("State provider server started for %s", self.workspace_path)

        try:
            self._read_loop()
        finally:
            self.stop()

    def stop(self):
        """Stop the server and clean up resources"""
        if not self._running:
            return
        self._running = False

        if self.provider is not None:
            try:
                self.provider.remove_listener(self._on_state_event)
            except Exception:
                pass

        try:
            self._send_notification(
                NotificationMethod.SHUTDOWN, {"reason": "server_shutdown"}
            )
        except Exception:
            pass

        logger.info("State provider server stopped")

    def _read_loop(self):
        """Main loop: read JSON-RPC requests from stdin and process them"""
        while self._running:
            try:
                line = self.stdin.readline()
                if not line:
                    logger.debug("stdin closed, stopping server")
                    break

                line_str = line.decode("utf-8").strip()
                if not line_str:
                    continue

                self._process_request(line_str)

            except Exception as e:
                logger.exception("Error in read loop: %s", e)
                if isinstance(e, (OSError, ValueError)) and self.stdin.closed:
                    break

    def _process_request(self, line: str):
        """Process a single JSON-RPC request"""
        try:
            msg = parse_message(line)
        except ValueError as e:
            self._send_response(create_error_response(0, PARSE_ERROR, str(e)))
            return

        if not isinstance(msg, RPCRequest) or msg.id is None:
            logger.warning("Received non-request message: %s", type(msg).__name__)
            return

        method, params, request_id = msg.method, msg.params, msg.id
        start = time.perf_counter()
        handler = self._handlers.get(method)
        if handler is None:
            response = create_error_response(
                request_id, METHOD_NOT_FOUND, f"Unknown method: {method}"
            )
        else:
            try:
                response = create_success_response(
                    request_id, handler(params, request_id)
                )
            except TypeError as e:
                logger.exception("Invalid request %s", method)
                response = create_error_response(request_id, INVALID_PARAMS, str(e))
            except PermissionError as e:
                response = create_error_response(
                    request_id, PERMISSION_DENIED, str(e), {"type": "PermissionError"}
                )
            except Exception as e:
                logger.debug("Error handling %s", method, exc_info=True)
                response = create_error_response(
                    request_id, INTERNAL_ERROR, str(e), {"type": type(e).__name__}
                )
        # Traced before the answer is sent: the client may stop the server as
        # soon as it has the answer, and the trace would then be lost
        trace.debug(
            "%s #%s %s: %.3fs, %s",
            method,
            request_id,
            params,
            time.perf_counter() - start,
            format_size(len(response)),
        )
        self._send_response(response)

    def _send_response(self, response: str):
        """Send a JSON-RPC response (thread-safe)"""
        trace_payload.debug("sent %s", response)
        with self._write_lock:
            self.stdout.write((response + "\n").encode("utf-8"))
            self.stdout.flush()

    def _send_notification(self, method: NotificationMethod, params: dict):
        """Send a JSON-RPC notification (thread-safe)"""
        notification = create_notification(method, params)
        trace.debug(
            "notification %s: %s",
            notification_kind(method.value, params),
            format_size(len(notification)),
        )
        self._send_response(notification)

    def _send_error_and_exit(self, code: int, message: str):
        """Send an error notification and exit"""
        self._send_notification(
            NotificationMethod.SHUTDOWN,
            {"reason": "error", "code": code, "message": message},
        )

    def _on_state_event(self, event: EventBase):
        """Send the events of what the client watches (see
        :meth:`_handle_watch`) as notifications"""
        if not self._event_filter.accepts(event):
            return
        try:
            # As written to the event files (read back with from_dict)
            self._send_notification(
                NotificationMethod.STATE_EVENT,
                {"event_type": event.event_type, "data": event.to_dict()},
            )
        except Exception as e:
            logger.exception("Error sending notification: %s", e)

    # -------------------------------------------------------------------------
    # Requests
    # -------------------------------------------------------------------------

    def _remote_handler(self, spec: RemoteMethodSpec) -> Callable[[dict], Any]:
        """Handler of a remote method: decodes the arguments, calls the
        provider and encodes its answer"""

        def handle(params: dict, request_id: int) -> Any:
            answer = _Answer(self, spec)
            try:
                # (the jobs given are read when decoding)
                arguments = spec.decode_arguments(params, answer)
                result = getattr(self.provider, spec.server_attr)(**arguments)
                if spec.stream:
                    # Each item is sent as it comes; the answer then ends
                    # the stream
                    for item in result:
                        self._send_notification(
                            NotificationMethod.PARTIAL_RESULT,
                            {
                                "id": request_id,
                                "result": spec.encode_answer(item, answer),
                            },
                        )
                    return None
            except JobNotFoundError:
                if spec.missing_job is RAISE:
                    raise
                result = spec.missing_job
            return spec.encode_answer(result, answer)

        return handle

    def _handle_get_sync_info(self, params: dict) -> dict:
        """The protocol version and the methods handled (sent first by the
        client), and the resolved workspace path"""
        return {
            "protocol_version": PROTOCOL_VERSION,
            "methods": sorted(self._handlers),
            "version": get_package_version("experimaestro"),
            # Resolved, as the paths of the jobs (e.g. ~/path, symbolic links)
            "workspace_path": str(self.workspace_path.resolve()),
        }

    def _handle_watch(self, params: dict) -> None:
        """The experiments whose events the client needs

        ``experiments`` is the list of watched experiment IDs, or null for all
        of them (the default, also for clients that never send this request).
        See :class:`~experimaestro.scheduler.event_filter.EventFilter`.
        """
        experiments = params.get("experiments")
        # (from the experiments: reading the jobs themselves can take long,
        # and the client then asks for them -- streamed, see iter_jobs)
        jobs = [
            job_id
            for experiment_id in experiments or ()
            for job_id in self.provider.get_experiment_job_info(experiment_id)
        ]
        self._event_filter.watch(experiments, jobs)

    # -------------------------------------------------------------------------
    # Encoding
    # -------------------------------------------------------------------------

    def experiment_to_dict(self, exp, summary: bool = False) -> dict:
        """The state of an experiment, sent to the client

        A summary (the list of experiments, much smaller) has the number of
        runs of the experiment instead of the job information.
        """
        data = exp.state_dict()
        # The counts, for the experiments without job states
        data["total_jobs"] = exp.total_jobs
        data["finished_jobs"] = exp.finished_jobs
        data["failed_jobs"] = exp.failed_jobs
        if summary:
            try:
                data["runs_count"] = len(
                    self.provider.get_experiment_runs(exp.experiment_id)
                )
            except Exception:
                data["runs_count"] = 1
        else:
            data["job_infos"] = {
                job_id: info.to_dict() for job_id, info in exp.job_infos.items()
            }
        return data

    def workspace_file(self, path: str) -> Path:
        """A file of the workspace, given relative to it (or absolute within
        it)

        Raises:
            PermissionError: when the path is outside of the workspace
        """
        relative = PurePosixPath(path)
        if relative.is_absolute():
            # A path given as reported by the server (e.g. through a
            # symbolic link to the workspace)
            try:
                relative = PurePosixPath(
                    Path(relative).resolve().relative_to(self.workspace_path.resolve())
                )
            except ValueError:
                raise PermissionError(f"{relative} is not a path in the workspace")
        if ".." in relative.parts:
            raise PermissionError(f"{relative} is not a path in the workspace")
        return self.workspace_path / relative
