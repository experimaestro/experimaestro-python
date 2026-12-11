"""JSON-RPC 2.0 protocol utilities for remote monitoring

This module provides JSON-RPC message types, serialization utilities,
and protocol constants for communication between StateProviderServer
and RemoteStateProviderClient.

Message format: Newline-delimited JSON (one JSON object per line)
"""

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

logger = logging.getLogger("xpm.remote.protocol")

#: One line per request (with its time and answer size) and notification, on
#: both sides — enable with ``--logging xpm.remote.trace=DEBUG`` (and with
#: ``--remote-logging`` for the remote side)
trace = logging.getLogger("xpm.remote.trace")
#: The messages themselves (very verbose)
trace_payload = logging.getLogger("xpm.remote.payload")


def format_size(size: int) -> str:
    """Message size, for the trace"""
    return f"{size} B" if size < 1024 else f"{size / 1024:.1f} kB"


def notification_kind(method: str, params: dict) -> str:
    """Notification method, with the event type of state events (for the trace)"""
    method = method.removeprefix("notification.")
    event_type = params.get("event_type")
    return f"{method} {event_type}" if event_type else method


# JSON-RPC 2.0 version
JSONRPC_VERSION = "2.0"

# Remote monitoring protocol version
# Increment this when making incompatible changes to the RPC protocol
# Format: MAJOR.MINOR (e.g., "1.0", "1.1", "3.0"); the client and the server
# must have the same major version.
#
# Adding a method is not an incompatible change: the server lists the methods it
# handles (``methods`` in the ``get_sync_info`` answer), and the client refuses
# to call the others (see RemoteMethodNotSupported)
#
# 3.0: the requests are the remote methods of the state providers (see
# remote_method.py), encoded from their type hints
# 3.1: streamed answers (PARTIAL_RESULT notifications), iter_jobs
PROTOCOL_VERSION = "3.1"

#: The first experimaestro version speaking each major protocol version. When
#: the major version changes, add the next minor version after the last
#: release (e.g. 2.13 after 2.12.x, or 3.0 when it is a major release): it
#: tells which version to upgrade to.
PROTOCOL_MIN_VERSIONS = {"3": "3.0"}


def protocol_min_version(protocol_version: str) -> str | None:
    """The first experimaestro version speaking a protocol version (None
    when not recorded)"""
    return PROTOCOL_MIN_VERSIONS.get(protocol_version.split(".")[0])


# Standard JSON-RPC error codes
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

# Custom error codes
CONNECTION_ERROR = -32001
WORKSPACE_NOT_FOUND = -32002
PERMISSION_DENIED = -32003
TIMEOUT_ERROR = -32004
VERSION_MISMATCH = -32005


class NotificationMethod(str, Enum):
    """Server-to-client notification methods"""

    # Generic state event notification (serialized dataclass)
    STATE_EVENT = "notification.state_event"

    # A part of the answer to a request whose answer is streamed (``id``: the
    # request, ``result``: the part), sent before the answer itself
    PARTIAL_RESULT = "notification.partial_result"

    # Control notifications
    FILE_CHANGED = "notification.file_changed"
    SHUTDOWN = "notification.shutdown"


class RPCMethod(str, Enum):
    """Client-to-server requests handled by the server itself (the others are
    the remote methods of the state providers, see
    :mod:`~experimaestro.scheduler.remote.remote_method`)"""

    #: The protocol version, the methods handled and the workspace path
    #: (sent first by the client); kept since protocol 1.0, so that clients
    #: and servers of different versions tell the user
    GET_SYNC_INFO = "get_sync_info"
    #: The experiments whose events the client needs
    WATCH = "watch"


class RemoteMethodNotSupported(RuntimeError):
    """The remote experimaestro is too old to handle a method"""

    def __init__(self, method: str, remote_version: str | None):
        version = f" ({remote_version})" if remote_version else ""
        super().__init__(
            f"The experimaestro of the remote host{version} is too old to handle "
            f"{method}: upgrade it to the local version"
        )
        self.method = method


class RemoteError(RuntimeError):
    """An error raised by the remote server while handling a request"""

    def __init__(self, message: str, remote_type: str | None = None):
        super().__init__(message)
        #: Name of the class of the exception raised on the server
        self.remote_type = remote_type


class JobNotFoundError(LookupError):
    """A job given to a remote method does not exist on the server"""


@dataclass
class RPCError:
    """JSON-RPC error object"""

    code: int
    message: str
    data: Any | None = None

    def to_dict(self) -> dict:
        result = {"code": self.code, "message": self.message}
        if self.data is not None:
            result["data"] = self.data
        return result

    @classmethod
    def from_dict(cls, d: dict) -> "RPCError":
        return cls(code=d["code"], message=d["message"], data=d.get("data"))


@dataclass
class RPCRequest:
    """JSON-RPC request message"""

    method: str
    params: dict = field(default_factory=dict)
    id: int | None = None  # None for notifications

    def to_dict(self) -> dict:
        result: dict[str, Any] = {"jsonrpc": JSONRPC_VERSION, "method": self.method}
        if self.params:
            result["params"] = self.params
        if self.id is not None:
            result["id"] = self.id
        return result

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, d: dict) -> "RPCRequest":
        return cls(method=d["method"], params=d.get("params", {}), id=d.get("id"))


@dataclass
class RPCResponse:
    """JSON-RPC response message"""

    id: int
    result: Any | None = None
    error: RPCError | None = None

    def to_dict(self) -> dict:
        d = {"jsonrpc": JSONRPC_VERSION, "id": self.id}
        if self.error is not None:
            d["error"] = self.error.to_dict()
        else:
            d["result"] = self.result
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, d: dict) -> "RPCResponse":
        error = None
        if "error" in d:
            error = RPCError.from_dict(d["error"])
        return cls(id=d["id"], result=d.get("result"), error=error)


@dataclass
class RPCNotification:
    """JSON-RPC notification (no id, no response expected)"""

    method: str
    params: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        result: dict[str, Any] = {"jsonrpc": JSONRPC_VERSION, "method": self.method}
        if self.params:
            result["params"] = self.params
        return result

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, d: dict) -> "RPCNotification":
        return cls(method=d["method"], params=d.get("params", {}))


def parse_message(line: str) -> RPCRequest | RPCResponse | RPCNotification:
    """Parse a JSON-RPC message from a line of text

    Args:
        line: A single line of JSON text

    Returns:
        RPCRequest, RPCResponse, or RPCNotification

    Raises:
        ValueError: If the message is malformed
    """
    try:
        d = json.loads(line)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON: {e}")

    if "jsonrpc" not in d or d["jsonrpc"] != JSONRPC_VERSION:
        raise ValueError("Invalid or missing jsonrpc version")

    # Response: has "id" and either "result" or "error"
    if "result" in d or "error" in d:
        return RPCResponse.from_dict(d)

    # Request or notification: has "method"
    if "method" in d:
        if "id" in d:
            return RPCRequest.from_dict(d)
        else:
            return RPCNotification.from_dict(d)

    raise ValueError("Cannot determine message type")


def create_error_response(id: int, code: int, message: str, data: Any = None) -> str:
    """Create a JSON-RPC error response

    Args:
        id: Request ID
        code: Error code
        message: Error message
        data: Optional additional data

    Returns:
        JSON string
    """
    response = RPCResponse(id=id, error=RPCError(code=code, message=message, data=data))
    return response.to_json()


def create_success_response(id: int, result: Any) -> str:
    """Create a JSON-RPC success response

    Args:
        id: Request ID
        result: Result data

    Returns:
        JSON string
    """
    response = RPCResponse(id=id, result=result)
    return response.to_json()


def create_notification(method: str | NotificationMethod, params: dict) -> str:
    """Create a JSON-RPC notification

    Args:
        method: Notification method name
        params: Notification parameters

    Returns:
        JSON string
    """
    if isinstance(method, NotificationMethod):
        method = method.value
    notification = RPCNotification(method=method, params=params)
    return notification.to_json()


def create_request(method: str, params: dict, id: int) -> str:
    """Create a JSON-RPC request

    Args:
        method: Method name
        params: Request parameters
        id: Request ID

    Returns:
        JSON string
    """
    request = RPCRequest(method=method, params=params, id=id)
    return request.to_json()


# Serialization helpers for data types


def serialize_datetime(dt) -> str | None:
    """Serialize datetime or timestamp to ISO format string

    Handles:
    - None: returns None
    - datetime: returns ISO format string
    - float/int: treats as Unix timestamp, converts to ISO format
    - str: returns as-is (already serialized)
    """
    if dt is None:
        return None
    if isinstance(dt, str):
        return dt  # Already serialized
    if isinstance(dt, (int, float)):
        # Unix timestamp
        return datetime.fromtimestamp(dt).isoformat()
    if isinstance(dt, datetime):
        return dt.isoformat()
    # Try to convert to string as fallback
    return str(dt)


def deserialize_datetime(s: str | None) -> datetime | None:
    """Deserialize ISO format string to datetime"""
    if s is None:
        return None
    return datetime.fromisoformat(s)
