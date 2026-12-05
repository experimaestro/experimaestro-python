"""Where log files are read from

A :class:`LogSource` gives a log rendered as a terminal would show it, by
slices (:meth:`LogSource.read_slice`, see
:func:`~experimaestro.logs.reader.read_log_slice`), used by the TUI and the
web UI.

The log of a remote workspace is rendered by the remote server
(:class:`ServerLogSource`): only the lines shown cross the network, not the
bytes of the progress bars that rewrite them. Other logs are rendered here
from their bytes (:class:`ByteLogSource`), read from a local file
(:class:`LocalLogSource`).

Reading may wait for the network: the UIs read outside of their event loop.

A log file can be replaced while it is read (a restarted job rotates or
truncates its logs): each source tells it with its :attr:`~LogSource.generation`,
which changes when the file is not the one read before (other inode, or other
start).

Remote sources check the size of the file from time to time (the *probe*),
less and less often while it does not change (see :class:`ProbeDelay`).

To see how the UIs behave on a slow network, the ``XPM_LOG_READ_DELAY``
environment variable slows down each read of the log files by that many
seconds.
"""

import hashlib
import logging
import os
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Protocol

logger = logging.getLogger("xpm.logs")

#: Size of the start of a file used to tell it apart from a file rewritten in
#: place
HEAD_SIZE = 4096
#: Bytes searched back for the start of a line (a long progress bar line)
LOCAL_LINE_SEARCH = 64 * 1024 * 1024
#: Bytes read at once while searching for the start of a line
LINE_SEARCH_CHUNK = 1024 * 1024

#: Delay added to each read (seconds), to try the UIs on a slow network
READ_DELAY = float(os.environ.get("XPM_LOG_READ_DELAY") or 0)


def _slow_down() -> None:
    if READ_DELAY:
        time.sleep(READ_DELAY)


class ProbeDelay:
    """Delay between two probes of a remote file: it grows while the file does
    not change, and is reset when it changes or is read by the user"""

    MIN = 1.0
    MAX = 30.0
    FACTOR = 1.5

    def __init__(self):
        self.delay = self.MIN
        #: When the last probe was made (time.monotonic)
        self.last: float | None = None

    def due(self) -> bool:
        return self.last is None or time.monotonic() - self.last >= self.delay

    def probed(self, changed: bool) -> None:
        self.last = time.monotonic()
        self.delay = self.MIN if changed else min(self.delay * self.FACTOR, self.MAX)

    def reset(self) -> None:
        """Probe again as soon as possible"""
        self.delay = self.MIN
        self.last = None


class LogSource(ABC):
    """A log file, rendered as a terminal would show it"""

    @abstractmethod
    def read_slice(
        self,
        offset: int | None = None,
        *,
        before: int | None = None,
        generation: int | None = None,
    ) -> dict:
        """A slice of the log, as :func:`~experimaestro.logs.reader.read_log_slice`"""
        ...

    def touch(self) -> None:
        """The user reads the log (opened, scrolled): check it again soon"""


class ByteLogSource(LogSource):
    """A log file whose bytes are read (and rendered here)"""

    #: Changes when the file was replaced: what was read before is stale
    generation: int
    #: Bytes searched back for the start of a line (see :meth:`line_start`)
    line_search = LOCAL_LINE_SEARCH

    def read_slice(
        self,
        offset: int | None = None,
        *,
        before: int | None = None,
        generation: int | None = None,
    ) -> dict:
        from experimaestro.logs.reader import render_log_slice

        return render_log_slice(self, offset, before=before, generation=generation)

    def line_start(self, offset: int) -> int | None:
        """Start of the line holding ``offset`` (None if it is more than
        :attr:`line_search` bytes before)"""
        end = offset
        while end > 0:
            if offset - end >= self.line_search:
                return None
            start = max(0, end - LINE_SEARCH_CHUNK)
            newline = self.read(start, end - start).rfind(b"\n")
            if newline >= 0:
                return start + newline + 1
            end = start
        return 0

    @abstractmethod
    def size(self) -> int | None:
        """Size of the file (None when it does not exist), checked (probed)
        when due"""
        ...

    @abstractmethod
    def read(self, offset: int, length: int) -> bytes:
        """Read a range of the file (shorter at its end)"""
        ...


class _Identity:
    """Tells whether a file is still the one read before: same inode, and same
    start (the first bytes read before are unchanged)"""

    def __init__(self):
        self.inode: int | None = None
        #: Length and hash of the start of the file known
        self.head: tuple[int, str] | None = None

    @property
    def fingerprint_length(self) -> int:
        return 0 if self.head is None else self.head[0]

    def update(
        self, inode: int, fingerprint: str | None, head: tuple[int, str]
    ) -> bool:
        """Record the identity of the file; returns whether it changed

        ``fingerprint`` is the hash of the first :attr:`fingerprint_length`
        bytes of the file (None when shorter), ``head`` the length and hash of
        its start now.
        """
        changed = self.inode is not None and (
            inode != self.inode
            or (self.head is not None and fingerprint != self.head[1])
        )
        self.inode = inode
        self.head = head if head[0] else None
        return changed

    def clear(self) -> None:
        self.inode = None
        self.head = None


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class LocalLogSource(ByteLogSource):
    """A log file of this host"""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.generation = 0
        self._identity = _Identity()

    def size(self) -> int | None:
        _slow_down()
        try:
            with self.path.open("rb") as f:
                stat = os.fstat(f.fileno())
                head = f.read(HEAD_SIZE)
        except FileNotFoundError:
            if self._identity.inode is not None:
                self._replaced()
            return None
        length = self._identity.fingerprint_length
        fingerprint = _hash(head[:length]) if len(head) >= length else None
        if self._identity.update(stat.st_ino, fingerprint, (len(head), _hash(head))):
            self.generation += 1
        return stat.st_size

    def _replaced(self) -> None:
        self._identity.clear()
        self.generation += 1

    def read(self, offset: int, length: int) -> bytes:
        _slow_down()
        try:
            with self.path.open("rb") as f:
                f.seek(offset)
                return f.read(length)
        except FileNotFoundError:
            return b""


class LogRenderer(Protocol):
    """Renders the logs of the remote workspace (see the ``read_log`` RPC)"""

    def read_log(
        self,
        path: Path,
        offset: int | None,
        before: int | None,
        generation: int | None,
    ) -> dict: ...


class ServerLogSource(LogSource):
    """A remote log file rendered by the remote server

    Following the log, the server is asked again only when the probe is due
    (see :class:`ProbeDelay`): in between, the answer is that nothing changed.
    """

    def __init__(self, remote: LogRenderer, path: Path):
        self.remote = remote
        #: Path of the log (in the local cache of the remote workspace)
        self.path = path
        self._lock = threading.Lock()
        self._probe = ProbeDelay()
        #: The last answer when following the log
        self._last: dict | None = None

    def read_slice(
        self,
        offset: int | None = None,
        *,
        before: int | None = None,
        generation: int | None = None,
    ) -> dict:
        with self._lock:
            last = self._last
            following = before is None and offset is not None and offset >= 0
            if (
                following
                and last is not None
                and (offset, generation) == (last["offset"], last["generation"])
                and not self._probe.due()
            ):
                return {**last, "content": "", "start": offset, "tail": False}
            _slow_down()
            answer = self.remote.read_log(self.path, offset, before, generation)
            if before is None:
                self._probe.probed(
                    last is None
                    or bool(answer["content"])
                    or (answer["size"], answer["partial"])
                    != (last["size"], last["partial"])
                )
                self._last = answer
            return answer

    def touch(self) -> None:
        self._probe.reset()
