"""Connectors module

This module contains :

- connectors
- process builders
- launchers

"""

import enum
import logging
import threading
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, TYPE_CHECKING
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from experimaestro.utils import logger
from experimaestro.locking import Lock, SyncLock
from experimaestro.tokens import Token
from experimaestro.utils.asyncio import asyncThreadcheck
from importlib.metadata import entry_points

if TYPE_CHECKING:
    from experimaestro.launchers import Launcher
    from experimaestro.scheduler.interfaces import PendingInfo
    from experimaestro.scheduler.jobs import JobState


class RedirectType(enum.Enum):
    INHERIT = 0
    FILE = 1
    PIPE = 2
    NONE = 3


class Redirect:
    _NONE: "Redirect"
    _INHERIT: "Redirect"

    def __init__(self, type: RedirectType, path=None, function=None):
        self.type = type
        self.path = path
        self.function = function

    @staticmethod
    def file(path: Path):
        return Redirect(RedirectType.FILE, path=path)

    @staticmethod
    def pipe(function):
        return Redirect(RedirectType.PIPE, function=function)

    @staticmethod
    def none():
        return Redirect._NONE

    @staticmethod
    def inherit():
        return Redirect._INHERIT


Redirect._NONE = Redirect(RedirectType.NONE)
Redirect._INHERIT = Redirect(RedirectType.INHERIT)


class OutputCaptureHandler:
    """Capture the full output of a file stream

    To be used with :meth:`Redirect.pipe`; the captured bytes are available
    through :attr:`output` (which waits for the reader thread to finish).
    """

    def __init__(self, threaded=True):
        self._output = b""
        self.thread = None
        self.threaded = threaded

    def __call__(self, fp):
        if self.threaded:
            self.thread = threading.Thread(target=self.read, args=(fp,))
            self.thread.start()
        else:
            self.read(fp)

    @property
    def output(self):
        if self.thread:
            self.thread.join()
        return self._output

    def read(self, fp):
        while True:
            data = fp.read()
            if data == b"":
                break
            self._output += data


class ProcessState(enum.Enum):
    SCHEDULED = 0
    RUNNING = 1
    FINISHED = 2
    DONE = 3
    ERROR = 4

    @property
    def running(self):
        return self.value < ProcessState.FINISHED.value

    @property
    def finished(self):
        return self.value >= ProcessState.FINISHED.value


class Process:
    #: List of handlers
    HANDLERS: dict[str, "Process"] = None

    #: Whether a serialized specification is only meaningful on the host that
    #: produced it. This is the case for OS process identifiers, but not for
    #: cluster-wide job identifiers (e.g. SLURM job IDs) which can be checked
    #: from any machine of the cluster.
    host_dependent: bool = True

    @classmethod
    def fromspec(cls, connector: "Connector", definition: dict[str, Any]) -> "Process":
        """Rebuild a process from a specification"""
        raise NotImplementedError(f"fromspec for {cls}")

    def tospec(self) -> dict[str, Any]:
        """Outputs a process specification"""
        raise NotImplementedError(f"tospec for {self.__class__}")

    @classmethod
    async def aio_fromspec_ended(
        cls, connector: "Connector", definition: dict[str, Any]
    ) -> "tuple[Process, int] | None":
        """Rebuilds a process that ended, with its exit code, from what its
        launcher still knows about it (e.g. SLURM accounting), so that
        :meth:`get_job_state` can tell how it ended. None if the launcher does
        not know (the default): the markers written by the job then say it."""
        return None

    @staticmethod
    async def aio_ended(
        connector: "Connector", definition: dict[str, Any]
    ) -> "tuple[Process, int] | None":
        """Process that ended, from a serialized definition (see
        :meth:`aio_fromspec_ended`)"""
        handler = Process.handler(definition.get("type", ""))
        if handler is None:
            return None
        try:
            return await handler.aio_fromspec_ended(connector, definition)
        except Exception:
            logging.warning(
                "Could not ask the launcher how process %s ended",
                definition,
                exc_info=True,
            )
            return None

    @classmethod
    def describe(cls, definition: dict[str, Any]) -> str | None:
        """Details about the process shown by the UIs (e.g. where it runs),
        computed from its specification without querying the launcher"""
        return None

    @staticmethod
    def describe_definition(definition: dict[str, Any]) -> str | None:
        """Details about a process from its specification (see
        :meth:`describe`), or None if there are none"""
        handler = Process.handler(definition.get("type", ""))
        if handler is None:
            return None
        try:
            return handler.describe(definition)
        except Exception:
            logging.debug("Could not describe process %s", definition, exc_info=True)
            return None

    @staticmethod
    def fromDefinition(connector: "Connector", definition: dict[str, Any]) -> "Process":
        """Retrieves a process from a serialized definition"""
        handler_type = definition["type"]
        handler = Process.handler(handler_type)
        assert handler is not None, f"No handler of type {handler_type}"
        try:
            return handler.fromspec(connector, definition)
        except Exception as e:
            logging.exception("Could not retrieve job from specification")
            raise e

    @staticmethod
    def handler(key: str) -> type["Process"]:
        """Get a handler"""
        if Process.HANDLERS is None:
            Process.HANDLERS = {}
            for ep in entry_points(group="experimaestro.process"):
                logging.debug("Adding process handler for type %s", ep.name)
                handler = ep.load()
                Process.HANDLERS[ep.name] = handler
                if handler is None:
                    logging.error("Handler of type %s is null", ep.name)

        return Process.HANDLERS.get(key, None)

    def wait(self) -> int:
        """Wait until the process finishes and returns the error code"""
        raise NotImplementedError(f"Not implemented: {self.__class__}.wait")

    async def aio_wait(self) -> int | None:
        """Asynchronously wait until the process finishes and returns the error code
        (None if it cannot be known).

        Subclasses should override this with a truly async implementation.
        Default implementation uses asyncThreadcheck to run wait() in a thread.
        """
        return await asyncThreadcheck("aio_wait", self.wait)

    async def aio_state(self, timeout: float | None = None) -> ProcessState:
        """Returns the job state

        :param timeout: maximum waiting time for a refresh
        """
        raise NotImplementedError(f"Not implemented: {self.__class__}.aio_state")

    async def aio_isrunning(self):
        """True is the process is truly running (I/O)"""
        return (await self.aio_state()).running

    async def aio_wait_until_running(
        self, poll_interval: float = 5.0
    ) -> "ProcessState":
        """Wait until the process transitions from SCHEDULED to RUNNING (or finishes).

        Subclasses (e.g., SLURM) may override with event-driven implementation.
        Default implementation polls aio_state() at regular intervals.

        Args:
            poll_interval: How often to poll for state changes (seconds)

        Returns:
            The new ProcessState (RUNNING or a finished state)
        """
        import asyncio

        while True:
            state = await self.aio_state()
            if state != ProcessState.SCHEDULED:
                return state
            await asyncio.sleep(poll_interval)

    async def aio_code(self) -> int | None:
        """Returns a future containing the returned code

        Returns None if the process has already finished – and no information is
        known about the process.
        """
        code = await self.aio_wait()
        logger.debug("Got return code %s for %s", code, self)
        return code

    async def aio_pending_updates(self) -> AsyncIterator["PendingInfo | None"]:
        """Tells why the process is still queued by its launcher

        Gives the reason each time it changes, and ``None`` once the process
        is not queued anymore (which ends the iteration). Nothing by default:
        the launcher does not queue processes, or does not say why.
        """
        for pending in ():
            yield pending

    async def aio_move(self, source: "Launcher", target: "Launcher") -> str | None:
        """Moves a queued process to another launcher

        Called for a process that its launcher (``source``) queues but may
        not start, with a fallback launcher (see ``Launcher.fallbacks``).

        :return: What was changed, or None if the process cannot be moved to
            this launcher (default)
        """
        return None

    def get_job_state(self, code: int) -> "JobState":
        """Convert a process exit code to a JobState

        This method allows process implementations to provide additional
        information about failures (e.g., timeout detection for SLURM jobs).

        Args:
            code: The process exit code

        Returns:
            JobState instance (JobState.DONE for success, JobStateError for failures)
        """
        from experimaestro.scheduler.jobs import JobState

        return JobState.DONE if code == 0 else JobState.ERROR

    @property
    def last_state_check(self) -> datetime | None:
        """Returns the time of the last state check, or None if unknown"""
        return None

    def kill(self):
        raise NotImplementedError(f"Not implemented: {self.__class__}.kill")


class ProcessThreadError(Exception):
    """Exception thrown by the forked process, to exit properly"""

    pass


class ProcessBuilder:
    """A process builder"""

    def __init__(self):
        import sys

        self.workingDirectory = None  # type: Optional[Path]
        self.stdin = Redirect.inherit()
        self.stdout = Redirect.inherit()
        self.stderr = Redirect.inherit()
        # Disable detaching in test mode to prevent rogue processes
        self.detach = not getattr(sys, "_called_from_test", False)
        self.environ: Mapping[str, str] = {}
        self.command = []

    def start(self, task_mode: bool = False) -> Process:
        """Start the process

        :param task_mode: True if the process is a job script
        """
        raise NotImplementedError("Method not implemented in %s" % self.__class__)


class Connector(ABC):
    def __init__(self, localpath: Path):
        """Creates a new connector

        Arguments:
            localpath {Path} -- The working directory
        """
        self._localpath = localpath

    @property
    def localpath(self):
        if not self._localpath.is_dir():
            self._localpath.mkdir(parents=True)
        return self._localpath

    @localpath.setter
    def localpath(self, localpath: Path):
        self._localpath = localpath

    @abstractmethod
    def processbuilder(self) -> ProcessBuilder: ...

    @abstractmethod
    def lock(self, path: Path, max_delay: int = -1) -> SyncLock:
        """Returns a sync lock on a file

        Args:
            path: Path to the lock file
            max_delay: Maximum wait time in seconds (-1 for infinite)

        Returns:
            SyncLock instance
        """
        ...

    @abstractmethod
    def async_lock(self, path: Path, max_delay: int = -1) -> Lock:
        """Returns an async lock on a file

        Args:
            path: Path to the lock file
            max_delay: Maximum wait time in seconds (-1 for infinite)

        Returns:
            Lock instance (async)
        """
        ...

    @abstractmethod
    def resolve(self, path: Path, basepath: Path = None): ...

    @abstractmethod
    def setExecutable(self, path: Path, flag: bool): ...

    @abstractmethod
    def createtoken(self, name: str, total: int) -> Token:
        """Returns a token in the default path for the connector"""
        ...


class Locator:
    pass


def parsepath(path: str | Path) -> Path:
    """Parse a path

    Returns a local path or a SshPath
    """
    if isinstance(path, Path):
        return path

    if isinstance(path, str) and path.startswith("ssh:"):
        from .ssh import SshPath

        return SshPath(path)

    return Path(path)
