"""All classes related to localhost management"""

__lazy_modules__ = ["filelock", "psutil"]  # PEP 810 (Python 3.15+)

import subprocess
from pathlib import Path, WindowsPath, PosixPath
import os
import threading
from experimaestro.launcherfinder import LauncherRegistry
import filelock
import psutil

from experimaestro.locking import Lock, SyncLock, create_async_file_lock

from . import (
    Connector,
    Process,
    ProcessBuilder,
    ProcessState,
    RedirectType,
    Redirect,
)
from experimaestro.tokens import Token, CounterToken
from experimaestro.utils import logger
from experimaestro.utils.protocol_check import ENV_PROTOCOL_CHECK
from experimaestro.taskglobals import (
    ENV_FOLDER_CHECK_INTERVAL,
    ENV_FOLDER_REMOVED_GRACE,
)
from experimaestro.utils.psutils import aio_wait_pid

#: Environment variables given to the job processes, even when the job
#: defines its own environment
FORWARDED_VARIABLES = (
    ENV_PROTOCOL_CHECK,
    ENV_FOLDER_CHECK_INTERVAL,
    ENV_FOLDER_REMOVED_GRACE,
)


class PsutilProcess(Process):
    """Wrapper for psutil process"""

    def __init__(self, pid: int):
        self._process = psutil.Process(pid)

    def wait(self) -> int | None:
        logger.debug("Waiting (psutil) for process with PID %s", self._process.pid)
        code = self._process.wait()
        logger.debug(
            "Finished to wait (psutil) for process with PID %s: code %s",
            self._process.pid,
            code,
        )
        return code

    async def aio_wait(self) -> int | None:
        """Asynchronously wait for process to finish (true async on Linux/macOS)"""
        logger.debug(
            "Async waiting (psutil) for process with PID %s", self._process.pid
        )
        code = await aio_wait_pid(self._process.pid)
        logger.debug(
            "Finished async wait (psutil) for process with PID %s: code %s",
            self._process.pid,
            code,
        )
        return code

    async def aio_state(self, timeout: float | None = None) -> ProcessState:
        if self._process.is_running():
            return ProcessState.RUNNING
        return ProcessState.FINISHED

    def tospec(self):
        return {"type": "local", "pid": self._process.pid}

    def kill(self):
        self._process.kill()

    def __repr__(self):
        return f"PsUtil({self._process})"


class LocalProcess(Process):
    def __init__(self, process: subprocess.Popen):
        self._process = process
        #: Whether the process was waited for (its exit code may be unknown)
        self._exited = False

    def __repr__(self):
        return f"Process({self._process.pid})"

    def wait(self) -> int:
        logger.debug("Waiting (python) for process with PID %s", self._process.pid)
        code = self._process.wait()
        logger.debug(
            "Finished to wait (python) for process with PID %s: %s",
            self._process.pid,
            code,
        )
        return code

    async def aio_wait(self) -> int | None:
        """Asynchronously wait for process to finish (true async on Linux/macOS)"""
        logger.debug(
            "Async waiting (python) for process with PID %s", self._process.pid
        )
        code = self._process.returncode
        if code is None:
            code = await aio_wait_pid(self._process.pid)
            if code is not None:
                # Update the Popen returncode
                self._process.returncode = code
            else:
                # Reaped elsewhere: the code is known if it was through Popen
                # (no call to poll(), which would then report a success)
                code = self._process.returncode
        self._exited = True
        logger.debug(
            "Finished async wait (python) for process with PID %s: %s",
            self._process.pid,
            code,
        )
        return code

    async def aio_state(self, timeout: float | None = None) -> ProcessState:
        if self._exited and self._process.returncode is None:
            return ProcessState.FINISHED

        code = self._process.poll()
        if code is None:
            return ProcessState.RUNNING

        if code == 0:
            return ProcessState.DONE

        return ProcessState.ERROR

    def tospec(self):
        return {"type": "local", "pid": self._process.pid}

    def kill(self):
        self._process.kill()

    @staticmethod
    def fromspec(connector, spec):
        pid = spec["pid"]
        try:
            return PsutilProcess(pid)
        except psutil.NoSuchProcess:
            pass

        return None


def getstream(redirect: Redirect, write: bool):
    if redirect.type == RedirectType.FILE:
        return redirect.path.open("w" if write else "r")

    if redirect.type == RedirectType.PIPE:
        return subprocess.PIPE

    if redirect.type == RedirectType.INHERIT:
        return None

    raise NotImplementedError("For %s", redirect)


class LocalProcessBuilder(ProcessBuilder):
    def start(self, task_mode=False):
        """Start the process

        :param task_mode: just ignored
        """
        stdin = getstream(self.stdin, False)
        stdout = getstream(self.stdout, True)
        stderr = getstream(self.stderr, True)

        # On Windows, the child Python process needs system variables like
        # SystemRoot to load asyncio's _overlapped module, so merge with
        # os.environ. On POSIX, preserve the previous behavior of passing the
        # job-defined env as-is (or inheriting if empty).
        if os.name == "nt":
            env = {**os.environ, **self.environ} if self.environ else None
        else:
            env = self.environ or None

        # Settings read by the job process itself (the protocol check is for
        # the test suite only)
        if env is not None:
            for name in FORWARDED_VARIABLES:
                if (value := os.environ.get(name)) is not None:
                    env = {**env, name: value}

        cwd = str(self.workingDirectory) if self.workingDirectory else None

        logger.debug("Popen process")
        if self.detach:
            # Start the task in its own session (new process group, detached
            # from the controlling terminal) so that a terminal-generated
            # signal — most notably SIGINT from Ctrl+C, which the shell sends
            # to the whole foreground process group — does not reach the task.
            # This is what allows Ctrl+C to interrupt the experiment driver
            # while leaving submitted jobs running. (POSIX only; ignored on
            # Windows.)
            p = subprocess.Popen(
                self.command,
                stdin=stdin,
                stderr=stderr,
                stdout=stdout,
                env=env,
                close_fds=True,
                cwd=cwd,
                start_new_session=True,
            )
        else:
            p = subprocess.Popen(
                self.command,
                stdin=stdin,
                stderr=stderr,
                stdout=stdout,
                env=env,
                cwd=cwd,
            )

        process = LocalProcess(p)

        if self.stdout and self.stdout.type == RedirectType.PIPE:
            self.stdout.function(p.stdout)
        if self.stderr and self.stderr.type == RedirectType.PIPE:
            self.stderr.function(p.stderr)

        return process


class AsyncLock(Lock):
    """Async inter-process lock using filelock.AsyncFileLock.

    Implements the Lock interface for use as an async context manager.
    """

    def __init__(self, path, timeout: float = -1):
        Lock.__init__(self)
        self.path = str(path)
        self._lock = create_async_file_lock(self.path, timeout=timeout)

    @property
    def acquired(self) -> bool:
        """Check if the lock is currently held."""
        return self._lock.is_locked

    async def _aio_acquire(self):
        logger.debug("Locking %s (async)", self.path)
        try:
            await self._lock.acquire()
        except filelock.Timeout:
            raise threading.ThreadError("Could not acquire lock")
        logger.debug("Locked %s (async)", self.path)

    async def _aio_release(self):
        logger.debug("Unlocking %s (async)", self.path)
        await self._lock.release()


class LocalConnector(Connector):
    """Connector for executing tasks on the local machine.

    This connector handles local file system operations and process execution.
    It is the default connector used when no remote execution is needed.

    Use :meth:`instance` to get a singleton instance of the local connector.

    :param localpath: Base path for experimaestro data. Defaults to
        ``~/.local/share/experimaestro`` or the value of ``XPM_WORKDIR``
        environment variable.
    """

    INSTANCE: Connector = None

    @staticmethod
    def instance():
        if LocalConnector.INSTANCE is None:
            LocalConnector.INSTANCE = LocalConnector()
        return LocalConnector.INSTANCE

    @staticmethod
    def init_registry(registry: LauncherRegistry):
        pass

    def __init__(self, localpath: Path = None):
        localpath = localpath
        if not localpath:
            localpath = Path(
                os.environ.get("XPM_WORKDIR", "~/.local/share/experimaestro")
            ).expanduser()
        super().__init__(localpath)

    def lock(self, path: Path, max_delay: int = -1) -> SyncLock:
        """Returns a sync lock

        Arguments:
            path {Path} -- Path of the lockfile
            max_delay {int} -- Maximum wait duration (seconds)
        """
        timeout = max_delay if max_delay > 0 else -1
        return SyncLock(path, timeout=timeout)

    def async_lock(self, path: Path, max_delay: int = -1) -> Lock:
        """Returns an async lock

        Arguments:
            path {Path} -- Path of the lockfile
            max_delay {int} -- Maximum wait duration (seconds)
        """
        timeout = max_delay if max_delay > 0 else -1
        return AsyncLock(path, timeout=timeout)

    def createtoken(self, name: str, total: int) -> Token:
        tokendir = self.localpath / "tokens"
        tokendir.mkdir(exist_ok=True, parents=True)
        return CounterToken.create(name, tokendir / ("%s.counter" % name), total)

    def processbuilder(self) -> ProcessBuilder:
        return LocalProcessBuilder()

    def resolve(self, path: Path, basepath: Path = None) -> str:
        assert isinstance(path, PosixPath) or isinstance(path, WindowsPath), (
            f"Unrecognized path {type(path)}"
        )
        if not basepath:
            return str(path.absolute())
        try:
            return str(path.relative_to(basepath))
        except ValueError:
            return str(path)

    def setExecutable(self, path: Path, flag: bool):
        import stat

        if os.name == "nt":
            # Windows has no execute bit; scripts are run via an explicit
            # interpreter (see CommandLineJob.aio_run).
            return

        current_mode = path.stat().st_mode

        if flag:
            # Add execute bits, respecting umask
            # Start with full execute permissions (0o111)
            exec_bits = stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
            # Apply umask to the execute bits
            current_umask = os.umask(0)
            os.umask(current_umask)
            exec_bits &= ~current_umask
            new_mode = current_mode | exec_bits
        else:
            # Remove all execute bits
            new_mode = current_mode & ~(stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        os.chmod(path, new_mode)

    def __str__(self):
        return "LocalConnector"
