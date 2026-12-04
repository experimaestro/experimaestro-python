"""Transports of the remote state provider

A transport gives the byte streams connecting a
:class:`~experimaestro.scheduler.remote.client.RemoteStateProviderClient` to
a :class:`~experimaestro.scheduler.remote.server.StateProviderServer`:

- :class:`SSHTransport`: the standard input and output of the server started
  on the remote host by ``ssh`` (no port forwarding, no tunnel); it also
  copies remote files with rsync over the same SSH connection (ControlMaster);
- :class:`PipeTransport`: a server running in a thread of this process, on a
  local provider (for tests).

A transport is opened again when the connection drops (see the client's
reconnection policy).
"""

import logging
import os
import re
import shlex
import subprocess
import sys
import tempfile
import threading
from abc import ABC, abstractmethod
from importlib.metadata import version as get_package_version
from pathlib import Path
from typing import IO, TYPE_CHECKING
from collections.abc import Callable

from termcolor import colored

if TYPE_CHECKING:
    from experimaestro.scheduler.remote.sync import RemoteFileSynchronizer
    from experimaestro.scheduler.state_provider import StateProvider

logger = logging.getLogger("xpm.remote.client")


class Transport(ABC):
    """Byte streams to a state provider server"""

    #: Workspace path given to the server (the server answers with the
    #: resolved one)
    remote_workspace: str = ""
    #: The workspace path as resolved by the server (~/path, symbolic links):
    #: the prefix of the paths it sends
    resolved_workspace: str | None = None

    @property
    @abstractmethod
    def description(self) -> str:
        """Where the server runs (for the messages)"""

    @abstractmethod
    def open(self) -> tuple[IO[bytes], IO[bytes]]:
        """Start a session: returns the streams to read the server messages
        from, and to write the requests to

        Raises:
            ConnectionError: when the server cannot be started
        """

    @abstractmethod
    def close(self) -> None:
        """End the current session (the reading stream gets to its end)"""

    def reset(self) -> None:
        """Called before opening a new session after the connection dropped"""

    def shutdown(self) -> None:
        """Called when the client disconnects (after closing the session)"""

    def sync_path(
        self, remote_path: str, local_cache: Path, include: list[str] | None
    ) -> Path | None:
        """Copy a remote path to the local cache (None if the transport
        cannot copy files)"""
        logger.warning("%s cannot copy files", self.description)
        return None

    def sync_file(self, remote_path: str, local_cache: Path) -> Path | None:
        """Copy a remote file to the local cache (None if the transport
        cannot copy files)"""
        return None

    def cancel_sync(self, remote_path: str) -> None:
        """Kill the running copy of a remote path, if any"""


# -----------------------------------------------------------------------------
# SSH
# -----------------------------------------------------------------------------


def _strip_dev_version(version: str) -> str:
    """Strip the .devN suffix from a version string ('2.0.0b3.dev8' ->
    '2.0.0b3')"""
    return re.sub(r"\.dev\d+$", "", version)


def _version_minor_constraint(version: str) -> str:
    """A >=major.minor.0 constraint from a full version string ('2.1.3' ->
    '>=2.1.0')"""
    m = re.match(r"(\d+\.\d+)\.", version)
    if m:
        return f">={m.group(1)}.0"
    return f">={version}"


def remote_xpm_command(
    remote_xpm_path: str | None = None,
    *,
    uv_offline: bool = False,
    remote_python: str | None = None,
    force_version: bool = False,
) -> list[str]:
    """The command running experimaestro on the remote host

    Either ``remote_xpm_path`` (which may contain arguments), or ``uv tool run``
    with a version compatible with the local one.
    """
    if remote_xpm_path:
        return shlex.split(remote_xpm_path)

    try:
        # Strip .devN suffix for release compatibility
        xpm_version = _strip_dev_version(get_package_version("experimaestro"))
    except Exception:
        xpm_version = None

    parts = ["uv", "tool", "run"]
    if uv_offline:
        parts.append("--offline")
    if remote_python:
        parts.extend(["--python", remote_python])
    if xpm_version is None:
        parts.append("experimaestro")
    elif force_version:
        parts.append(f"experimaestro=={xpm_version}")
    else:
        parts.append(f"experimaestro{_version_minor_constraint(xpm_version)}")
    return parts


def remote_shell_command(args: list[str], shell_init: str | None = None) -> str:
    """The shell command line running ``args`` on the remote host

    SSH joins its arguments with spaces and passes them to the remote shell,
    so the command is given as a single string, run after ``shell_init`` (in
    the same shell).
    """
    command = shlex.join(args)
    return f"{shell_init}; {command}" if shell_init else command


class ProcessTransport(Transport):
    """The server is a process started by a command, and the requests and
    answers go through its standard input and output (its standard error is
    shown)"""

    def __init__(
        self,
        command: list[str],
        remote_workspace: str,
        output_callback: Callable[[str], None] | None = None,
        description: str = "localhost",
    ):
        """
        Args:
            command: Command running the server (``experimaestro experiments
                --workdir PATH monitor-server``)
            output_callback: Callback for the output of the process (stderr);
                by default, printed with a colored prefix
        """
        self._command = command
        self.remote_workspace = remote_workspace
        self.output_callback = output_callback
        self._description = description
        self._process: subprocess.Popen | None = None
        self._stderr_thread: threading.Thread | None = None

    @property
    def description(self) -> str:
        return self._description

    def command(self) -> list[str]:
        """The command running the server"""
        return self._command

    def open(self) -> tuple[IO[bytes], IO[bytes]]:
        cmd = self.command()
        logger.info(
            "Connecting to %s, workspace: %s", self.description, self.remote_workspace
        )
        logger.debug("Server command: %s", shlex.join(cmd))
        try:
            process = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
        except Exception as e:
            raise ConnectionError(f"Failed to connect to {self.description}: {e}")
        self._process = process
        self._stderr_thread = threading.Thread(
            target=self._stderr_loop,
            args=(process.stderr,),
            daemon=True,
            name="RemoteClient-Stderr",
        )
        self._stderr_thread.start()
        assert process.stdout is not None and process.stdin is not None
        return process.stdout, process.stdin

    def _stderr_loop(self, stderr):
        """Show the output of the process"""
        while True:
            try:
                line = stderr.readline()
                if not line:
                    break
                line_str = line.decode("utf-8").rstrip("\n\r")
                if not line_str:
                    continue
                if self.output_callback is not None:
                    self.output_callback(line_str)
                else:
                    # On stderr, to keep the standard output of the command
                    # line clean
                    prefix = colored("[SSH] ", "cyan", attrs=["bold"])
                    print(f"{prefix}{line_str}", file=sys.stderr)  # noqa: T201
            except Exception as e:
                logger.debug("Error reading stderr: %s", e)
                break

    def close(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        try:
            if process.stdin is not None:
                process.stdin.close()
        except Exception:
            pass
        try:
            process.terminate()
            process.wait(timeout=5.0)
        except Exception:
            try:
                process.kill()
            except Exception:
                pass
        thread = self._stderr_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)


class SSHTransport(ProcessTransport):
    """The server is run on the remote host by ``ssh``, and the requests and
    answers go through the standard input and output of ``ssh`` (no port
    forwarding, no tunnel)

    The SSH connection is shared (ControlMaster) with the rsync copies of
    remote files.
    """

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
        remote_log_levels: str | None = None,
    ):
        """
        Args:
            host: SSH host (user@host or host)
            remote_workspace: Path to workspace on the remote host
            ssh_options: Additional SSH options (e.g., ["-p", "2222"])
            remote_xpm_path: Path to experimaestro executable on remote host.
                If None, uses 'uv tool run experimaestro==<version>'.
            output_callback: Callback for the SSH process output (stderr);
                by default, printed with a colored prefix
            remote_shell_init: Shell commands to run before the remote
                experimaestro command (e.g., 'module load python/3.10')
            uv_offline: Pass --offline to uv tool run (use cached packages)
            remote_python: Python interpreter for uv tool run --python
            force_version: Pin exact version (==X.Y.Z) instead of minor
                (>=X.Y.0)
            remote_log_levels: Logging levels of the remote server, as the
                ``--logging`` option (e.g. ``xpm.remote.trace=DEBUG``); its
                logs are shown locally
        """
        super().__init__([], remote_workspace, output_callback, description=host)
        self.host = host
        self.ssh_options = ssh_options or []
        self.remote_xpm_path = remote_xpm_path
        self.remote_shell_init = remote_shell_init
        self.uv_offline = uv_offline
        self.remote_python = remote_python
        self.force_version = force_version
        self.remote_log_levels = remote_log_levels
        # A short path, to stay under the Unix socket path limit (104 bytes)
        self._control_path: str | None = tempfile.mktemp(prefix="xpm-", dir="/tmp")
        self._synchronizer: "RemoteFileSynchronizer | None" = None

    def command(self) -> list[str]:
        """The SSH command running the remote server"""
        cmd = [
            "ssh",
            "-o",
            "ControlMaster=auto",
            "-o",
            f"ControlPath={self._control_path}",
            "-o",
            "ControlPersist=yes",
        ]
        cmd.extend(self.ssh_options)
        # Detect a dead connection (the first value of an option is used: the
        # user's options take precedence)
        cmd.extend(["-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3"])
        cmd.append(self.host)

        remote_cmd_parts = remote_xpm_command(
            self.remote_xpm_path,
            uv_offline=self.uv_offline,
            remote_python=self.remote_python,
            force_version=self.force_version,
        )
        if self.remote_log_levels:
            remote_cmd_parts.extend(["--logging", self.remote_log_levels])
        remote_cmd_parts.extend(
            ["experiments", "--workdir", self.remote_workspace, "monitor-server"]
        )
        cmd.append(remote_shell_command(remote_cmd_parts, self.remote_shell_init))
        return cmd

    def reset(self) -> None:
        # A dead connection may still be the master of the multiplexed ones
        self._exit_control_master()

    def shutdown(self) -> None:
        self._exit_control_master()
        self._control_path = None

    def _exit_control_master(self) -> None:
        """Stop the SSH ControlMaster (if any)"""
        if not self._control_path:
            return
        try:
            subprocess.run(
                ["ssh", "-o", f"ControlPath={self._control_path}", "-O", "exit"]
                + [self.host],
                capture_output=True,
                timeout=5.0,
            )
        except Exception:
            pass
        try:
            Path(self._control_path).unlink(missing_ok=True)
        except Exception:
            pass

    def _get_synchronizer(self, local_cache: Path) -> "RemoteFileSynchronizer":
        from experimaestro.scheduler.remote.sync import RemoteFileSynchronizer

        if self._synchronizer is None:
            # Through the connection of the server (ControlPath)
            ssh_options = list(self.ssh_options)
            if self._control_path:
                ssh_options.extend(["-o", f"ControlPath={self._control_path}"])
            bwlimit = os.environ.get("XPM_SYNC_BWLIMIT")
            self._synchronizer = RemoteFileSynchronizer(
                host=self.host,
                remote_workspace=Path(self.resolved_workspace or self.remote_workspace),
                local_cache=local_cache,
                ssh_options=ssh_options,
                bwlimit=int(bwlimit) if bwlimit and bwlimit.isdigit() else None,
            )
        return self._synchronizer

    def sync_path(
        self, remote_path: str, local_cache: Path, include: list[str] | None
    ) -> Path | None:
        from experimaestro.scheduler.remote.sync import SyncCancelled

        synchronizer = self._get_synchronizer(local_cache)
        try:
            return synchronizer.sync_path(remote_path, include=include)
        except SyncCancelled:
            logger.info("Sync of %s cancelled", remote_path)
            return None
        except Exception as e:
            logger.warning("Failed to sync path %s: %s", remote_path, e)
            return None

    def sync_file(self, remote_path: str, local_cache: Path) -> Path | None:
        from experimaestro.scheduler.remote.sync import SyncCancelled

        try:
            return self._get_synchronizer(local_cache).sync_file(remote_path)
        except SyncCancelled:
            logger.info("Copy of %s cancelled", remote_path)
            return None
        except Exception as e:
            logger.warning("Failed to copy the file %s: %s", remote_path, e)
            return None

    def cancel_sync(self, remote_path: str) -> None:
        if self._synchronizer is not None:
            self._synchronizer.cancel(remote_path)


# -----------------------------------------------------------------------------
# In-process (tests)
# -----------------------------------------------------------------------------


class PipeTransport(Transport):
    """A server running in a thread of this process, on a local provider,
    connected by pipes (for tests: the remote layer without SSH)"""

    def __init__(self, provider: "StateProvider", workspace_path: Path):
        self.provider = provider
        self.remote_workspace = str(workspace_path)
        self._client_out: IO[bytes] | None = None
        self._server_out: IO[bytes] | None = None
        self._thread: threading.Thread | None = None
        #: Number of sessions opened
        self.sessions = 0

    @property
    def description(self) -> str:
        return "pipe"

    def open(self) -> tuple[IO[bytes], IO[bytes]]:
        from experimaestro.scheduler.remote.server import StateProviderServer

        requests_read, requests_write = os.pipe()
        answers_read, answers_write = os.pipe()
        server_in = os.fdopen(requests_read, "rb")
        server_out = os.fdopen(answers_write, "wb")
        client_in = os.fdopen(answers_read, "rb")
        client_out = os.fdopen(requests_write, "wb", buffering=0)
        server = StateProviderServer(
            Path(self.remote_workspace),
            stdin=server_in,
            stdout=server_out,
            provider=self.provider,
        )

        def serve():
            try:
                server.start()
            finally:
                for file in (server_out, server_in):
                    try:
                        file.close()
                    except Exception:
                        pass

        self._client_out = client_out
        self._server_out = server_out
        self._thread = threading.Thread(target=serve, daemon=True, name="PipeServer")
        self._thread.start()
        self.sessions += 1
        return client_in, client_out

    def close(self) -> None:
        """Close the requests pipe: the server stops, and the client reads
        the end of its messages"""
        client_out, self._client_out = self._client_out, None
        if client_out is not None:
            try:
                client_out.close()
            except Exception:
                pass
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5.0)

    def drop(self) -> None:
        """Simulate a lost connection: the client reads the end of the
        messages of the server, which stops"""
        server_out, self._server_out = self._server_out, None
        if server_out is not None:
            try:
                server_out.close()
            except Exception:
                pass
        self.close()
