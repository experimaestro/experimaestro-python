"""Log sources: local logs, logs rendered by the remote server, files
replaced while read"""

import json
import os
import socket
from pathlib import Path

import psutil
import pytest

from experimaestro.logs.reader import LogFile
from experimaestro.logs.source import LocalLogSource, ProbeDelay, ServerLogSource
from experimaestro.scheduler.remote import cache_dir
from experimaestro.scheduler.remote.cache_dir import (
    MARKER,
    PREFIX,
    remove_stale_cache_dirs,
)
from experimaestro.scheduler.remote.server import StateProviderServer
from experimaestro.scheduler.workspace_state_provider import WorkspaceStateProvider


@pytest.fixture(autouse=True)
def probe_always(monkeypatch):
    """Probe at each read (no waiting between probes)"""
    monkeypatch.setattr(ProbeDelay, "due", lambda self: True)


class Renderer:
    """Renders the logs of a workspace through the ``read_log`` request of the
    remote server, counting the requests and the bytes sent"""

    def __init__(self, workspace: Path):
        self.provider = WorkspaceStateProvider(workspace, no_cleanup=True)
        self.server = StateProviderServer(workspace, provider=self.provider)
        self.requests = 0
        self.sent = 0

    def read_log(self, path, offset, before=None, generation=None):
        answer = self.server._handlers["read_log"](
            {
                "path": str(path),
                "offset": offset,
                "before": before,
                "generation": generation,
            },
            0,
        )
        self.requests += 1
        self.sent += len(json.dumps(answer))
        return answer

    def close(self):
        self.provider.close()


@pytest.fixture
def renderer(tmp_path):
    (tmp_path / "job").mkdir()
    renderer = Renderer(tmp_path)
    yield renderer
    renderer.close()


def test_local_log_rewritten_in_place(tmp_path):
    path = tmp_path / "task.err"
    path.write_text("first run\n")
    reader = LogFile(LocalLogSource(path))
    assert reader.read_tail() == (["first run"], "")
    with path.open("r+") as f:
        f.write("second run, writing a longer log\n")
    assert reader.read_new_content() == (["second run, writing a longer log"], "")


def test_probe_delay_grows_while_unchanged():
    delay = ProbeDelay()
    for _ in range(20):
        delay.probed(changed=False)
    assert delay.delay == ProbeDelay.MAX
    delay.probed(changed=True)
    assert delay.delay == ProbeDelay.MIN


def test_stale_cache_dirs_removed(tmp_path, monkeypatch):
    """Only the marked cache directories of the monitors gone are removed"""

    def cache(name: str, pid: int | None, host=socket.gethostname()):
        path = tmp_path / f"{PREFIX}{name}"
        path.mkdir()
        if pid is not None:
            (path / MARKER).write_text(json.dumps({"pid": pid, "host": host}))
        return path

    # A process id that is not running: a free one (e.g. the highest + 1) may
    # be taken meanwhile by a process started by another test, so this one is
    # declared gone
    gone = max(psutil.pids()) + 1
    pid_exists = psutil.pid_exists
    monkeypatch.setattr(
        cache_dir.psutil, "pid_exists", lambda pid: pid != gone and pid_exists(pid)
    )
    stale = cache("gone", gone)
    kept = [
        cache("running", os.getppid()),
        cache("unmarked", None),
        cache("other-host", gone, host="another-host"),
    ]
    (tmp_path / f"{PREFIX}file").write_text("not a directory")

    assert remove_stale_cache_dirs(tmp_path) == [stale]
    assert all(path.is_dir() for path in kept)


def test_read_log_stays_in_workspace(renderer):
    for path in ("../outside", "/etc/passwd"):
        with pytest.raises(PermissionError):
            renderer.read_log(path, 0)


def test_read_log_absolute_path(tmp_path):
    """An absolute path in the workspace is read, also when the workspace is
    given through a symbolic link"""
    (tmp_path / "real" / "job").mkdir(parents=True)
    (tmp_path / "real" / "job" / "task.err").write_text("hello\n")
    (tmp_path / "link").symlink_to(tmp_path / "real")
    for workspace in ("real", "link"):
        renderer = Renderer(tmp_path / workspace)
        try:
            for other in ("real", "link"):
                path = tmp_path / other / "job" / "task.err"
                assert renderer.read_log(path, 0)["content"] == "hello\n"
        finally:
            renderer.close()


def progress_log(updates: int) -> tuple[list[str], str, str]:
    """Lines, then a progress bar rewritten ``updates`` times (no new line);
    returns the lines, the last state of the bar and the log"""
    lines = [f"INFO line {i:05d} {'x' * 50}" for i in range(5_000)]

    def bar(i: int) -> str:
        filled = 10 * i // updates
        return f"Indexing: {i:7d}|{'█' * filled}{' ' * (10 - filled)}| docs/s"

    text = "".join(f"{line}\n" for line in lines)
    text += "".join(f"\r{bar(i)}" for i in range(updates))
    return lines, bar(updates - 1), text


def test_server_rendered_log(tmp_path, renderer):
    """A log rendered by the remote server: the lines before a long progress
    bar, and the bar as last drawn, without sending the bar's rewrites"""
    lines, bar, text = progress_log(100_000)
    (tmp_path / "job" / "task.err").write_text(text)
    reader = LogFile(ServerLogSource(renderer, Path("job/task.err")))

    shown, partial = reader.read_tail()
    assert partial == bar
    assert shown and shown == lines[-len(shown) :]
    assert renderer.sent < 2 * 128 * 1024 < len(text.encode()) // 10
    while earlier := reader.read_before():
        shown = earlier + shown
    assert shown == lines

    # Following: the new content only
    with open(tmp_path / "job" / "task.err", "a") as f:
        f.write("\ndone\n")
    assert reader.read_new_content() == ([bar, "done"], "")


@pytest.mark.parametrize("rotate", [False, True], ids=["truncated", "rotated"])
def test_server_rendered_log_replaced(tmp_path, renderer, rotate):
    """A log rewritten (restarted job) is read again, even when it is longer
    than the first one when checked"""
    path = tmp_path / "job" / "task.err"
    path.write_text("first run\n")
    reader = LogFile(ServerLogSource(renderer, Path("job/task.err")))
    assert reader.read_tail() == (["first run"], "")
    if rotate:
        path.rename(path.with_suffix(".old.err"))
    path.write_text("second run, writing a longer log\n")
    assert reader.read_new_content() == (["second run, writing a longer log"], "")


def test_server_rendered_log_not_asked_while_probe_not_due(
    tmp_path, renderer, monkeypatch
):
    (tmp_path / "job" / "task.err").write_text("a\n")
    reader = LogFile(ServerLogSource(renderer, Path("job/task.err")))
    assert reader.read_tail() == (["a"], "")
    monkeypatch.setattr(ProbeDelay, "due", lambda self: False)
    requests = renderer.requests
    assert reader.read_new_content() == ([], "")
    assert renderer.requests == requests
