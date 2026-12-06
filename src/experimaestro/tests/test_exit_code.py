"""Tests of the recorded exit code of the jobs"""

import asyncio
import contextlib
import json
import os
import signal
import subprocess
import sys

import pytest

from experimaestro import Param, Task
from experimaestro.connectors import ProcessState
from experimaestro.connectors.local import LocalProcess
from experimaestro.scheduler import FailedExperiment, JobState
from experimaestro.utils import psutils

from .utils import TemporaryExperiment, is_posix

pytestmark = pytest.mark.skipif(not is_posix(), reason="POSIX exit codes")


class ExitTask(Task):
    mode: Param[str]

    def execute(self):
        if self.mode == "error":
            raise RuntimeError("Expected")
        if self.mode == "kill":
            os.kill(os.getpid(), signal.SIGKILL)


@pytest.mark.parametrize(
    "mode,code", [("done", 0), ("error", 1), ("kill", -signal.SIGKILL)]
)
def test_exit_code_is_kept(mode, code):
    """The exit code is kept once the job is finalized (memory and disk)"""
    with contextlib.suppress(FailedExperiment):
        with TemporaryExperiment("exit_code"):
            job = ExitTask.C(mode=mode).submit().__xpm__.job
            state = job.finalState().result()
            assert (state == JobState.DONE) == (mode == "done")
            assert job.exit_code == code
            assert json.loads(job.status_path.read_text())["exit_code"] == code


def _spawn(code: int) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", f"import sys; sys.exit({code})"])


def test_polling_unknown_code():
    """The code of a process that is already gone is unknown"""
    p = _spawn(3)
    p.wait()
    assert asyncio.run(psutils._aio_wait_polling(p.pid)) is None


@pytest.mark.skipif(not psutils._has_pidfd(), reason="pidfd not available")
def test_pidfd_not_a_child():
    """The exit code of a process that is not a child is unknown"""
    parent = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import subprocess, sys\n"
            "p = subprocess.Popen([sys.executable, '-c',"
            " 'import time; time.sleep(1); raise SystemExit(3)'])\n"
            "print(p.pid, flush=True)\n"
            "p.wait()",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    with parent:
        pid = int(parent.stdout.readline())
        assert asyncio.run(psutils.aio_wait_pid(pid)) is None


def test_local_process_keeps_code():
    """A code already known is not replaced by an unknown one"""
    p = _spawn(3)
    p.wait()
    assert asyncio.run(LocalProcess(p).aio_wait()) == 3
    assert p.returncode == 3


def test_local_process_reaped_elsewhere():
    """A process reaped elsewhere ended, but is not said to be successful"""
    p = _spawn(3)
    os.waitpid(p.pid, 0)
    process = LocalProcess(p)
    assert asyncio.run(process.aio_wait()) is None
    assert asyncio.run(process.aio_state()) == ProcessState.FINISHED
