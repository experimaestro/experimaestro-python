"""Tasks used by the filesystem protocol tests

Every task appends a line to ``runs`` (in its job directory) when it starts,
so that a test can count how many times a job has been executed.
"""

import os
import shutil
import signal
import sys
import time
from pathlib import Path

from experimaestro import (
    GracefulTimeout,
    Meta,
    Param,
    PathGenerator,
    ResumableTask,
    Task,
    TaskCancelled,
    field,
)


def _record_run(path: Path):
    with path.open("a") as out:
        out.write(f"{os.getpid()}\n")


class Quick(Task):
    """Ends immediately"""

    x: Param[int] = field(default=0, ignore_default=True)
    runs: Meta[Path] = field(default_factory=PathGenerator("runs"))

    def execute(self):
        _record_run(self.runs)


class Failing(Task):
    """Raises an exception"""

    x: Param[int] = field(default=0, ignore_default=True)
    runs: Meta[Path] = field(default_factory=PathGenerator("runs"))

    def execute(self):
        _record_run(self.runs)
        raise RuntimeError("failing on purpose")


class Controllable(Task):
    """Signals that it started (``touch``), then waits for ``wait``

    Processes of rank > 0 (``RANK``) end immediately.
    """

    x: Param[int] = field(default=0, ignore_default=True)
    runs: Meta[Path] = field(default_factory=PathGenerator("runs"))
    touch: Meta[Path] = field(default_factory=PathGenerator("touch"))
    wait: Meta[Path] = field(default_factory=PathGenerator("wait"))

    def execute(self):
        if int(os.environ.get("RANK", "0")) > 0:
            return
        _record_run(self.runs)
        self.touch.write_text("started")
        while not self.wait.is_file():
            time.sleep(0.05)


class CatchCancel(Task):
    """Catches the cancellation and exits with code 0"""

    x: Param[int] = field(default=0, ignore_default=True)
    runs: Meta[Path] = field(default_factory=PathGenerator("runs"))
    touch: Meta[Path] = field(default_factory=PathGenerator("touch"))

    def execute(self):
        _record_run(self.runs)
        self.touch.write_text("started")
        try:
            while True:
                time.sleep(0.05)
        except TaskCancelled:
            sys.exit(0)


class TimeoutOnce(ResumableTask):
    """Resumable task whose first run times out: it signals that it started
    (``touch``), waits for ``wait``, then raises ``GracefulTimeout`` (as a task
    reaching its time limit does). Later runs end immediately."""

    x: Param[int] = field(default=0, ignore_default=True)
    runs: Meta[Path] = field(default_factory=PathGenerator("runs"))
    touch: Meta[Path] = field(default_factory=PathGenerator("touch"))
    wait: Meta[Path] = field(default_factory=PathGenerator("wait"))

    def execute(self):
        _record_run(self.runs)
        if len(self.runs.read_text().splitlines()) > 1:
            return
        self.touch.write_text("started")
        while not self.wait.is_file():
            time.sleep(0.05)
        raise GracefulTimeout("time limit reached (test)")


class SlurmTimeoutOnce(ResumableTask):
    """Resumable task whose first run reaches its (fake) SLURM time limit: it
    signals that it started (``touch``), waits for ``wait``, then is terminated
    as SLURM does — the job is recorded as timed out by SLURM, and gets
    SIGTERM (so that it writes that it was cancelled). Later runs end
    immediately. Only for the fake SLURM of ``tests/launchers/bin``."""

    x: Param[int] = field(default=0, ignore_default=True)
    runs: Meta[Path] = field(default_factory=PathGenerator("runs"))
    touch: Meta[Path] = field(default_factory=PathGenerator("touch"))
    wait: Meta[Path] = field(default_factory=PathGenerator("wait"))

    def execute(self):
        _record_run(self.runs)
        if len(self.runs.read_text().splitlines()) > 1:
            return
        self.touch.write_text("started")
        while not self.wait.is_file():
            time.sleep(0.05)

        # The fake sacct reports TIMEOUT for a job with a <jobid>.timeout file
        sacct = shutil.which("sacct")
        assert sacct is not None, "not run by the fake SLURM"
        jobs = Path(sacct).resolve().parents[1] / "slurm" / "jobs"
        (jobs / f"{os.environ['SLURM_JOB_ID']}.timeout").write_text("timeout")
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(30)  # Interrupted by TaskCancelled


#: Any of the tasks above
ProtocolTask = (
    Quick | Failing | Controllable | CatchCancel | TimeoutOnce | SlurmTimeoutOnce
)

TASKS: dict[str, type[Task]] = {
    cls.__name__: cls
    for cls in (
        Quick,
        Failing,
        Controllable,
        CatchCancel,
        TimeoutOnce,
        SlurmTimeoutOnce,
    )
}
