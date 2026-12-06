"""What is kept of the directory of a task that runs again"""

import asyncio
import contextlib
import json
import os
import socket
from pathlib import Path

import pytest

from experimaestro import Meta, PathGenerator, ResumableTask, Task, field
from experimaestro.scheduler import FailedExperiment, JobState
from experimaestro.scheduler.base import Scheduler

from .utils import TemporaryExperiment


class _Run:
    """Fails unless `ok` exists, after recording what it found"""

    def run(self):
        found = sorted(p.name for p in Path(".").iterdir())
        with self.ok.with_name("found.jsonl").open("at") as out:
            out.write(json.dumps(found) + "\n")

        Path("data").mkdir(exist_ok=True)
        (Path("data") / "file.txt").write_text("content")
        Path("checkpoint.txt").write_text("content")
        if not Path("link").is_symlink():
            Path("link").symlink_to(self.ok.parent / "outside")
        if not self.ok.exists():
            raise RuntimeError("Failing")


class PlainTask(Task, _Run):
    ok: Meta[Path]
    checkpoint: Meta[Path] = field(default_factory=PathGenerator("checkpoint.txt"))

    def execute(self):
        self.run()


class CheckpointTask(ResumableTask, _Run):
    ok: Meta[Path]
    checkpoint: Meta[Path] = field(default_factory=PathGenerator("checkpoint.txt"))

    def execute(self):
        self.run()


LEFT = {"data", "checkpoint.txt", "link"}


def run_twice(tmp_path: Path, cls, between=lambda job: None):
    """Runs a task that fails, then runs it again"""
    outside = tmp_path / "files" / "outside"
    outside.mkdir(parents=True)
    (outside / "precious.txt").write_text("content")
    ok = tmp_path / "files" / "ok"

    def run():
        task = cls.C(ok=ok)
        # The first run fails
        with contextlib.suppress(FailedExperiment):
            with TemporaryExperiment("clean", workdir=tmp_path / "ws"):
                task.submit()
        return task.__xpm__.job

    job = run()
    assert job.state.is_error()
    assert LEFT <= {p.name for p in job.path.iterdir()}
    between(job)
    ok.touch()
    job = run()
    assert job.state == JobState.DONE
    # Symbolic links are not followed
    assert (outside / "precious.txt").exists()
    lines = (ok.parent / "found.jsonl").read_text().splitlines()
    assert len(lines) == 2
    return job, set(json.loads(lines[1]))


def test_task_directory_cleaned(tmp_path):
    job, found = run_twice(tmp_path, PlainTask)
    assert not (found & LEFT)
    assert ".experimaestro" in found
    assert job.lockpath.name in found


def test_resumable_task_directory_kept(tmp_path):
    _, found = run_twice(tmp_path, CheckpointTask)
    assert LEFT <= found


def test_task_become_resumable_directory_kept(tmp_path):
    """The class tells whether a task is resumable, not its last status"""

    def not_resumable(job):
        status = json.loads(job.status_path.read_text())
        assert status["resumable"] is True
        status["resumable"] = False
        job.status_path.write_text(json.dumps(status))

    job, found = run_twice(tmp_path, CheckpointTask, not_resumable)
    assert LEFT <= found
    assert job.resumable


class _Job:
    """What the cleaning needs of a job"""

    resumable = False

    def __init__(self, path: Path):
        from experimaestro.launchers.direct import DirectLauncher
        from experimaestro.connectors.local import LocalConnector

        self.path = path
        self.launcher = DirectLauncher(LocalConnector())
        self.donepath = path / "task.done"
        self.pidpath = path / "task.pid"
        self.lockpath = path / "task.lock"
        self.xpm_dir = path / ".experimaestro"
        self.status_path = self.xpm_dir / "status.json"


@pytest.fixture
def job(tmp_path):
    path = tmp_path / "job"
    (path / ".experimaestro").mkdir(parents=True)
    for name in ("task.lock", "result.txt", ".experimaestro/status.json"):
        (path / name).touch()
    return _Job(path)


def clean(job):
    scheduler = Scheduler.__new__(Scheduler)
    asyncio.run(scheduler._clean_job_directory(job))
    return {p.name for p in job.path.iterdir()}


def test_clean(job):
    assert clean(job) == {"task.lock", ".experimaestro"}


def test_job_never_started_not_cleaned(job):
    job.status_path.unlink()
    assert "result.txt" in clean(job)


def test_done_job_not_cleaned(job):
    job.donepath.touch()
    assert "result.txt" in clean(job)


def test_running_job_not_cleaned(job):
    spec = {"type": "local", "pid": os.getpid(), "host": socket.gethostname()}
    job.pidpath.write_text(json.dumps(spec))
    assert "result.txt" in clean(job)


def test_symlink_not_cleaned(job, tmp_path):
    link = tmp_path / "link"
    link.symlink_to(job.path)
    job.path = link
    assert "result.txt" in clean(job)
