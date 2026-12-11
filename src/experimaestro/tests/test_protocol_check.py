"""Tests of the filesystem protocol checker itself

The checkers used here check every operation (``attribute=False``): the
operations are made by the test code, which the checker of the test suite
ignores.
"""

from pathlib import Path

import pytest

from experimaestro.locking import create_file_lock
from experimaestro.utils.atomic import atomic_write_json
from experimaestro.utils.protocol_check import ProtocolChecker, replaced

pytestmark = pytest.mark.protocol_check_off

HASH = "0" * 64


@pytest.fixture
def jobdir(tmp_path) -> Path:
    path = tmp_path / "jobs" / "my.task" / HASH
    path.mkdir(parents=True)
    return path


def rules(check: ProtocolChecker) -> list[str]:
    return [v.rule for v in check.violations]


def test_marker_without_job_lock(jobdir):
    with replaced(ProtocolChecker("experiment", attribute=False)) as check:
        atomic_write_json(jobdir / "task.done", {})
        (jobdir / "task.failed").write_text("{}")
        (jobdir / "task.done").unlink()
    assert rules(check) == ["I3", "I3", "I3"]


def test_marker_with_job_lock(jobdir):
    with replaced(ProtocolChecker("experiment", attribute=False)) as check:
        with create_file_lock(jobdir / "task.lock"):
            atomic_write_json(jobdir / "task.done", {})
            (jobdir / "task.pid").write_text("{}")
            (jobdir / "task.pid").unlink()
    assert rules(check) == []


def test_lock_of_another_job(jobdir):
    with replaced(ProtocolChecker("experiment", attribute=False)) as check:
        with create_file_lock(jobdir / "other.lock"):
            (jobdir / "task.pid").write_text("{}")
    assert rules(check) == ["I1-pid"]


def test_lock_released_before_marker(jobdir):
    """I2: a job releases its lock after publishing its outcome"""
    with replaced(ProtocolChecker("job", attribute=False)) as check:
        with create_file_lock(jobdir / "task.lock"):
            pass
    assert rules(check) == ["I2"]

    with replaced(ProtocolChecker("job", attribute=False)) as check:
        with create_file_lock(jobdir / "task.lock"):
            atomic_write_json(jobdir / "task.done", {})
    assert rules(check) == []


def test_pid_removed_before_marker(jobdir):
    with replaced(ProtocolChecker("job", attribute=False)) as check:
        with create_file_lock(jobdir / "task.lock"):
            (jobdir / "task.pid").write_text("{}")
            (jobdir / "task.pid").unlink()
            atomic_write_json(jobdir / "task.failed", {})
    assert rules(check) == ["I2"]


def test_run_status_lock(tmp_path):
    run = tmp_path / "experiments" / "xp" / "20261211_120000"
    run.mkdir(parents=True)
    with replaced(ProtocolChecker("experiment", attribute=False)) as check:
        atomic_write_json(run / "status.json", {})
        with create_file_lock(run / ".status.json.lock"):
            atomic_write_json(run / "status.json", {})
    assert rules(check) == ["I6"]
    assert check.violations[0].deviation == "D-10"


def test_token_holder_files(tmp_path):
    token = tmp_path / "tokens" / "gpu.counter"
    (token / "jobs").mkdir(parents=True)
    with replaced(ProtocolChecker("experiment", attribute=False)) as check:
        (token / "jobs" / f"my.task@{HASH}.json").write_text("{}")
        with create_file_lock(token / "ipc.lock"):
            (token / "jobs" / f"my.task@{HASH}.json").unlink()
    assert rules(check) == ["I10"]


def test_symlinked_job_directory(jobdir, tmp_path):
    """Paths are compared once resolved (run directories link to jobs)"""
    link = tmp_path / "experiments" / "xp" / "run" / "jobs" / "my.task" / HASH
    link.parent.mkdir(parents=True)
    link.symlink_to(jobdir)
    with replaced(ProtocolChecker("experiment", attribute=False)) as check:
        with create_file_lock(jobdir / "task.lock"):
            atomic_write_json(link / "task.done", {})
    assert rules(check) == []


def test_test_code_is_ignored(jobdir):
    """With attribution, operations made by the tests are not checked"""
    with replaced(ProtocolChecker("experiment")) as check:
        atomic_write_json(jobdir / "task.done", {})
    assert rules(check) == []
