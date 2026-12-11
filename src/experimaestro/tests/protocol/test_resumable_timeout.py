"""Timeout of a resumable task followed by several schedulers (I1)

Experiments sharing a job all wait for its process: the one that started it,
and those that re-attached to it (started while it was running, possibly after
the experiment that started it died). When the job times out, it must be
restarted exactly once — whichever experiment does it — and the timeout
counted once. This holds even when no experiment followed the job when it timed
out: the next one to run records the end of the run, asking the launcher why
it ended (SLURM terminates a job at its time limit, and the job then writes
that it was cancelled).
"""

import json

import pytest

from experimaestro.tests.utils import is_posix

from .conftest import JobFiles, wait_for
from .tasks import SlurmTimeoutOnce, TimeoutOnce

pytestmark = pytest.mark.skipif(not is_posix(), reason="POSIX signals and flock")


def retry_count(job: JobFiles) -> int:
    status = json.loads((job.path / ".experimaestro" / "status.json").read_text())
    return status["retry_count"]


def scheduler_logs(actors) -> str:
    return "\n".join(
        path.read_text() for path in sorted(actors.crashdir.glob("xp-*.log"))
    )


def wait_reattached(actors, count: int):
    """Waits until ``count`` schedulers re-attached to a running job"""
    wait_for(
        lambda: scheduler_logs(actors).count("waiting to complete") >= count,
        f"{count} scheduler(s) to re-attach to the job",
    )


def check_restarted_once(actors, job: JobFiles):
    """The job ran twice (the run that timed out, one restart), was launched
    twice, and its timeout was counted once"""
    assert job.done.exists(), actors.logs()
    assert job.runs == 2
    assert scheduler_logs(actors).count("Process started") == 2
    assert retry_count(job) == 1


def test_timeout_started_and_reattached(actors):
    """One experiment started the job, another re-attached to it"""
    task = TimeoutOnce.C(x=1)
    job = JobFiles.of(actors.workdir, task)

    started = actors.experiment(task, name="started")
    wait_for(job.touch_path().exists, "the task to start")
    reattached = actors.experiment(task, name="reattached")
    wait_reattached(actors, 1)

    job.release()
    assert actors.wait_exit(started) == 0, actors.logs()
    assert actors.wait_exit(reattached) == 0, actors.logs()
    check_restarted_once(actors, job)


def test_timeout_both_reattached(actors):
    """Two experiments re-attached to a job whose experiment died"""
    task = TimeoutOnce.C(x=1)
    job = JobFiles.of(actors.workdir, task)

    first = actors.experiment(task, name="first")
    wait_for(job.touch_path().exists, "the task to start")
    first.kill()
    first.wait()

    xps = [actors.experiment(task, name=name) for name in ("a", "b")]
    wait_reattached(actors, 2)

    job.release()
    for xp in xps:
        assert actors.wait_exit(xp) == 0, actors.logs()
    check_restarted_once(actors, job)


def test_timeout_taken_over(actors):
    """The experiment that started the job died: the one that re-attached to
    it restarts it"""
    task = TimeoutOnce.C(x=1)
    job = JobFiles.of(actors.workdir, task)

    started = actors.experiment(task, name="started")
    wait_for(job.touch_path().exists, "the task to start")
    reattached = actors.experiment(task, name="reattached")
    wait_reattached(actors, 1)
    started.kill()
    started.wait()

    job.release()
    assert actors.wait_exit(reattached) == 0, actors.logs()
    check_restarted_once(actors, job)


def end_unfollowed(actors, task, job: JobFiles, **kwargs):
    """Starts the job, kills its experiment, and lets the run end (time out)
    with no experiment following it"""
    started = actors.experiment(task, name="started", **kwargs)
    wait_for(job.touch_path().exists, "the task to start")
    started.kill()
    started.wait()

    job.release()
    wait_for(
        lambda: job.failed.exists() and not job.pid.exists(),
        "the run of the job to end",
    )


def test_timeout_unfollowed(actors):
    """No experiment followed the job when it timed out: the next one records
    the timeout and restarts the job"""
    task = TimeoutOnce.C(x=1)
    job = JobFiles.of(actors.workdir, task)
    end_unfollowed(actors, task, job)

    later = actors.experiment(task, name="later")
    assert actors.wait_exit(later) == 0, actors.logs()
    check_restarted_once(actors, job)


def test_timeout_unfollowed_two_later(actors):
    """Two experiments find the unrecorded timeout at the same time: it is
    counted once, and the job restarted once"""
    task = TimeoutOnce.C(x=1)
    job = JobFiles.of(actors.workdir, task)
    end_unfollowed(actors, task, job)

    xps = [actors.experiment(task, name=name) for name in ("a", "b")]
    for xp in xps:
        assert actors.wait_exit(xp) == 0, actors.logs()
    check_restarted_once(actors, job)


def test_slurm_timeout_unfollowed(actors, slurm):
    """No experiment followed the job when SLURM terminated it at its time
    limit (the job wrote that it was cancelled): the next experiment asks
    SLURM, records the timeout and restarts the job"""
    task = SlurmTimeoutOnce.C(x=1)
    job = JobFiles.of(actors.workdir, task)
    end_unfollowed(actors, task, job, slurm=slurm)
    assert json.loads(job.failed.read_text())["reason"] == "cancelled"

    later = actors.experiment(task, name="later", slurm=slurm)
    assert actors.wait_exit(later) == 0, actors.logs()
    check_restarted_once(actors, job)
