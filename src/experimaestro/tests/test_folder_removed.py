"""A job stops when its folder is removed"""

import os
import shutil
import time
from pathlib import Path

import pytest

from experimaestro import Meta, PathGenerator, Task, field
from experimaestro.scheduler import JobState

from .utils import TemporaryExperiment, wait_for

pytestmark = pytest.mark.tasks


class WaitsForever(Task):
    touch: Meta[Path] = field(default_factory=PathGenerator("touch"))

    def execute(self):
        self.touch.write_text(str(os.getpid()))
        while True:
            time.sleep(0.1)


class IgnoresCancellation(Task):
    touch: Meta[Path] = field(default_factory=PathGenerator("touch"))

    def execute(self):
        self.touch.write_text(str(os.getpid()))
        while True:
            try:
                time.sleep(0.1)
            except BaseException:
                pass


@pytest.mark.parametrize("task_class", [WaitsForever, IgnoresCancellation])
def test_job_stops_when_its_folder_is_removed(task_class, monkeypatch):
    monkeypatch.setenv("XPM_JOB_FOLDER_CHECK_INTERVAL", "0.2")
    if task_class is IgnoresCancellation:
        monkeypatch.setenv("XPM_JOB_FOLDER_REMOVED_GRACE", "1.0")

    with TemporaryExperiment("folder-removed", timeout_multiplier=10):
        task = task_class.C().submit()
        job = task.__xpm__.job
        wait_for(task.touch.is_file, "the task to start")

        # The task never ends by itself: the job ends only if it is stopped
        shutil.rmtree(job.path)
        wait_for(
            lambda: job.settled is not None and job.settled.done(),
            "the job to stop",
        )
        assert job.scheduler_state == JobState.ERROR
