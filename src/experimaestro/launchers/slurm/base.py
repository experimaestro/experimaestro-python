import asyncio
import logging
import math
import threading
from datetime import datetime
from pathlib import Path
from collections.abc import Iterable
from typing import (
    Any,
    TYPE_CHECKING,
    get_type_hints,
)
from experimaestro.connectors.local import LocalConnector
import re
from shlex import quote as shquote
from contextlib import contextmanager
from dataclasses import dataclass
from experimaestro.utils import ThreadingCondition
from functools import cached_property
from experimaestro.launchers import Launcher
from experimaestro.launchers.environments import (
    PYTHON_VARIABLE,
    python_environments,
    shell_selection,
)
from experimaestro.scriptbuilder import PythonScriptBuilder
from .pilot import DEADLINE_ENV, PilotOptions, start_in_pilot
from experimaestro.connectors import (
    Connector,
    OutputCaptureHandler,
    ProcessBuilder,
    Process,
    ProcessState,
    Redirect,
    RedirectType,
)

if TYPE_CHECKING:
    from experimaestro.scheduler.interfaces import PendingInfo
    from experimaestro.scheduler.jobs import JobState

logger = logging.getLogger("xpm.slurm")

# Cached job end time (absolute timestamp).
# Only used when a task is running within a SLURM job.
_slurm_job_end_time: float | None = None


class SlurmLauncherInformation:
    """Launcher information for SLURM jobs, used during task execution."""

    def __init__(self, binpath: str = "/usr/bin"):
        self.binpath = Path(binpath)

    def remaining_time(self) -> float | None:
        """Returns the remaining time in seconds before the SLURM job times out.

        Uses the SLURM_JOB_ID environment variable to query squeue for the
        remaining time; a job run by a pilot allocation also has its own
        deadline (``XPM_JOB_DEADLINE``), the earliest end is used. The job end
        time is cached on first call.

        Returns:
            The remaining time in seconds, or None if no time limit.
        """
        import os
        import time

        global _slurm_job_end_time

        # Use cached end time if available
        if _slurm_job_end_time is not None:
            remaining = _slurm_job_end_time - time.time()
            return max(0.0, remaining)

        # A job run by a pilot has its own deadline
        deadline: float | None = None
        if value := os.environ.get(DEADLINE_ENV):
            deadline = float(value)

        # Query SLURM for remaining time and compute end time
        job_id = os.environ.get("SLURM_JOB_ID")
        remaining_seconds = None
        if job_id:
            remaining_seconds = self._query_remaining_time(job_id)
        else:
            logger.debug("No SLURM_JOB_ID in environment, cannot get remaining time")

        now = time.time()
        ends = [
            end
            for end in (
                deadline,
                now + remaining_seconds if remaining_seconds is not None else None,
            )
            if end is not None
        ]
        if not ends:
            return None

        # Cache the absolute end time
        _slurm_job_end_time = min(ends)
        return max(0.0, _slurm_job_end_time - now)

    def _query_remaining_time(self, job_id: str) -> float | None:
        """Query SLURM for remaining time of a job."""
        import subprocess

        try:
            result = subprocess.run(
                [
                    f"{self.binpath}/squeue",
                    "--job",
                    job_id,
                    "--format=%L",
                    "--noheader",
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )

            if result.returncode != 0:
                logger.warning(
                    "squeue returned error code %d: %s",
                    result.returncode,
                    result.stderr,
                )
                return None

            time_str = result.stdout.strip()
            # SLURM may return non-numeric placeholders depending on job state:
            # UNLIMITED (no time limit), NOT_SET (not yet started),
            # INVALID / N/A (no meaningful remaining time, e.g. completed jobs).
            if not time_str or time_str in ("UNLIMITED", "NOT_SET", "INVALID", "N/A"):
                return None

            return self._parse_slurm_time(time_str)
        except subprocess.TimeoutExpired:
            logger.warning("Timeout querying squeue for remaining time")
            return None
        except Exception as e:
            logger.warning("Error querying SLURM remaining time: %s", e)
            return None

    @staticmethod
    def _parse_slurm_time(time_str: str) -> float | None:
        """Parse SLURM time format to seconds.

        SLURM time format can be:
        - D-HH:MM:SS (days-hours:minutes:seconds)
        - HH:MM:SS (hours:minutes:seconds)
        - MM:SS (minutes:seconds)
        - SS (seconds)

        Returns:
            Time in seconds, or None if parsing fails
        """
        try:
            days = 0
            if "-" in time_str:
                days_str, time_str = time_str.split("-", 1)
                days = int(days_str)

            parts = time_str.split(":")
            if len(parts) == 3:
                hours, minutes, seconds = int(parts[0]), int(parts[1]), int(parts[2])
            elif len(parts) == 2:
                hours = 0
                minutes, seconds = int(parts[0]), int(parts[1])
            elif len(parts) == 1:
                hours = 0
                minutes = 0
                seconds = int(parts[0])
            else:
                logger.warning("Could not parse SLURM time: %s", time_str)
                return None

            return float(days * 86400 + hours * 3600 + minutes * 60 + seconds)
        except (ValueError, IndexError) as e:
            logger.warning("Could not parse SLURM time '%s': %s", time_str, e)
            return None


#: SLURM pending reasons that do not go away by themselves: the job may stay
#: queued until an administrator (or the user) does something
STUCK_REASONS = frozenset(
    {
        "BadConstraints",
        "DependencyNeverSatisfied",
        "InvalidAccount",
        "InvalidQOS",
        "JobHeldAdmin",
        "JobHeldUser",
        "NodeDown",
        "PartitionConfig",
        "PartitionDown",
        "PartitionInactive",
        "PartitionNodeLimit",
        "ReqNodeNotAvail",
    }
)

#: Texts of the pending reasons (given as sentences by some SLURM versions)
#: that do not go away by themselves
STUCK_MARKS = ("DOWN, DRAINED",)

_REASON_CODE = re.compile(r"\w+")


def _resolve(future: asyncio.Future, value) -> None:
    """Set the result of a future, unless the one waiting for it gave up"""
    if not future.done():
        future.set_result(value)


class SlurmJobState:
    start: str
    end: str
    status: str

    STATE_MAP = {
        "CONFIGURING": ProcessState.SCHEDULED,
        "REQUEUE_FED": ProcessState.SCHEDULED,
        "PENDING": ProcessState.SCHEDULED,
        "REQUEUE_HOLD": ProcessState.SCHEDULED,
        "COMPLETING": ProcessState.RUNNING,
        "RUNNING": ProcessState.RUNNING,
        "COMPLETED": ProcessState.DONE,
        "FAILED": ProcessState.ERROR,
        "DEADLINE": ProcessState.ERROR,
        "NODE_FAIL": ProcessState.ERROR,
        "REVOKED": ProcessState.ERROR,
        "TIMEOUT": ProcessState.ERROR,
        "CANCELLED": ProcessState.ERROR,
        "BOOT_FAIL": ProcessState.ERROR,
        "OUT_OF_MEMORY": ProcessState.ERROR,
    }

    @staticmethod
    def get_failure_status(reason: str):
        """Get the JobFailureStatus for a fatal pending reason, or None"""
        from experimaestro.scheduler.jobs import JobFailureStatus

        _REASON_TO_STATUS = {
            "PartitionTimeLimit": JobFailureStatus.REJECTED_TIMELIMIT,
        }
        return _REASON_TO_STATUS.get(reason)

    def __init__(self, status, start, end):
        self.slurm_state = status if status[-1] == "+" else status
        self.reason = ""
        if self.slurm_state.startswith("CANCELLED"):
            self.state = ProcessState.ERROR
        else:
            self.state = SlurmJobState.STATE_MAP.get(self.slurm_state, None)
            if self.state is None:
                logging.warning(
                    "Unknown state: %s (supposing this is an error)", self.slurm_state
                )
                self.state = ProcessState.ERROR

        self.start = start
        self.end = end

    def pending_info(self) -> "PendingInfo | None":
        """Why the job is pending (None if it is not, or if SLURM gives no
        reason), flagging the reasons that do not go away by themselves"""
        from experimaestro.scheduler.interfaces import PendingInfo

        text = self.reason.strip()
        if self.slurm_state != "PENDING" or not text or text == "None":
            return None

        # The reason is a code, possibly followed by details (e.g.
        # "ReqNodeNotAvail, UnavailableNodes:n[1-3]"), or a sentence
        code = text.split(",", 1)[0].strip()
        if not _REASON_CODE.fullmatch(code):
            code = text
        stuck = code in STUCK_REASONS or any(mark in text for mark in STUCK_MARKS)
        return PendingInfo(
            reason=code, stuck=stuck, detail=text if text != code else None
        )

    def set_pending_reason(self, reason: str):
        """Update state based on pending reason from squeue"""
        self.reason = reason
        if (
            self.slurm_state == "PENDING"
            and self.get_failure_status(reason) is not None
        ):
            logging.error("SLURM job will never start (reason: %s)", reason)
            self.state = ProcessState.ERROR

    def finished(self):
        """Returns true if the job has finished"""
        return self.state.finished

    def __repr__(self):
        return f"{self.slurm_state} ({self.start}-{self.end})"


class SacctError(RuntimeError):
    """sacct ended with an error: the state of the jobs is unknown"""


def _sacct(
    launcher: "SlurmLauncher", jobids: Iterable[str] | None = None
) -> dict[str, SlurmJobState]:
    """States of SLURM jobs from the accounting, by job ID

    :param jobids: the jobs to look for, whenever they ran. Without them, sacct
        only lists the jobs of the current day: a job that ended before midnight
        is not there.
    :raises SacctError: if sacct fails
    """
    builder = launcher.connector.processbuilder()
    builder.command = [f"{launcher.binpath}/sacct", "-n", "-p"]
    if jobids is not None:
        builder.command.append("--jobs=" + ",".join(jobids))
    builder.command.append("--format=JobID,State,Start,End")
    handler = OutputCaptureHandler()
    builder.detach = False
    builder.stdout = Redirect.pipe(handler)
    builder.environ = launcher.launcherenv
    process = builder.start()
    output = handler.output.decode("utf-8")
    if code := process.wait():
        raise SacctError(f"sacct failed with code {code}")

    states: dict[str, SlurmJobState] = {}
    for line in output.splitlines():
        line = line.strip()
        if line:
            try:
                jobid, state, start, end, *_ = line.split("|")
                states[jobid] = SlurmJobState(state, start, end)
                logger.debug("Parsed line: %s", line)
            except ValueError:
                logger.error("Could not parse line %s", line)
    return states


class SlurmProcessWatcher(threading.Thread):
    """Process that calls sacct at regular interval to check job status"""

    WATCHERS: dict[tuple[tuple[str, Any]], "SlurmProcessWatcher"] = {}
    WATCHERS_LOCK = threading.Lock()

    def __init__(self, launcher: "SlurmLauncher"):
        super().__init__(daemon=True)
        self.launcher = launcher
        self.count = 0  # Will be incremented to 1 by first get() call
        self.jobs: dict[str, SlurmJobState] = {}
        # IDs of the jobs asked for (protected by updating_jobs): looked for by
        # ID when sacct does not list them
        self.requested: set[str] = set()

        self.cv = ThreadingCondition()
        self.fetched_event = threading.Event()
        self.updating_jobs = threading.Lock()
        self.last_check_time: datetime | None = None

        # Async waiters for job completion: jobid -> list of (asyncio.Future, event_loop)
        self.async_waiters: dict[
            str, list[tuple[asyncio.Future, asyncio.AbstractEventLoop]]
        ] = {}
        # Async waiters for state change: jobid -> list of (asyncio.Future, event_loop)
        self.async_state_waiters: dict[
            str, list[tuple[asyncio.Future, asyncio.AbstractEventLoop]]
        ] = {}
        self.async_waiters_lock = threading.Lock()

        # Async waiters for first fetch: list of (asyncio.Future, event_loop)
        self.async_fetched_waiters: list[
            tuple[asyncio.Future, asyncio.AbstractEventLoop]
        ] = []
        # Note: start() is called by get() after incrementing count

    @staticmethod
    def acquire(launcher: "SlurmLauncher") -> "SlurmProcessWatcher":
        """Acquire a reference to the watcher, creating it if needed.

        The caller must call release() when done to allow the watcher to stop.
        """
        with SlurmProcessWatcher.WATCHERS_LOCK:
            watcher = SlurmProcessWatcher.WATCHERS.get(launcher.key, None)
            is_new = watcher is None
            if is_new:
                watcher = SlurmProcessWatcher(launcher)
                SlurmProcessWatcher.WATCHERS[launcher.key] = watcher
            with watcher.cv:
                watcher.count += 1
            # Start thread after incrementing count (for new watchers only)
            if is_new:
                watcher.start()
        return watcher

    @staticmethod
    def release(watcher: "SlurmProcessWatcher"):
        """Release a reference to the watcher."""
        with watcher.cv:
            watcher.count -= 1
            watcher.cv.notify()

    @staticmethod
    @contextmanager
    def get(launcher: "SlurmLauncher"):
        watcher = SlurmProcessWatcher.acquire(launcher)
        try:
            yield watcher
        finally:
            SlurmProcessWatcher.release(watcher)

    def _request(self, jobid: str):
        """Follow this job, even when it is not one of the current day"""
        with self.updating_jobs:
            self.requested.add(jobid)

    def getjob(self, jobid, timeout=None, *, wait_for_update: bool = True):
        """Get job state from the watcher (blocking).

        Args:
            jobid: The SLURM job ID to look up
            timeout: Timeout for waiting for an update (only if wait_for_update=True)
            wait_for_update: If True (default), wait for the next poll cycle.
                If False, return current cached data immediately after first fetch.
        """
        self._request(jobid)

        # Ensures that we have fetched at least once
        self.fetched_event.wait()

        if wait_for_update:
            # Waits that jobs are refreshed (with a timeout)
            with self.cv:
                logger.debug(
                    "Waiting for information about %s [timeout=%s]", jobid, timeout
                )
                self.cv.wait(timeout=timeout)

        # Ensures jobs are not updated right now
        with self.updating_jobs:
            return self.jobs.get(jobid)

    async def aio_getjob(self, jobid) -> SlurmJobState | None:
        """Get job state from the watcher (async, non-blocking).

        Waits asynchronously for the first fetch if needed, then returns
        the current cached state without waiting for updates.

        Args:
            jobid: The SLURM job ID to look up

        Returns:
            SlurmJobState or None if job not found
        """
        self._request(jobid)

        # If already fetched, return immediately
        if self.fetched_event.is_set():
            with self.updating_jobs:
                return self.jobs.get(jobid)

        # Register for async notification of first fetch
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        with self.async_waiters_lock:
            self.async_fetched_waiters.append((future, loop))

        # Check again in case it was set while we were registering
        if self.fetched_event.is_set():
            # Cancel our waiter and return immediately
            with self.async_waiters_lock:
                self.async_fetched_waiters = [
                    (f, lp) for f, lp in self.async_fetched_waiters if f is not future
                ]
            with self.updating_jobs:
                return self.jobs.get(jobid)

        # Wait for the first fetch
        await future

        # Return the job state
        with self.updating_jobs:
            return self.jobs.get(jobid)

    def register_async_waiter(
        self, jobid: str, loop: asyncio.AbstractEventLoop
    ) -> asyncio.Event:
        """Register an async waiter for a job.

        Returns an asyncio.Event that will be set when the job finishes.
        """
        self._request(jobid)
        event = loop.create_future()
        with self.async_waiters_lock:
            if jobid not in self.async_waiters:
                self.async_waiters[jobid] = []
            self.async_waiters[jobid].append((event, loop))
        return event

    def register_async_state_waiter(
        self, jobid: str, loop: asyncio.AbstractEventLoop
    ) -> asyncio.Future:
        """Register an async waiter for job state change.

        Returns an asyncio.Future that will be set on next state update.
        """
        self._request(jobid)
        future = loop.create_future()
        with self.async_waiters_lock:
            if jobid not in self.async_state_waiters:
                self.async_state_waiters[jobid] = []
            self.async_state_waiters[jobid].append((future, loop))
        return future

    def _notify_async_waiters(self):
        """Notify async waiters for finished jobs and state changes"""
        with self.async_waiters_lock:
            # Notify completion waiters
            finished_jobs = []
            for jobid, waiters in self.async_waiters.items():
                state = self.jobs.get(jobid)
                if state and state.finished():
                    finished_jobs.append(jobid)
                    for future, loop in waiters:
                        # Set the result from watcher thread to asyncio loop
                        loop.call_soon_threadsafe(_resolve, future, state)

            for jobid in finished_jobs:
                del self.async_waiters[jobid]

            # Notify state change waiters (always notify with current state)
            for jobid, waiters in list(self.async_state_waiters.items()):
                state = self.jobs.get(jobid)
                for future, loop in waiters:
                    loop.call_soon_threadsafe(_resolve, future, state)
            self.async_state_waiters.clear()

    def _notify_async_fetched_waiters(self):
        """Notify async waiters waiting for the first fetch"""
        with self.async_waiters_lock:
            for future, loop in self.async_fetched_waiters:
                loop.call_soon_threadsafe(_resolve, future, True)
            self.async_fetched_waiters.clear()

    def _check_pending_reasons(self, pending_ids: list[str]):
        """Query squeue for pending job reasons and update states.

        Jobs with fatal reasons (e.g. PartitionTimeLimit) are cancelled
        and marked as errors.
        """
        builder = self.launcher.connector.processbuilder()
        builder.command = [
            f"{self.launcher.binpath}/squeue",
            "--jobs=" + ",".join(pending_ids),
            "--format=%i|%r",
            "--noheader",
        ]
        handler = OutputCaptureHandler()
        builder.detach = False
        builder.stdout = Redirect.pipe(handler)
        builder.environ = self.launcher.launcherenv
        process = builder.start()
        process.wait()
        output = handler.output.decode("utf-8")

        cancel_ids = []
        for line in output.split("\n"):
            line = line.strip()
            if not line:
                continue
            try:
                jobid, reason = line.split("|", 1)
                jobid = jobid.strip()
                reason = reason.strip()
                if jobid in self.jobs:
                    self.jobs[jobid].set_pending_reason(reason)
                    if SlurmJobState.get_failure_status(reason) is not None:
                        cancel_ids.append(jobid)
            except ValueError:
                logger.error("Could not parse squeue line: %s", line)

        # Cancel jobs that will never start
        if cancel_ids:
            builder = self.launcher.connector.processbuilder()
            builder.command = [
                f"{self.launcher.binpath}/scancel",
                *cancel_ids,
            ]
            builder.environ = self.launcher.launcherenv
            builder.start()
            logger.warning(
                "Cancelled SLURM jobs with fatal pending reasons: %s",
                ", ".join(cancel_ids),
            )

    def _fetch_jobs(self) -> dict[str, SlurmJobState]:
        """Ask SLURM for the state of the jobs

        The jobs of the current day are listed; those asked for that are not
        there (e.g. ended before midnight) are then looked for by ID.
        """
        jobs = _sacct(self.launcher)

        with self.updating_jobs:
            old_jobs = self.jobs
            missing = self.requested - jobs.keys()

        # The state of a finished job does not change: no need to ask again
        for jobid in list(missing):
            old = old_jobs.get(jobid)
            if old and old.finished():
                jobs[jobid] = old
                missing.remove(jobid)

        if missing:
            logger.debug("Jobs not listed by sacct, asking for them: %s", missing)
            try:
                found = _sacct(self.launcher, sorted(missing))
            except SacctError as e:
                logger.warning("Could not get the state of %s: %s", missing, e)
                found = old_jobs
            jobs.update({jobid: found[jobid] for jobid in missing & found.keys()})

        # Carry forward reason from previous poll
        for jobid, state in jobs.items():
            old = old_jobs.get(jobid)
            if old and old.reason:
                state.reason = old.reason
        return jobs

    def _poll(self):
        """Update the state of the jobs"""
        logger.debug("Checking SLURM state with sacct")
        jobs = self._fetch_jobs()
        with self.updating_jobs:
            self.jobs = jobs

        # Check pending jobs via squeue to get reasons
        pending_ids = [
            jid for jid, js in self.jobs.items() if js.slurm_state == "PENDING"
        ]
        if pending_ids:
            try:
                self._check_pending_reasons(pending_ids)
            except Exception:
                # (e.g. no squeue command): the jobs are still followed
                logger.warning(
                    "Could not get the reasons why SLURM jobs are pending",
                    exc_info=True,
                )

        self.last_check_time = datetime.now()

    def run(self):
        while self.count > 0:
            try:
                self._poll()
            except Exception:
                # The thread must go on, or the jobs would be waited for
                # forever: the last known states are kept until the next poll
                logger.warning(
                    "Could not get the state of the SLURM jobs, trying again in %ss",
                    self.launcher.interval,
                    exc_info=True,
                )

            # Notify async waiters for finished jobs
            self._notify_async_waiters()

            with self.cv:
                logger.debug("Jobs %s", self.jobs)
                self.fetched_event.set()
                self.cv.notify_all()

            # Notify async waiters for first fetch (outside cv lock)
            self._notify_async_fetched_waiters()

            with self.cv:
                self.cv.wait_for(
                    lambda: self.count == 0, timeout=self.launcher.interval
                )

            # Check if we should stop - grace period allows reuse
            if self.count == 0:
                # Wait one more interval before stopping, allowing other
                # callers to reuse this watcher
                logger.debug(
                    "SLURM watcher has no holders, entering grace period (%s)",
                    self.launcher.key,
                )
                with self.cv:
                    self.cv.wait_for(
                        lambda: self.count > 0, timeout=self.launcher.interval
                    )

                if self.count == 0:
                    with SlurmProcessWatcher.WATCHERS_LOCK:
                        with self.cv:
                            if self.count == 0:
                                logger.debug(
                                    "Stopping SLURM watcher process (%s)",
                                    self.launcher.key,
                                )
                                del SlurmProcessWatcher.WATCHERS[self.launcher.key]
                                break


def _sacct_job(launcher: "SlurmLauncher", jobid: str) -> SlurmJobState | None:
    """State of a SLURM job from the accounting (None if unknown)

    The job is asked for by its ID: sacct then looks for it whenever it ran.
    """
    try:
        return _sacct(launcher, [str(jobid)]).get(str(jobid))
    except SacctError as e:
        logger.warning("Could not get the state of SLURM job %s: %s", jobid, e)
        return None


class BatchSlurmProcess(Process):
    """A batch slurm process"""

    # A SLURM job ID can be checked from any machine of the cluster
    host_dependent = False

    def __init__(
        self, launcher: "SlurmLauncher", jobid: str, *, hold_watcher: bool = False
    ):
        self.launcher = launcher
        self.jobid = jobid
        self._last_state: SlurmJobState | None = None
        self._watcher: SlurmProcessWatcher | None = None

        # Optionally acquire a watcher reference to keep it alive
        if hold_watcher:
            self._watcher = SlurmProcessWatcher.acquire(launcher)

    def _release_watcher(self):
        """Release the held watcher reference if any."""
        if self._watcher is not None:
            SlurmProcessWatcher.release(self._watcher)
            self._watcher = None

    def __del__(self):
        # Ensure watcher is released if process is garbage collected
        self._release_watcher()

    def wait(self):
        try:
            with SlurmProcessWatcher.get(self.launcher) as watcher:
                while True:
                    state = watcher.getjob(self.jobid)
                    if state and state.finished():
                        self._last_state = state
                        return 0 if state.slurm_state == "COMPLETED" else 1
        finally:
            # Release held watcher when wait completes
            self._release_watcher()

    async def aio_wait(self) -> int:
        """Asynchronously wait for SLURM job to finish (event-driven)"""
        logger.debug("Async waiting for SLURM job %s", self.jobid)
        loop = asyncio.get_running_loop()

        try:
            with SlurmProcessWatcher.get(self.launcher) as watcher:
                # Check if already finished (async to avoid blocking on first fetch)
                state = await watcher.aio_getjob(self.jobid)
                if state and state.finished():
                    self._last_state = state
                    return 0 if state.slurm_state == "COMPLETED" else 1

                # Register and wait for the job to finish
                future = watcher.register_async_waiter(self.jobid, loop)
                self._last_state = await future

                code = 0 if self._last_state.slurm_state == "COMPLETED" else 1
                logger.debug(
                    "Finished async wait for SLURM job %s: code %s", self.jobid, code
                )
                return code
        finally:
            # Release held watcher when wait completes
            self._release_watcher()

    def get_job_state(self, code: int) -> "JobState":
        """Convert SLURM exit code to JobState, detecting timeouts"""
        from experimaestro.scheduler.jobs import (
            JobState,
            JobStateError,
            JobFailureStatus,
        )

        if code == 0:
            return JobState.DONE

        # Check if this was a SLURM timeout
        if self._last_state and self._last_state.slurm_state == "TIMEOUT":
            logger.info("SLURM job %s timed out", self.jobid)
            return JobStateError(
                JobFailureStatus.TIMEOUT, message="SLURM job time limit reached"
            )

        # Check if job was rejected due to fatal pending reason
        if self._last_state and (
            failure_status := SlurmJobState.get_failure_status(self._last_state.reason)
        ):
            logger.info(
                "SLURM job %s rejected (reason: %s, status: %s)",
                self.jobid,
                self._last_state.reason,
                failure_status.name,
            )
            return JobStateError(
                failure_status,
                message=f"Rejected by SLURM (reason: {self._last_state.reason})",
            )

        return JobState.ERROR

    async def aio_state(self, timeout: float | None = None) -> ProcessState:
        # Get watcher - either use held one or acquire temporarily
        if self._watcher is not None:
            watcher = self._watcher
            release_after = False
        else:
            watcher = SlurmProcessWatcher.acquire(self.launcher)
            release_after = True

        try:
            jobinfo = await watcher.aio_getjob(self.jobid)
            return jobinfo.state if jobinfo else ProcessState.SCHEDULED
        finally:
            if release_after:
                SlurmProcessWatcher.release(watcher)

    async def aio_wait_until_running(self) -> ProcessState:
        """Wait until the job transitions from SCHEDULED to RUNNING (or finishes).

        Uses the SLURM watcher's event-driven notification instead of polling.
        Returns the new ProcessState (RUNNING or a finished state).
        """
        loop = asyncio.get_running_loop()

        with SlurmProcessWatcher.get(self.launcher) as watcher:
            while True:
                # Check current state
                jobinfo = await watcher.aio_getjob(self.jobid)
                if jobinfo:
                    if jobinfo.state != ProcessState.SCHEDULED:
                        return jobinfo.state
                else:
                    # Job not found yet, wait for next update
                    pass

                # Register for state change notification and wait
                future = watcher.register_async_state_waiter(self.jobid, loop)
                await future

    async def aio_pending_updates(self):
        """The SLURM reason why the job is pending, each time it changes
        (read by the watcher at each poll)"""
        loop = asyncio.get_running_loop()
        last = None

        with SlurmProcessWatcher.get(self.launcher) as watcher:
            while True:
                jobinfo = await watcher.aio_getjob(self.jobid)
                if jobinfo is not None:
                    if jobinfo.slurm_state != "PENDING":
                        # Running (or over): not queued anymore
                        if last is not None:
                            yield None
                        return
                    if (info := jobinfo.pending_info()) != last:
                        last = info
                        yield info

                # Wait for the next poll
                await watcher.register_async_state_waiter(self.jobid, loop)

    async def aio_move(self, source: Launcher, target: Launcher) -> str | None:
        """Changes the options of the pending job to those of another SLURM
        launcher (``scontrol update``): the job keeps its identifier"""
        if (
            not isinstance(source, SlurmLauncher)
            or not isinstance(target, SlurmLauncher)
            or target.pilot is not None
            or target.key != self.launcher.key
            or target.connector is not self.launcher.connector
        ):
            return None

        settings = source.options.changes(target.options)
        if not settings:
            logger.info(
                "SLURM job %s cannot be moved from %s to %s",
                self.jobid,
                source.options,
                target.options,
            )
            return None

        if not await asyncio.to_thread(self._scontrol_update, target, settings):
            return None
        self.launcher = target

        # The reason why the job is pending is the one of the former options
        # until SLURM is asked again: wait for a check started after the
        # change (the first one might be running)
        loop = asyncio.get_running_loop()
        with SlurmProcessWatcher.get(self.launcher) as watcher:
            for _ in range(2):
                await watcher.register_async_state_waiter(self.jobid, loop)

        return f"SLURM job {self.jobid}: {' '.join(settings)}"

    def _scontrol_update(self, launcher: "SlurmLauncher", settings: list[str]) -> bool:
        """Changes the settings of the job, returning whether SLURM accepted"""
        builder = launcher.connector.processbuilder()
        builder.command = [
            f"{launcher.binpath}/scontrol",
            "update",
            f"JobId={self.jobid}",
            *settings,
        ]
        handler = OutputCaptureHandler()
        builder.detach = False
        builder.stdout = Redirect.pipe(handler)
        builder.environ = launcher.launcherenv
        code = builder.start().wait()
        if code != 0:
            logger.warning(
                "SLURM refused to change job %s (%s): %s",
                self.jobid,
                " ".join(settings),
                handler.output.decode("utf-8", errors="replace").strip(),
            )
        return code == 0

    def kill(self):
        logger.warning("Killing slurm job %s", self.jobid)
        builder = self.launcher.connector.processbuilder()
        builder.command = [f"{self.launcher.binpath}/scancel", f"{self.jobid}"]
        builder.start()

    @property
    def last_state_check(self) -> datetime | None:
        """Returns the time of the last SLURM state check"""
        if self._watcher is not None:
            return self._watcher.last_check_time
        return None

    def __repr__(self):
        return f"slurm:{self.jobid}"

    def tospec(self):
        return {"type": "slurm", "pid": self.jobid, "options": self.launcher.key}

    @classmethod
    async def aio_fromspec_ended(
        cls, connector: Connector, spec: dict[str, Any]
    ) -> "tuple[BatchSlurmProcess, int] | None":
        options = {k: v for k, v in spec.get("options", ())}
        launcher = SlurmLauncher(connector=connector, **options)
        state = await asyncio.to_thread(_sacct_job, launcher, spec["pid"])
        if state is None or not state.finished():
            return None
        process = cls(launcher, spec["pid"])
        process._last_state = state
        return process, 0 if state.slurm_state == "COMPLETED" else 1

    @classmethod
    def fromspec(cls, connector: Connector, spec: dict[str, Any]):
        options = {k: v for k, v in spec.get("options", ())}
        launcher = SlurmLauncher(connector=connector, **options)

        # Create process with hold_watcher=True to keep watcher alive
        # until wait/aio_wait completes
        process = BatchSlurmProcess(launcher, spec["pid"], hold_watcher=True)

        # Check that the process is running (watcher is already held by process)
        # Use wait_for_update=False to get cached data immediately
        logger.debug("Checking SLURM job %s", process.jobid)
        jobinfo = process._watcher.getjob(process.jobid, wait_for_update=False)
        if jobinfo and jobinfo.state.running:
            logger.debug("SLURM job is running (%s), returning process", process.jobid)
            return process

        # Job not running, release the watcher and return None
        process._release_watcher()
        return None


def addstream(command: list[str], option: str, redirect: Redirect):
    if redirect.type == RedirectType.FILE:
        command.extend([option, redirect.path])
    elif redirect.type == RedirectType.INHERIT:
        pass
    else:
        raise NotImplementedError("For %s", redirect)


class SlurmProcessBuilder(ProcessBuilder):
    def __init__(self, launcher: "SlurmLauncher"):
        super().__init__()
        self.launcher = launcher
        # SLURM should always use sbatch (detach=True) by default,
        # even in test mode, since sbatch is the normal submission path
        self.detach = True

    def start(self, task_mode: bool = False) -> Process:
        """Start the process"""
        builder = self.launcher.connector.processbuilder()
        builder.environ = self.launcher.launcherenv
        builder.detach = False

        if not self.detach:
            # Simplest case: we wait for the output
            builder.workingDirectory = self.workingDirectory
            builder.command = [f"{self.launcher.binpath}/srun"]
            builder.command.extend(self.launcher.options.args())
            builder.command.extend(self.command)
            builder.stdin = self.stdin
            builder.stdout = self.stdout
            builder.stderr = self.stderr
            builder.environ = self.environ
            builder.detach = False
            return builder.start()

        if task_mode and self.launcher.pilot is not None:
            process = start_in_pilot(
                self.launcher,
                [str(c) for c in self.command],
                workspace=self.workingDirectory,
                stdout=self.stdout,
                stderr=self.stderr,
            )
            if process is not None:
                return process

        builder.command = [f"{self.launcher.binpath}/sbatch", "--parsable"]

        if not task_mode:
            # Use command line parameters when not running a task
            builder.command.extend(self.launcher.options.args())

            if self.workingDirectory:
                workdir = self.launcher.connector.resolve(self.workingDirectory)
                builder.command.append(f"--chdir={workdir}")
            addstream(builder.command, "-e", self.stderr)
            addstream(builder.command, "-o", self.stdout)
            addstream(builder.command, "-i", self.stdin)

        builder.command.extend(self.command)
        logger.info(
            "slurm sbatch command: %s", " ".join(f'"{s}"' for s in builder.command)
        )
        handler = OutputCaptureHandler()
        builder.stdout = Redirect.pipe(handler)
        builder.stderr = Redirect.inherit()
        p = builder.start()
        if p.wait() != 0:
            logger.error("Error while running sbatch command")
            raise RuntimeError("Error while submitting job")

        output = handler.output.decode("utf-8").strip(" \n")
        RE_SUBMITTED_JOB = re.compile(r"""^(\d+)(?:;.*)?$""", re.MULTILINE)
        m = RE_SUBMITTED_JOB.match(output)
        if m is None:
            raise RuntimeError(f"Could not get the submitted job ID from {output}")

        return BatchSlurmProcess(self.launcher, m.group(1))


#: SLURM options that can be changed for a pending job, with the name of the
#: ``scontrol update`` setting
_SCONTROL_SETTINGS = {
    "partition": "Partition",
    "constraint": "Features",
    "qos": "QOS",
    "account": "Account",
    "time": "TimeLimit",
    "mem": "MinMemoryNode",
    "cpus_per_task": "CPUsPerTask",
    "nodes": "NumNodes",
    "exclude": "ExcNodeList",
    "nodelist": "ReqNodeList",
}

#: Options removed by an empty ``scontrol update`` setting
_SCONTROL_RESETTABLE = frozenset(
    {"constraint", "qos", "account", "exclude", "nodelist"}
)

#: Memory units of ``sbatch --mem``, in mebibytes
_MEMORY_UNITS = {"K": 1 / 1024, "M": 1, "G": 1024, "T": 1024**2}


def _mebibytes(mem: str) -> int | None:
    """Memory given as for ``sbatch --mem`` (megabytes, or with a unit) in
    mebibytes (as for ``scontrol update MinMemoryNode``), None if not valid"""
    match = re.fullmatch(r"(\d+)([KMGT])?", str(mem).strip().upper())
    if match is None:
        return None
    return math.ceil(int(match[1]) * _MEMORY_UNITS[match[2] or "M"])


@dataclass
class SlurmOptions:
    # Options
    nodes: int | None = 1
    """Number of requested nodes"""

    time: str | None = None
    """Requested time"""

    account: str | None = None
    """The account for launching the job"""

    qos: str | None = None
    """The requested Quality of Service"""

    partition: str | None = None
    """The requested partition"""

    constraint: str | None = None
    """Logic expression on node features (as defined by the administator)"""

    mem: str | None = None
    """Requested memory on the node (in megabytes by default)"""

    exclude: str | None = None
    """List of hosts to exclude"""

    mem_per_gpu: str | None = None
    """Requested memory per allocated GPU (size with units: K, M, G, or T)"""

    cpus_per_task: str | None = None
    """Number of cpus requested per task"""

    nodelist: str | None = None
    """Request a specific list of hosts"""

    ntasks_per_node: int | None = None
    """Number of tasks to run on each node"""

    # GPU-related
    gpus: int | None = None
    """Number of GPUs"""

    gpus_per_node: int | None = None
    """Number of GPUs per node"""

    def args(self) -> list[str]:
        """Returns the corresponding options"""
        options = []
        for key in get_type_hints(SlurmOptions).keys():
            value = getattr(self, key, None)
            if value is not None:
                options.append(
                    f"""--{key.replace("_", "-")}={value}""",
                )

        return options

    def changes(self, target: "SlurmOptions") -> list[str] | None:
        """Settings (for ``scontrol update``) that change a pending job
        submitted with these options into one submitted with the target ones

        :return: the settings (e.g. ``["Partition=cpu", "Features=avx2"]``),
            or None if a difference cannot be changed for a pending job
        """
        settings = []
        for key in get_type_hints(SlurmOptions).keys():
            old, new = getattr(self, key), getattr(target, key)
            if old == new:
                continue
            name = _SCONTROL_SETTINGS.get(key)
            if name is None:
                return None
            if new is None:
                # Removes the setting, when it can be
                if key not in _SCONTROL_RESETTABLE:
                    return None
                new = ""
            elif key == "mem":
                # (scontrol takes mebibytes, without unit)
                if (new := _mebibytes(new)) is None:
                    return None
            settings.append(f"{name}={new}")
        return settings

    def merge(self, other: "SlurmOptions"):
        merged = SlurmOptions()

        for key, value in self.__dict__.items():
            setattr(merged, key, value)

        for key, value in other.__dict__.items():
            if value is not None:
                setattr(merged, key, value)

        return merged

    @staticmethod
    def format_time(duration_s: int):
        """Format time for the SLURM option

        :param duration_s: Time duration in seconds1
        :return: The configuration string
        """
        seconds = duration_s % 60
        minutes = (duration_s // 60) % 60
        hours = duration_s // 3600
        return f"{hours}:{minutes}:{seconds}"


#: Marks an unchanged argument
_KEEP: Any = object()


class SlurmLauncher(Launcher):
    """Slurm workload manager launcher

    https://slurm.schedmd.com/documentation.html
    """

    def __init__(
        self,
        *,
        connector: Connector = None,
        options: SlurmOptions = None,
        interval: float = 60,
        main=None,
        launcherenv: dict[str, str] = None,
        binpath="/usr/bin",
        pilot: PilotOptions | None = None,
        priority: float = 0,
    ):
        """
        Arguments:
            main: Main slurm launcher to avoid launching too many polling jobs
            interval: seconds between polling job statuses
            pilot: run the jobs in pilot allocations (beta)
            priority: priority within a DynamicLauncher (higher = preferred)
        """
        super().__init__(connector or LocalConnector.instance(), priority=priority)
        self.binpath = Path(binpath)
        self.interval = interval
        self.launcherenv = launcherenv
        self.options = options or SlurmOptions()
        self.pilot = pilot

    def __str__(self):
        pilot = f", pilot={self.pilot}" if self.pilot else ""
        return f"SlurmLauncher({self.options}, path={self.binpath}{pilot})"

    @staticmethod
    def get_cli():
        from .cli import cli

        return cli

    @cached_property
    def key(self):
        """Returns a dictionary characterizing this launcher when calling sacct/etc"""
        return (
            ("binpath", str(self.binpath)),
            ("interval", self.interval),
        )

    def config(self, *, pilot: Any = _KEEP, **kwargs):
        """Returns a new Slurm launcher with the given configuration

        :param pilot: the pilot options (``None`` to submit each job with
            sbatch); unchanged if not given
        :param kwargs: SLURM options (see :class:`SlurmOptions`), also set
            for the fallback launchers
        """
        launcher = SlurmLauncher(
            connector=self.connector,
            binpath=self.binpath,
            launcherenv=self.launcherenv,
            options=self.options.merge(SlurmOptions(**kwargs)),
            interval=self.interval,
            pilot=self.pilot if pilot is _KEEP else pilot,
            priority=self.priority,
        )
        # The fallback launchers are configured the same way
        launcher.fallback_delay = self.fallback_delay
        launcher.fallback_threshold = self.fallback_threshold
        launcher.fallback_retry_delay = self.fallback_retry_delay
        launcher.fallbacks = [
            fallback.config(pilot=pilot, **kwargs)
            if isinstance(fallback, SlurmLauncher)
            else fallback
            for fallback in self.fallbacks
        ]
        return launcher

    def availability_key(self):
        """The nodes the jobs are submitted to"""
        options = self.options
        return (
            "slurm",
            str(self.binpath),
            options.partition,
            options.constraint,
            options.qos,
            options.nodelist,
        )

    def scriptbuilder(self):
        """Returns the script builder

        We assume Unix, but should be changed to PythonScriptBuilder when working
        """
        return SlurmScriptBuilder(self)

    def processbuilder(self) -> SlurmProcessBuilder:
        """Returns the process builder for this launcher

        By default, returns the associated connector builder"""
        return SlurmProcessBuilder(self)

    def launcher_info_code(self) -> str:
        """Returns Python code to set up launcher info during task execution."""
        return (
            "    from experimaestro.launchers.slurm import SlurmLauncherInformation\n"
            "    from experimaestro import taskglobals\n"
            f'    taskglobals.Env.instance().launcher_info = SlurmLauncherInformation(binpath="{self.binpath}")\n'
        )


def srun_command(script: str, python, environments=None) -> str:
    """The end of the job script: runs the (quoted) task script, with the
    Python interpreter chosen on the node when the current environment lists
    others (see :mod:`experimaestro.launchers.environments`)"""
    if environments is None:
        environments = python_environments()
    if not environments:
        return f"srun ./{script}\n"
    return (
        shell_selection(str(python), environments)
        + f'srun "${PYTHON_VARIABLE}" ./{script}\n'
    )


class SlurmScriptBuilder(PythonScriptBuilder):
    def __init__(self, launcher: SlurmLauncher, pythonpath=None):
        super().__init__(pythonpath)
        self.launcher = launcher
        self.processtype = "slurm"

    def write(self, job):
        py_path = super().write(job)
        main_path = py_path.parent

        def relpath(path: Path):
            return shquote(self.launcher.connector.resolve(path, main_path))

        # Writes the sbatch shell script containing all the options
        sh_path = job.path / ("%s.sh" % job.name)
        with sh_path.open("wt") as out:
            out.write("""#!/bin/sh\n\n""")

            workdir = self.launcher.connector.resolve(main_path)
            out.write(f"#SBATCH --chdir={shquote(workdir)}\n")
            out.write(f"""#SBATCH --error={relpath(job.stderr)}\n""")
            out.write(f"""#SBATCH --output={relpath(job.stdout)}\n""")

            for arg in self.launcher.options.args():
                out.write(f"""#SBATCH {arg}\n""")

            # We finish by the call to srun, with the Python environment chosen
            # on the node if the current one lists others
            out.write("\n")
            out.write(srun_command(relpath(py_path), self.pythonpath))
            out.write("\n")

        self.launcher.connector.setExecutable(sh_path, True)
        return sh_path
