"""Process utilities for async process waiting

Provides true async process waiting using OS-native mechanisms:
- Linux 5.3+: pidfd_open
- macOS/BSD: kqueue with EVFILT_PROC
- Fallback: polling with psutil
"""

# Needed until psutil can wait for a process asynchronously (since 7.2.2,
# Process.wait is event-driven, but still blocking):
# https://github.com/giampaolo/psutil/issues/2703

__lazy_modules__ = ["psutil"]  # PEP 810 (Python 3.15+)

import asyncio
import logging
import os
import select
import sys

import psutil

logger = logging.getLogger("xpm.psutils")


async def _aio_wait_pidfd(pid: int) -> int | None:
    """Wait for process using pidfd (Linux 5.3+, true async)"""
    loop = asyncio.get_event_loop()
    pidfd = os.pidfd_open(pid)

    try:
        future = loop.create_future()
        loop.add_reader(pidfd, future.set_result, None)

        try:
            await future
        finally:
            loop.remove_reader(pidfd)

        try:
            reaped, status = os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            # Not our child (e.g. a re-attached job) or already reaped: the
            # process ended, but its exit code cannot be known
            return None
        if reaped == 0:
            return None
        return os.waitstatus_to_exitcode(status)
    finally:
        os.close(pidfd)


async def _aio_wait_kqueue(pid: int) -> int | None:
    """Wait for process using kqueue (macOS/BSD, true async)"""
    loop = asyncio.get_event_loop()
    kq = select.kqueue()

    # NOTE_EXITSTATUS is required to get the exit status in the data field
    # Python's select module doesn't expose this constant, so define it here
    NOTE_EXITSTATUS = 0x04000000

    try:
        event = select.kevent(
            pid,
            filter=select.KQ_FILTER_PROC,
            flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
            fflags=select.KQ_NOTE_EXIT | NOTE_EXITSTATUS,
        )
        kq.control([event], 0)

        future = loop.create_future()
        loop.add_reader(kq.fileno(), future.set_result, None)

        try:
            await future
        finally:
            loop.remove_reader(kq.fileno())

        events = kq.control([], 1, 0)
        # Reap the child (kqueue only reports its exit), or it stays a zombie
        try:
            os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            pass  # Not our child (e.g. a re-attached job)
        if events:
            # With NOTE_EXITSTATUS, data contains the raw wait status
            raw_status = events[0].data
            exit_code = os.waitstatus_to_exitcode(raw_status)
            logger.debug(
                "kqueue exit: pid=%s raw_status=%s exit_code=%s",
                pid,
                raw_status,
                exit_code,
            )
            return exit_code
        return None
    finally:
        kq.close()


async def _aio_wait_polling(pid: int) -> int | None:
    """Fallback: wait for process using polling"""
    poll_interval = 0.01

    try:
        proc = psutil.Process(pid)
        # A zombie process has already exited but lingers until reaped by its
        # parent; psutil's is_running() reports it as running, so polling on
        # is_running() alone loops forever. Check the status explicitly. This
        # is the common case when the child exits before we start waiting (so
        # pidfd_open raised ProcessLookupError and we fell back to here).
        while proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE:
            await asyncio.sleep(poll_interval)
            poll_interval = min(poll_interval * 1.5, 10.0)
        # Reap the (possibly zombie) child and return its exit code.
        return proc.wait(timeout=1)
    except (psutil.NoSuchProcess, psutil.TimeoutExpired):
        return None


def _has_pidfd() -> bool:
    """Check if pidfd_open is available (Linux 5.3+)"""
    return sys.platform == "linux" and hasattr(os, "pidfd_open")


def _has_kqueue() -> bool:
    """Check if kqueue is available (macOS/BSD)"""
    return sys.platform == "darwin" and hasattr(select, "kqueue")


async def aio_wait_pid(pid: int) -> int | None:
    """Cross-platform async wait for process exit (true async when available)

    Uses pidfd on Linux 5.3+, kqueue on macOS/BSD, falls back to polling.

    Args:
        pid: Process ID to wait for

    Returns:
        Exit code of the process, or None if it cannot be known (e.g. on Linux,
        when the process is not a child of this one)
    """
    if _has_pidfd():
        try:
            return await _aio_wait_pidfd(pid)
        except OSError:
            # pidfd_open raises ProcessLookupError if the process already
            # exited before we started waiting (common for fast tasks); the
            # polling fallback handles that (including reaping a zombie).
            logger.debug("pidfd path failed for PID %s, falling back to polling", pid)
    elif _has_kqueue():
        try:
            return await _aio_wait_kqueue(pid)
        except OSError:
            logger.debug("kqueue failed for PID %s, falling back to polling", pid)

    return await _aio_wait_polling(pid)
