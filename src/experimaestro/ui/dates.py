"""Dates as shown by the TUI and the web UI (app/src/format.ts mirrors it)"""

from datetime import datetime


def _local(dt: datetime) -> datetime:
    """A date in local time (naive dates are taken as local)"""
    return dt.astimezone() if dt.tzinfo is not None else dt


def format_short_date(dt: datetime) -> str:
    """``2026-12-03 09:42``"""
    return _local(dt).strftime("%Y-%m-%d %H:%M")


def format_relative(dt: datetime, now: datetime | None = None) -> str:
    """How long ago: ``just now``, ``5 min ago``, ``2 h ago``, ``3 d ago``"""
    dt = _local(dt)
    if now is None:
        now = datetime.now(dt.tzinfo)
    minutes = int((now - dt).total_seconds() // 60)
    if minutes < 1:
        return "just now"
    if minutes < 60:
        return f"{minutes} min ago"
    if minutes < 48 * 60:
        return f"{minutes // 60} h ago"
    return f"{minutes // (24 * 60)} d ago"


def run_started_text(started_at: datetime | None, now: datetime | None = None) -> str:
    """When the run shown started: ``Started 2026-12-03 09:42 (2 h ago)``"""
    if started_at is None:
        return "Start unknown"
    return (
        f"Started {format_short_date(started_at)} ({format_relative(started_at, now)})"
    )
