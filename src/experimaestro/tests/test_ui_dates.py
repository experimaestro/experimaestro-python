"""Dates as shown by the interfaces (mirrored by app/src/format.ts)"""

from datetime import datetime, timedelta

import pytest

from experimaestro.ui.dates import format_relative, run_started_text

NOW = datetime(2026, 5, 4, 12, 0)


@pytest.mark.parametrize(
    "elapsed, text",
    [
        (timedelta(seconds=30), "just now"),
        (timedelta(minutes=5), "5 min ago"),
        (timedelta(minutes=59), "59 min ago"),
        (timedelta(hours=2, minutes=30), "2 h ago"),
        (timedelta(hours=47), "47 h ago"),
        (timedelta(days=3, hours=1), "3 d ago"),
    ],
)
def test_format_relative(elapsed, text):
    assert format_relative(NOW - elapsed, NOW) == text


def test_run_started_text():
    started = datetime(2026, 5, 4, 9, 42)
    assert run_started_text(started, NOW) == "Started 2026-05-04 09:42 (2 h ago)"
    assert run_started_text(None) == "Start unknown"
