"""When the run shown started, shown with the experiment

The date is formatted by the interfaces (the browser in the web UI), so these
tests do not apply to the protocol-level driver.
"""

import re

import pytest

pytestmark = [pytest.mark.anyio, pytest.mark.ui("tui", "browser")]


def started(text: str) -> str:
    """The date of ``Started <date> (<elapsed> ago)``"""
    match = re.fullmatch(r"Started (.+) \((\d+ (?:min|h|d) ago|just now)\)", text)
    assert match, text
    return match[1]


async def test_current_run_started(ui):
    """The start of the current run is shown"""
    await ui.open_experiment("baseline")
    assert started(await ui.run_started()) == "2026-01-02 09:00"


async def test_former_run_started(ui):
    """The start of the former run shown is shown"""
    await ui.open_experiment("baseline", "20260101_100000")
    assert started(await ui.run_started()) == "2026-01-01 10:00"


async def test_single_run_started(ui):
    """Also shown when there is no run to choose (a single run)"""
    await ui.open_experiment("sweep")
    assert started(await ui.run_started()) == "2026-01-03 12:00"


@pytest.mark.ui("browser")
async def test_run_started_full_date(ui):
    """Hovering the start of the run gives the full date and time"""
    await ui.open_experiment("baseline")
    title = await ui._run_started().get_attribute("title")
    assert "2026" in title and "9:00:00" in title


@pytest.mark.ui("browser")
async def test_run_options_show_start(ui):
    """The runs are listed with their start (their id, when it is a date)"""
    await ui.open_experiment("baseline")
    labels = await ui.page.locator("select[aria-label='Run'] option").all_inner_texts()
    assert any(label.startswith("⭐ 2026-01-02 09:00:00") for label in labels)
    assert any(label.startswith("2026-01-01 10:00:00") for label in labels)
    # Each run is listed once
    assert len(labels) == 2
