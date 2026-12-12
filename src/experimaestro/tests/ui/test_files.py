"""The file browser of the web UI: the files of a job folder or of an experiment
run, and their preview"""

import base64
import json
import shutil

import pytest

from experimaestro.webui.routes import files as files_routes

from .conftest import DRIVERS
from .drivers import job_folder, run_folder
from .scenario import LEARN_DONE

pytestmark = pytest.mark.anyio

#: The interfaces with a file browser
WITH_FILES = pytest.mark.ui("web", "browser")

#: A 1x1 PNG image
PIXEL = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgG"
    "AWjR9awAAAABJRU5ErkJggg=="
)

CONFIG = {"model": "bm25", "metrics": {"map": 0.25}}


@pytest.fixture
def job_files(provider):
    """Files written by LEARN_DONE in its folder"""
    folder = job_folder(provider, "pkg.Learn", LEARN_DONE)
    (folder / "scores.csv").write_text("name,score\nalpha,0.5\nbeta,0.7\n")
    (folder / "config.json").write_text(json.dumps(CONFIG))
    # JSON without extension: told by its content
    (folder / "params").write_text(json.dumps(CONFIG))
    (folder / "plot.png").write_bytes(PIXEL)
    (folder / "results").mkdir()
    (folder / "results" / "metrics.jsonl").write_text('{"step": 1}\n{"step": 2}\n')
    (folder / "results" / "notes.txt").write_text("converged after 2 steps\n")
    return folder


@pytest.fixture
async def web(ui_provider):
    """The web server (HTTP checks, whatever the client)"""
    async with DRIVERS["web"](ui_provider) as driver:
        await driver.open_experiment("baseline")
        yield driver


@WITH_FILES
async def test_job_folder_listed(ui, job_files):
    """The files of a job folder are listed, folders first, and its folders
    can be opened"""
    await ui.open_experiment("baseline")
    files = await ui.job_files(LEARN_DONE)
    assert list(files)[0] == "results"
    assert files["results"] == "dir"
    assert {"scores.csv", "config.json", "params", "plot.png"} <= set(files)
    assert files["scores.csv"] == "file"
    assert await ui.job_files(LEARN_DONE, "results") == {
        "metrics.jsonl": "file",
        "notes.txt": "file",
    }


@WITH_FILES
async def test_file_previews(ui, job_files):
    """Each file is shown with its type"""
    await ui.open_experiment("baseline")

    csv = await ui.job_file(LEARN_DONE, "scores.csv")
    assert csv.mime == "text/csv" and "alpha" in csv.text

    config = await ui.job_file(LEARN_DONE, "config.json")
    assert config.mime == "application/json" and "model" in config.text

    image = await ui.job_file(LEARN_DONE, "plot.png")
    assert image.mime == "image/png" and image.text is None

    notes = await ui.job_file(LEARN_DONE, "results/notes.txt")
    assert notes.mime == "text/plain" and "converged" in notes.text

    metrics = await ui.job_file(LEARN_DONE, "results/metrics.jsonl")
    assert metrics.mime == "application/jsonl" and "step" in metrics.text


@WITH_FILES
@pytest.mark.skipif(shutil.which("file") is None, reason="no file command")
async def test_type_from_content(ui, job_files):
    """A file without extension gets the type of its content"""
    await ui.open_experiment("baseline")
    params = await ui.job_file(LEARN_DONE, "params")
    assert params.mime == "application/json"


@pytest.mark.ui("browser")
async def test_previews_rendered(ui, job_files):
    """The browser shows CSV files as tables, JSON files as trees, images as
    images, and the other text files as text"""
    await ui.open_experiment("baseline")
    kinds = {
        path: (await ui.job_file(LEARN_DONE, path)).kind
        for path in (
            "scores.csv",
            "config.json",
            "plot.png",
            "results/metrics.jsonl",
            "results/notes.txt",
        )
    }
    assert kinds == {
        "scores.csv": "csv",
        "config.json": "json",
        "plot.png": "image",
        "results/metrics.jsonl": "jsonl",
        "results/notes.txt": "text",
    }


async def test_only_job_files(web, job_files):
    """Only the files of the job folder are sent"""
    assert web.file_response(LEARN_DONE, "../" + LEARN_DONE).status_code == 403
    assert web.file_response(LEARN_DONE, str(job_files / "params")).status_code == 403
    assert web.file_response(LEARN_DONE, "missing.txt").status_code == 404
    assert web.file_response(LEARN_DONE, "results").status_code == 400


async def test_file_response(web, job_files, ui_provider, monkeypatch):
    """Files are sent with their size, can be downloaded, are never run as
    pages of the web UI; whole files are sent from a local file (a copy for
    a remote workspace), or are read by blocks when they cannot be copied
    (refused when too large)"""
    response = web.file_response(LEARN_DONE, "scores.csv", download=1)
    assert response.headers["x-file-size"] == str(
        (job_files / "scores.csv").stat().st_size
    )
    assert response.headers["content-disposition"].startswith("attachment")
    assert response.headers["content-security-policy"] == "sandbox"

    # The first bytes only
    response = web.file_response(LEARN_DONE, "scores.csv", length=4)
    assert response.content == b"name"

    monkeypatch.setattr(files_routes, "MAX_FILE_SIZE", 10)
    monkeypatch.setattr(files_routes, "MAX_RANGE", 8)
    response = web.client.get(
        f"/api/jobs/pkg.Learn/{LEARN_DONE}/file", params={"path": "scores.csv"}
    )
    if ui_provider.is_remote:
        # The in-process transport cannot copy files
        assert response.status_code == 413
    else:
        assert response.content == (job_files / "scores.csv").read_bytes()
        assert response.headers["content-type"].startswith("text/csv")
    # Read by blocks of MAX_RANGE bytes
    response = web.file_response(LEARN_DONE, "scores.csv", length=10)
    assert response.content == b"name,score"


async def test_files_page_served(web, job_files):
    """A link to the files of a job opens the web UI"""
    response = web.client.get(
        f"/xps/baseline/jobs/pkg.Learn/{LEARN_DONE}/files/results"
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")


# --- Files of an experiment run

#: Former and current runs of the "baseline" experiment
FORMER, CURRENT = "20260101_100000", "20260102_090000"


@pytest.fixture
def run_files(provider):
    """Files written by both runs of an experiment (only the current one has
    results)"""
    for run_id in (FORMER, CURRENT):
        folder = run_folder(provider, "baseline", run_id)
        (folder / "notes.txt").write_text(f"notes of {run_id}\n")
    results = folder / "results"
    results.mkdir()
    (results / "scores.csv").write_text("name,score\nalpha,0.5\n")
    # Results often link to the files of the jobs
    job = job_folder(provider, "pkg.Learn", LEARN_DONE)
    (job / "runs").mkdir()
    (job / "runs" / "metrics.txt").write_text("loss 0.1\n")
    (results / "learn").symlink_to(job / "runs")
    return folder


@WITH_FILES
async def test_experiment_files(ui, run_files):
    """The files of the current run are listed and previewed, following the
    links to the files of the jobs"""
    files = await ui.experiment_files("baseline")
    assert files["results"] == "dir" and files["notes.txt"] == "file"
    assert await ui.experiment_files("baseline", "results") == {
        "learn": "dir",
        "scores.csv": "file",
    }
    scores = await ui.experiment_file("baseline", "results/scores.csv")
    assert scores.mime == "text/csv" and "alpha" in scores.text
    metrics = await ui.experiment_file("baseline", "results/learn/metrics.txt")
    assert "loss 0.1" in metrics.text


@WITH_FILES
async def test_former_run_files(ui, run_files):
    """The files are those of the run shown"""
    assert "results" not in await ui.experiment_files("baseline", run_id=FORMER)
    notes = await ui.experiment_file("baseline", "notes.txt", run_id=FORMER)
    assert f"notes of {FORMER}" in notes.text
    notes = await ui.experiment_file("baseline", "notes.txt")
    assert f"notes of {CURRENT}" in notes.text


async def test_only_run_files(web, run_files):
    """Only the files of the run folder are sent"""

    def status(path, **kwargs):
        return web.experiment_response(
            "file", kwargs.pop("xp", "baseline"), path=path, **kwargs
        ).status_code

    assert status("notes.txt") == 200
    assert status(f"../{FORMER}/notes.txt") == 403
    assert status(str(run_files / "notes.txt")) == 403
    assert status("missing.txt") == 404
    assert status("results") == 400
    assert status("notes.txt", run_id="missing") == 404
    assert status("notes.txt", xp="missing") == 404
    web.client.cookies.clear()
    assert status("notes.txt") == 401


@pytest.mark.ui("browser")
async def test_files_open_on_results(ui, run_files):
    """The Files page opens on the results, or on the run folder when there
    are none; its URL names the file shown"""

    async def shown() -> set[str]:
        await ui.page.get_by_test_id("file-list").wait_for()
        await ui.settle()
        return set(await ui._listed_files(ui.page.locator("body")))

    fallback = ui.page.get_by_test_id("file-fallback")
    await ui.open_experiment("baseline")
    await ui._nav("Files")
    assert ui.page.url == f"{ui.url}/xps/baseline/files/results"
    assert await shown() == {"learn", "scores.csv"}
    assert not await fallback.count()

    await ui.page.locator("select[aria-label='Run']").select_option(FORMER)
    await fallback.wait_for()
    assert "notes.txt" in await shown()

    await ui.page.goto(f"{ui.url}/xps/baseline/files/results/scores.csv")
    await ui.page.get_by_test_id("csv-table").wait_for()

    await ui.page.goto(f"{ui.url}/all/files")
    await ui.page.get_by_text("Select an experiment").wait_for()


@pytest.mark.ui("browser")
async def test_back_to_the_files(ui, run_files):
    """The file shown replaces the list, which is a click away"""
    files = ui.page.get_by_test_id("file-list")
    preview = ui.page.get_by_test_id("file-preview")
    scores = files.get_by_text("scores.csv")

    await ui.experiment_file("baseline", "results/scores.csv")
    assert not await files.count()
    await ui.page.get_by_title("Back to the files").click()
    await scores.click()
    await preview.wait_for()

    # Also from the path of the file
    path = ui.page.get_by_test_id("file-breadcrumb")
    assert "scores.csv" in await path.inner_text()
    await path.get_by_text("results").click()
    await scores.wait_for()
    assert not await preview.count()
    assert ui.page.url == f"{ui.url}/xps/baseline/files/results"
