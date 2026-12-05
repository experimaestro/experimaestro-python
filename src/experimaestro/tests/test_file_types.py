"""Types of the files shown by the file browser (utils/files.py)"""

import json
import shutil
import subprocess

import pytest

from experimaestro.utils import files


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "scores.csv").write_text("name,score\nalpha,0.5\n")
    (tmp_path / "table.tsv").write_text("a\tb\n1\t2\n")
    (tmp_path / "steps.jsonl").write_text('{"step": 1}\n{"step": 2}\n')
    (tmp_path / "params").write_text(json.dumps({"model": "bm25"}))
    (tmp_path / "empty.txt").write_text("")
    (tmp_path / "sub").mkdir()
    return tmp_path


NAMES = ["scores.csv", "table.tsv", "steps.jsonl", "params"]


@pytest.mark.skipif(shutil.which("file") is None, reason="no file command")
def test_types_from_content(folder):
    """The file command tells the type of a file from its content; its name
    tells more when that type is generic"""
    assert files.detect_mime_types(folder, NAMES) == {
        "scores.csv": "text/csv",
        "table.tsv": "text/tab-separated-values",
        "steps.jsonl": "application/jsonl",
        "params": "application/json",
    }


def test_types_without_file_command(folder, monkeypatch):
    """Without the file command, the types are guessed from the names"""
    monkeypatch.setattr(files.shutil, "which", lambda name: None)
    assert files.detect_mime_types(folder, NAMES) == {
        "scores.csv": "text/csv",
        "table.tsv": "text/tab-separated-values",
        "steps.jsonl": "application/jsonl",
        "params": None,
    }


def test_list_dir(folder):
    """Folders first, then the files by name, with their type"""
    entries = files.list_dir(folder)
    assert [(entry.name, entry.kind) for entry in entries][:2] == [
        ("sub", "dir"),
        ("empty.txt", "file"),
    ]
    by_name = {entry.name: entry for entry in entries}
    assert by_name["sub"].mime is None
    assert by_name["scores.csv"].mime == "text/csv"
    assert by_name["scores.csv"].size == len("name,score\nalpha,0.5\n")


def test_read_file_range(folder, monkeypatch):
    """At most MAX_RANGE bytes are read; the type is given from the start of
    the file"""
    monkeypatch.setattr(files, "MAX_RANGE", 4)
    first = files.read_file_range(folder / "scores.csv", 0, 100)
    assert (first.data, first.mime) == (b"name", "text/csv")
    assert first.size == len("name,score\nalpha,0.5\n")
    after = files.read_file_range(folder / "scores.csv", 5, 100)
    assert (after.data, after.mime) == (b"scor", None)
    with pytest.raises(ValueError):
        files.read_file_range(folder / "scores.csv", -1, 4)


def test_type_aliases(folder, monkeypatch):
    """Other names of a type (e.g. by recent versions of file) are normalised"""
    monkeypatch.setattr(files.shutil, "which", lambda name: "/usr/bin/file")
    monkeypatch.setattr(
        files.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args, 0, stdout=b"steps.jsonl\0: application/x-ndjson\n"
        ),
    )
    assert files.detect_mime_types(folder, ["steps.jsonl"]) == {
        "steps.jsonl": "application/jsonl"
    }
