"""Tests for the `experimaestro dag` CLI command (Hugging Face Hub resolution)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest
from click.testing import CliRunner

from experimaestro.cli import cli

REPO_ID = "someuser/some-model"


def _sample_serialized_objects() -> list[dict]:
    return [
        {
            "id": 1,
            "type": "Train",
            "identifier": "train_id",
            "fields": {"lr": 0.001},
            "task": 1,
        },
        {
            "id": 2,
            "type": "ModelLoader",
            "identifier": "loader_id",
            "fields": {"train": {"type": "python", "value": 1}},
            "task": 1,
        },
    ]


def _fake_hf(monkeypatch, **download_kwargs) -> MagicMock:
    """Installs a fake huggingface_hub module, returns its hf_hub_download"""
    download = MagicMock(**download_kwargs)
    monkeypatch.setitem(
        sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=download)
    )
    return download


def _no_hf(monkeypatch) -> MagicMock:
    """Makes huggingface_hub unimportable, and returns a mock of httpx.get"""
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    get = MagicMock()
    monkeypatch.setattr(httpx, "get", get)
    return get


def _workspace(tmp_path: Path) -> Path:
    """An empty workspace"""
    ws_dir = tmp_path / "ws"
    (ws_dir / "experiments").mkdir(parents=True)
    (ws_dir / ".__experimaestro__").touch()
    return ws_dir


def test_dag_hf_with_huggingface_hub(monkeypatch, tmp_path: Path):
    """`experimaestro dag owner/model` resolves via hf_hub_download when available."""
    exp_file = tmp_path / "experimaestro.json"
    exp_file.write_text(json.dumps(_sample_serialized_objects()), encoding="utf-8")
    download = _fake_hf(monkeypatch, return_value=str(exp_file))

    result = CliRunner().invoke(cli, ["dag", REPO_ID, "--mermaid", "-"])

    assert result.exit_code == 0, result.output
    assert "Resolving experimaestro.json from Hugging Face Hub" in result.stderr
    # The Mermaid diagram on stdout is not mixed with progress messages
    assert result.stdout.lstrip().startswith("graph TD")
    assert "Train" in result.stdout
    assert "ModelLoader" in result.stdout
    download.assert_called_once_with(repo_id=REPO_ID, filename="experimaestro.json")


def test_dag_hf_http_fallback_when_huggingface_hub_missing(monkeypatch, tmp_path):
    """Falls back to httpx when huggingface_hub is not installed."""
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    get = _no_hf(monkeypatch)
    get.return_value.json.return_value = _sample_serialized_objects()

    result = CliRunner().invoke(cli, ["dag", REPO_ID, "--mermaid", "-"])

    assert result.exit_code == 0, result.output
    assert "graph TD" in result.stdout
    assert "Train" in result.stdout
    get.assert_called_once()
    args, kwargs = get.call_args
    assert args[0] == (
        f"https://huggingface.co/{REPO_ID}/resolve/main/experimaestro.json"
    )
    assert kwargs["follow_redirects"] is True
    assert "Authorization" not in kwargs["headers"]


@pytest.mark.parametrize("source", ["env", "file"])
def test_dag_hf_http_fallback_token(monkeypatch, tmp_path, source):
    """The httpx fallback uses the token from the environment or the token file."""
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    get = _no_hf(monkeypatch)
    get.return_value.json.return_value = _sample_serialized_objects()
    if source == "env":
        monkeypatch.setenv("HF_TOKEN", "secret-token")
    else:
        (tmp_path / "token").write_text("secret-token\n", encoding="utf-8")

    result = CliRunner().invoke(cli, ["dag", REPO_ID, "--mermaid", "-"])

    assert result.exit_code == 0, result.output
    assert get.call_args.kwargs["headers"] == {"Authorization": "Bearer secret-token"}


def test_dag_hf_error_reported_without_workspace(monkeypatch):
    """When HF fetch fails and no workspace is defined, the HF error is shown."""
    _fake_hf(monkeypatch, side_effect=RuntimeError("404 Not Found"))

    result = CliRunner().invoke(cli, ["dag", "someuser/missing", "--mermaid", "-"])

    assert result.exit_code == 1
    assert "404 Not Found" in result.output


def test_dag_hf_error_reported_when_workspace_also_misses(monkeypatch, tmp_path):
    """When HF fetch fails and workspace has no matching experiment, HF error is shown."""
    _fake_hf(monkeypatch, side_effect=RuntimeError("404 Not Found"))
    ws_dir = _workspace(tmp_path)

    result = CliRunner().invoke(
        cli, ["dag", "someuser/missing", "-w", str(ws_dir), "--mermaid", "-"]
    )

    assert result.exit_code == 1
    assert "404 Not Found" in result.output


def test_dag_hf_malformed_json_exits_without_workspace_fallthrough(
    monkeypatch, tmp_path: Path
):
    """If HF returns invalid graph payload, report error instead of falling through."""
    bad_file = tmp_path / "experimaestro.json"
    bad_file.write_text("{not valid json", encoding="utf-8")
    _fake_hf(monkeypatch, return_value=str(bad_file))
    ws_dir = _workspace(tmp_path)

    result = CliRunner().invoke(
        cli, ["dag", "someuser/broken", "-w", str(ws_dir), "--mermaid", "-"]
    )

    assert result.exit_code == 1
    assert "Error loading serialized graph from Hugging Face Hub" in result.output
    assert "not found" not in result.output


def test_dag_workspace_job_does_not_query_hf(monkeypatch, tmp_path):
    """A workspace job (task/hash) is found without querying the Hub."""
    from experimaestro.tools.inspect_params import discovery

    params = tmp_path / "params.json"
    params.write_text(json.dumps(_sample_serialized_objects()), encoding="utf-8")
    monkeypatch.setattr(discovery, "find_job_params_file", lambda *_: params)
    download = _fake_hf(monkeypatch, side_effect=AssertionError("Hub queried"))
    ws_dir = _workspace(tmp_path)

    result = CliRunner().invoke(
        cli, ["dag", "mytask/abc123", "-w", str(ws_dir), "--mermaid", "-"]
    )

    assert result.exit_code == 0, result.output
    assert "Train" in result.stdout
    download.assert_not_called()


def test_dag_non_repo_target_does_not_query_hf(monkeypatch, tmp_path):
    """A target that is not a repository ID (task:hash) never queries the Hub."""
    download = _fake_hf(monkeypatch, side_effect=AssertionError("Hub queried"))
    ws_dir = _workspace(tmp_path)

    result = CliRunner().invoke(
        cli, ["dag", "mytask:abc123", "-w", str(ws_dir), "--mermaid", "-"]
    )

    assert result.exit_code == 1
    download.assert_not_called()
