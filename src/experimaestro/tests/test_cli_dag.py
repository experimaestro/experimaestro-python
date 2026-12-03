"""Tests for the `experimaestro dag` CLI command (Hugging Face Hub resolution)."""

from __future__ import annotations

import builtins
import json
import types
from pathlib import Path
from unittest.mock import MagicMock

from click.testing import CliRunner

from experimaestro.cli import cli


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


def test_dag_hf_with_huggingface_hub(monkeypatch, tmp_path: Path):
    """`experimaestro dag owner/model` resolves via hf_hub_download when available."""
    exp_file = tmp_path / "experimaestro.json"
    exp_file.write_text(json.dumps(_sample_serialized_objects()), encoding="utf-8")

    fake_hf = types.SimpleNamespace(
        hf_hub_download=MagicMock(return_value=str(exp_file))
    )
    monkeypatch.setitem(__import__("sys").modules, "huggingface_hub", fake_hf)

    runner = CliRunner()
    result = runner.invoke(cli, ["dag", "VictorMorand/Mice-P-61m", "--mermaid", "-"])

    assert result.exit_code == 0, result.output
    assert "Resolving experimaestro.json from Hugging Face Hub" in result.output
    assert "graph TD" in result.output
    assert "Train" in result.output
    assert "ModelLoader" in result.output
    fake_hf.hf_hub_download.assert_called_once_with(
        repo_id="VictorMorand/Mice-P-61m", filename="experimaestro.json"
    )


def test_dag_hf_http_fallback_when_huggingface_hub_missing(monkeypatch):
    """Falls back to httpx when huggingface_hub is not installed."""
    real_import = builtins.__import__

    def _no_hf_import(name, *args, **kwargs):
        if name == "huggingface_hub":
            raise ImportError("No module named 'huggingface_hub'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_hf_import)

    mock_resp = MagicMock()
    mock_resp.json.return_value = _sample_serialized_objects()
    mock_resp.raise_for_status.return_value = None

    import httpx

    mock_get = MagicMock(return_value=mock_resp)
    monkeypatch.setattr(httpx, "get", mock_get)

    runner = CliRunner()
    result = runner.invoke(cli, ["dag", "VictorMorand/Mice-P-61m", "--mermaid", "-"])

    assert result.exit_code == 0, result.output
    assert "Resolving experimaestro.json from Hugging Face Hub" in result.output
    assert "graph TD" in result.output
    assert "Train" in result.output
    mock_get.assert_called_once()
    call_args, call_kwargs = mock_get.call_args
    assert (
        call_args[0]
        == "https://huggingface.co/VictorMorand/Mice-P-61m/resolve/main/experimaestro.json"
    )
    assert call_kwargs["follow_redirects"] is True


def test_dag_hf_error_reported_when_workspace_also_misses(monkeypatch, tmp_path: Path):
    """When HF fetch fails and workspace has no matching experiment, HF error is shown."""
    fake_hf = types.SimpleNamespace(
        hf_hub_download=MagicMock(side_effect=RuntimeError("404 Not Found"))
    )
    monkeypatch.setitem(__import__("sys").modules, "huggingface_hub", fake_hf)

    # Provide an empty workspace so _open_provider succeeds and _select_experiment returns None
    ws_dir = tmp_path / "ws"
    (ws_dir / "experiments").mkdir(parents=True)

    runner = CliRunner()
    result = runner.invoke(
        cli, ["dag", "VictorMorand/DoesNotExist", "-w", str(ws_dir), "--mermaid", "-"]
    )

    assert result.exit_code == 1
    assert "404 Not Found" in result.output


def test_dag_hf_malformed_json_exits_without_workspace_fallthrough(
    monkeypatch, tmp_path: Path
):
    """If HF returns invalid graph payload, report error instead of falling through."""
    bad_file = tmp_path / "experimaestro.json"
    bad_file.write_text("{not valid json", encoding="utf-8")

    fake_hf = types.SimpleNamespace(
        hf_hub_download=MagicMock(return_value=str(bad_file))
    )
    monkeypatch.setitem(__import__("sys").modules, "huggingface_hub", fake_hf)

    runner = CliRunner()
    result = runner.invoke(cli, ["dag", "VictorMorand/BrokenRepo", "--mermaid", "-"])

    assert result.exit_code == 1
    assert "Error loading serialized graph from Hugging Face Hub" in result.output
    assert "Experiment 'VictorMorand/BrokenRepo' not found" not in result.output
