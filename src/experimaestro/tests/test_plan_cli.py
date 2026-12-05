"""Tests of `experimaestro run` with plan modules and YAML files of studies"""

import json
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from experimaestro.cli import cli

FIXTURES = Path(__file__).parent / "fixtures" / "plans"


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(FIXTURES))
    workdir = tmp_path / "workdir"
    workdir.mkdir()

    def invoke(*args, dry_run=True):
        options = ["--workdir", str(workdir)]
        if dry_run:
            options += ["--run-mode", "DRY_RUN"]
        result = CliRunner().invoke(cli, ["run", *options, *args])
        return result

    yield invoke
    for name in ("plans_fixture", "plans_yaml_fixture"):
        sys.modules.pop(name, None)


def test_list_definitions(run):
    result = run("plans_fixture")
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert "training  plans_fixture.training  A training" in lines
    assert "ablation  ablation" in lines


def test_list_patches(run):
    result = run("plans_fixture:training", "--list-patches")
    assert result.exit_code == 0, result.output
    assert result.output.splitlines() == [
        "layers=2,lr=0.001",
        "layers=2,lr=0.0001",
        "layers=4,lr=0.001",
        "layers=4,lr=0.0001",
    ]
    result = run("plans_fixture:ablation", "--list-patches")
    assert result.output.splitlines() == ["reference", "decay=0.1", "dim=64"]


def test_run_study(run):
    result = run("plans_fixture:training")
    assert result.exit_code == 0, result.output
    assert "RUN layers=4,lr=0.0001 layers=4 lr=0.0001 decay=0.0 seed=12" in (
        result.output
    )
    assert result.output.count("RUN ") == 4


def test_patch_option(run):
    result = run("plans_fixture:training", "--patch", "layers=4,lr=0.001")
    assert result.exit_code == 0, result.output
    assert result.output.count("RUN ") == 1
    result = run("plans_fixture:training", "--patch", "nope")
    assert result.exit_code != 0
    assert "unknown patch nope" in result.output


def test_command_line_patch(run):
    result = run("plans_fixture:training", "-c", "seed=3")
    assert result.exit_code == 0, result.output
    assert result.output.count("seed=3") == 4
    result = run("plans_fixture:training", "-c", "lr=0.1")
    assert result.exit_code != 0
    assert "lr varies in the plan (2 values)" in result.output
    result = run("plans_fixture:training", "-c", "nothing=1")
    assert result.exit_code != 0
    assert "no field 'nothing'" in result.output


def test_show(run):
    result = run("plans_fixture:training", "--show")
    assert result.exit_code == 0, result.output
    assert "seed: 12" in result.output
    assert "layers=4,lr=0.001:\n  model.layers: 4\n  lr: 0.001" in result.output


def test_plain_run_function(run):
    result = run("plans_fixture:single")
    assert result.exit_code == 0, result.output
    assert "PLAIN lr=0.001 seed=12" in result.output
    result = run("plans_fixture:several")
    assert result.exit_code != 0
    assert "use a Study" in result.output
    result = run("plans_fixture:several", "--patch", "seed=2")
    assert "PLAIN lr=0.001 seed=2" in result.output


def test_plan_is_recorded(run, tmp_path):
    result = run("plans_fixture:ablation", dry_run=False)
    assert result.exit_code == 0, result.output
    # (the run folder and the link to the current run)
    (record,) = {
        path.resolve()
        for path in (tmp_path / "workdir" / "experiments" / "ablation").glob(
            "*/plan.json"
        )
    }
    data = json.loads(record.read_text())
    assert [p["id"] for p in data["patches"]] == ["reference", "decay=0.1", "dim=64"]
    assert data["shared"]["seed"] == 12
    assert data["patches"][2]["tags"] == {"dim": 64}


def test_yaml_study(run):
    yaml_file = str(FIXTURES / "study.yaml")
    result = run(yaml_file, "--list-patches")
    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[-4:] == [
        "layers=2,lr=0.01",
        "layers=2,lr=0.001,decay=0.1",
        "layers=4,lr=0.01",
        "layers=4,lr=0.001,decay=0.1",
    ]
    result = run(yaml_file)
    assert result.exit_code == 0, result.output
    assert "RUN layers=4,lr=0.01 layers=4 lr=0.01 decay=0.0" in result.output


def test_list_patches_needs_a_plan(run, tmp_path):
    (tmp_path / "plain.yaml").write_text("id: plain\nmodule: plans_fixture\n")
    result = run(str(tmp_path / "plain.yaml"), "--list-patches")
    assert result.exit_code != 0
    assert "need a plan" in result.output
