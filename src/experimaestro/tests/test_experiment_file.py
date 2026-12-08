"""Tests of `experimaestro run` with a YAML file naming a Python file"""

import json
import sys
import types

import pytest
from click.testing import CliRunner

from experimaestro import Config, Param
from experimaestro.cli import cli
from experimaestro.experiments.cli import load_experiment_file

EXPERIMENT = """
from experimaestro import Param, PathGenerator, Meta, Path, Task, field
from experimaestro.experiments import ExperimentSpecification, specification


class FileTask(Task):
    x: Param[int]
    output: Meta[Path] = field(default_factory=PathGenerator("output.txt"))

    def execute(self):
        self.output.write_text(str(self.x))


@specification
class Specification(ExperimentSpecification):
    x: int = 1


def run(helper, spec: Specification):
    FileTask.C(x=spec.x).submit()
"""

NAME = "xpm_experiment_file"


@pytest.fixture(autouse=True)
def clean_modules(monkeypatch):
    monkeypatch.setattr(sys, "path", sys.path[:])
    yield
    sys.modules.pop(NAME, None)


def test_task_in_experiment_file(tmp_path):
    """The experiment file can define the tasks it submits"""
    (tmp_path / f"{NAME}.py").write_text(EXPERIMENT)
    yaml_file = tmp_path / "experiment.yaml"
    yaml_file.write_text(json.dumps({"id": "file-task", "file": NAME, "x": 3}))
    workdir = tmp_path / "workdir"
    workdir.mkdir()

    result = CliRunner().invoke(cli, ["run", "--workdir", str(workdir), str(yaml_file)])
    assert result.exit_code == 0, (result.output, result.exception)
    (output,) = workdir.glob("jobs/*/*/output.txt")
    assert output.read_text() == "3"


def test_failing_experiment_file(tmp_path):
    """A file that cannot be loaded is not left in sys.modules"""
    path = tmp_path / f"{NAME}.py"
    path.write_text("raise ValueError('failed')")
    with pytest.raises(ValueError, match="failed"):
        load_experiment_file(NAME, path)
    assert NAME not in sys.modules


def test_experiment_file_named_as_module(tmp_path, monkeypatch):
    """An experiment file does not replace another module"""
    other = types.ModuleType(NAME)
    monkeypatch.setitem(sys.modules, NAME, other)
    path = tmp_path / f"{NAME}.py"
    path.write_text("x = 1")
    assert load_experiment_file(NAME, path).x == 1
    assert sys.modules[NAME] is other


def test_unknown_module():
    """Clear error for a configuration whose module is not in sys.modules"""

    class Unknown(Config):
        x: Param[int]

    Unknown.__module__ = "xpm_unknown_module"
    xpmtype = Unknown.__getxpmtype__()
    xpmtype.originaltype.__module__ = "xpm_unknown_module"
    with pytest.raises(RuntimeError, match="xpm_unknown_module"):
        xpmtype.arguments
