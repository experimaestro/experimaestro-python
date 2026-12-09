"""Tests of `experimaestro tools refactor yaml-to-plan`"""

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

EXPERIMENT = """
from enum import Enum
from pathlib import Path
from experimaestro.experiments import ExperimentSpecification, specification
from experimaestro.experiments.grid import GridSearch
from experimaestro.experiments.plan import Plan

class Mode(Enum):
    FAST = "fast"
    SLOW = "slow"

@specification
class Model:
    layers: GridSearch[int] = 1
    name: str = "small"

@specification
class Base(ExperimentSpecification):
    seed: int = 0
    mode: Mode = Mode.FAST
    model: Model = Model()

@specification
class Training(Base):
    lr: GridSearch[float] = 0.1
    epochs: int = 1
    sizes: list[int] = [1]
    options: dict[str, int] = {}
    folder: Path = Path(".")

@specification
class Evaluation(Base):
    metric: str = "acc"

def run(helper, spec: Training):
    \"\"\"Trains\"\"\"
"""

FILES = {
    "proj/setup.py": "import os\nos.environ['XPM_TEST_SETUP'] = '1'\n",
    "proj/training.py": EXPERIMENT,
    "proj/evaluation.py": """
        import os
        from proj.training import Evaluation
        assert os.environ["XPM_TEST_SETUP"] == "1"

        def run(helper, spec: Evaluation): ...
        """,
    "proj/planned.py": """
        from experimaestro.experiments.plan import Plan
        from proj.training import Training

        def run(helper, plan: Plan[Training]): ...
        """,
    # Used by the two experiments: a patch of Base
    "xps/_common.yaml": """
        # Seed of the paper
        seed: 12  # not 42
        model:
          # The big one
          name: big
        """,
    "xps/_train.yaml": """
        imports: [_common]
        module: proj.training
        lr: 1e-3
        options: {a: 1}
        """,
    # Names that are not Python identifiers
    "xps/X+Y/1-train.yaml": """
        imports: [../_train.yaml]
        id: train
        title: "A \\"title\\""
        tags: [a, b]
        mode: slow
        dirty_git: ignore
        folder: some/folder
        sizes:
          - 1
          - 2
        """,
    "xps/child.yaml": """
        parent: X+Y/1-train.yaml
        id: child
        epochs: 3
        """,
    "xps/merged.yaml": """
        imports: [_train.yaml]
        id: merged
        options: {b: 2}
        """,
    "xps/grid.yaml": """
        imports: [_train.yaml]
        id: grid
        lr: [0.1, 0.2, 0.1]
        model:
          layers: {range: [1, 4]}
        grid_search:
          seed: [1, 2]
          config_dicts:
            - {epochs: 2}
            - {epochs: 3, model.name: tiny}
        """,
    "xps/mult.yaml": """
        id: mult
        module: proj.training
        lr: {range_mult: [1e-4, 3, 10]}
        """,
    "xps/single.yaml": """
        id: single
        module: proj.training
        lr: [0.5]
        """,
    "xps/eval.yaml": """
        imports: [_common.yaml]
        id: eval
        pre_experiment: ../proj/setup.py
        module: proj.evaluation
        metric: f1
        """,
    "xps/planned.yaml": "{id: planned, module: proj.planned, epochs: 5}",
    "xps/file.yaml": "{id: file, file: ../proj/training.py, epochs: 4}",
    "xps/other.yaml": "something: else",
    ".hidden/x.yaml": "{id: x, module: proj.training}",
}


@pytest.fixture
def project(tmp_path):
    for name, content in FILES.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(content).lstrip("\n"))
    return tmp_path


def convert(project: Path, *args: str, code: int = 0) -> str:
    """In a process: the modules of the project are imported"""
    process = subprocess.run(
        [sys.executable, "-m", "experimaestro"]
        + ["tools", "refactor", "yaml-to-plan", *args],
        cwd=project,
        capture_output=True,
        text=True,
    )
    assert process.returncode == code, process.stdout + process.stderr
    return process.stdout


def test_folder(project):
    yamls = {p: p.read_text() for p in project.rglob("*.yaml")}
    output = convert(project, ".", "--perform")
    assert "9 experiment(s) converted and checked, 0 with differences" in output
    assert "xps/other.yaml: skipped" in output
    assert "proj.training: run(helper, spec) must become" in output
    assert not list((project / ".hidden").glob("*.py"))
    # The YAML files are kept
    assert yamls == {p: p.read_text() for p in project.rglob("*.yaml")}

    xps = project / "xps"
    common = (xps / "_common.py").read_text()
    assert "def base(s: Base):" in common
    assert "# Seed of the paper\n    s.seed = 12  # not 42" in common
    assert "# The big one" in common
    assert "ExperimentDefinition" not in common

    train = (xps / "X_Y" / "_1_train.py").read_text()
    assert "@patch(extends=train_base)" in train
    assert "from xps._train import base as train_base" in train
    assert "    s.lr = 0.001" in (xps / "_train.py").read_text()
    # Not the values of the imported files
    assert "seed" not in train

    grid = (xps / "grid.py").read_text()
    assert "p.model.layers: range(1, 4)" in grid
    assert "p.lr: [0.1, 0.2]" in grid
    assert "geometric(0.0001, 3, 10.0)" in (xps / "mult.py").read_text()

    # Dictionaries are merged by YAML files: no patch is extended
    merged = (xps / "merged.py").read_text()
    assert "import base" not in merged and "'a': 1, 'b': 2" in merged

    evaluation = (xps / "eval.py").read_text()
    assert evaluation.index("import proj.setup") < evaluation.index("proj.evaluation")


def test_run_converted(project):
    """The converted experiments are run as documented"""
    convert(project, "xps", "--perform")

    def xpm(*args):
        process = subprocess.run(
            [sys.executable, "-m", "experimaestro", *args],
            cwd=project,
            capture_output=True,
            text=True,
        )
        assert process.returncode == 0, process.stdout + process.stderr
        return process.stdout

    patches = xpm("plan", "list", "xps/grid.py")
    # 2 x 3 x 2 x 2, after the comment
    expression, *ids = patches.strip().splitlines()
    assert len([i for i in ids if not i.startswith("#")]) >= 24
    xpm(
        "run", "xps/child.py", "--run-mode", "dry_run", "--workdir", str(project / "ws")
    )
    shown = xpm("plan", "show", "xps/X_Y/_1_train.py")
    assert "id: train" in shown and "seed: 12" in shown


def test_dry_run(project):
    output = convert(project, "xps/mult.yaml")
    assert "DRY RUN: 1 experiment(s)" in output
    assert "grid(p.lr, geometric(" in output
    assert not (project / "xps" / "mult.py").exists()


def test_files_and_imports(project):
    """The imported files are converted too"""
    convert(project, "xps/child.yaml", "xps/mult.yaml", "--perform")
    files = {
        p.relative_to(project / "xps").as_posix()
        for p in project.rglob("*.py")
        if p.is_relative_to(project / "xps")
    }
    assert files == {
        "_common.py",
        "_train.py",
        "X_Y/_1_train.py",
        "child.py",
        "mult.py",
    }


def test_output_folder(project):
    convert(project, "xps", "--perform", "--output", "proj/xps")
    assert (project / "proj" / "xps" / "child.py").exists()
    assert not list((project / "xps").rglob("*.py"))


def test_existing_files(project):
    """Python files are not replaced, except (--force) converted ones"""
    path = project / "xps" / "mult.py"
    path.write_text("# precious")
    convert(project, "xps/mult.yaml", "--perform")
    assert path.read_text() == "# precious"
    converted = project / "xps" / "mult_xp.py"
    converted.write_text(converted.read_text() + "# changed")
    output = convert(project, "xps/mult.yaml", "--perform")
    assert "already converted" in output
    assert "# changed" in converted.read_text()
    assert not (project / "xps" / "mult_xp2.py").exists()
    convert(project, "xps/mult.yaml", "--perform", "--force")
    assert path.read_text() == "# precious"
    assert "# changed" not in converted.read_text()


def test_errors(project):
    (project / "xps" / "bad.yaml").write_text("{id: bad, module: proj.nowhere}")
    (project / "xps" / "missing.yaml").write_text("{id: x, imports: [nowhere.yaml]}")
    output = convert(project, "xps", "--perform", code=1)
    assert "xps/bad.yaml: NOT CONVERTED" in output
    assert "xps/missing.yaml: NOT CONVERTED" in output
    assert "9 experiment(s) converted and checked" in output


def test_verification(project):
    """A conversion that changes the specifications is reported"""
    code = """
import sys
from pathlib import Path
from experimaestro.experiments.plan.from_yaml import Converter, verify
result = Converter().convert([Path("xps/mult.yaml"), Path("xps/child.yaml")])
for path, code in result.modules.items():
    path.parent.mkdir(exist_ok=True)
    path.write_text(code.replace("epochs = 3", "epochs = 4"))
for path, error in verify(result).items():
    print(path.name, error)
"""
    process = subprocess.run(
        [sys.executable, "-c", code], cwd=project, capture_output=True, text=True
    )
    assert process.stdout.splitlines() == [
        "child.py epochs: 3 in the YAML file, 4 in Python"
    ], process.stderr


# --- Removing the YAML files


def git(project: Path, *args: str):
    options = ["-c", "user.name=Test", "-c", "user.email=test@example.org"]
    options += ["-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
    subprocess.run(
        ["git", *options, *args], cwd=project, check=True, capture_output=True
    )


@pytest.fixture
def repository(project):
    git(project, "init")
    git(project, "add", "-A")
    git(project, "commit", "-m", "files")
    return project


def yaml_files(project: Path) -> set[str]:
    folder = project / "xps"
    return {p.relative_to(folder).as_posix() for p in folder.rglob("*.yaml")}


def test_remove(repository):
    before = yaml_files(repository)
    # Only with --perform
    output = convert(repository, "xps", "--remove-yaml")
    assert "xps/mult.yaml: would be removed" in output
    assert yaml_files(repository) == before

    output = convert(repository, "xps", "--perform", "--remove-yaml")
    assert "xps/mult.yaml: removed" in output
    # Not an experiment
    assert yaml_files(repository) == {"other.yaml"}


def test_remove_after_conversion(repository):
    """The files are removed after a first conversion, and an edition"""
    convert(repository, "xps", "--perform")
    path = repository / "xps" / "mult.py"
    path.write_text(path.read_text() + "# changed")
    child = repository / "xps" / "child.py"
    child.write_text(child.read_text().replace("epochs = 3", "epochs = 4"))
    convert(repository, "xps", "--perform", "--remove-yaml", code=1)
    assert "# changed" in path.read_text()
    # It differs: it is kept, with what it imports
    assert yaml_files(repository) == {
        "other.yaml",
        "child.yaml",
        "X+Y/1-train.yaml",
        "_train.yaml",
        "_common.yaml",
    }


def test_remove_only_given(repository):
    """A file that is imported by another one, or not given, is kept"""
    before = yaml_files(repository)
    convert(
        repository,
        *("xps/mult.yaml", "xps/X+Y/1-train.yaml", "xps/eval.yaml"),
        *("--perform", "--remove-yaml"),
    )
    assert before - yaml_files(repository) == {"mult.yaml", "eval.yaml"}


def test_remove_not_committed(repository):
    xps = repository / "xps"
    (xps / "mult.yaml").write_text((xps / "mult.yaml").read_text() + "# changed\n")
    (xps / "new.yaml").write_text("{id: new, module: proj.training}")
    (xps / "staged.yaml").write_text("{id: staged, module: proj.training}")
    git(repository, "add", "xps/staged.yaml")
    args = ("xps", "--perform", "--remove-yaml")
    output = convert(repository, *args, code=1)
    assert "xps/mult.yaml: kept, not committed" in output
    assert "xps/new.yaml: kept, not tracked by git" in output
    assert "xps/staged.yaml: kept, not committed" in output
    kept = {"mult.yaml", "new.yaml", "staged.yaml", "other.yaml"}
    assert yaml_files(repository) == kept

    convert(repository, *args, "--force-remove")
    assert yaml_files(repository) == {"other.yaml"}


def test_remove_no_git(project, monkeypatch):
    # The temporary folder might be in a repository
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(project.parent.resolve()))
    before = yaml_files(project)
    args = ("xps", "--perform", "--remove-yaml")
    output = convert(project, *args, code=1)
    assert "xps/mult.yaml: kept, not in a git repository" in output
    assert yaml_files(project) == before
    convert(project, *args, "--force-remove")
    assert yaml_files(project) == {"other.yaml"}


def test_force_remove_alone(project):
    convert(project, "xps", "--perform", "--force-remove", code=2)
