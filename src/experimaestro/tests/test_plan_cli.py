"""Tests of `experimaestro run` and `experimaestro plan` with plan modules and YAML files"""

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
    _unload_fixtures()


@pytest.fixture
def plan(run):
    """Invokes `experimaestro plan COMMAND ARGS` (``run``: unloads the fixtures)"""

    def invoke(command, *args):
        return CliRunner().invoke(cli, ["plan", command, *args])

    return invoke


def _unload_fixtures():
    for name in list(sys.modules):
        if name in (
            "plans_fixture",
            "plans_yaml_fixture",
            "plans_grid_fixture",
            "plans_tuning_fixture",
            "proj",
        ) or (name.startswith(("proj.", "pkg"))):
            sys.modules.pop(name, None)


def test_list_definitions(run, plan):
    # run needs a name
    result = run("plans_fixture")
    assert result.exit_code == 2
    assert "plans_fixture defines several experiments (training, ablation" in (
        result.output
    )
    result = plan("list", "plans_fixture")
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert "training    plans_fixture.training  A training" in lines
    assert "ablation    ablation" in lines
    assert "documented  documented  Trains the models" in lines
    assert "retitled    retitled  Another title" in lines


def test_list_patches(plan):
    result = plan("list", "plans_fixture:training")
    assert result.exit_code == 0, result.output
    assert result.output.splitlines() == [
        "# base >> grid(model.layers, [2, 4]) * grid(lr, [0.001, 0.0001])",
        "layers=2,lr=0.001",
        "layers=2,lr=0.0001",
        "layers=4,lr=0.001",
        "layers=4,lr=0.0001",
    ]
    result = plan("list", "plans_fixture:ablation")
    assert result.output.splitlines() == [
        '# base >> named("reference", {}) + {decay: 0.1} + {model.dim: 64}',
        "reference",
        "decay=0.1",
        "dim=64",
    ]


def test_run_plan_function(run):
    result = run("plans_fixture:training")
    assert result.exit_code == 0, result.output
    assert "RUN layers=4,lr=0.0001 layers=4 lr=0.0001 decay=0.0 seed=12" in (
        result.output
    )
    assert result.output.count("RUN ") == 4


def test_wrapped_plan_function(run):
    result = run("plans_fixture:wrapped")
    assert result.exit_code == 0, result.output
    assert result.output.count("RUN ") == 2
    assert "RUN seed=2 layers=2" in result.output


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


def test_show(plan):
    result = plan("show", "plans_fixture:training")
    assert result.exit_code == 0, result.output
    assert "seed: 12" in result.output
    assert "layers=4,lr=0.001:\n  model.layers: 4\n  lr: 0.001" in result.output


def test_expression_with_variable_names(plan, tmp_path):
    # The variables of the module (and of the modules it imports) name the
    # plans they hold
    module = tmp_path / "named_plans_fixture.py"
    module.write_text(
        "from experimaestro.experiments.plan import ExperimentDefinition, grid, named\n"
        "import named_plans_other as other\n"
        "from plans_fixture import base, p, train\n\n"
        "layers = grid(p.model.layers, [2, 4])\n"
        "checks = named('small', {p.model.dim: 8}) + {p.decay: 0.5}\n"
        "xp = ExperimentDefinition(experiment=train, plan=base >> layers + checks)\n"
        "more = ExperimentDefinition(\n"
        "    experiment=train,\n"
        "    plan=(xp.plan >> grid(p.seed, [1, 2])) + other.ablation.plan,\n"
        ")\n"
    )
    # A module of the same folder (the module above is a top-level one)
    (tmp_path / "named_plans_other.py").write_text(
        "from plans_fixture import ablation\n"
    )
    sys.path.insert(0, str(tmp_path))
    try:
        result = plan("list", "named_plans_fixture:xp")
        assert result.exit_code == 0, result.output
        assert result.output.splitlines()[0] == "# base >> layers + checks"
        result = plan("show", "named_plans_fixture:more")
        assert result.exit_code == 0, result.output
        lines = result.output.splitlines()
        assert lines[:2] == [
            "# (xp.plan >> grid(seed, [1, 2])) + other.ablation.plan",
            "# Shared by all the patches",
        ]
        # -c: a last patch
        result = plan("list", "named_plans_fixture:xp", "-c", "lr=0.5")
        assert result.output.splitlines()[0] == (
            "# base >> layers + checks >> {lr: 0.5}"
        )
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("named_plans_fixture", None)
        sys.modules.pop("named_plans_other", None)


LIBRARY = (
    "from experimaestro.experiments.plan import grid\n"
    "from plans_fixture import p\n\n"
    "seeds = grid(p.seed, [1, 2])\n"
)
EXPERIMENT = (
    "from experimaestro.experiments.plan import ExperimentDefinition\n"
    "import fake_library\n"
    "from plans_fixture import p, train\n\n"
    "xp = ExperimentDefinition(experiment=train, plan=fake_library.seeds + {p.decay: 1})\n"
)


def _fake_library(monkeypatch, folder: Path):
    """A module outside the experiment's project, imported by it"""
    import importlib.util

    folder.mkdir()
    (folder / "fake_library.py").write_text(LIBRARY)
    spec = importlib.util.spec_from_file_location(
        "fake_library", folder / "fake_library.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "fake_library", module)
    spec.loader.exec_module(module)


def test_expression_names_from_the_project_only(plan, tmp_path, monkeypatch):
    # The plans held by the modules of another project are not named
    _fake_library(monkeypatch, tmp_path / "library")

    # In a package: only the modules of the same top-level package
    package = tmp_path / "pkgnames"
    (package / "xps").mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "xps" / "__init__.py").write_text("")
    (package / "local.py").write_text(LIBRARY)
    (package / "xps" / "seeds.py").write_text(EXPERIMENT)
    (package / "xps" / "local_seeds.py").write_text(
        EXPERIMENT.replace("import fake_library", "from pkgnames import local").replace(
            "fake_library.seeds", "local.seeds"
        )
    )
    result = plan("list", str(package / "xps" / "seeds.py"))
    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[0] == "# grid(seed, [1, 2]) + {decay: 1}"
    result = plan("list", str(package / "xps" / "local_seeds.py"))
    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[0] == "# local.seeds + {decay: 1}"

    # A top-level module: only the modules under its folder
    folder = tmp_path / "toplevel"
    folder.mkdir()
    (folder / "toplevel_seeds.py").write_text(EXPERIMENT)
    try:
        result = plan("list", str(folder / "toplevel_seeds.py"))
        assert result.exit_code == 0, result.output
        assert result.output.splitlines()[0] == "# grid(seed, [1, 2]) + {decay: 1}"
    finally:
        sys.path.remove(str(folder))
        sys.modules.pop("toplevel_seeds", None)


def test_same_project(tmp_path):
    from types import ModuleType

    from experimaestro.experiments.plan.render import same_project

    def module(name: str, file: Path | None = None) -> ModuleType:
        m = ModuleType(name)
        m.__file__ = str(file) if file else None
        return m

    xp = module("myproject.xps.seeds")
    assert same_project(xp, module("myproject"))
    assert same_project(xp, module("myproject.experiment"))
    assert not same_project(xp, module("myprojectx"))
    assert not same_project(xp, module("numpy"))

    top = module("seeds", tmp_path / "seeds.py")
    assert same_project(top, module("experiment", tmp_path / "experiment.py"))
    assert same_project(top, module("sub.mod", tmp_path / "sub" / "mod.py"))
    assert not same_project(top, module("numpy", tmp_path.parent / "numpy.py"))
    venv = tmp_path / ".venv" / "lib" / "site-packages" / "numpy" / "__init__.py"
    assert not same_project(top, module("numpy", venv))
    assert not same_project(top, module("builtin_like"))


def test_plain_run_function(run):
    result = run("plans_fixture:single")
    assert result.exit_code == 0, result.output
    assert "PLAIN lr=0.001 seed=12" in result.output
    result = run("plans_fixture:several")
    assert result.exit_code != 0
    assert "use run(helper, plan: Plan[Spec]) (or --patch ID)" in result.output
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
    assert data["expression"] == (
        'base >> named("reference", {}) + {decay: 0.1} + {model.dim: 64}'
    )
    assert [p["id"] for p in data["patches"]] == ["reference", "decay=0.1", "dim=64"]
    assert data["shared"]["seed"] == 12
    assert data["patches"][2]["tags"] == {"dim": 64}


def test_searches_are_recorded(run, tmp_path):
    """Each run records in its plan.json what it did with the searches"""

    def searches() -> list[dict]:
        folder = tmp_path / "workdir" / "experiments" / "search"
        records = [
            json.loads(path.read_text())
            for path in sorted(folder.glob("*/plan.json"))
            if not path.parent.is_symlink()
        ]
        return records[-1]["searches"]

    result = run("plans_tuning_fixture:search", dry_run=False)
    assert result.exit_code == 0, result.output
    (first,) = searches()
    assert first["state"] == "complete"
    assert first["added"] == {"trials": [0, 1], "results": [0, 1]}

    result = run("--trials", "3", "plans_tuning_fixture:search", dry_run=False)
    assert result.exit_code == 0, result.output
    (second,) = searches()
    assert second["replayed"]["trials"] == 2
    assert second["added"]["trials"] == [2, 2]
    assert "3 trials" in second["tuning"]


def test_yaml_plan_function(run, plan, tmp_path):
    # module: with run(helper, plan: Plan[Spec]): a plan of one patch
    config = tmp_path / "plan.yaml"
    config.write_text(
        "id: yaml-plan\nmodule: plans_yaml_fixture\nmodel:\n  layers: 4\n"
    )
    result = run(str(config), "-c", "lr=0.01")
    assert result.exit_code == 0, result.output
    assert "TITLE A plan function run from a YAML file PATCHES 1" in result.output
    assert "RUN default layers=4 lr=0.01 decay=0.0" in result.output
    result = plan("list", str(config))
    assert result.output.splitlines()[-1:] == ["default"]

    # A grid search is refused
    config.write_text(
        "id: yaml-plan\nmodule: plans_yaml_fixture\nmodel:\n  layers: [2, 4]\n"
    )
    result = run(str(config))
    assert result.exit_code != 0
    assert "a YAML file gives a single configuration" in result.output
    assert "run(helper, plan: Plan[Spec])" in result.output


def test_list_patches_of_a_yaml_file(run, plan, tmp_path):
    (tmp_path / "plain.yaml").write_text("id: plain\nmodule: plans_fixture\n")
    result = plan("list", str(tmp_path / "plain.yaml"))
    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[-1:] == ["default"]
    result = run(str(tmp_path / "plain.yaml"), "--patch", "default")
    assert result.exit_code == 0, result.output
    assert "PLAIN lr=0.001" in result.output
    result = run(str(tmp_path / "plain.yaml"), "--patch", "nope")
    assert result.exit_code != 0
    assert "unknown patch nope" in result.output


def test_yaml_grid_search(run, tmp_path):
    # Expanded by generate_grid in a run(helper, spec) function
    config = tmp_path / "grid.yaml"
    config.write_text(
        "id: grid\nmodule: plans_grid_fixture\nmodel:\n  layers: [2, 4]\n"
    )
    result = run(str(config))
    assert result.exit_code == 0, result.output
    assert result.output.count("GRID ") == 2


def test_export_a_patch_as_a_yaml_file(run, plan, tmp_path):
    result = plan("show", "plans_fixture:training", "--patch", "layers=4,lr=0.001")
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[:4] == [
        "# base >> grid(model.layers, [2, 4]) * grid(lr, [0.001, 0.0001])",
        "# Patch layers=4,lr=0.001 of plans_fixture:training",
        "experiment: plans_fixture:training",
        "id: plans_fixture.training.layers_4_lr_0.001",
    ]
    assert "model:\n  layers: 4\n  dim: 32\nlr: 0.001" in result.output

    best = tmp_path / "best.yaml"
    best.write_text(result.output)
    result = run(str(best))
    assert result.exit_code == 0, result.output
    assert "RUN default layers=4 lr=0.001 decay=0.0 seed=12" in result.output
    assert result.output.count("RUN ") == 1
    assert "plans_fixture.training.layers_4_lr_0.001" in result.output


def test_yaml_experiment(run, tmp_path):
    # A run(helper, spec) function, and -c
    config = tmp_path / "plain.yaml"
    config.write_text("experiment: plans_fixture:run\nid: plain\nlr: 0.5\n")
    result = run(str(config), "-c", "seed=7")
    assert result.exit_code == 0, result.output
    assert "PLAIN lr=0.5 seed=7" in result.output

    # A single configuration: no grid search
    config.write_text("experiment: plans_fixture:training\nmodel:\n  layers: [2, 4]\n")
    result = run(str(config))
    assert result.exit_code != 0
    assert "gives a single configuration" in result.output

    # A plan function receives a plan of one patch
    config.write_text("experiment: plans_fixture:train\nid: one\nlr: 0.5\n")
    result = run(str(config))
    assert result.exit_code == 0, result.output
    assert "RUN default layers=2 lr=0.5 decay=0.0 seed=0" in result.output
    assert result.output.count("RUN ") == 1

    config.write_text("experiment: plans_fixture:nothing\n")
    result = run(str(config))
    assert result.exit_code != 0
    assert "plans_fixture has no 'nothing'" in result.output


def test_title_and_description_from_the_docstring(run, tmp_path):
    result = run("plans_fixture:retitled")
    assert result.exit_code == 0, result.output
    assert "TITLE Another title / Each model is trained\ntwice." in result.output

    # Recorded in plan.json
    result = run("plans_fixture:documented", dry_run=False)
    assert result.exit_code == 0, result.output
    (record,) = {
        path.resolve()
        for path in (tmp_path / "workdir" / "experiments" / "documented").glob(
            "*/plan.json"
        )
    }
    data = json.loads(record.read_text())
    assert data["title"] == "Trains the models"
    assert data["description"] == "Each model is trained\ntwice."

    # experiment: module:name, the YAML values win
    config = tmp_path / "documented.yaml"
    config.write_text("experiment: plans_fixture:documented\ntitle: Mine\n")
    result = run(str(config))
    assert result.exit_code == 0, result.output
    assert "TITLE Mine / Each model is trained\ntwice." in result.output

    # A YAML file of a run(helper, spec) function
    (tmp_path / "plain.yaml").write_text("id: plain\nmodule: plans_fixture\n")
    result = run(str(tmp_path / "plain.yaml"))
    assert result.exit_code == 0, result.output
    assert "title=Runs one configuration" in result.output
    (tmp_path / "plain.yaml").write_text(
        "id: plain\nmodule: plans_fixture\ntitle: Set\n"
    )
    result = run(str(tmp_path / "plain.yaml"))
    assert "title=Set" in result.output


def test_yaml_plan_function_title_from_the_docstring(run, tmp_path):
    (tmp_path / "plan.yaml").write_text("id: x\nmodule: plans_yaml_fixture\n")
    result = run(str(tmp_path / "plan.yaml"))
    assert result.exit_code == 0, result.output
    assert "TITLE A plan function run from a YAML file" in result.output


# --- Targets: Python files and modules of one definition


def test_python_file_target(run, plan, monkeypatch):
    monkeypatch.chdir(FIXTURES)
    result = plan("list", "proj/xps/rates.py")
    assert result.exit_code == 0, result.output
    assert result.output.splitlines() == [
        "# grid(lr, [0.1, 0.01])",
        "lr=0.1",
        "lr=0.01",
    ]
    result = run("proj/xps/rates.py")
    assert result.exit_code == 0, result.output
    assert "RUN lr=0.01 lr=0.01 seed=0" in result.output

    # The module imports another definition: only its own one counts
    result = plan("list", "proj/xps/rates_seeds.py")
    assert result.exit_code == 0, result.output
    assert len(result.output.splitlines()) == 7
    assert result.output.splitlines()[:2] == [
        "# rates.plan * grid(seed, [1, 2, 3])",
        "lr=0.1,seed=1",
    ]

    result = run("proj/xps/rates.py:nope")
    assert result.exit_code != 0
    assert "has no definition 'nope' (definitions: xp)" in result.output
    result = run("proj/xps/nothing.py")
    assert result.exit_code != 0
    assert "no such file" in result.output


def test_single_definition_default_id(run, monkeypatch, tmp_path):
    from experimaestro.experiments.plan.runner import (
        load_definitions,
        plan_target,
    )

    monkeypatch.chdir(FIXTURES)
    for argument in ("proj.xps.rates", "proj/xps/rates.py", "proj.xps.rates:xp"):
        target = plan_target(argument)
        assert target is not None
        loaded = load_definitions(target)
        assert loaded.definition.id == "rates", argument
        assert loaded.reference == "proj.xps.rates:xp"
    seeds = load_definitions(plan_target("proj.xps.rates_seeds"))
    assert seeds.definition.id == "rates_seeds"
    assert seeds.definition.effective_title == "Three seeds"

    # Several definitions: <module>.<variable>
    loaded = load_definitions(plan_target("plans_fixture:training"))
    assert loaded.definition.id == "plans_fixture.training"

    # The experiment runs in the folder of its id
    result = run("proj/xps/rates.py", dry_run=False)
    assert result.exit_code == 0, result.output
    assert (tmp_path / "workdir" / "experiments" / "rates").is_dir()


def test_python_file_in_a_package(plan, tmp_path):
    from experimaestro.experiments.plan.runner import file_module_name

    package = tmp_path / "pkgroot" / "pkgxp"
    (package / "xps").mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "xps" / "__init__.py").write_text("")
    (package / "experiment.py").write_text(
        (FIXTURES / "proj" / "experiment.py").read_text()
    )
    (package / "xps" / "lr.py").write_text(
        "from experimaestro.experiments.plan import ExperimentDefinition, grid\n"
        "from ..experiment import p, run\n\n"
        "xp = ExperimentDefinition(experiment=run, plan=grid(p.lr, [0.5, 0.25]))\n"
    )
    assert file_module_name(package / "xps" / "lr.py") == (
        "pkgxp.xps.lr",
        tmp_path / "pkgroot",
    )
    result = plan("list", str(package / "xps" / "lr.py"))
    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[1:] == ["lr=0.5", "lr=0.25"]


def test_plan_target():
    from experimaestro.experiments.plan.runner import PlanTarget, plan_target

    assert plan_target("a/b.py") == PlanTarget(None, None, Path("a/b.py"))
    assert plan_target("a/b.py:x") == PlanTarget(None, ["x"], Path("a/b.py"))
    assert plan_target("a.b") == PlanTarget("a.b", None)
    assert plan_target("a.b:x,y") == PlanTarget("a.b", ["x", "y"])
    assert plan_target("a/b.yaml") is None


# --- Hierarchy (parent), search and colours


def _tree_package(root: Path) -> Path:
    """A package with a hierarchy of definitions (made-up)"""
    package = root / "pkgtree"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "experiment.py").write_text(
        (FIXTURES / "proj" / "experiment.py").read_text()
    )
    header = (
        "from experimaestro.experiments.plan import ExperimentDefinition, grid\n"
        "from .experiment import p, run\n\n"
    )
    (package / "groups.py").write_text(
        header + "rates = ExperimentDefinition(\n"
        "    id='rates', abstract=True, experiment=run, title='Learning rates',\n"
        "    tags=['model=mlp'], plan={p.seed: 7},\n"
        ")\n"
        "small = ExperimentDefinition(\n"
        "    id='rates.small', parent=rates, plan=grid(p.lr, [0.1, 0.01]),\n"
        "    title='Small rates', tags=['small'],\n"
        ")\n"
        "nothing = ExperimentDefinition(abstract=True, title='Nothing yet')\n"
    )
    (package / "more.py").write_text(
        header + "from .groups import small\n\n"
        "tiny = ExperimentDefinition(\n"
        "    id='rates.tiny', parent=small, plan={p.seed: 3}, title='Seed three'\n"
        ")\n"
        "seeds = ExperimentDefinition(\n"
        "    id='seeds', experiment=run, plan=grid(p.seed, [1, 2]), title='Seeds'\n"
        ")\n"
    )
    (package / "broken.py").write_text(
        "# ExperimentDefinition\nraise RuntimeError('cannot import me')\n"
    )
    (package / "script.py").write_text("raise RuntimeError('never imported')\n")
    return package


@pytest.fixture
def tree(tmp_path, monkeypatch):
    _tree_package(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    yield tmp_path
    _unload_fixtures()


def test_parent_definition(tree):
    import importlib

    from experimaestro.experiments.plan import ExperimentDefinition

    more = importlib.import_module("pkgtree.more")
    groups = importlib.import_module("pkgtree.groups")
    tiny = more.tiny
    assert tiny.parent is groups.small
    assert tiny.experiment is groups.rates.experiment
    assert tiny.tags == ("model=mlp", "small")
    assert [p.spec.seed for p in tiny.resolve().patches] == [3, 3]
    assert [p.spec.lr for p in tiny.resolve().patches] == [0.1, 0.01]
    assert [p.spec.seed for p in groups.small.resolve().patches] == [7, 7]
    # Not inherited: the title and the abstract flag
    assert not tiny.abstract
    assert tiny.effective_title == "Seed three"

    with pytest.raises(TypeError, match="needs an experiment"):
        ExperimentDefinition(title="no experiment")


def test_run_and_list_a_hierarchy(tree, run, plan):
    # The only concrete definition of the module is run
    result = run("pkgtree.groups")
    assert result.exit_code == 0, result.output
    assert "RUN lr=0.1 lr=0.1 seed=7" in result.output

    result = run("pkgtree.groups:rates")
    assert result.exit_code != 0
    assert "rates is abstract" in result.output

    result = plan("list", "pkgtree.more")
    assert result.exit_code == 0, result.output
    assert result.output.splitlines() == [
        "rates       rates  Learning rates  [model=mlp]  (abstract)",
        "└─ small    rates.small  Small rates  [small]",
        "   └─ tiny  rates.tiny  Seed three",
        "seeds       seeds  Seeds",
    ]

    result = plan("list", "pkgtree.more:rates/small/tiny")
    assert result.exit_code == 0, result.output
    assert result.output.splitlines() == [
        "# {seed: 7} >> small.plan >> {seed: 3}",
        "lr=0.1",
        "lr=0.01",
    ]
    result = plan("list", "pkgtree.more:small/tiny")
    assert result.exit_code == 0, result.output
    result = plan("list", "pkgtree")
    assert result.exit_code == 1
    assert "plan search -i pkgtree" in result.output
    result = plan("list", "pkgtree/")
    assert result.exit_code == 2
    assert "pkgtree/ is a folder" in result.output
    result = plan("list", "pkgtree.more:other/tiny")
    assert result.exit_code != 0
    assert "the path of tiny is rates/small/tiny" in result.output


def test_search(tree, plan):
    def search(*args):
        result = plan("search", *args)
        assert result.exit_code == 0, result.output
        return result

    result = search("--flat")
    assert result.stdout.splitlines() == [
        "pkgtree.groups:rates",
        "pkgtree.groups:small",
        "pkgtree.groups:nothing",
        "pkgtree.more:tiny",
        "pkgtree.more:seeds",
    ]
    # The modules that cannot be imported are reported
    assert "pkgtree/broken.py: RuntimeError: cannot import me" in result.stderr
    assert "never imported" not in result.stderr

    # Tags are inherited; tag:k matches k=v
    assert search("--flat", "tag:small").stdout.splitlines() == [
        "pkgtree.groups:small",
        "pkgtree.more:tiny",
    ]
    assert len(search("--flat", "tag:model").stdout.splitlines()) == 3
    assert search("--flat", "-i", "pkgtree.more", "under:rates/small").stdout == (
        "pkgtree.more:tiny\n"
    )
    assert search("--flat", "SEED", "-i", "pkgtree").stdout.splitlines() == [
        "pkgtree.more:tiny",
        "pkgtree.more:seeds",
    ]

    # The tree shows the ancestors of what is found
    result = search("three")
    assert result.stdout.splitlines() == [
        "pkgtree.groups:rates     rates  Learning rates  [model=mlp]  (abstract)",
        "└─ pkgtree.groups:small  rates.small  Small rates  [small]",
        "   └─ pkgtree.more:tiny  rates.tiny  Seed three",
    ]

    (found,) = json.loads(search("--json", "three").stdout)
    assert found["reference"] == "pkgtree.more:tiny"
    assert found["path"] == "rates/small/tiny"
    assert found["parent"] == "pkgtree.groups:small"
    assert found["tags"] == ["model=mlp", "small"]


def test_colors(tree, plan):
    result = plan("list", "pkgtree.more:tiny")
    assert "\x1b[" not in result.output
    for command in ("list", "show"):
        result = CliRunner().invoke(
            cli, ["plan", "--color", command, "pkgtree.more:tiny"]
        )
        assert result.exit_code == 0, result.output
        assert "\x1b[" in result.output
    result = CliRunner().invoke(cli, ["plan", "--color", "search", "tiny"])
    assert "\x1b[" in result.stdout
    result = CliRunner().invoke(cli, ["plan", "--no-color", "search", "tiny"])
    assert "\x1b[" not in result.stdout
