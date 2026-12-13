"""Hyperparameter tuning in plans: searches, journals and drivers"""

import json

import pytest

from experimaestro.experiments import ExperimentSpecification, specification
from experimaestro.experiments.plan import (
    ExperimentDefinition,
    Journal,
    Plan,
    PlanError,
    RandomSearch,
    Tuning,
    VaryingField,
    choice,
    fields,
    grid,
    intrange,
    loguniform,
    tunable,
    uniform,
)
from experimaestro.experiments.plan.runner import format_patches
from experimaestro.tests.tasks.tuning import Objective, read_value
from experimaestro.tests.utils import TemporaryExperiment


@specification
class Spec(ExperimentSpecification):
    x: float = 0.0
    fail_above: float = 2.0
    depth: int = 2
    act: str = "relu"


p = fields(Spec)


def run(helper, plan: Plan[Spec]):
    pass


def definition(plan, journal, trials=4, parallel=2, driver=None):
    return ExperimentDefinition(
        id="tune",
        experiment=run,
        plan=plan,
        tuning=Tuning(
            driver or RandomSearch(seed=0),
            trials=trials,
            parallel=parallel,
            journal=journal,
        ),
    )


def search(plan: Plan[Spec]) -> list[tuple[str, float, float | None]]:
    """Runs the trials of the plan (the experiment's loop)"""
    for trial in plan.each():
        task = Objective.C(x=trial.spec.x, fail_above=trial.spec.fail_above)
        task.submit()
        trial.report(task, read_value)
    return [(t.id, t.spec.x, t.value) for t in plan.trials()]


# --- Plans


def test_journal_is_required():
    with pytest.raises(TypeError, match="journal="):
        Tuning(RandomSearch(seed=0), trials=3)


def test_listing_and_varying_field():
    plan = grid(p.depth, [2, 4]) * tunable(
        {p.x: uniform(0, 1), p.act: choice(["relu", "gelu"])}
    )
    resolved = definition(plan, Journal.none()).resolve()
    assert [x.id for x in resolved.patches] == ["depth=2", "depth=4"]
    listing = format_patches(resolved)
    assert "tuned: x ~ uniform(0.0, 1.0), act ~ choice(['relu', 'gelu'])" in listing
    assert "RandomSearch(seed=0), 4 trials and 2 in parallel" in listing
    with pytest.raises(VaryingField, match="x is tuned"):
        resolved.spec.x
    with pytest.raises(VaryingField, match="tuned"):
        list(resolved.each(p.x))


def test_definition_errors():
    t = tunable({p.x: uniform(0, 1)})
    with pytest.raises(PlanError, match="tuning="):
        ExperimentDefinition(id="t", experiment=run, plan=t).resolve()
    with pytest.raises(PlanError, match="no tunable"):
        definition(grid(p.depth, [2, 4]), Journal.none()).resolve()
    with pytest.raises(PlanError, match="tuned, then assigned"):
        definition(t >> {p.x: 0.5}, Journal.none()).resolve()
    with pytest.raises(PlanError, match="map"):
        definition(t.map(lambda s: {p.depth: 3}), Journal.none()).resolve()


def test_distributions_check_the_field_types():
    with pytest.raises(TypeError, match="float field"):
        tunable({p.depth: uniform(0, 1)})
    with pytest.raises(ValueError):
        loguniform(0, 1)
    tunable({p.depth: intrange(1, 8, step=2)})


# --- Running searches


def test_search_and_journal(tmp_path):
    folder = tmp_path / "journal"
    plan = tunable({p.x: uniform(0, 1)})

    with TemporaryExperiment("tune", workdir=tmp_path / "ws"):
        resolved = definition(plan, Journal.folder(folder)).resolve()
        first = search(resolved)
        best = resolved.best()
    assert [t[0] for t in first] == [f"trial-{n}" for n in range(4)]
    assert all(value is not None for _, _, value in first)
    assert best.value == max(value for _, _, value in first)

    (journal,) = folder.glob("*.xpm-journal.jsonl")
    events = [json.loads(line) for line in journal.read_text().splitlines()]
    assert events[0]["version"] == 1
    assert sum("propose" in e for e in events) == 4
    assert sum("tell" in e for e in events) == 4

    # A rerun replays the journal: same trials, same values, nothing new
    with TemporaryExperiment("tune", workdir=tmp_path / "ws"):
        resolved = definition(plan, Journal.folder(folder)).resolve()
        assert search(resolved) == first
    assert len(journal.read_text().splitlines()) == len(events)

    # More trials: the search goes on after the recorded ones
    with TemporaryExperiment("tune", workdir=tmp_path / "ws"):
        resolved = definition(plan, Journal.folder(folder), trials=6).resolve()
        longer = search(resolved)
    assert longer[:4] == first
    assert len(longer) == 6


def test_no_journal_starts_again(tmp_path):
    plan = tunable({p.x: uniform(0, 1)})
    with TemporaryExperiment("tune", workdir=tmp_path / "ws") as xp:
        first = search(definition(plan, Journal.none(), trials=2).resolve())
        assert not (xp.experiment_base / "tuning").exists()
    with TemporaryExperiment("tune", workdir=tmp_path / "ws"):
        # Seeded, run in order: the same trials
        assert search(definition(plan, Journal.none(), trials=2).resolve()) == first


def test_experiment_journal(tmp_path):
    plan = grid(p.depth, [2, 4]) * tunable({p.x: uniform(0, 1)})
    with TemporaryExperiment("tune", workdir=tmp_path / "ws") as xp:
        resolved = definition(plan, Journal.experiment(), trials=2).resolve()
        for scope in resolved.each(p.depth):
            search(scope)
        journals = sorted(
            f.name.split("-")[0]
            for f in (xp.experiment_base / "tuning").glob("*.xpm-journal.jsonl")
        )
    # One search (and journal) per depth
    assert journals == ["depth=2", "depth=4"]


def test_failed_trials(tmp_path):
    # Every trial fails: no best trial
    plan = {p.fail_above: -1.0} >> tunable({p.x: uniform(0, 1)})
    with TemporaryExperiment("tune", workdir=tmp_path / "ws"):
        resolved = definition(plan, Journal.none(), trials=2).resolve()
        results = search(resolved)
        assert [value for _, _, value in results] == [None, None]
        with pytest.raises(PlanError, match="no trial"):
            resolved.best()


def test_unreported_trial(tmp_path):
    plan = tunable({p.x: uniform(0, 1)})
    with TemporaryExperiment("tune", workdir=tmp_path / "ws"):
        resolved = definition(plan, Journal.none(), trials=2).resolve()
        with pytest.raises(PlanError, match="was not reported"):
            for _ in resolved.each():
                pass


def test_optuna(tmp_path):
    pytest.importorskip("optuna")
    from experimaestro.experiments.plan.tuning_optuna import Optuna

    folder = tmp_path / "journal"
    plan = tunable({p.x: uniform(0, 1)})
    driver = Optuna(seed=0, options={"n_startup_trials": 2})
    with TemporaryExperiment("tune", workdir=tmp_path / "ws"):
        first = search(
            definition(plan, Journal.folder(folder), trials=4, driver=driver).resolve()
        )
    assert len(first) == 4
    with TemporaryExperiment("tune", workdir=tmp_path / "ws"):
        longer = search(
            definition(plan, Journal.folder(folder), trials=5, driver=driver).resolve()
        )
    assert longer[:4] == first


def test_locked_journal(tmp_path):
    """Two processes cannot run the same search at once"""
    from experimaestro.locking import create_file_lock

    folder = tmp_path / "journal"
    plan = tunable({p.x: uniform(0, 1)})
    with TemporaryExperiment("tune", workdir=tmp_path / "ws"):
        search(definition(plan, Journal.folder(folder), trials=1).resolve())
        (journal,) = folder.glob("*.xpm-journal.jsonl")
        # Written through a temporary file: nothing left behind
        assert {f.name for f in folder.iterdir()} == {
            journal.name,
            journal.name + ".lock",
        }
        with create_file_lock(journal.with_name(journal.name + ".lock")):
            with pytest.raises(RuntimeError, match="another process"):
                search(definition(plan, Journal.folder(folder), trials=1).resolve())


def test_run_record(tmp_path):
    """Each run records in its plan.json what it did with each search"""
    folder = tmp_path / "journal"
    plan = tunable({p.x: uniform(0, 1)})

    def run_search(trials: int) -> dict:
        record_file = tmp_path / "plan.json"
        with TemporaryExperiment("tune", workdir=tmp_path / "ws"):
            resolved = definition(plan, Journal.folder(folder), trials=trials).resolve()
            assert resolved._context is not None
            resolved._context.attach(record_file, {"definition": "tune"})
            search(resolved)
        (record,) = json.loads(record_file.read_text())["searches"]
        return record

    first = run_search(4)
    assert first["state"] == "complete"
    assert first["replayed"] == {"events": 0, "trials": 0, "results": 0}
    assert first["added"] == {"trials": [0, 3], "results": [0, 3]}
    assert first["journal"].endswith(".xpm-journal.jsonl")
    assert first["best"]["trial"].startswith("trial-")

    second = run_search(6)
    assert second["replayed"] == {"events": 8, "trials": 4, "results": 4}
    assert second["added"] == {"trials": [4, 5], "results": [4, 5]}
    assert second["key"] == first["key"]
