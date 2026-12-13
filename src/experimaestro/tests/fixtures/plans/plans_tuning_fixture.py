"""A search run by `experimaestro run` (test_plan_cli, made-up)"""

from experimaestro.experiments import ExperimentSpecification, specification
from experimaestro.experiments.plan import (
    ExperimentDefinition,
    Journal,
    Plan,
    RandomSearch,
    Tuning,
    fields,
    tunable,
    uniform,
)
from experimaestro.tests.tasks.tuning import Objective, read_value


@specification
class Spec(ExperimentSpecification):
    x: float = 0.0


p = fields(Spec)


def run(helper, plan: Plan[Spec]):
    for trial in plan.each():
        task = Objective.C(x=trial.spec.x).submit()
        trial.report(task, read_value)


search = ExperimentDefinition(
    id="search",
    experiment=run,
    plan=tunable({p.x: uniform(0, 1)}),
    tuning=Tuning(
        RandomSearch(seed=0), trials=2, parallel=2, journal=Journal.experiment()
    ),
)
