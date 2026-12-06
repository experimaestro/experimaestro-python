"""The specification and the run functions (test_plan_cli, made-up)"""

from experimaestro.experiments import ExperimentSpecification, specification
from experimaestro.experiments.plan import Plan, fields


@specification
class Spec(ExperimentSpecification):
    lr: float = 1e-3
    seed: int = 0


p = fields(Spec)


def run(helper, plan: Plan[Spec]):
    """Trains with several learning rates"""
    for t in plan.each():
        print(f"RUN {t.id} lr={t.spec.lr} seed={t.spec.seed}")  # noqa: T201
