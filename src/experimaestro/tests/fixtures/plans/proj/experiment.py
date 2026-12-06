"""The specification and the run functions (test_plan_cli, made-up)"""

from experimaestro.experiments import ExperimentSpecification, specification
from experimaestro.experiments.plan import Plan, fields


@specification
class Spec(ExperimentSpecification):
    lr: float = 1e-3
    seed: int = 0


p = fields(Spec)


# Plan[Spec] (as in the documentation): what run receives is a ResolvedPlan,
# whose methods type checkers do not know
def run(helper, plan: Plan[Spec]):
    """Trains with several learning rates"""
    for t in plan.each():  # type: ignore[attr-defined]
        print(f"RUN {t.id} lr={t.spec.lr} seed={t.spec.seed}")  # noqa: T201
