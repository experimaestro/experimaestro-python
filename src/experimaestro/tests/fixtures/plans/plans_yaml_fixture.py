"""run(helper, plan) run from a YAML file (test_plan_cli)"""

from experimaestro.experiments.plan import Plan

from plans_fixture import Spec  # type: ignore[import-not-found]


def run(helper, plan: Plan[Spec]):
    """A plan function run from a YAML file"""
    print(f"TITLE {plan.spec.title} PATCHES {len(plan)}")  # noqa: T201
    for t in plan.each():
        print(  # noqa: T201
            f"RUN {t.id} layers={t.spec.model.layers} lr={t.spec.lr}"
            f" decay={t.spec.decay}"
        )
