"""run(helper, plan) run from a YAML file (test_plan_cli)"""

from experimaestro.experiments.plan import Plan

from plans_fixture import Spec  # type: ignore[import-not-found]


# Plan[Spec] (as in the documentation): what run receives is a ResolvedPlan,
# whose methods type checkers do not know
def run(helper, plan: Plan[Spec]):
    """A plan function run from a YAML file"""
    print(f"TITLE {plan.spec.title} PATCHES {len(plan)}")  # type: ignore[attr-defined,arg-type]  # noqa: T201
    for t in plan.each():  # type: ignore[attr-defined]
        print(  # noqa: T201
            f"RUN {t.id} layers={t.spec.model.layers} lr={t.spec.lr}"
            f" decay={t.spec.decay}"
        )
