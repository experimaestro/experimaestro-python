"""Study run from a YAML file (test_plan_cli)"""

from experimaestro.experiments.plan import Study

from plans_fixture import Spec, p  # type: ignore[import-not-found]


class run(Study[Spec]):
    def run(self, helper, plan):
        for t in plan.each():
            print(  # noqa: T201
                f"RUN {t.id} layers={t.spec.model.layers} lr={t.spec.lr}"
                f" decay={t.spec.decay}"
            )
        assert plan.spec.id == "yaml-study"
        assert p is not None
