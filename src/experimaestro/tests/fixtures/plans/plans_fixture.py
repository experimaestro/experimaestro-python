"""Plan module used by test_plan_cli (made-up specification)"""

from experimaestro.experiments import (
    ExperimentSpecification,
    GridSearch,
    specification,
)
from experimaestro.experiments.plan import (
    ExperimentDef,
    Study,
    fields,
    grid,
    named,
    nested,
    patch,
    variants,
)


@specification
class Model:
    layers: GridSearch[int] = 2
    dim: int = 16


@specification
class Spec(ExperimentSpecification):
    model: Model = Model()
    lr: float = 1e-3
    decay: float = 0.0
    seed: int = 0


p = fields(Spec)


@patch
def base(s: Spec):
    s.seed = 12
    with nested(s.model) as m:
        m.dim = 32


class Training(Study[Spec]):
    def run(self, helper, plan):
        for model in plan.each(p.model):
            for t in model.each():
                print(  # noqa: T201
                    f"RUN {t.id} layers={t.spec.model.layers} lr={t.spec.lr}"
                    f" decay={t.spec.decay} seed={t.spec.seed}"
                )


class Documented(Training):
    """A documented study (the documented run method wins)"""

    def run(self, helper, plan):
        """Trains the models

        Each model is trained
        twice.
        """
        print(f"TITLE {plan.spec.title} / {plan.spec.description}")  # noqa: T201
        super().run(helper, plan)


def run(helper, spec: Spec):
    """Runs one configuration

    Prints the learning rate.
    """
    print(f"PLAIN lr={spec.lr} seed={spec.seed} title={spec.title}")  # noqa: T201


training = ExperimentDef(
    title="A training",
    experiment=Training,
    plan=base >> grid(p.model.layers, [2, 4]) * grid(p.lr, [1e-3, 1e-4]),
)
ablation = ExperimentDef(
    id="ablation",
    experiment=Training,
    plan=base >> variants(named("reference", {}), {p.decay: 0.1}, {p.model.dim: 64}),
)
single = ExperimentDef(experiment=run, plan=base)
several = ExperimentDef(experiment=run, plan=grid(p.seed, [1, 2]))
documented = ExperimentDef(id="documented", experiment=Documented, plan=base)
retitled = documented.replace(id="retitled", title="Another title")
