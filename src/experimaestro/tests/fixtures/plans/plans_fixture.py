"""Plan module used by test_plan_cli (made-up specification)"""

from experimaestro.experiments import (
    ExperimentHelper,
    ExperimentSpecification,
    GridSearch,
    specification,
)
from experimaestro.experiments.plan import (
    ExperimentDefinition,
    Plan,
    fields,
    grid,
    named,
    nested,
    patch,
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


def train(helper, plan: Plan[Spec]):
    for model in plan.each(p.model):
        for t in model.each():
            print(  # noqa: T201
                f"RUN {t.id} layers={t.spec.model.layers} lr={t.spec.lr}"
                f" decay={t.spec.decay} seed={t.spec.seed}"
            )


def train_documented(helper, plan: Plan[Spec]):
    """Trains the models

    Each model is trained
    twice.
    """
    print(f"TITLE {plan.spec.title} / {plan.spec.description}")  # noqa: T201
    train(helper, plan)


def run(helper, spec: Spec):
    """Runs one configuration

    Prints the learning rate.
    """
    print(f"PLAIN lr={spec.lr} seed={spec.seed} title={spec.title}")  # noqa: T201


training = ExperimentDefinition(
    title="A training",
    experiment=train,
    plan=base >> grid(p.model.layers, [2, 4]) * grid(p.lr, [1e-3, 1e-4]),
)
ablation = ExperimentDefinition(
    id="ablation",
    experiment=train,
    plan=base >> named("reference", {}) + {p.decay: 0.1} + {p.model.dim: 64},
)
single = ExperimentDefinition(experiment=run, plan=base)
several = ExperimentDefinition(experiment=run, plan=grid(p.seed, [1, 2]))
documented = ExperimentDefinition(
    id="documented", experiment=train_documented, plan=base
)
retitled = documented.replace(id="retitled", title="Another title")
wrapped = ExperimentDefinition(
    id="wrapped", experiment=ExperimentHelper(train), plan=grid(p.seed, [1, 2])
)
