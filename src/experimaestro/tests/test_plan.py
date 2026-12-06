"""Tests of the experimental plans (patches, plans, resolution and scopes)"""

import logging

import pytest

from experimaestro.experiments import ExperimentSpecification, specification
from experimaestro.experiments.plan import (
    ExperimentDef,
    InvalidValue,
    Patch,
    PlanConflict,
    PlanError,
    SpecView,
    Study,
    UnknownField,
    UnresolvedField,
    VaryingField,
    arange,
    fields,
    geometric,
    geomspace,
    grid,
    group,
    linspace,
    named,
    nested,
    patch,
    resolve,
    variants,
)
from experimaestro.experiments.plan.scope import ResolvedPlan


@specification
class Encoder:
    features: int = 1024
    normalized: bool = False
    rank_weights: bool = False


@specification
class Recipe:
    penalty: float = 0.01
    bias: float = 0.0
    aux: float = 0.0
    lr: float = 1e-3
    encoder: Encoder = Encoder()
    datasets: list[str] = ["a"]


@specification
class Spec(ExperimentSpecification):
    # resolve() is called without a definition (that sets the id)
    id: str = "test"
    recipe: Recipe = Recipe()
    seed: int = 0
    name: str = ""
    validation: str = "small"


@specification
class SubSpec(Spec):
    extra: int = 0


p = fields(Spec)


def ids(plan, cls=Spec):
    return [r.id for r in resolve(plan, cls)]


# --- Paths


def test_fields_checks_paths():
    assert str(p.recipe.encoder.features) == "recipe.encoder.features"
    with pytest.raises(UnknownField):
        p.recipe.unknown
    with pytest.raises(AttributeError):
        p.seed.other
    assert p.recipe.lr == p.recipe.lr
    assert len({p.recipe.lr, p.recipe.lr, p.seed}) == 2


# --- Patches


def test_patch_decorator_records_assignments():
    @patch
    def base(s: Spec):
        s.seed = 12
        # The untyped form of nested()
        with s.recipe as r:  # type: ignore[attr-defined]
            r.lr = "0.5"  # converted
        with nested(s.recipe.encoder) as e:
            e.features = 32

    assert isinstance(base, Patch)
    assert [(a.path, a.value) for a in base.assignments] == [
        ("seed", 12),
        ("recipe.lr", 0.5),
        ("recipe.encoder.features", 32),
    ]


def test_patch_errors_are_collected():
    with pytest.raises(ExceptionGroup) as info:

        @patch
        def bad(s: Spec):
            s.unknown = 1  # type: ignore[attr-defined]
            s.seed = "not an int"  # type: ignore[assignment]
            s.recipe.nothing.x = 2  # type: ignore[attr-defined]
            s.name = "ok"

    assert len(info.value.exceptions) == 3
    assert info.value.subgroup(UnknownField) is not None
    assert info.value.subgroup(InvalidValue) is not None


def test_recorder_order_and_reading():
    r = patch(Spec)
    r.recipe.lr = 0.1
    r.recipe = Recipe(lr=0.2)  # erases the assignments below
    r.recipe.bias = 1.0  # modifies the assigned object
    assert r.recipe.lr == 0.2
    assert r.recipe.bias == 1.0
    with pytest.raises(UnresolvedField):
        r.seed
    with pytest.raises(UnknownField):
        r.nothing = 1  # raised at once outside @patch

    # Values read back are copies
    r.recipe.datasets = ["x"]
    r.recipe.datasets.append("y")
    assert r.recipe.datasets == ["x"]

    q = patch({p.seed: 1}) >> r
    (spec,) = [x.spec for x in resolve(q, Spec)]
    assert spec.recipe.lr == 0.2 and spec.recipe.bias == 1.0 and spec.seed == 1


def test_patch_extends_and_update():
    @patch
    def common(s: Spec):
        s.seed = 1
        s.recipe.update(lr=0.5, bias=2.0)

    @patch(extends=common)
    def child(s: SubSpec):
        s.update({"recipe": {"encoder": {"features": 8}}, "extra": 3})
        s.seed = 2

    assert child.cls is SubSpec
    (spec,) = [x.spec for x in resolve(child, SubSpec)]
    assert (spec.seed, spec.recipe.lr, spec.recipe.encoder.features, spec.extra) == (
        2,
        0.5,
        8,
        3,
    )

    with pytest.raises(TypeError):

        @patch(extends=child)
        def other(s: Spec):
            pass


def test_specification_update_field_is_refused():
    with pytest.raises(TypeError):

        @specification
        class Bad:
            update: int = 0


# --- Operators


def test_operators():
    a = patch({p.seed: 1})
    b = patch({p.recipe.lr: 0.1})
    assert len(a * b) == 2
    with pytest.raises(PlanConflict):
        a * {p.seed: 2}
    with pytest.raises(PlanConflict):
        patch({p.recipe: Recipe()}) * {p.recipe.lr: 0.2}
    assert [x.spec.seed for x in resolve(a >> {p.seed: 2}, Spec)] == [2]
    assert ids(grid(p.seed, [1, 2]) + {p.name: "x"}) == ["seed=1", "seed=2", "default"]
    with pytest.raises(TypeError):
        {p.seed: 1} >> {p.seed: 2}
    # A leading dict is wrapped, the others are plain dicts
    plan = patch({p.seed: 1}) >> {p.name: "n"} >> grid(p.recipe.lr, [0.1, 0.2])
    assert [(x.spec.seed, x.spec.name) for x in resolve(plan, Spec)] == [
        (1, "n"),
        (1, "n"),
    ]
    # A dict on the left of a plan works
    assert ids({p.seed: 3} >> grid(p.recipe.lr, [0.1, 0.2])) == ["lr=0.1", "lr=0.2"]


def test_product_conflicts_in_plans():
    with pytest.raises(PlanConflict):
        resolve(grid(p.seed, [1, 2]) * grid(p.seed, [3]), Spec)
    # The shared part on the left of >> is not checked
    plan = {p.seed: 0} >> grid(p.seed, [1, 2]) * grid(p.recipe.lr, [0.1])
    assert ids(plan) == ["seed=1,lr=0.1", "seed=2,lr=0.1"]


def test_grid():
    assert ids(grid({p.seed: [1, 2], p.recipe.lr: [0.1, 0.2]})) == [
        "seed=1,lr=0.1",
        "seed=1,lr=0.2",
        "seed=2,lr=0.1",
        "seed=2,lr=0.2",
    ]
    with pytest.raises(ValueError):
        grid(p.seed, [])
    with pytest.raises(InvalidValue):
        grid(p.seed, ["x"])


def test_grid_duplicates(caplog):
    with caplog.at_level(logging.WARNING):
        assert ids(grid(p.seed, [1, 1.0, 2])) == ["seed=1", "seed=2"]
    assert "duplicate" in caplog.text


def test_value_helpers():
    assert list(range(16, 64, 16)) == [16, 32, 48]
    assert arange(0.1, 0.5, 0.1) == [0.1, 0.2, 0.3, 0.4]
    assert linspace(0.0, 1.0, 5) == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert geometric(1e-4, 4, 10) == [1e-4 * 10**i for i in range(4)]
    assert geomspace(1e-5, 1e-3, 3) == [1e-5, 1e-4, 1e-3]
    # Rounding can be changed or disabled
    assert arange(0.1, 0.5, 0.1, digits=None)[2] == 0.1 + 2 * 0.1
    assert linspace(0.0, 1.0, 4, digits=3) == [0.0, 0.333, 0.667, 1.0]
    assert geomspace(1, 2, 3, digits=2) == [1, 1.4, 2]
    assert geomspace(1, 2, 3, digits=None)[1] == 2**0.5
    with pytest.raises(InvalidValue):
        grid(p.seed, linspace(1, 10, 3))


# --- Tags and ids


r = p.recipe

base = patch(
    {
        r.penalty: 0.05,
        r.bias: -1.0,
        r.lr: 1.5e-3,
        r.encoder.features: 32768,
    }
)
core = grid(r.penalty, [0.02, 0.05, 0.10])
checks = variants(
    named("zero-bias", {r.bias: 0.0}),
    named("aux", {r.aux: 0.05}),
)
normalized = {r.encoder.normalized: True} >> variants(
    named("normalized", {}),
    named("rank", {r.aux: 0.05, r.encoder.rank_weights: True}),
)


def test_tags_and_ids():
    resolved = resolve(base >> core + checks + normalized, Spec)
    assert [(x.id, x.tags) for x in resolved] == [
        ("penalty=0.02", {"penalty": 0.02}),
        ("penalty=0.05", {"penalty": 0.05}),
        ("penalty=0.1", {"penalty": 0.1}),
        ("zero-bias", {"bias": 0.0}),
        ("aux", {"aux": 0.05}),
        ("normalized", {}),
        ("rank", {"aux": 0.05, "rank_weights": True}),
    ]
    assert resolved[6].spec.recipe.encoder.normalized
    assert resolved[6].tag_paths["rank_weights"] == "recipe.encoder.rank_weights"


def test_short_names_are_unique_suffixes():
    @specification
    class Two:
        a: Encoder = Encoder()
        b: Encoder = Encoder()

    q = fields(Two)
    assert ids(grid(q.a.features, [1, 2]) * grid(q.b.features, [3]), Two) == [
        "a.features=1,b.features=3",
        "a.features=2,b.features=3",
    ]


def test_id_quoting():
    assert ids(variants({p.name: "a b"}, {p.name: "x=y"})) == [
        'name="a b"',
        'name="x=y"',
    ]


def test_duplicate_ids_and_patches(caplog):
    with pytest.raises(PlanError, match="same id"):
        resolve(variants(named("a", {p.seed: 1}), named("a", {p.seed: 2})), Spec)
    with caplog.at_level(logging.WARNING):
        assert ids(grid(p.seed, [1, 2]) + grid(p.seed, [2])) == ["seed=1", "seed=2"]
    assert "repeats" in caplog.text


def test_tag_and_untag():
    v = p.recipe.encoder
    prefix = {v.normalized: True}
    plan = (prefix >> variants({v.features: 8}, {v.features: 16})).tag(v)
    assert ids(plan) == [
        "features=8,normalized=True",
        "features=16,normalized=True",
    ]
    plan = grid(p.seed, [1, 2]) * grid(p.recipe.lr, [0.1, 0.2])
    plan = plan.where(lambda s: s.recipe.lr == 0.1).untag(p.recipe.lr)
    assert ids(plan) == ["seed=1", "seed=2"]
    assert ids(grid(p.seed, [1, 2]).tag(s=p.name) >> {p.name: "z"}) == [
        "seed=1,s=z",
        "seed=2,s=z",
    ]


# --- Methods


def test_unset():
    common = patch({p.seed: 1, p.recipe.lr: 0.3})
    plan = common.unset(p.recipe.lr) * grid(p.recipe.lr, [0.1, 0.2])
    assert [x.spec.recipe.lr for x in resolve(plan, Spec)] == [0.1, 0.2]
    plan = (common >> grid(p.seed, [2, 3])).unset(p.recipe)
    assert [x.spec.recipe.lr for x in resolve(plan, Spec)] == [1e-3, 1e-3]


def test_where_map_expand_order():
    plan = grid(p.seed, [1, 2, 3]).where(lambda s: s.seed != 2)
    assert ids(plan) == ["seed=1", "seed=3"]

    doubled = grid(p.recipe.lr, [0.1, 0.2]).map(
        lambda s: {p.recipe.bias: s.recipe.lr * 2}
    )
    assert [x.spec.recipe.bias for x in resolve(doubled, Spec)] == [0.2, 0.4]
    # The right side of >> wins over the mapped values
    plan = doubled >> {p.recipe.bias: 5.0}
    assert [x.spec.recipe.bias for x in resolve(plan, Spec)] == [5.0, 5.0]
    # ... and * checks them
    with pytest.raises(PlanConflict):
        resolve(doubled * {p.recipe.bias: 5.0}, Spec)

    plan = grid(p.seed, [1, 2]).expand(
        lambda s: grid(p.recipe.lr, [0.1] if s.seed == 1 else [0.2, 0.3])
    )
    assert ids(plan) == ["seed=1,lr=0.1", "seed=2,lr=0.2", "seed=2,lr=0.3"]


@specification
class Pair:
    left: Spec | None = None
    right: Spec | None = None
    shared: int = 0


q = fields(Pair)


def test_at():
    inner = grid(p.seed, [1, 2]).map(lambda s: {p.name: f"seed{s.seed}"})
    plan = {q.shared: 3} >> (inner.at(q.left) + {q.right: patch({p.seed: 7})})
    resolved = resolve(plan, Pair)
    assert [x.id for x in resolved] == ["seed=1", "seed=2", "default"]
    assert resolved[0].tag_paths == {"seed": "left.seed"}
    assert resolved[0].spec.left.name == "seed1"
    assert resolved[0].spec.right is None
    assert resolved[2].spec.right.seed == 7

    root = ResolvedPlan(Pair, resolved)
    left = root.at(q.left)
    assert len(left) == 2
    assert [s.spec.seed for s in left.each(p.seed)] == [1, 2]
    with pytest.raises(TypeError):
        grid(p.seed, [1]).at(q.shared)


# --- Scopes


def test_scopes_and_varying_fields():
    plan = base >> grid(p.validation, ["small", "large"]) * (
        grid(r.encoder.features, [8, 16]) * grid(r.lr, [0.1, 0.2])
    )
    root = ResolvedPlan(Spec, resolve(plan, Spec))
    assert root.spec.seed == 0
    with pytest.raises(VaryingField, match="validation has 2 values"):
        root.spec.validation
    assert isinstance(root.spec.recipe, SpecView)

    seen = []
    for val in root.each(group(p.validation)):
        assert isinstance(val.spec.validation, str)
        for enc in val.each(r.encoder):
            features = enc.spec.recipe.encoder.features
            with pytest.raises(VaryingField):
                enc.spec.recipe.lr
            for training in enc.each():
                assert training.spec.recipe.encoder.features == features
                seen.append(training.id)
        assert val.tags == {"validation": val.spec.validation}
    assert seen == [x.id for x in root.patches]
    assert len(seen) == 8


def test_varying_field_is_not_attribute_error():
    root = ResolvedPlan(Spec, resolve(grid(p.seed, [1, 2]), Spec))
    with pytest.raises(VaryingField):
        getattr(root.spec, "seed", None)


# --- Definitions


class SpecStudy(Study[Spec]):
    def run(self, helper, plan):
        pass


def run_plain(helper, spec: Spec):
    pass


def test_definition():
    d = ExperimentDef(id="xp", experiment=SpecStudy, plan=grid(p.seed, [1, 2]))
    resolved = d.resolve()
    assert [x.spec.id for x in resolved.patches] == ["xp", "xp"]
    assert ExperimentDef(experiment=SpecStudy).resolve().spec.id == "test"
    assert ExperimentDef(experiment=run_plain).spec_class is Spec
    assert len(ExperimentDef(experiment=run_plain).resolve()) == 1

    with pytest.raises(TypeError):
        ExperimentDef(
            experiment=SpecStudy,
            plan=grid(fields(Pair).shared, [1]),
        )


def test_required_fields():
    @specification
    class Required:
        value: int

    class RequiredStudy(Study[Required]):
        pass

    with pytest.raises(PlanError, match="value is required"):
        ExperimentDef(experiment=RequiredStudy).resolve()
    resolved = ExperimentDef(
        experiment=RequiredStudy, plan={fields(Required).value: 1}
    ).resolve()
    assert resolved.spec.value == 1


# --- Patches with pending functions


def double_lr(s):
    return {p.recipe.bias: s.recipe.lr * 2}


def test_map_on_a_patch_is_a_patch():
    q = patch({p.recipe.lr: 0.25}).map(double_lr)
    assert isinstance(q, Patch) and q.pending
    assert [(a.path, a.value) for a in q.assignments] == [("recipe.lr", 0.25)]
    (r1,) = resolve(q, Spec)
    assert r1.spec.recipe.bias == 0.5

    # The function sees what is on the left of the patch
    plan = grid(p.seed, [1, 2]) >> patch({}).map(lambda s: {p.name: f"s{s.seed}"})
    assert [x.spec.name for x in resolve(plan, Spec)] == ["s1", "s2"]

    # ... and its values are not tags (ids come from the grid)
    assert ids(plan) == ["seed=1", "seed=2"]


def test_pending_patch_operations():
    q = patch({p.recipe.lr: 0.25}).map(double_lr)

    # named: the id, and the mapped values are named too
    (r1,) = resolve(variants(named("doubled", q)), Spec)
    assert (r1.id, r1.spec.recipe.bias) == ("doubled", 0.5)

    # * checks the mapped values at resolution
    assert isinstance(q * {p.recipe.bias: 1.0}, Patch)
    with pytest.raises(PlanConflict):
        resolve(q * {p.recipe.bias: 1.0}, Spec)
    with pytest.raises(PlanConflict):
        q * {p.recipe.lr: 1.0}  # known now: checked now
    (r2,) = resolve(q >> {p.recipe.bias: 1.0}, Spec)
    assert r2.spec.recipe.bias == 1.0

    # unset also removes the mapped values
    (r3,) = resolve(q.unset(p.recipe.bias), Spec)
    assert (r3.spec.recipe.lr, r3.spec.recipe.bias) == (0.25, 0.0)

    # at: the function sees the sub-specification
    moved = q.at(fields(Pair).left)
    assert isinstance(moved, Patch)
    (r4,) = resolve(moved, Pair)
    assert r4.spec.left.recipe.bias == 0.5

    # a dict value
    assert isinstance(patch({fields(Pair).left: q, fields(Pair).shared: 1}), Patch)


def test_extending_a_pending_patch():
    q = patch({p.recipe.lr: 0.25}).map(double_lr)

    @patch(extends=q)
    def child(s: Spec):
        s.seed = 3
        with pytest.raises(UnresolvedField, match="pending function"):
            s.recipe.lr

    assert isinstance(child, Patch) and child.pending
    (r1,) = resolve(child, Spec)
    assert (r1.spec.seed, r1.spec.recipe.bias) == (3, 0.5)

    # The function's assignments come after the patch it extends: they win
    @patch(extends=q)
    def override(s: Spec):
        s.recipe.bias = 7.0

    (r2,) = resolve(override, Spec)
    assert r2.spec.recipe.bias == 7.0


def test_definition_replace_adds_seeds():
    one_seed = ExperimentDef(
        id="xp",
        experiment=SpecStudy,
        plan=patch({p.seed: 12}) >> grid(p.recipe.lr, [0.1, 0.2]),
    )
    seeds = one_seed.replace(plan=one_seed.plan >> grid(p.seed, [12, 13, 14]))
    assert seeds.id == "xp" and one_seed.plan is not seeds.plan
    assert [x.id for x in seeds.resolve().patches] == [
        f"lr={lr},seed={seed}" for lr in (0.1, 0.2) for seed in (12, 13, 14)
    ]
    strict = one_seed.replace(
        id="xp-seeds", plan=one_seed.plan.unset(p.seed) * grid(p.seed, [12, 13, 14])
    )
    assert strict.id == "xp-seeds"
    assert [x.id for x in strict.resolve().patches] == [
        x.id for x in seeds.resolve().patches
    ]
    with pytest.raises(TypeError):
        one_seed.replace(unknown=1)


# --- Title and description from the docstring


class DocumentedRun(Study[Spec]):
    """Not used: run is documented"""

    def run(self, helper, plan):
        """Compares the penalties

        The penalties are compared
          on two datasets.

        With three seeds.
        """


class DocumentedClass(Study[Spec]):
    """Compares the biases

    A longer description.
    """

    def run(self, helper, plan):
        pass


class InheritedRun(DocumentedRun):
    pass


def run_documented(helper, spec: Spec):
    """Runs one configuration"""


def test_experiment_doc():
    from experimaestro.experiments import ExperimentHelper
    from experimaestro.experiments.plan.definition import experiment_doc

    assert experiment_doc(DocumentedRun) == (
        "Compares the penalties",
        "The penalties are compared\n  on two datasets.\n\nWith three seeds.",
    )
    assert experiment_doc(DocumentedClass) == (
        "Compares the biases",
        "A longer description.",
    )
    assert experiment_doc(InheritedRun)[0] == "Compares the penalties"
    assert experiment_doc(SpecStudy) == ("", "")
    assert experiment_doc(run_documented) == ("Runs one configuration", "")
    assert experiment_doc(ExperimentHelper(run_documented))[0] == (
        "Runs one configuration"
    )
    assert experiment_doc(run_plain) == ("", "")
    assert experiment_doc("module:name") == ("", "")


def test_definition_title_from_docstring():
    d = ExperimentDef(id="xp", experiment=DocumentedRun)
    assert d.title == "" and d.effective_title == "Compares the penalties"
    spec = d.resolve().spec
    assert spec.title == "Compares the penalties"
    assert spec.description.startswith("The penalties are compared")
    assert ExperimentDef(experiment=run_documented).resolve().spec.title == (
        "Runs one configuration"
    )

    # Explicit values win, field by field
    explicit = ExperimentDef(id="xp", experiment=DocumentedRun, title="Penalties")
    spec = explicit.resolve().spec
    assert spec.title == "Penalties"
    assert spec.description.startswith("The penalties are compared")
    spec = d.replace(description="Only one").resolve().spec
    assert (spec.title, spec.description) == ("Compares the penalties", "Only one")

    # replace keeps the docstring for the fields it does not set
    seeds = d.replace(id="xp-seeds", title="Penalties, 3 seeds")
    assert seeds.description == ""
    spec = seeds.resolve().spec
    assert spec.title == "Penalties, 3 seeds"
    assert spec.description.startswith("The penalties are compared")
    other = d.replace(experiment=DocumentedClass)
    assert other.effective_title == "Compares the biases"
