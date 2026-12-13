# Specifications from configurations

Rather than copying the parameters of a {py:class}`~experimaestro.Config` into
the specification, a {py:class}`~experimaestro.experiments.ConfigSpec` field
mirrors them: plans reach them with typed paths, and the experiment builds the
configuration with `to_config()`.

```python
# classifier/model.py
from experimaestro import Config, Param, field


class Encoder(Config):
    size: Param[int] = field(default=512, ignore_default=True)


class Model(Config):
    encoder: Param[Encoder]
    hidden_dim: Param[int] = field(default=128, ignore_default=True)
    dropout: Param[float] = field(default=0.1, ignore_default=True)
```

```python
# classifier/experiment.py
from experimaestro.experiments import (
    ConfigSpec,
    ExperimentSpecification,
    spec_field,
    specification,
)
from experimaestro.experiments.plan import Plan, fields

from classifier.model import Encoder, Model


@specification
class Training(ExperimentSpecification):
    # One field per parameter of Model a YAML file can give (hidden_dim,
    # dropout); encoder, a configuration, is left out
    model: ConfigSpec[Model]
    encoder: ConfigSpec[Encoder] = spec_field(defaults={"size": 128})


p = fields(Training)


def run(helper, plan: Plan[Training]):
    """Trains classifiers"""
    for training in plan.each():
        encoder = training.spec.encoder.to_config()
        # The parameters left out are given to to_config
        model = training.spec.model.to_config(encoder=encoder)
        ...
```

```python
# classifier/xps/sizes.py
from experimaestro.experiments.plan import ExperimentDefinition, grid, named

from classifier.experiment import p, run

xp = ExperimentDefinition(
    experiment=run,
    plan=grid(p.model.hidden_dim, [64, 256])
    + named("big", {p.model.hidden_dim: 1024, p.encoder.size: 512}),
)
```

```console
$ experimaestro plan list classifier/xps/sizes.py
# grid(model.hidden_dim, [64, 256]) + named("big", {model.hidden_dim: 1024, encoder.size: 512})
hidden_dim=64
hidden_dim=256
big             hidden_dim=1024 size=512
```

The `big` run builds `Model.C(hidden_dim=1024, dropout=0.1,
encoder=Encoder.C(size=512))`. A [YAML file](yaml.md#single-configurations-in-yaml-files)
gives the same fields as nested values (`model: {hidden_dim: 256, dropout:
0.2}`).

`ConfigSpec[Model]` has one field per parameter of `Model` whose value can be
read from YAML (numbers, strings, booleans, paths, enums, and lists, sets,
tuples and dictionaries of those), with the same type, documentation and
default (required parameters default to `MISSING`). Parameters whose value is
or contains a configuration, constants and generated values (e.g. paths created
by a `PathGenerator`) are left out: give them to `to_config(**extra)`, which
builds `Model.C(...)` from the specification values, `extra` replacing them.
Values go through the configuration's own validation, so the identifier is the
same as when building the configuration by hand. A `ConfigSpec` field defaults
to the specification with all its default values.

The fields can be changed with these options:

| Option | Default | Description |
|--------|---------|-------------|
| `meta` | `False` | Also include the `Meta` parameters |
| `include` | `None` | Only include these parameters |
| `exclude` | `None` | Do not include these parameters |
| `defaults` | `None` | Default values of parameters (`{"lr": 1e-4}`) |
| `grid` | `None` | Parameters accepting a [YAML grid search](../grid_search.md) (`GridSearch[T]`) |

They are given either to `spec_field(...)` (other keyword arguments go to
`attr.field`), or as class keyword arguments of a subclass, which can also
declare fields (replacing the generated ones, or new fields that are not given
to the configuration) and methods:

```python
class ModelSpec(ConfigSpec[Model], meta=True, exclude=["dropout"]):
    hidden_dim: int = 128


@specification
class Specification(ExperimentSpecification):
    model: ModelSpec
    small_model: ModelSpec = spec_field(defaults={"hidden_dim": 16})
```

Options are inherited by subclasses, which can add fields but not remove them
(`exclude` or `include` of an inherited field is an error).
