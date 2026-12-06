# Advanced configurations

The features below are not needed to write most experiments; see
[Configurations](config.md) first.

(composition-operator)=
## Composition operator

The `@` operator provides a concise syntax for composing configurations. When
a configuration has a parameter that accepts another configuration type, you
can use `@` instead of explicitly naming the parameter.

:::{admonition} Basic composition
:class: example

```python
from experimaestro import Config, Param


class Inner(Config):
    x: Param[int]


class Outer(Config):
    inner: Param[Inner]


# These two are equivalent:
outer1 = Outer.C(inner=Inner.C(x=42))
outer2 = Outer.C() @ Inner.C(x=42)
```
:::

The operator finds the unique parameter in the outer configuration that can
accept the inner configuration's type. If there are multiple matching
parameters or none, a {py:exc}`ValueError` is raised.

### Chaining compositions

When chaining multiple `@` operations, each configuration is added to the
**same** outer configuration (left-associative behavior):

```python
from experimaestro import Config, Param


class TypeA(Config):
    pass


class TypeB(Config):
    pass


class Multi(Config):
    a: Param[TypeA]
    b: Param[TypeB]


# Adds both TypeA and TypeB to Multi
result = Multi.C() @ TypeA.C() @ TypeB.C()
```

For **nested** structures, use parentheses to compose from inside out:

```python
from experimaestro import Config, Param


class Inner(Config):
    x: Param[int]


class Middle(Config):
    inner: Param[Inner]


class Outer(Config):
    middle: Param[Middle]


# Creates Outer(middle=Middle(inner=Inner(x=1)))
result = Outer.C() @ (Middle.C() @ Inner.C(x=1))
```

### Ambiguity and errors

The composition operator raises {py:exc}`ValueError` in two cases:

1. **No matching parameter**: The outer configuration has no parameter that
   accepts the inner type
2. **Ambiguous**: Multiple parameters can accept the inner type

```python
from experimaestro import Config, Param


class Inner(Config):
    x: Param[int]


class Ambiguous(Config):
    a1: Param[Inner]
    a2: Param[Inner]  # Same type as a1


# Raises ValueError: ambiguous - both a1 and a2 accept Inner
Ambiguous.C() @ Inner.C(x=1)
```


(partial-identifiers)=
## Partial Identifiers

Sometimes you want to share directories (like checkpoints) across tasks that
differ only in certain parameters. For example, when training a model with
different numbers of iterations but the same learning rate, you might want
all runs to share the same checkpoint directory.

**Partial identifiers** (using {py:func}`~experimaestro.partial` and {py:func}`~experimaestro.param_group`) allow you to define parameter subsets that compute partial
identifiers by excluding certain parameter groups. This enables:

- Sharing checkpoint directories across training runs with different iteration counts
- Resuming training from checkpoints saved by different configurations
- Organizing experiment outputs by logical parameter groups

### Defining Parameter Groups

First, define parameter groups at module level:

```python
from experimaestro import param_group

# Create parameter groups
iter_group = param_group("iter")
model_group = param_group("model")
```

### Using Partial Identifiers in Tasks

Define partial identifiers as class attributes and assign parameters to groups:

```python
from experimaestro import Task, Param, Meta, field, PathGenerator, partial, param_group
from pathlib import Path

iter_group = param_group("iter")


class Learn(Task):
    # Define a partial identifier that excludes iteration-related parameters
    checkpoints = partial(exclude_groups=[iter_group])

    # This parameter is in the iter group - excluded from partial identifier
    max_iter: Param[int] = field(groups=[iter_group])

    # This parameter has no group - included in partial identifier
    learning_rate: Param[float]

    # Path generated using the partial identifier
    checkpoints_path: Meta[Path] = field(
        default_factory=PathGenerator("checkpoints", partial=checkpoints)
    )

    def execute(self):
        # self.checkpoints_path will be in:
        # WORKSPACE/partials/TASK_ID/checkpoints/PARTIAL_ID/checkpoints/
        save_checkpoint(self.checkpoints_path / "model.pt")
```

### How Partial Identifiers Work

- Tasks with the same values for **non-excluded** parameters will have the
  same partial identifier
- Tasks can have different values for **excluded** parameters and still
  share the same partial directory

```python
# (Assuming Learn is defined as above)

# These have different full identifiers but the SAME partial identifier
task1 = Learn.C(max_iter=100, learning_rate=0.1)
task2 = Learn.C(max_iter=200, learning_rate=0.1)

# This has a DIFFERENT partial identifier (learning_rate differs)
task3 = Learn.C(max_iter=100, learning_rate=0.2)
```

### Partial Identifier Options

The `partial()` function supports several options:

| Option | Description |
|--------|-------------|
| `exclude_groups` | List of parameter groups to exclude from partial identifier |
| `include_groups` | List of groups to always include (overrides exclusion) |
| `exclude_all` | If True, exclude all parameters by default |
| `exclude_no_group` | If True, exclude parameters with no group assigned |

```python
from experimaestro import partial, param_group

iter_group = param_group("iter")
model_group = param_group("model")

# Exclude specific groups
checkpoints = partial(exclude_groups=[iter_group])

# Include only specific groups (exclude everything else)
model_params = partial(exclude_all=True, include_groups=[model_group])

# Exclude ungrouped parameters
grouped_only = partial(exclude_no_group=True)
```

### Parameters in Multiple Groups

A parameter can belong to multiple groups:

```python
from experimaestro import Task, Param, field, partial, param_group

iter_group = param_group("iter")
model_group = param_group("model")


class MyTask(Task):
    checkpoints = partial(exclude_groups=[iter_group])

    # This parameter is in both groups
    x: Param[int] = field(groups=[iter_group, model_group])
```

If **any** of a parameter's groups is excluded, the parameter is excluded
from the partial identifier (unless overridden by `include_groups`).

(value-classes)=
## Value classes

By default, the configuration class itself is used to create instances. However,
you may want to use a different class for the runtime instance, especially when:

- You want to avoid importing heavy dependencies (like PyTorch) during configuration
- The runtime class needs to inherit from external classes (like `nn.Module`)
- You want to separate configuration logic from implementation logic

The `@Config.value_class()` decorator allows registering an external value class:

```python
from experimaestro import Config, Param, field


class Model(Config):
    hidden_size: Param[int]
    num_layers: Param[int] = field(default=3, ignore_default=True)


@Model.value_class()
class TorchModel(Model):
    """The actual PyTorch implementation"""

    def __post_init__(self):
        import torch.nn as nn

        # Now we can safely import PyTorch
        self.layers = nn.ModuleList(
            [
                nn.Linear(self.hidden_size, self.hidden_size)
                for _ in range(self.num_layers)
            ]
        )

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
```

### Value class requirements

The value class must:

1. **Be a subclass of the configuration class**: This ensures type compatibility
2. **Inherit from parent value classes**: If the parent configuration has a value class,
   the child value class must inherit from it

```python
from experimaestro import Config, Param


class BaseModel(Config):
    base_param: Param[int]


@BaseModel.value_class()
class BaseModelImpl(BaseModel):
    def base_method(self):
        return self.base_param * 2


class ChildModel(BaseModel):
    child_param: Param[int]


# Must inherit from BOTH ChildModel AND BaseModelImpl
@ChildModel.value_class()
class ChildModelImpl(ChildModel, BaseModelImpl):
    def child_method(self):
        return self.base_method() + self.child_param
```

### Accessing the value class

You can access the value class through the `XPMValue` property:

```python
# (Assuming Model is defined as above)

# Returns TorchModel if registered, or Model itself otherwise
Model.XPMValue

# Creating instances uses the value class automatically
config = Model.C(hidden_size=256)
instance = config.instance()  # Returns a TorchModel instance
```

### Skipping intermediate classes

If an intermediate class in the hierarchy doesn't have a value class,
child classes can still define their own:

```python
from experimaestro import Config, Param


class Base(Config):
    x: Param[int]


@Base.value_class()
class BaseImpl(Base):
    pass


class Middle(Base):  # No value class defined
    y: Param[int]


class Leaf(Middle):
    z: Param[int]


# LeafImpl must inherit from BaseImpl (skipping Middle which has no impl)
@Leaf.value_class()
class LeafImpl(Leaf, BaseImpl):
    pass
```

(accessing-configuration)=
## Accessing configuration from instances

When a configuration is instantiated (via `config.instance()`), it is often
useful to access the original configuration object from the resulting instance.
This is made possible by the `xpmconfig` property.

By default, `config.instance()` tracks the original configuration. This
behavior can be controlled with the `keep` parameter (which defaults to `True`).

```python
config = MyModel.C(gamma=0.1)
instance = config.instance()

# Access the original configuration
assert instance.xpmconfig is config
```

### Recursive tracking

Configuration tracking is recursive. If a configuration contains other
configuration objects as parameters, those sub-configurations are also
instantiated, and their instances will also have their `xpmconfig` property
set to the corresponding original sub-configuration.

```python
sub_config = SubModel.C(x=1)
main_config = MainModel.C(sub=sub_config)
instance = main_config.instance()

# Recursive tracking
assert instance.sub.xpmconfig is sub_config
```

### Unified API

The `xpmconfig` property is available on both configuration objects and
their instances. When called on a configuration object, it returns
the object itself. This allows configuration and instances to be used
interchangeably in many contexts.

```python
def process(obj):
    # Works whether obj is a Config or an instantiated value
    config = obj.xpmconfig
    print(f"Processing with config: {config}")
```

(instance-based-configurations)=
## Instance-based configurations

By default, two {py:class}`~experimaestro.Config` instances with identical parameters will have the same identifier. This is the desired behavior in most cases, as it ensures task deduplication and caching. However, in some scenarios, you need to distinguish between different instances even when their parameters are identical.

This is where {py:class}`~experimaestro.InstanceConfig` comes in. When a class derives from {py:class}`~experimaestro.InstanceConfig` instead of {py:class}`~experimaestro.Config`, each instance will have a unique identifier based on the order it appears during identifier computation.

### When to use InstanceConfig

Use {py:class}`~experimaestro.InstanceConfig` when:

- **Shared vs. Separate Resources**: You need to distinguish between shared and separate instances of the same configuration (e.g., shared model weights vs. separate model instances)
- **Multiple Identical Configurations**: The same configuration appears multiple times in a workflow, and each occurrence should be treated as distinct

:::{admonition} Shared vs Separate Model Instances
:class: example

```python
from experimaestro import Param, Config, InstanceConfig, field


class SubModel(InstanceConfig):  # Use InstanceConfig instead of Config
    """A model component that can be shared or separate"""

    hidden_size: Param[int] = field(default=128, ignore_default=True)


class Ensemble(Config):
    """An ensemble using multiple models"""

    model1: Param[SubModel]
    model2: Param[SubModel]


# Create two instances with identical parameters
sm1 = SubModel.C(hidden_size=128)
sm2 = SubModel.C(hidden_size=128)

# Case 1: Shared instance - the same SubModel is used for both parameters
# This means model1 and model2 share weights/state
shared_ensemble = Ensemble.C(model1=sm1, model2=sm1)

# Case 2: Separate instances - different SubModel instances for each parameter
# This means model1 and model2 have independent weights/state
separate_ensemble = Ensemble.C(model1=sm1, model2=sm2)

# The Ensemble configurations will have DIFFERENT identifiers
# Even though both use SubModel instances with hidden_size=128
assert shared_ensemble.__identifier__() != separate_ensemble.__identifier__()

# This distinction is important: with regular Config, both would have
# the same identifier since the parameters are identical. With InstanceConfig,
# the framework can distinguish between shared and separate instances.
```
:::

### Backwards compatibility

{py:class}`~experimaestro.InstanceConfig` is designed to be backwards compatible with existing experiments. The first occurrence of an {py:class}`~experimaestro.InstanceConfig` instance (with a given set of parameters) will have the same identifier as a regular {py:class}`~experimaestro.Config` would have. Only when a second instance with identical parameters is encountered does the instance order marker get added to the identifier.

This means you can migrate existing configurations to {py:class}`~experimaestro.InstanceConfig` without invalidating previous experiments, as long as you were only using a single instance of each configuration.

:::{warning}
Be careful when migrating to {py:class}`~experimaestro.InstanceConfig` if your workflow previously created multiple instances with the same parameters. The identifiers will change for the second and subsequent instances.
:::

### How it works

During identifier computation, Experimaestro tracks `InstanceConfig` instances by their base identifier (computed from parameters). When the same base identifier is encountered multiple times (but with different Python object instances), each occurrence after the first gets a unique instance order marker added to its identifier.

The instance order is deterministic and based on the traversal order during identifier computation, ensuring reproducibility across runs.
