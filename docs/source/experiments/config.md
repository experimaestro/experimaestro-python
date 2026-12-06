# Configurations

A configuration ({py:class}`~experimaestro.Config`) describes the parameters of
a component of an experiment: a dataset, a model, a training procedure. Its
parameters are typed (`Param[int]`, `Param[Model]`) and checked when set, can
be other configurations, and can be documented. A configuration computes an
**identifier** from its parameters, which is what lets experimaestro run each
task only once and find its results again.

This page covers what every user needs. The [advanced
configurations](config-advanced.md) page covers composition, partial
identifiers, value classes and instance-based configurations, and
[Prepare configurations](prepare.md) the preparation of data before the tasks.

(configuration-identifiers)=
## Configuration identifiers

A configuration identifier is a hash (SHA-256) of the type of the configuration
and of the values of its parameters (see [how it is
computed](#how-is-a-configuration-identifier-computed)):

1. **Uniqueness**: two configurations with different parameters have
   different identifiers; two with the same parameters have the same one.
2. **Run-once guarantee**: a task is run once per identifier, and its results
   are stored in a folder named after it, so they are reused across
   experiments and runs.

## Defining a configuration

A configuration is defined whenever an object derives from {py:class}`~experimaestro.Config`.

When an identifier is not given, it is computed as `__module__.__qualname__`. In that case,
it is possible to shorten the definition using the `Config` class as a base class.

:::{admonition} Example
:class: example

```python
from experimaestro import Param, Config


class MyModel(Config):
    __xpmid__ = "my.model"

    gamma: Param[float]
```

Here, {py:data}`~experimaestro.Param` is used to declare a parameter.
:::

defines a configuration with name `my.model` and one argument `gamma` that has the type `float`.

`__xpmid__` can also be a class method to generate dynamic ids for all descendant configurations
When `__xpmid__` is missing, the qualified name is used.

## Object hierarchy

When deriving `B` from {py:class}`~experimaestro.Config`, experimaestro creates a **configuration
object** `A.XPMConfig` from {py:class}`~experimaestro.core.objects.ConfigMixin` and `A`. When calling the
configuration constructor `A.C(...)` or (`B.C(...)`), the returned object is of
type `A.XPMConfig` or `B.XPMConfig`, which extends the original object with a
configuration specific behavior.

![object hierarchy](../img/xpm-objects.svg)


## Object life cycle

### Initialisation

During [task](./task.md) execution, the objects are constructed following
these steps:

- The object is constructed using `self.__init__()`
- The attributes are set (e.g. `gamma` in the example above)
- `self.__post_init__()` is called (if the method exists)
- Pre-tasks are ran (if any, see below)

Sometimes, it is necessary to postpone a part of the initialization of a configuration
object because it depends on an external processing. In this case, the {py:func}`~experimaestro.initializer` decorator can
be used:

```python
from experimaestro import Config, initializer


class MyConfig(Config):
    # The decorator ensures the initializer can only be called once
    @initializer
    def initialize(self):
        # Do whatever is needed
        pass
```

## Types

Possible types are:

- basic Python types (`str`, `int`, `float`, `bool`) and paths `pathlib.Path`
- lists, using `list[T]`
- sets, using `set[T]` (see [Sets](#sets) below)
- enumerations, using `Enum` from the `enum` package
- dictionaries (support for basic types in keys only) with `dict[U, V]`
- Other configurations

(sets)=
### Sets

Sets (`set[T]`) are supported as parameter types. Since sets are unordered,
experimaestro sorts elements deterministically before computing the identifier,
ensuring that `{A, B}` and `{B, A}` always produce the same identifier.

For **primitive types** (int, str, float, enum), sets work directly:

```python
from experimaestro import Config, Param


class MyConfig(Config):
    tags: Param[set[str]]


# Order does not matter for identifiers
c1 = MyConfig.C(tags={"a", "b", "c"})
c2 = MyConfig.C(tags={"c", "a", "b"})
# c1 and c2 have the same identifier
```

For **Config objects**, elements must be **sealed** before being placed in a set,
because Config objects are only hashable once their identifier has been computed
and cached. Use {py:func}`~experimaestro.sealed_set` to seal and collect elements
in one step:

```python
from experimaestro import Config, Param, sealed_set


class Model(Config):
    lr: Param[float]


class Ensemble(Config):
    models: Param[set[Model]]


m1 = Model.C(lr=0.01)
m2 = Model.C(lr=0.02)

# sealed_set seals each Config element and returns a set
ensemble = Ensemble.C(models=sealed_set(m1, m2))
```

Alternatively, you can seal configs individually with {py:meth}`~experimaestro.Config.seal`:

```python
m1 = Model.C(lr=0.01).seal()
m2 = Model.C(lr=0.02).seal()
ensemble = Ensemble.C(models={m1, m2})
```

:::{warning}
Attempting to put an unsealed Config object in a `set[T]` parameter will raise
a `TypeError`. Always use `sealed_set()` or call `.seal()` on each element first.
:::

(parameters)=
## Parameters

```python
from experimaestro import Config, Param, field


class MyConfig(Config):
    """My configuration

    Long description of the configuration.

    Attributes:
        x: The parameter x
        y: The parameter y
    """

    # Default value ignored in identifier computation (backwards-compatible behavior)
    # If value == 1, it won't be included in identifier
    x: Param[int] = field(default=1, ignore_default=True)

    # Default value always included in identifier computation
    # Even if value == 1, it will be included in identifier
    w: Param[int] = field(default=1)

    # Factory default always included in identifier
    v: Param[SomeConfig] = field(default_factory=SomeConfig.C)

    # Factory default ignored when value == default
    u: Param[SomeConfig] = field(default_factory=SomeConfig.C, ignore_default=True)

    # Without default value
    y: Param[type]

    # Using a docstring
    z: Param[int]
    """Most important parameter of the model"""
```

- `name` defines the name of the argument, which can be retrieved by the instance `self` (class) or passed as an argument (function)
- `type` is the type of the argument (more details below)
- Default values can be specified using {py:func}`~experimaestro.field`:
    - `field(default=value)`: The default is `value`, always included in the signature computation.
    - `field(default=value, ignore_default=True)`: The default is `value`, and if the actual value equals the default, it won't be included in the signature computation. This allows adding new parameters without changing past experiment signatures.
    - `field(default_factory=callable)`: A callable that produces the default value, always included in the signature computation (like `default`).
    - `field(default_factory=callable, ignore_default=True)`: Factory default excluded from identifier when value equals the default.

:::{warning} Bare default values are refused
Bare default values like `x: Param[int] = 23` raise an error since
experimaestro 3.0 (they were deprecated in 2.x). This syntax is ambiguous
because it's unclear whether the default should be ignored in identifier
computation or not.

Use `field(default=23, ignore_default=True)` to keep the backwards-compatible behavior
(default ignored in identifier) or `field(default=23)` to always include the value in
identifier.

Run `experimaestro tools refactor default-values` to automatically convert bare defaults.
:::

:::{warning} `field(ignore_default=<value>)` syntax is refused
Passing the default value directly to `ignore_default` raises an error since
experimaestro 3.0. Use `field(default=23, ignore_default=True)` instead.
:::

### Default Values

:::{warning}
When changing an `ignore_default` value, the identifier of configurations
**might** change. The reason is explained below.
:::

Adding a new parameter to a `Config` with `field(default=..., ignore_default=True)` will not change the original `id`.

**Why?** The motivation is that with this behavior, you can add experimental parameters
that were previously hard-coded.

For instance, if the original class is:

```python
from experimaestro import Config, Param


class MyConfig(Config):
    a: Param[int]


obj = MyConfig.C(a=2)
id_old = obj.__identifier__()
```

Then when using `field(default=..., ignore_default=True)` for parameter b will yield an object with the
same identifier when using the default value:

```python
from experimaestro import Config, Param, field


class MyConfig(Config):
    a: Param[int]
    b: Param[int] = field(default=4, ignore_default=True)


# When not setting `b`, the identifier is the same
obj = MyConfig.C(a=2)
new_id = obj.__identifier__()
assert new_id == old_id

# When setting `b` to the default value, still the same
obj = MyConfig.C(a=2, b=4)
new_id = obj.__identifier__()
assert new_id == old_id
```

:::{warning}
The identifier can be different if only the ignore_default value is changed. In particular,
if the default value is 2 (and not 4)

```python
from experimaestro import Config, Param, field


class MyConfig(Config):
    a: Param[int]
    b: Param[int] = field(default=2, ignore_default=True)


# Here, `b` is not the default value
obj = MyConfig.C(a=4, b=4)
new_id = obj.__identifier__()
assert new_id != old_id
```
:::

### field(default=...) vs field(default=..., ignore_default=True)

The key difference between `field(default=...)` and `field(default=..., ignore_default=True)`:

| Feature | `field(default=X)` | `field(default=X, ignore_default=True)` |
|---------|-------------------|----------------------------------------|
| Default value | X | X |
| Included in identifier when value==X | **Yes** | **No** |
| Use case | When you want the default value to be part of the task signature | When adding new parameters to existing configs without breaking old identifiers |

The same applies to `default_factory`:

| Feature | `field(default_factory=F)` | `field(default_factory=F, ignore_default=True)` |
|---------|--------------------------|------------------------------------------------|
| Default value | F() | F() |
| Included in identifier when value==F() | **Yes** | **No** |

```python
from experimaestro import Config, Param, field


class ConfigA(Config):
    x: Param[int] = field(default=1)  # Always in identifier


class ConfigB(Config):
    x: Param[int] = field(default=1, ignore_default=True)  # Ignored if x==1


# These will have DIFFERENT identifiers
a = ConfigA.C(x=1)
b = ConfigB.C(x=1)
assert a.__identifier__() != b.__identifier__()

# But these will have the SAME identifier
a2 = ConfigA.C(x=2)
b2 = ConfigB.C(x=2)
# Both include x=2 in their identifiers (since 2 != default value)
```


### Overriding parameters

When a subclass redefines a parameter from a parent class, experimaestro issues
a warning to alert you about the potential unintended override. To intentionally
override a parent parameter, use `field(overrides=True)`:

```python
from experimaestro import Param, Config, field


class Parent(Config):
    value: Param[int]


class Child(Parent):
    # This will produce a warning about overriding 'value'
    value: Param[int]


class ChildWithOverride(Parent):
    # This explicitly marks the override as intentional - no warning
    value: Param[int] = field(overrides=True)
```

#### Type compatibility

When overriding a parameter, the new type must be compatible with the parent type:

- For **Config types**: The child type must be a subtype of the parent type (covariant)
- For **primitive types**: The types must match exactly

```python
from experimaestro import Param, Config, field


class BaseModel(Config):
    pass


class AdvancedModel(BaseModel):
    pass


class Parent(Config):
    model: Param[BaseModel]


# OK - AdvancedModel is a subtype of BaseModel
class Child(Parent):
    model: Param[AdvancedModel] = field(overrides=True)


# ERROR - str is not compatible with int (raises TypeError)
class BadChild(Parent):
    value: Param[str] = field(overrides=True)
```

### Constants

Constants ({py:data}`~experimaestro.Constant`) are special parameters that cannot be modified. They are useful to note that the
behavior of a configuration/task has changed, and thus that the signature should not be the
same (as the result of the processing will differ).

```python
from experimaestro import Config, Constant


class MyConfig(Config):
    # Constant
    version: Constant[str] = "2.1"
```

### Metadata

Metadata are parameters which are ignored during the signature computation. For
instance, the human readable name of a model would be a metadata. They are
declared as parameters, but using the {py:data}`~experimaestro.Meta` type hint.

Example

```python
from experimaestro import Config, Meta


class MyConfig(Config):
    """
    Attributes:
        count: The number of documents in the collection
    """

    count: Meta[type]
```

It is also possible to dynamically change the type of an argument using the {py:func}`~experimaestro.setmeta` function:

```python
from experimaestro import setmeta

# Forces the parameter to be a meta-parameter
a = setmeta(A(), True)

# Forces the parameter to be a meta-parameter
a = setmeta(A(), False)
```

### Path option

It is possible to define special options that will be set
to paths relative to the task directory using {py:class}`~experimaestro.PathGenerator`. For instance,

```python
from experimaestro import Config, Meta, PathGenerator, field
from pathlib import Path


class MyConfig(Config):
    output: Meta[Path] = field(default_factory=PathGenerator("output.txt"))
```

defines the instance variable `path` as a path `.../output.txt` within the task
directory. To ensure there are no conflicts, paths are defined by following the
config/task path, i.e. if the executed task has a parameter `model`, `model` has
a parameter `optimization`, and optimization a path parameter `loss.txt`, then
the file will be `./out/model/optimization/loss.txt`.

## Validation

If a configuration has a `__validate__` method, it is called to validate
the values before a task is submitted. This allows to fail fast when parameters
are not valid.

```python
from experimaestro import Param, Config, field


class ModelLearn(Config):
    batch_size: Param[int] = field(default=100, ignore_default=True)
    micro_batch_size: Param[int] = field(default=100, ignore_default=True)

    def __validate__(self):
        assert self.batch_size % self.micro_batch_size == 0
```

`Config` defines a no-op `__validate__`, so an override can always call
`super().__validate__()` to run the checks of its parent classes.

(deprecating-a-configuration-or-attributes)=
## Deprecating a configuration or attributes

When a configuration is moved (or equivalently its `__xpmid__` changed), its signature
changes, and thus the same tasks can be run twice. To avoid this, use the {py:func}`~experimaestro.deprecate`
decorator.

### Simple deprecation (legacy pattern)

For simple cases where the old and new configurations have the same parameters, use
{py:func}`~experimaestro.deprecate` with inheritance:

:::{admonition} Example
:class: example

```python
from experimaestro import Param, Config, deprecate


class NewConfiguration(Config):
    pass


@deprecate
class OldConfiguration(NewConfiguration):
    # Only pass is allowed here
    pass
```
:::

### Deprecation with conversion

For cases where the deprecated configuration has different parameters and needs to
be converted to the new format, use `@deprecate(TargetConfig)` with a `__convert__`
method:

:::{admonition} Example
:class: example

```python
from experimaestro import Param, Config, deprecate


class NewConfig(Config):
    """New configuration with a list of values."""

    values: Param[list[int]]


@deprecate(NewConfig)
class OldConfig(Config):
    """Old configuration with a single value."""

    value: Param[int]

    def __convert__(self):
        # Convert old single value to new list format
        return NewConfig(values=[self.value])
```
:::

The `__convert__` method should return an equivalent instance of the target
configuration. The identifier is computed from the converted configuration,
ensuring that equivalent old and new configurations produce the same job
identifier.

This also supports chained deprecation for multiple version migrations:

:::{admonition} Example
:class: example

```python
class ConfigV2(Config):
    values: Param[list[int]]


@deprecate(ConfigV2)
class ConfigV1(Config):
    value: Param[int]

    def __convert__(self):
        return ConfigV2(values=[self.value])


@deprecate(ConfigV1)
class ConfigV0(Config):
    val: Param[int]

    def __convert__(self):
        return ConfigV1(value=self.val)
```
:::

### Immediate replacement with replace=True

In some cases, you want the deprecated configuration to be immediately replaced
by the new one during creation. Use `replace=True` for this behavior:

:::{admonition} Example
:class: example

```python
from experimaestro import Param, Config, deprecate


class NewConfig(Config):
    values: Param[list[int]]


@deprecate(NewConfig, replace=True)
class OldConfig(Config):
    value: Param[int]

    def __convert__(self):
        return NewConfig(values=[self.value])


# Creating OldConfig actually returns a NewConfig instance
result = OldConfig.C(value=42)
print(type(result).__name__)  # "NewConfig.XPMConfig"
print(result.values)  # [42]
```
:::

With `replace=True`:

- Creating the deprecated configuration immediately calls `__convert__` and returns
  the new configuration type
- The original deprecated identifier is still preserved for `fix_deprecated` tool
  to create symlinks between old and new job directories
- If code tries to set an attribute that existed on the deprecated config but not
  on the new one, a warning is logged and the value is discarded

### Deprecating a parameter

It is possible to deprecate a parameter or option:

:::{admonition} Example
:class: example

```python
from experimaestro import Param, Config, deprecate, field


class Learning(Config):
    losses: Param[list[Loss]] = field(default_factory=list, ignore_default=True)

    @deprecate
    def loss(self, value):
        # Checking that the new param is not used
        assert len(self.losses) == 0
        # We allow several losses to be defined now
        self.losses.append(value)
```
:::

**Warning** the signature will change when deprecating attributes


To fix the identifiers, one can use the `deprecated` command. This
will create symbolic links so that old jobs are preserved and
re-used.

```sh
experimaestro tools deprecated list WORKDIR
```


## How is a configuration identifier computed?

The principale is the following. Any value can be associated with a unique byte
string: the byte string is obtained by outputting the type of the value (e.g.
string, `ir.adhoc.dataset`) and the value itself as a binary string. A special
handling of configurations and tasks (objects) is performed by sorting keys in
ascending lexicographic order, thus ensuring the uniqueness of the
representation.

 Moreover:

- **Ignored default values** are removed when the value matches the default
  (e.g. `k1` when set to 0.9 with `field(default=0.9, ignore_default=True)`). This
  allows to handle the situation where one adds a new experimental parameter (e.g. a
  new loss component). In that case, using `field(default=..., ignore_default=True)`
  allows to add this parameter without invalidating all the previously ran experiments.
- **Regular default values** using `field(default=...)` are always included in
  the identifier computation, even when the value matches the default.
- **Ignored values** are removed (e.g. the number of threads when
  indexing, the path where the index is stored)
