# Submitting tasks and tags

:::{note}
This page is about writing the experiment code by hand. To declare the runs of
an experiment (a grid of learning rates, seeds, ablations) rather than loop
over them, see [Grid search](grid_search.md) (or [Plans](plans.md), alpha).
:::

## Building and submitting tasks

Once tasks and configurations are defined, an experiment combines them in
plain Python code, which gives a lot of freedom: loops, conditions, functions
building parts of the experiment.

Configuration and task arguments can be set with the constructor or by
assigning a member of the configuration, as in the example below:

:::{admonition} Example
:class: example

```python
model = Model1.C(layers=3)
learnedmodel = Learn.C(epochs=100)
learnedmodel.model = model
learnedmodel.submit()
```
:::

- line 1: the `Model1` configuration is set with argument `layers` set to `3`.
- line 2: the `Learn` task is configured with parameter `epochs` set to 100
- line 3: Set the parameter `model` of the `Learn` task instance to `model`
- line 4: Submit the task to the job scheduler

Once a task is submitted, the value of its arguments cannot be changed (it is
**sealed**), so that configurations and tasks can safely be reused afterwards.

### Unique job identifier

When a task is submitted, its identifier is computed from the values of its
arguments (see [Configuration identifiers](config.md#configuration-identifiers)).
Some arguments are left out:

- metadata (`Meta[...]`, e.g. a `PathGenerator` output path), and parameters
  whose type is `Path` or {py:class}`~experimaestro.DataPath`;
- arguments with a default given by `field(default=..., ignore_default=True)`, when their
  value is the default.

## Limiting concurrency

Use a [token](tokens.md) to keep at most a given number of jobs running at the
same time.

(tags)=
## Tags

Tags allow to monitor specific experimental parameters.

### Tagging a value

Tagging a value can be done easily by using the {py:func}`~experimaestro.tag` function from `experimaestro`:

`tag(value: Union[str, int, float, bool])`

For example,

```python
from experimaestro import tag

model = MyModel.C(epochs=tag(100))
```

will create a tag with key "epochs" and value "100".

Adding a tag can be also be done by using a configuration instance method:

`tag(name: str, value: Union[str, int, float, bool])`

### Retrieving tags

To retrieve tags, use the {py:meth}`~experimaestro.Config.tags` method.
In the above example, `model.tags()` will return `{ "epochs": 100 }`

### Stopping tag propagation

By default, tags propagate from a sub-configuration up to the configurations
that use it. Use {py:func}`~experimaestro.stop_tags` to prevent the tags of a
sub-configuration (and all of its descendants) from being collected by the
parent:

```python
from experimaestro import tag, stop_tags

config = MyConfig.C(x=stop_tags(SubConfig.C(lr=tag(0.001))))
config.tags()  # does NOT include "lr"
```

This is useful when a tagged value is meaningful only within a nested
configuration and should not appear in the parent's tags (for instance, to keep
{py:func}`~experimaestro.tagspath` paths or experiment logs focused on the
parameters that actually vary).

`stop_tags` can be combined with {py:func}`~experimaestro.tag` by nesting the
two wrappers — the value is tagged on the parent while the descendant tags stay
blocked:

```python
# "x" is tagged, but the inner "lr" tag is blocked
config = MyConfig.C(x=stop_tags(tag(SubConfig.C(lr=tag(0.001)))))
```

Initialization tasks also propagate their tags, and can be wrapped the same way:

```python
task.submit(init_tasks=[stop_tags(init_task)])
```

An initialization task cannot be tagged with {py:func}`~experimaestro.tag`
(there is no parameter name to attach the tag to).

### Paths based on tags

Use {py:func}`~experimaestro.tagspath` to create a unique path where
all the tags associated with configuration will be associated with
their values. The keys are ordered to ensure the uniqueness of the path.

## Summarizing experimental results

For each experiment (identified by its name), a folder is created automatically. This
can be used to store additional experimental results as shown in the example below:

```python
from experimaestro import tag, tagspath

with experiment(
    "...main experimental folder path...", "experiment ID", port=12346
) as xp:
    model = Model.C()
    gpu_token = xp.token("gpu", 1)

    # Experimental plan
    models = {}
    for dlen_max, n_tokens in product([50, 200], [100, 1000]):
        data = Data.C(n_tokens=tag(n_tokens))
        learn = Learn.C(data=data, model=model, dlen_max=tag(dlen_max))
        learn.add_dependencies(gpu_token.dependency(1))
        models[tagspath(learn)] = learn.submit().jobpath

    # Build a central "runs" directory to plot easily the metrics
    runpath = xp.resultspath / "runs"
    runpath.mkdir(exist_ok=True, parents=True)
    for key, learn in models.items():
        (runpath / key).symlink_to(learn.jobpath / "runs")

    # Wait until experiment completes
    xp.wait()
    for key, learn in models.items():
        process(models)
```

The product of lists above can also be declared rather than looped over, with
[Grid search](grid_search.md): the experiment code then receives one
specification per combination of values.

## Event handlers


Callbacks can be registered to accomplish some actions e.g. on task completion.

- {py:meth}`~experimaestro.Task.on_completed` registers a callback that is
  called when the task terminates successfully


## Misc

### Command Line Arguments

You can easily define command line arguments with [click](https://click.palletsprojects.com)
by using the {py:func}`~experimaestro.click.forwardoption` decorator

```python
from experimaestro import Config, Param, field
from experimaestro.click import forwardoption, arguments
import click


class MyModel(Config):
    epochs: Param[int] = field(default=100, ignore_default=True)
    "Number of learning epochs"


@forwardoption(arguments(MyModel).epochs)
@click.command()
def cli(epochs):
    model = MyModel.C(epochs=epochs)
```

This will automatically use the type, help and default value of the matching option
