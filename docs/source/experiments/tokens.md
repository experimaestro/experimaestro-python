# Limiting concurrency with tokens

A **token** holds a fixed number of units. A job that requests units waits
until enough are free, takes them while it runs, and gives them back when it
ends. Tokens keep jobs from competing for a scarce resource (a GPU, the memory
of the machine, a licence, the bandwidth of a server) rather than letting them
fail: the scheduler holds the jobs back instead.

## Creating a token and using it

{py:meth}`xp.token(name, count) <experimaestro.experiment.token>` returns
the token `name` of the workspace, with `count` units. Request units for a task
before submitting it, either by calling the token or with
`add_dependencies`:

```python
from experimaestro import experiment

with experiment(workdir, "my-experiment") as xp:
    gpu = xp.token("gpu", 2)  # 2 units

    # Each Learn task takes one unit: at most 2 run at the same time
    for lr in [1e-3, 1e-2, 1e-1]:
        gpu(1, Learn.C(lr=lr)).submit()

    # Equivalent form, convenient in a chain of calls
    Learn.C(lr=1).add_dependencies(gpu.dependency(1)).submit()
```

A task can request several units (`gpu(2, task)`) to account for jobs that
use more of the resource, and several tokens.

:::{warning}
`xp.token(...)` is a method: keep the token in a variable of your own
(`gpu = xp.token(...)`), never in `xp.token`. Creating a token does not limit
anything by itself: only the tasks that request units are limited.
:::

## Tokens are shared

A token is stored as a file in the workspace (`tokens/<name>.counter` in the
folder of the connector). Two experiments running at the same time in the same
workspace, and asking for a token with the same name, share its units: this is
how to limit the jobs of several experiments together.

## Tokens from the launcher file

Tokens can also be attached by the [launcher file](../launchers/index.md#launcher-file)
instead of the experiment: `experimaestro launchers direct generate` writes a
`launchers.py` and a `tokens.yaml` where each task requests memory (and GPU)
tokens matching its requirements (`cpu(mem=4G)`, `cuda(mem=24G)`), so that
the tasks running at the same time fit in the memory of the machine. The
experiment code then only gives requirements to `find_launcher`.
