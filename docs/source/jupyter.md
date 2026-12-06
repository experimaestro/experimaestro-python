# Jupyter Integration

Experimaestro provides a few helpers for notebooks (they require
`ipywidgets`). Outside of these helpers, an experiment can also be used in a
notebook as anywhere else, with the {py:class}`~experimaestro.experiment`
context manager.

## Starting an experiment from a notebook

`serverwidget` starts an experiment, with its web interface, and displays a
button to stop and restart it. Tasks submitted in the following cells belong to
this experiment:

```python
from experimaestro.utils.jupyter import serverwidget


def setup(widget):
    # Called each time the experiment starts: widget.current is the experiment
    widget.gpu = widget.current.token("gpu", 1)


# "ri/intro" is both the workspace folder and the experiment ID
xpw = serverwidget("ri/intro", port=12500, hook=setup)
```

The cell prints the address of the web interface. Submitting a task then
works as in a script:

```python
xpw.gpu(1, Learn.C(epochs=100)).submit()
```

See [Tokens](experiments/tokens.md) for `token`.

## Monitoring a job

`jobmonitor` displays the progress of a job (if the task reports it, see
{py:func}`~experimaestro.progress`) and waits for it to complete:

```python
from experimaestro.utils.jupyter import jobmonitor

jobmonitor(Learn.C(epochs=100).submit())
```
