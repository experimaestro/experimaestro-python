# Grid search in YAML files

:::{tip}
For new experiments, declare the runs with a [plan](plans.md): plans are the
recommended way to write sweeps (shared values, ablations, coupled values,
seeds), and will replace grid search in YAML files. Grid search in YAML files
still works, and will only be deprecated once plans are beta; see
[Moving to plans](#moving-to-plans).
:::

With [`experimaestro run`](cli-runner.md), the values to try can be declared
in the YAML file, and `generate_grid(spec)` gives the experiment code one
finished specification per combination, instead of nested loops over lists.

A rule of thumb: when the experiment code loops over a list field of its
specification to train one model per value (`learning_rates: [0.001, 0.01,
0.1]`), the list is a grid axis: declare the field as `GridSearch[float]`.
When every run is measured on the whole list (evaluation datasets, generation
budgets), it stays a list field.

## Defining Search Spaces

To enable grid search for a specification field, use the `GridSearch[T]` type hint. This allows the field to accept either a single value (of type `T`) or a search space definition.

```python
from experimaestro.experiments import ExperimentSpecification, specification
from experimaestro.experiments.grid import GridSearch


@specification
class MySpec(ExperimentSpecification):
    learning_rate: GridSearch[float] = 0.001
    batch_size: GridSearch[int] = 32
```

### Inline Lists

You can define a list of values directly in your YAML specification:

```yaml
id: my-experiment
learning_rate: [0.1, 0.01, 0.001]
#or yaml list fashion
batch_size:
  - 16
  - 32
```

### Value Ranges and Steps

You can also define a range of values using a dictionary with `values_range` or its shorthand alias `range`. An optional third argument defines the step size:

```yaml
id: my-experiment

# Generates: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
learning_rate:
  values_range: [0, 10]

# Generates: [16, 26, 36, 46, 56] (with a step of 10)
hidden_dim:
  range: [16, 64, 10]
```

The range lists are expanded using Python's native `range(start, stop, [step])` logic.

### Multiplier-Based Ranges (Geometric Progression)

For sweeps where parameters scale geometrically (like learning rates), you can define a multiplier-based range using `range_mult` (or `values_mult`). It accepts a list of `[start, n_iter, multiplier]`:

```yaml
id: my-experiment

# Generates: [0.0001, 0.001, 0.01, 0.1]
learning_rate:
  range_mult: [1e-4, 4, 10]
```

## Explicit Grid Search Block

Sometimes you want to define a grid search for parameters that are deeply nested or when you want to keep the search space definition separate from the main specification values. You can use the `grid_search` block in your YAML:

```yaml
id: my-experiment
lr: 0.01
sub_config:
  param: 10

grid_search:
  lr: [0.1, 0.01]
  sub_config.param: [10, 20, 30]
```

The keys in the `grid_search` block are dot-separated paths to the fields in your specification.

Duplicate values (e.g. `lr: [0.1, 0.01, 0.1]`), and duplicate dictionaries in
`config_dicts`, are ignored with a warning: only the first occurrence is used.
Values are compared after conversion to the field type, so `"0.1"` and `0.1`
are duplicates.

### Coupled Parameters (`config_dicts`)

When you want to evaluate specific combinations of parameters together rather than computing their full Cartesian product, you can use `config_dicts` inside the `grid_search` block:

```yaml
id: my-experiment

grid_search:
  config_dicts:
    - model: "bert-base-uncased"
      batch_size: 32
      lr: 2e-5
    - model: "bert-large-uncased"
      batch_size: 16
      lr: 1e-5
```

or equivalently in one line:
```yaml
id: my-experiment

grid_search:
  config_dicts:
    - {model: "bert-base-uncased", batch_size: 32,  lr: 2e-5 }
    - {model: "bert-large-uncased",  batch_size: 16, lr: 1e-5 }
```

Dictionaries may set different keys: a key missing from a dictionary keeps the
value of the base specification (and is tagged with it when another dictionary
changes it). Only what changes from the base needs to be written:

```yaml
grid_search:
  config_dicts:
    - {lr: 2e-5}
    - {lr: 1e-5, batch_size: 16}   # batch_size: the base value in the first one
```

When the runs are more than a product of lists (shared values, ablations,
coupled values), see [Plans](plans.md) (alpha).

You can also combine `config_dicts` with independent grid search parameters (defined inline or in `grid_search`). Experimaestro will compute the Cartesian product of the coupled parameter sets and the independent grid parameters:

```yaml
id: my-experiment

grid_search:
  seed: [42, 43, 44]
  config_dicts:
    - model: "bert-base-uncased"
      batch_size: 32
    - model: "bert-large-uncased"
      batch_size: 16
```
This generates 3 x 2 = 6 specifications.

## Generating Permutations

The grid search is managed manually in your `run` function. This gives you full control over how to manage experiment IDs, logging, and task submission.

The `generate_grid` function returns two lists:
1.  **`specifications`**: A list of finalized specification objects, each representing one permutation.
2.  **`tags`**: A list of dictionaries containing the specific parameter values that were set for each permutation.

```python
from experimaestro.experiments import (
    ExperimentHelper,
    ExperimentSpecification,
    specification,
)
from experimaestro.experiments.grid import GridSearch, generate_grid


@specification
class MySpec(ExperimentSpecification):
    learning_rate: GridSearch[float] = 0.001


def run(helper: ExperimentHelper, spec: MySpec):
    # Generate all permutations and their corresponding tags
    specifications, all_tags = generate_grid(spec)

    for point_spec, tags in zip(specifications, all_tags):
        # Each permutation is a finalized MySpec specification
        # 'tags' contains the specific values used (e.g., {'learning_rate': 0.1})

        # Use tags to create a descriptive experiment ID
        tag_suffix = ".".join(f"{k}={v}" for k, v in tags.items())
        sub_id = f"{point_spec.id}.{tag_suffix}" if tag_suffix else point_spec.id

        # Run your experiment logic for this specification
        ...
```

## How it Works

1.  **Validation**: When Experimaestro loads your YAML, the `GridSearch[T]` type hint uses a Pydantic validator to coerce the input (scalar, list, or range dict) into a `GenericParams` object.
2.  **Discovery**: The `generate_grid` function recursively scans your specification to find all `GenericParams` that define a search space.
3.  **Permutations**: It computes the Cartesian product of all discovered search spaces.
4.  **Finalization**: For each permutation, it creates a deep copy of your specification, injects the specific values for that permutation, and converts all `GenericParams` back to their underlying native Python types (`float`, `int`, etc.). This ensures that the rest of your code doesn't need to know about `GridSearch`.

## Moving to plans

The equivalent of each YAML construct in a [plan](plans/yaml.md#moving-from-a-yaml-grid-search)
is listed in the plans documentation, and
`experimaestro tools refactor yaml-to-plan` [converts YAML
files](plans/yaml.md#moving-from-yaml-files). A `run(helper, plan: Plan[S])` function
refuses `GridSearch[T]` values: grid search in YAML files only works with a
`run(helper, spec)` function calling `generate_grid(spec)`.
