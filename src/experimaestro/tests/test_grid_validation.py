from experimaestro.experiments.grid import GridSearch, GenericParams
from experimaestro.experiments.specification import (
    ExperimentSpecification,
    specification,
)
from experimaestro.utils.config import validate_attrs
import pytest

# Deprecated (plans replace grid search in YAML files)
pytestmark = pytest.mark.filterwarnings("ignore:.*grid search in YAML files")


@specification()
class SubConfig:
    value: GridSearch[int] = 1


@specification()
class MainSpec(ExperimentSpecification):
    lr: GridSearch[float] = 0.01
    tags: list[str] | None = None
    sub: SubConfig | None = None


def test_validate_attrs_grid_search():
    data = {
        "id": "test",
        "lr": [0.1, 0.01],
        "sub": {"value": {"values_list": [1, 2, 3]}},
    }

    spec = validate_attrs(MainSpec, data)

    assert isinstance(spec.lr, GenericParams)
    assert spec.lr.values_list == [0.1, 0.01]

    assert isinstance(spec.sub.value, GenericParams)
    assert spec.sub.value.values_list == [1, 2, 3]


def test_validate_attrs_scalar():
    data = {"id": "test", "lr": 0.05, "sub": {"value": 10}}

    spec = validate_attrs(MainSpec, data)

    assert isinstance(spec.lr, GenericParams)
    assert spec.lr.value == 0.05

    assert isinstance(spec.sub.value, GenericParams)
    assert spec.sub.value.value == 10


def test_generate_grid_from_cli_config():
    from experimaestro.experiments.grid import generate_grid

    data = {
        "id": "test",
        "lr": 0.01,
        "grid_search": {"lr": [0.1, 0.01], "sub.value": [1, 2]},
        "sub": {"value": 0},
    }

    spec = validate_attrs(MainSpec, data)
    specs, tags = generate_grid(spec)

    assert len(specs) == 4

    # Check one permutation
    assert specs[0].lr in [0.1, 0.01]
    assert specs[0].sub.value in [1, 2]


def test_unique_value_in_tags_from_validation():
    from experimaestro.experiments.grid import generate_grid

    data = {"id": "test", "lr": 0.05, "sub": {"value": 10}}

    spec = validate_attrs(MainSpec, data)
    specs, tags = generate_grid(spec)

    assert len(specs) == 1
    assert tags[0] == {}

    # Test with multi-value param
    data_multi = {"id": "test", "lr": [0.05, 0.1], "sub": {"value": 10}}

    cfg_multi = validate_attrs(MainSpec, data_multi)
    configs_multi, tags_multi = generate_grid(cfg_multi)

    assert len(configs_multi) == 2
    assert tags_multi[0] == {"lr": 0.05}
    assert tags_multi[1] == {"lr": 0.1}


def test_unrecognized_key_in_validation():
    import pytest
    from pydantic import ValidationError

    data = {
        "id": "test",
        "lr": {"ranges": [0.1, 0.01]},  # "ranges" is unrecognized
    }

    with pytest.raises(ValidationError) as excinfo:
        validate_attrs(MainSpec, data)

    err_msg = str(excinfo.value)
    assert "Unrecognized keys in GridSearch parameter: ranges" in err_msg
    assert (
        "Possible options are: range, range_mult, value, values_list, values_mult, values_range"
        in err_msg
    )


def test_validate_attrs_with_config_dicts():
    from experimaestro.experiments.grid import generate_grid

    data = {
        "id": "test",
        "lr": 0.01,
        "grid_search": {
            "config_dicts": [
                {"lr": 0.05, "sub.value": 10},
                {"lr": 0.005, "sub.value": 20},
            ]
        },
        "sub": {"value": 0},
    }

    spec = validate_attrs(MainSpec, data)
    specs, tags = generate_grid(spec)

    assert len(specs) == 2
    assert specs[0].lr == 0.05
    assert specs[0].sub.value == 10
    assert specs[1].lr == 0.005
    assert specs[1].sub.value == 20

    assert tags[0] == {"lr": 0.05, "sub.value": 10}
    assert tags[1] == {"lr": 0.005, "sub.value": 20}


def test_validate_attrs_with_grid_search_annotation():
    import attr
    from typing import Any
    from experimaestro.experiments.grid import generate_grid

    @specification()
    class CustomConfig(ExperimentSpecification):
        grid_search: dict[str, GridSearch[Any]] = attr.field(factory=dict)
        lr: float | None = 0.01
        batch_size: int | None = 32

    data = {
        "id": "test",
        "grid_search": {
            "config_dicts": [
                {"lr": 0.05, "batch_size": 16},
                {"lr": 0.005, "batch_size": 64},
            ]
        },
    }

    spec = validate_attrs(CustomConfig, data)
    specs, tags = generate_grid(spec)

    assert len(specs) == 2
    assert specs[0].lr == 0.05
    assert specs[0].batch_size == 16
    assert specs[1].lr == 0.005
    assert specs[1].batch_size == 64

    assert tags[0] == {"lr": 0.05, "batch_size": 16}
    assert tags[1] == {"lr": 0.005, "batch_size": 64}


def test_error_attrs_raises_on_unrecognized_keys():
    data = {
        "id": "test",
        "lr": 0.05,
        "unexpected_key_xyz": 123,
    }

    with pytest.raises(ValueError, match="unexpected_key_xyz"):
        validate_attrs(MainSpec, data)
