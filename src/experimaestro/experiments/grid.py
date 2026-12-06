from typing import (
    Any,
    TypeVar,
    Union,
    get_args,
    get_origin,
    get_type_hints,
    Annotated,
)
from pydantic import BeforeValidator
from itertools import product
import logging
import copy
import warnings
import attr

logger = logging.getLogger(__name__)

GRID_DEPRECATION = (
    "grid search in YAML files (GridSearch[T] values, grid_search:,"
    " config_dicts, generate_grid) is deprecated and will be removed:"
    " write the runs as a plan (grid(...), patches combined with +); a YAML"
    " file gives a single configuration"
)


def warn_grid_deprecated(what: str, stacklevel: int = 3):
    """Warns that a grid search feature is used (FutureWarning: shown to users)"""
    warnings.warn(f"{what}: {GRID_DEPRECATION}", FutureWarning, stacklevel=stacklevel)


T = TypeVar("T")


@attr.define()
class GenericParams:
    """A class to represent a parameter that can be a single value, a list of values, or a range of values."""

    value: Any = None
    values_list: list[Any] | None = None
    values_range: tuple[int, ...] | None = None
    values_mult: tuple[Any, ...] | None = None

    @property
    def is_grid(self) -> bool:
        """Returns True if this parameter represents a search space."""
        return len(self.as_list()) > 1

    def as_list(self) -> list[Any]:
        """Returns the search space as a list of values."""
        if self.values_list:
            return list(self.values_list)
        if self.values_range:
            return list(range(*self.values_range))
        if self.values_mult:
            if len(self.values_mult) != 3:
                raise ValueError(
                    "range_mult must have exactly 3 elements: [start, n_iter, multiplier]"
                )
            start, n_iter, multiplier = self.values_mult

            # Convert strings (e.g. '1e-4') to numbers to prevent python string repetition
            def to_num(val):
                if isinstance(val, str):
                    try:
                        return (
                            float(val)
                            if ("." in val or "e" in val.lower())
                            else int(val)
                        )
                    except ValueError:
                        return val
                return val

            start = to_num(start)
            multiplier = to_num(multiplier)
            return [start * (multiplier**i) for i in range(int(n_iter))]
        return [self.value]

    @classmethod
    def from_any(cls, obj: Any, target_type: type = Any) -> "GenericParams":
        """Coerces a value into a GenericParams object."""

        def converter(value: Any) -> Any:
            """Attempts to convert a value to the target_type."""
            if target_type is Any:
                return value

            types_to_try = []
            if get_origin(target_type) is Union:
                types_to_try.extend(get_args(target_type))
            else:
                types_to_try.append(target_type)

            for t in types_to_try:
                if t is type(None):
                    continue
                try:
                    return t(value)
                except (ValueError, TypeError):
                    continue

            return value

        # 1. Already the right type
        if isinstance(obj, cls):
            return obj

        # 2. It's a raw value
        if isinstance(obj, (str, int, float, bool)):
            return cls(value=converter(obj))

        # 3. It's a list
        if isinstance(obj, (list, tuple)):
            return cls(values_list=[converter(v) for v in obj])

        # 4. It's a dict
        if isinstance(obj, dict):
            d = dict(obj)

            # Check for unrecognized keys
            RECOGNIZED_KEYS = {
                "value",
                "values_list",
                "values_range",
                "range",
                "values_mult",
                "range_mult",
            }
            unrecognized = set(d.keys()) - RECOGNIZED_KEYS
            if unrecognized:
                options_str = ", ".join(sorted(RECOGNIZED_KEYS))
                raise ValueError(
                    f"Unrecognized keys in GridSearch parameter: {', '.join(sorted(unrecognized))}. "
                    f"Possible options are: {options_str}"
                )

            value = d.get("value")
            values_list = d.get("values_list")

            if value is not None:
                value = converter(value)

            if values_list is not None:
                values_list = [converter(v) for v in values_list]

            # Support both 'values_range' and 'range'
            range_val = d.get("values_range") or d.get("range")

            # Support both 'values_mult' and 'range_mult'
            mult_val = d.get("values_mult") or d.get("range_mult")

            return cls(
                value=value,
                values_list=values_list,
                values_range=(tuple(range_val) if range_val is not None else None),
                values_mult=(tuple(mult_val) if mult_val is not None else None),
            )

        return cls(value=converter(obj))


def _coerce_to_generic_params(v: Any) -> Any:
    if isinstance(v, GenericParams):
        return v
    return GenericParams.from_any(v)


GridSearch = Annotated[
    T | GenericParams,
    BeforeValidator(_coerce_to_generic_params),
]
"""
Type alias for configuration fields supporting inline grid search.

.. deprecated::
    Write the runs as a plan (``grid(p.field, [...])``): see the grid search
    documentation.
"""


def set_nested_attr(obj: Any, path: str, value: Any):
    """Sets a nested attribute on an object."""
    keys = path.split(".")
    current = obj
    for key in keys[:-1]:
        current = getattr(current, key)
    setattr(current, keys[-1], value)


def get_nested_value(obj: Any, path: str) -> Any:
    """The value at a dot-separated path (GridSearch values as their value)"""
    for key in path.split("."):
        obj = getattr(obj, key)
    if isinstance(obj, GenericParams) and not obj.is_grid:
        return obj.as_list()[0]
    return obj


def get_nested_attr_type(obj: Any, path: str) -> Any:
    """
    Traverses a nested object to find the type hint of the final attribute.
    Raises ValueError if the path is invalid.
    """
    keys = path.split(".")
    current_obj = obj
    for i, key in enumerate(keys[:-1]):
        if not hasattr(current_obj, key):
            raise ValueError(
                f"Invalid grid search path '{path}': "
                f"'{key}' not found in {type(current_obj).__name__} "
                f"(at level {'.'.join(keys[:i]) if i > 0 else 'root'})"
            )
        current_obj = getattr(current_obj, key)

    last_key = keys[-1]
    if not hasattr(current_obj, last_key):
        raise ValueError(
            f"Invalid grid search path '{path}': "
            f"'{last_key}' not found in {type(current_obj).__name__} "
            f"(at level {'.'.join(keys[:-1]) if len(keys) > 1 else 'root'})"
        )

    # attrs fields know their type even when the class has no annotation for
    # them (e.g. the fields of ConfigSpec classes)
    if attr.has(type(current_obj)):
        field = attr.fields_dict(type(current_obj)).get(last_key)
        if (
            field is not None
            and field.type is not None
            and not isinstance(field.type, str)
        ):
            return field.type

    try:
        type_hints = get_type_hints(type(current_obj))
        return type_hints.get(last_key, Any)
    except Exception:
        return Any


def discover_grid_params(obj: Any, prefix: str = "") -> dict[str, GenericParams]:
    """Recursively find all GenericParams instances in an attrs object"""
    found = {}
    if attr.has(type(obj)):
        for f in attr.fields(type(obj)):
            val = getattr(obj, f.name)
            path = f"{prefix}.{f.name}" if prefix else f.name
            if isinstance(val, GenericParams):
                if val.is_grid:
                    found[path] = val
            elif val is not None and not isinstance(val, (str, int, float, bool)):
                # Avoid recursing into primitives or enums (which are strings/ints)
                from enum import Enum

                if not isinstance(val, Enum):
                    found.update(discover_grid_params(val, path))
    return found


def finalize_config(obj: Any):
    """Recursively convert all non-grid GenericParams to scalars"""
    if attr.has(type(obj)):
        for f in attr.fields(type(obj)):
            val = getattr(obj, f.name)
            if isinstance(val, GenericParams) and not val.is_grid:
                setattr(obj, f.name, val.value)
            elif val is not None and not isinstance(val, (str, int, float, bool)):
                from enum import Enum

                if not isinstance(val, Enum):
                    finalize_config(val)


def _get_type_converter(target_type: Any):
    """Returns a callable that attempts to convert a value to target_type."""
    if target_type is Any:
        return lambda value: value

    if get_origin(target_type) is Annotated:
        target_type = get_args(target_type)[0]

    types_to_try = [
        t
        for t in (
            get_args(target_type) if get_origin(target_type) is Union else [target_type]
        )
        if t is not type(None) and t is not GenericParams
    ]

    def converter(value: Any) -> Any:
        if value is None:
            return None
        for t in types_to_try:
            try:
                return t(value)
            except (ValueError, TypeError):
                continue
        return value

    return converter


def _validate_and_convert_config_dicts(
    spec: Any,
    config_dicts: Any,
    grid_params: dict[str, GenericParams],
    explicit_keys: set[str],
) -> list[dict[str, Any]]:
    """
    Validates config_dicts structure, checks for key consistency across all dictionaries,
    prevents key collisions with independent grid parameters, and converts values to target types.
    """
    if isinstance(config_dicts, GenericParams):
        config_dicts = config_dicts.values_list

    if not isinstance(config_dicts, list):
        raise ValueError(
            f"'config_dicts' in grid_search must be a list of dictionaries, got {type(config_dicts).__name__}"
        )

    if len(config_dicts) == 0:
        raise ValueError(
            "'config_dicts' in grid_search must contain at least one dictionary"
        )

    for idx, item in enumerate(config_dicts):
        if not isinstance(item, dict):
            raise ValueError(
                f"All elements in 'config_dicts' must be dictionaries, but item at index {idx} is of type {type(item).__name__}"
            )
        if len(item) == 0:
            raise ValueError(
                f"Dictionary at index {idx} in 'config_dicts' is empty. Dictionaries must contain parameter mappings."
            )

    # Entries may have different keys: a key an entry does not set keeps
    # the value of the base specification
    expected_keys = set().union(*(item.keys() for item in config_dicts))

    active_grid_keys = {k for k, gp in grid_params.items() if gp.is_grid}
    collisions = expected_keys.intersection(active_grid_keys | explicit_keys)
    if collisions:
        raise ValueError(
            f"Conflicting grid search definition: parameters {sorted(collisions)} "
            f"are defined both in 'config_dicts' and as independent grid search parameters"
        )

    converters = {}
    for key in expected_keys:
        target_type = get_nested_attr_type(spec, key)
        converters[key] = _get_type_converter(target_type)

    converted_config_dicts = []
    for item in config_dicts:
        converted_item = {key: converters[key](val) for key, val in item.items()}
        converted_config_dicts.append(converted_item)

    return _without_duplicates(converted_config_dicts, config_dicts, "'config_dicts'")


def _without_duplicates(values: list, raw_values: list, what: str) -> list:
    """Removes the duplicate values (keeping the first one), with a warning

    Duplicates would only generate the same configurations twice. Values are
    compared after conversion (they are not necessarily hashable).
    """
    unique, indices = [], []
    for idx, value in enumerate(values):
        if value in unique:
            logger.warning(
                "Ignoring duplicate value %s for %s (at index %d, same as index %d)",
                raw_values[idx],
                what,
                idx,
                indices[unique.index(value)],
            )
        else:
            unique.append(value)
            indices.append(idx)
    return unique


def generate_grid(spec: Any) -> tuple[list[Any], list[dict]]:
    """
    Generates a list of configuration permutations for a grid search, based
    on a `grid_search` dictionary in the main configuration object or inline definitions.

    returns:
     specs: List of all specifications
     tags: a list of dicts with the same length as specs, where each dict
           contains the parameter values that were set for that specification.

    .. deprecated::
        Write the runs as a plan (``grid(...)``, patches combined with ``+``).
    """
    warn_grid_deprecated("generate_grid()")
    # 1. Discover inline grid parameters
    grid_params = discover_grid_params(spec)

    # 2. Extract config_dicts and merge remaining explicit grid_search block
    raw_config_dicts = None
    explicit_keys: set[str] = set()
    if hasattr(spec, "grid_search") and spec.grid_search:
        explicit_grid = dict(spec.grid_search)
        raw_config_dicts = explicit_grid.pop("config_dicts", None)
        explicit_keys = set(explicit_grid.keys())
        for path, gp in explicit_grid.items():
            if isinstance(gp, GenericParams):
                grid_params[path] = gp
            else:
                grid_params[path] = GenericParams.from_any(gp)

    converted_config_dicts = None
    if raw_config_dicts is not None:
        converted_config_dicts = _validate_and_convert_config_dicts(
            spec, raw_config_dicts, grid_params, explicit_keys
        )
        # Remove config_dicts keys from grid_params since their values are provided by config_dicts
        for item in converted_config_dicts:
            for key in item.keys():
                grid_params.pop(key, None)

    # If no grid parameters and no config_dicts found, just return the original specification.
    if not grid_params and not converted_config_dicts:
        logger.info("no params to grid search, returning the specification as is")
        new_spec = copy.deepcopy(spec)
        finalize_config(new_spec)
        return [new_spec], [{}]

    param_paths = list(grid_params.keys())
    value_options = []
    for path in param_paths:
        target_type = get_nested_attr_type(spec, path)
        converter = _get_type_converter(target_type)

        gp_from_framework = (
            grid_params[path]
            if isinstance(grid_params[path], GenericParams)
            else GenericParams.from_any(grid_params[path])
        )
        raw_values = gp_from_framework.as_list()
        converted_values = [converter(v) for v in raw_values]
        value_options.append(
            _without_duplicates(
                converted_values, raw_values, f"parameter '{path}' in grid search"
            )
        )

    # Generate combinations
    grid_combinations = list(product(*value_options)) if value_options else [()]
    dict_combinations = converted_config_dicts if converted_config_dicts else [{}]

    # Determine which config_dicts keys vary across items (only tag varying keys)
    # (a key missing from an entry stands for the base value)
    varying_dict_keys = set()
    if converted_config_dicts and len(converted_config_dicts) > 1:
        all_keys = set().union(*(d.keys() for d in converted_config_dicts))
        for key in all_keys:
            base_value = get_nested_value(spec, key)
            values = [d.get(key, base_value) for d in converted_config_dicts]
            if any(v != values[0] for v in values[1:]):
                varying_dict_keys.add(key)

    output_specs = []
    tags = []
    base_spec = copy.deepcopy(spec)
    # Clear grid_search to make generated specifications clean
    if hasattr(base_spec, "grid_search"):
        base_spec.grid_search = {}

    logger.info("Building grid search specifications")
    for param_combo, cfg_dict in product(grid_combinations, dict_combinations):
        spec_tags = {}
        new_spec = copy.deepcopy(base_spec)

        for i, (path, value) in enumerate(zip(param_paths, param_combo)):
            if len(value_options[i]) > 1:
                spec_tags[path] = value
            set_nested_attr(new_spec, path, value)

        for path, value in cfg_dict.items():
            if path in varying_dict_keys:
                spec_tags[path] = value
            set_nested_attr(new_spec, path, value)
        for path in sorted(varying_dict_keys - cfg_dict.keys()):
            # Not set by this entry: tagged with the base value
            spec_tags[path] = get_nested_value(new_spec, path)

        # Convert any remaining single-value GenericParams to scalars
        finalize_config(new_spec)

        output_specs.append(new_spec)
        tags.append(spec_tags)

    return output_specs, tags
