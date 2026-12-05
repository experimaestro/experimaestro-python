"""Plans built from values: ``grid``, ``variants`` and the value helpers"""

import logging
import math
from collections.abc import Iterable
from typing import Any

from .paths import FieldPath, convert, path_names, path_root, path_type
from .plan import Assignment, Patch, Plan, Product, Variants, to_plan

logger = logging.getLogger("xpm.plan")


def grid(path: Any, values: Iterable[Any] | None = None) -> Plan:
    """One patch ``{path: v}`` per value, in order

    ``grid({p.a: [...], p.b: [...]})`` is the product of the grids (the last
    axis varies fastest). A repeated value is dropped with a warning.
    """
    if isinstance(path, dict):
        if values is not None:
            raise TypeError("grid({...}) takes no values argument")
        if not path:
            raise ValueError("grid({}) has no axis")
        plans = [grid(p, v) for p, v in path.items()]
        result = plans[0]
        for plan in plans[1:]:
            result = Product(result, plan, strict=True)
        return result

    if not isinstance(path, FieldPath):
        raise TypeError(f"grid() takes a path (fields(S).x), not {path!r}")
    if values is None:
        raise TypeError("grid() needs the values")
    if isinstance(values, (str, bytes)):
        raise TypeError("grid(): the values are a string, not a list of values")

    raw = list(values)
    if not raw:
        raise ValueError(f"grid({path}): no value")
    converted: list[Any] = []
    for value in raw:
        value = convert(path_type(path), value)
        if value in converted:
            logger.warning("grid(%s): ignoring the duplicate value %r", path, value)
            continue
        converted.append(value)

    names = path_names(path)
    cls = path_root(path)
    return Variants(
        Patch(cls, [Assignment(names, value, tag=True)]) for value in converted
    )


def variants(*entries: Any) -> Plan:
    """The given patches in order

    Entries are patches, dicts or plans (or a single iterable of them); the
    fields each entry assigns are its tags. ``{}`` is the patch it is
    combined with, unchanged.
    """
    if len(entries) == 1 and not isinstance(entries[0], (dict, Plan)):
        entries = tuple(entries[0])
    plans: list[Plan] = []
    for entry in entries:
        plan = to_plan(entry)
        plans.append(plan.as_variant() if isinstance(plan, Patch) else plan)
    return Variants(plans)


# --- Value helpers


DIGITS = 15
"""Default number of significant digits of the computed values"""


def _round(value: float, digits: int | None) -> float:
    """Rounds to significant digits (None: no rounding)

    The default removes the floating point noise of computed values
    (``0.1 + 0.2`` gives ``0.3``).
    """
    if digits is None:
        return value
    return float(f"{value:.{digits}g}")


def arange(
    start: float, stop: float, step: float, *, digits: int | None = DIGITS
) -> list[float]:
    """Floats from start to stop (excluded), by step

    Values are rounded to ``digits`` significant digits (None: no rounding).
    """
    if step == 0:
        raise ValueError("arange(): step is 0")
    n = math.ceil((stop - start) / step - 1e-9)
    return [_round(start + i * step, digits) for i in range(max(n, 0))]


def linspace(
    start: float, stop: float, n: int, *, digits: int | None = DIGITS
) -> list[float]:
    """``n`` evenly spaced values, stop included

    Values are rounded to ``digits`` significant digits (None: no rounding).
    """
    if n < 1:
        raise ValueError("linspace(): n must be at least 1")
    if n == 1:
        return [start]
    step = (stop - start) / (n - 1)
    return [_round(start + i * step, digits) for i in range(n - 1)] + [stop]


def geometric(start: float, n: int, factor: float) -> list[float]:
    """``start * factor**i`` for ``i < n``

    As YAML's ``range_mult``, with no rounding (so that the values, and the
    identifiers computed from them, are the same).
    """
    return [start * (factor**i) for i in range(int(n))]


def geomspace(
    start: float, stop: float, n: int, *, digits: int | None = DIGITS
) -> list[float]:
    """``n`` values evenly spaced on a log scale, stop included

    Values are rounded to ``digits`` significant digits (None: no rounding).
    """
    if start <= 0 or stop <= 0:
        raise ValueError("geomspace(): start and stop must be positive")
    if n < 1:
        raise ValueError("geomspace(): n must be at least 1")
    if n == 1:
        return [start]
    ratio = (stop / start) ** (1 / (n - 1))
    return (
        [start] + [_round(start * ratio**i, digits) for i in range(1, n - 1)] + [stop]
    )
