"""Experimental plans: composable patches of a specification

See the documentation (Experiments > Patches and plans).

.. warning::
    This feature is in **alpha**. The API may change in future releases.
"""

from .builders import arange, geometric, geomspace, grid, linspace
from .definition import ExperimentDefinition
from .patch import Recorder, named, nested, patch
from .paths import (
    FieldPath,
    Group,
    InvalidValue,
    UnknownField,
    UnresolvedField,
    fields,
    group,
)
from .plan import Patch, PlanConflict, PlanExpr
from .resolve import PlanError, ResolvedPatch, resolve
from .scope import Plan, Scope, SpecView, VaryingField
from .tuning import (
    DriverSetting,
    Journal,
    RandomSearch,
    Trial,
    Tuning,
    TuningDriver,
    choice,
    intrange,
    loguniform,
    tunable,
    uniform,
)

__all__ = [
    "DriverSetting",
    "ExperimentDefinition",
    "FieldPath",
    "Group",
    "InvalidValue",
    "Journal",
    "Patch",
    "Plan",
    "PlanConflict",
    "PlanError",
    "PlanExpr",
    "RandomSearch",
    "Recorder",
    "ResolvedPatch",
    "Scope",
    "SpecView",
    "Trial",
    "Tuning",
    "TuningDriver",
    "UnknownField",
    "UnresolvedField",
    "VaryingField",
    "arange",
    "choice",
    "fields",
    "geometric",
    "geomspace",
    "grid",
    "group",
    "intrange",
    "linspace",
    "loguniform",
    "named",
    "nested",
    "patch",
    "resolve",
    "tunable",
    "uniform",
]
