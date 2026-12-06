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

__all__ = [
    "ExperimentDefinition",
    "FieldPath",
    "Group",
    "InvalidValue",
    "Patch",
    "Plan",
    "PlanConflict",
    "PlanExpr",
    "PlanError",
    "Recorder",
    "ResolvedPatch",
    "Scope",
    "SpecView",
    "UnknownField",
    "UnresolvedField",
    "VaryingField",
    "arange",
    "fields",
    "geometric",
    "geomspace",
    "grid",
    "group",
    "linspace",
    "named",
    "nested",
    "patch",
    "resolve",
]
