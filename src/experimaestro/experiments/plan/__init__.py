"""Experimental plans: composable patches of a specification

See the documentation (Experiments > Patches and plans).
"""

from .builders import arange, geometric, geomspace, grid, linspace
from .definition import ExperimentDef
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
from .plan import Patch, Plan, PlanConflict
from .resolve import PlanError, ResolvedPatch, resolve
from .scope import ResolvedPlan, Scope, SpecView, VaryingField

__all__ = [
    "ExperimentDef",
    "FieldPath",
    "Group",
    "InvalidValue",
    "Patch",
    "Plan",
    "PlanConflict",
    "PlanError",
    "Recorder",
    "ResolvedPatch",
    "ResolvedPlan",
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
