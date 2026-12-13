"""Resolution of a plan: specifications, tags and ids of its patches"""

import logging
import re
from collections.abc import Iterable
from typing import Any

import attr

from experimaestro.experiments.specification import MISSING

from .paths import default_instance, get_value, leaf_paths, set_value
from .plan import Assignment, Item, PlanExpr, _below, overlaps, to_plan

logger = logging.getLogger("xpm.plan")


class PlanError(ValueError):
    """The plan cannot be resolved (invalid patches, duplicate ids, ...)"""


@attr.define
class ResolvedPatch:
    """A patch of a resolved plan"""

    #: The patch's id: its name, otherwise ``k=v,...`` of its tags
    id: str
    #: Tags (short name → value)
    tags: dict[str, Any]
    #: The resolved specification
    spec: Any
    #: The assignments, in order (dotted path, value)
    assignments: list[tuple[str, Any]]
    #: Full path of each tag (short name → dotted path)
    tag_paths: dict[str, str]
    #: A patch with tuned fields: its trials are proposed during the run
    open: "OpenPatch | None" = None

    def __repr__(self):
        return f"ResolvedPatch({self.id})"


@attr.define
class OpenPatch:
    """What a patch with tuned fields needs to build its trials"""

    cls: type
    item: Item
    #: The tuned fields (TunedField)
    fields: tuple[Any, ...]
    #: Tag name of each tuned field (dotted path → short name)
    names: dict[str, str]
    #: The specification without the tuned values
    base_spec: Any

    def trial(self, n: int, values: dict[str, Any]) -> ResolvedPatch:
        """The patch of trial n (values: dotted path → value)"""
        assignments = list(self.item.assignments)
        by_position = sorted(self.fields, key=lambda f: f.position, reverse=True)
        for f in by_position:
            assignments.insert(
                f.position, Assignment(f.names, values[f.path], tag=True)
            )
        spec = default_instance(self.cls)
        for a in assignments:
            set_value(spec, self.cls, a.names, a.value)
        errors = _validate(spec, self.cls)
        if errors:
            raise PlanError(f"trial {n}: invalid values:\n- " + "\n- ".join(errors))
        base = self.base_patch
        tags = dict(base.tags)
        paths = dict(base.tag_paths)
        for f in self.fields:
            name = self.names[f.path]
            tags[name] = values[f.path]
            paths[name] = f.path
        prefix = "" if base.id == "default" else f"{base.id},"
        return ResolvedPatch(
            id=f"{prefix}trial-{n}",
            tags=tags,
            spec=spec,
            assignments=[(a.path, a.value) for a in assignments],
            tag_paths=paths,
        )

    #: The resolved patch (set at resolution)
    base_patch: Any = None


def _validate(spec: Any, cls: type, where: str = "") -> list[str]:
    """The required fields left unset (MISSING), and attrs validators"""
    errors = []
    if attr.has(type(spec)):
        try:
            attr.validate(spec)
        except Exception as e:
            errors.append(f"{where or 'specification'}: {e}")
        for f in attr.fields(type(spec)):
            value = getattr(spec, f.name)
            path = f"{where}.{f.name}" if where else f.name
            if value is MISSING:
                errors.append(f"{path} is required")
            elif attr.has(type(value)):
                errors.extend(_validate(value, type(value), path))
    validate = getattr(spec, "__validate__", None)
    if callable(validate) and not where:
        try:
            validate()
        except Exception as e:
            errors.append(str(e))
    return errors


def _format_value(value: Any) -> str:
    text = str(value.value if hasattr(value, "value") and _is_enum(value) else value)
    if re.search(r"[,=/\s]", text) or text == "":
        return '"' + text.replace('"', '\\"') + '"'
    return text


def _is_enum(value: Any) -> bool:
    from enum import Enum

    return isinstance(value, Enum)


def _short_names(paths: Iterable[tuple[str, ...]]) -> dict[tuple[str, ...], str]:
    """The shortest path suffix unique among the paths"""
    paths = list(dict.fromkeys(paths))
    result = {}
    for path in paths:
        for n in range(1, len(path) + 1):
            suffix = path[-n:]
            if not any(o != path and o[-n:] == suffix for o in paths):
                result[path] = ".".join(suffix)
                break
        else:
            result[path] = ".".join(path)
    return result


def _item_tags(
    item: Item, defaults: Any
) -> dict[tuple[str, ...], tuple[str | None, bool]]:
    """Tag paths of an item → (label, named)"""
    tags: dict[tuple[str, ...], tuple[str | None, bool]] = {}
    for a in item.assignments:
        if a.tag:
            tags.pop(a.names, None)
            tags[a.names] = (None, a.named)
    for mark in item.marks:
        if mark.untag:
            for path in list(tags):
                if _below(path, mark.names):
                    del tags[path]
            continue
        for path in leaf_paths(item.cls, mark.names):
            if get_value(item.spec, path) != get_value(defaults, path):
                tags[path] = (mark.label, False)
    for mark in item.marks:
        if mark.untag:
            for path in list(tags):
                if _below(path, mark.names):
                    del tags[path]
    return tags


def resolve(
    plan: Any, cls: type, initial: Iterable[Assignment] = ()
) -> list[ResolvedPatch]:
    """Resolves a plan against the defaults of a specification class

    ``initial`` are assignments made before the plan (the definition's
    metadata). Raises :class:`PlanError` if a patch is invalid or two
    patches have the same id.
    """
    plan = to_plan(plan)
    if plan.cls is not None and not issubclass(cls, plan.cls):
        raise PlanError(
            f"the plan is for {plan.cls.__qualname__}, not {cls.__qualname__}"
        )
    items = plan.evaluate(Item(cls, tuple(initial)))
    if not items:
        raise PlanError("the plan has no patch")

    # Validation (a tuned field takes an example value)
    errors = []
    for ix, item in enumerate(items):
        for f in item.space:
            for a in item.assignments[f.position :]:
                if overlaps(a.names, f.names):
                    errors.append(
                        f"patch {ix + 1}: {f.path} is tuned, then assigned"
                        f" ({a.path}): the assignment would replace the trials'"
                        " values"
                    )
        for error in _validate(_example_spec(item, cls), cls):
            errors.append(f"patch {ix + 1}: {error}")
    if errors:
        raise PlanError("invalid patches:\n- " + "\n- ".join(errors))

    # Duplicates (the first one is kept)
    kept: list[Item] = []
    for item in items:
        if (
            same := next(
                (k for k in kept if k.spec == item.spec and k.space == item.space),
                None,
            )
        ) is not None:
            logger.warning(
                "Ignoring a patch that repeats another one: %s (same as %s)",
                _describe(item),
                _describe(same),
            )
            continue
        kept.append(item)

    # Tags and ids
    defaults = default_instance(cls)
    item_tags = [_item_tags(item, defaults) for item in kept]
    short = _short_names(
        [path for tags in item_tags for path, (label, _) in tags.items() if not label]
        + [f.names for item in kept for f in item.space]
    )
    result: list[ResolvedPatch] = []
    for item, tags in zip(kept, item_tags):
        values, paths, id_parts = {}, {}, list(item.names)
        for path, (label, named) in tags.items():
            name = label or short[path]
            value = get_value(item.spec, path)
            values[name] = value
            paths[name] = ".".join(path)
            if not named:
                id_parts.append(f"{name}={_format_value(value)}")
        patch = ResolvedPatch(
            id=",".join(id_parts) if id_parts else "default",
            tags=values,
            spec=item.spec,
            assignments=[(a.path, a.value) for a in item.assignments],
            tag_paths=paths,
        )
        if item.space:
            patch.open = OpenPatch(
                cls,
                item,
                item.space,
                {f.path: short[f.names] for f in item.space},
                item.spec,
                patch,
            )
        result.append(patch)

    seen: dict[str, int] = {}
    for ix, patch in enumerate(result):
        if patch.id in seen:
            raise PlanError(
                f"patches {seen[patch.id] + 1} and {ix + 1} have the same id"
                f" {patch.id!r}: name one of them with named()"
            )
        seen[patch.id] = ix
    return result


def _example_spec(item: Item, cls: type) -> Any:
    """The specification, with an example value for each tuned field"""
    if not item.space:
        return item.spec
    spec = default_instance(cls)
    assignments = list(item.assignments)
    for f in sorted(item.space, key=lambda f: f.position, reverse=True):
        assignments.insert(f.position, Assignment(f.names, f.distribution.example()))
    for a in assignments:
        set_value(spec, cls, a.names, a.value)
    return spec


def _describe(item: Item) -> str:
    if item.names:
        return "-".join(item.names)
    tags = [f"{a.path}={a.value!r}" for a in item.assignments if a.tag]
    return ", ".join(tags) or "the defaults"


def resolve_plan(plan: PlanExpr, cls: type, initial: Iterable[Assignment] = ()):
    """The root scope of a resolved plan"""
    from .scope import Plan

    return Plan(cls, resolve(plan, cls, initial))
