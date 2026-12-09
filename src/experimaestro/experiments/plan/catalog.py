"""Finding definitions: their hierarchy, their tags, and ``plan search``

The definitions are found in modules (:func:`collect` walks folders and
packages); a :class:`Catalog` indexes them by identity, so that the parent of
a definition (an object, possibly defined in another module) gives its entry,
hence its name and its path in the hierarchy.
"""

import functools
import os
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from types import ModuleType
from typing import Any

import attr
import click
from rich.text import Text

from .definition import ExperimentDefinition

#: Folders never searched (besides the hidden ones and virtual environments)
SKIP_FOLDERS = {"__pycache__", "node_modules", "site-packages"}
#: Files never imported when searching a folder
SKIP_FILES = {"conftest.py", "setup.py", "__main__.py"}
#: A file is imported when searching a folder only if it contains this text
MARKER = "ExperimentDefinition"


@attr.define(eq=False)
class Entry:
    """A definition of a module"""

    module: str
    #: The variable holding it
    name: str
    #: The definition, with its default id (see :func:`module_definitions`)
    definition: ExperimentDefinition
    #: The module's variable itself (what the children have as parent)
    original: ExperimentDefinition

    @property
    def reference(self) -> str:
        """What ``run`` and ``plan`` take (``module:name``)"""
        return f"{self.module}:{self.name}"


class Catalog:
    """The definitions of some modules, and their hierarchy"""

    def __init__(self):
        #: id(original) → entry, in the order they were found
        self.entries: dict[int, Entry] = {}
        #: The files or modules that could not be imported, and why
        self.errors: list[tuple[str, str]] = []

    def add_module(self, module: ModuleType) -> list[Entry]:
        """Adds the definitions of a module (see :func:`module_definitions`)"""
        from .runner import module_definitions

        variables = vars(module)
        result = []
        for name, definition in module_definitions(module).items():
            original = variables[name]
            entry = self.entries.get(id(original))
            if entry is None:
                entry = Entry(module.__name__, name, definition, original)
                self.entries[id(original)] = entry
            result.append(entry)
        return result

    def entry_of(self, definition: ExperimentDefinition) -> Entry | None:
        """The entry of a definition (its module is added if needed)"""
        if (entry := self.entries.get(id(definition))) is not None:
            return entry
        module = sys.modules.get(definition.origin or "")
        if module is None:
            return None
        try:
            self.add_module(module)
        except click.ClickException:
            return None
        return self.entries.get(id(definition))

    def parent(self, entry: Entry) -> Entry | None:
        parent = entry.original.parent
        return None if parent is None else self.entry_of(parent)

    def path(self, entry: Entry) -> tuple[str, ...]:
        """The names of the ancestors (root first), then the entry's"""
        names = [entry.name]
        for ancestor in entry.original.ancestors:
            found = self.entry_of(ancestor)
            names.append(found.name if found is not None else ancestor.id or "?")
        return tuple(reversed(names))


def check_path(catalog: Catalog, entry: Entry, path: tuple[str, ...]) -> bool:
    """True if ``path`` (``a/b/name``) ends the path of the entry"""
    return catalog.path(entry)[-len(path) :] == path


# --- Collecting the definitions


def _candidate_files(folder: Path) -> Iterable[Path]:
    """The Python files of a folder that may hold definitions"""
    for root, folders, files in os.walk(folder):
        here = Path(root)
        folders[:] = sorted(
            name
            for name in folders
            if not name.startswith(".")
            and name not in SKIP_FOLDERS
            and not (here / name / "pyvenv.cfg").is_file()
        )
        for name in sorted(files):
            if not name.endswith(".py") or name in SKIP_FILES:
                continue
            path = here / name
            try:
                if MARKER in path.read_text(errors="replace"):
                    yield path
            except OSError:
                continue


def _error(e: BaseException) -> str:
    if isinstance(e, click.ClickException):
        return e.format_message()
    return f"{type(e).__name__}: {e}"


def _add(catalog: Catalog, where: str, load: Callable[[], ModuleType]) -> list[Entry]:
    """Imports a module and adds its definitions (errors are recorded)"""
    try:
        return catalog.add_module(load())
    except KeyboardInterrupt:
        raise
    except BaseException as e:
        catalog.errors.append((where, _error(e)))
        return []


def _package_modules(package: ModuleType) -> Iterable[tuple[str, Path]]:
    """The modules of a package that may hold definitions"""
    for folder in getattr(package, "__path__", []):
        folder = Path(folder)
        for path in _candidate_files(folder):
            parts = list(path.relative_to(folder).with_suffix("").parts)
            if parts[-1] == "__init__":
                parts.pop()
            if all(part.isidentifier() for part in parts):
                yield ".".join([package.__name__, *parts]), path


def collect(catalog: Catalog, root: str) -> list[Entry]:
    """The definitions under a folder, a Python file, a module or a package

    In a folder (or a package), only the files containing
    ``ExperimentDefinition`` are imported; the files that cannot be imported
    are recorded in ``catalog.errors``.
    """
    import importlib

    from .runner import _add_cwd_to_path, _import_file

    path = Path(root)
    if path.is_dir():
        result = []
        for file in _candidate_files(path):
            result += _add(catalog, str(file), functools.partial(_import_file, file))
        return result
    if path.suffix == ".py" or path.is_file():
        return _add(catalog, root, lambda: _import_file(path))

    _add_cwd_to_path()
    try:
        module = importlib.import_module(root)
    except KeyboardInterrupt:
        raise
    except BaseException as e:
        catalog.errors.append((root, _error(e)))
        return []
    result = _add(catalog, root, lambda: module)
    for name, _ in _package_modules(module):
        load = functools.partial(importlib.import_module, name)
        result += _add(catalog, name, load)
    return result


# --- Searching


@attr.define
class Query:
    """``plan search`` terms: words, ``tag:T`` (or ``tag:k=v``), ``under:a/b``"""

    words: list[str] = attr.Factory(list)
    tags: list[str] = attr.Factory(list)
    under: list[tuple[str, ...]] = attr.Factory(list)


def parse_query(terms: Iterable[str]) -> Query:
    query = Query()
    for term in terms:
        for part in term.split():
            key, sep, value = part.partition(":")
            match (key, sep):
                case ("tag", ":"):
                    if not value:
                        raise click.UsageError("tag: needs a tag (tag:T or tag:k=v)")
                    query.tags.append(value.lower())
                case ("under", ":"):
                    names = tuple(n for n in value.lower().split("/") if n)
                    if not names:
                        raise click.UsageError("under: needs a path (under:a/b)")
                    query.under.append(names)
                case _:
                    query.words.append(part.lower())
    return query


def _has_tag(tags: Iterable[str], wanted: str) -> bool:
    return any(tag == wanted or tag.partition("=")[0] == wanted for tag in tags)


def matches(catalog: Catalog, entry: Entry, query: Query) -> bool:
    """True if the entry matches all the terms of the query"""
    definition = entry.definition
    tags = [tag.lower() for tag in definition.tags]
    if not all(_has_tag(tags, tag) for tag in query.tags):
        return False
    path = tuple(name.lower() for name in catalog.path(entry))
    if not all(path[: len(names)] == names for names in query.under):
        return False
    text = " ".join(
        [
            entry.reference,
            definition.id or "",
            "/".join(path),
            definition.effective_title,
            definition.effective_description,
            *tags,
        ]
    ).lower()
    return all(word in text for word in query.words)


def search(catalog: Catalog, entries: Iterable[Entry], query: Query) -> list[Entry]:
    return [entry for entry in entries if matches(catalog, entry, query)]


def as_json(catalog: Catalog, entry: Entry) -> dict[str, Any]:
    definition = entry.definition
    parent = catalog.parent(entry)
    return {
        "reference": entry.reference,
        "module": entry.module,
        "name": entry.name,
        "id": definition.id,
        "path": "/".join(catalog.path(entry)),
        "parent": parent.reference if parent is not None else None,
        "abstract": definition.abstract,
        "title": definition.effective_title,
        "description": definition.effective_description,
        "tags": list(definition.tags),
    }


# --- The tree


def _with_ancestors(catalog: Catalog, entries: Iterable[Entry]) -> list[Entry]:
    """The entries and their ancestors (each ancestor before its children)"""
    result: dict[int, Entry] = {}
    for entry in entries:
        chain = [entry]
        while (parent := catalog.parent(chain[-1])) is not None:
            chain.append(parent)
        for item in reversed(chain):
            result.setdefault(id(item), item)
    return list(result.values())


def format_tree(
    catalog: Catalog,
    entries: list[Entry],
    *,
    label: Callable[[Entry], str] = lambda entry: entry.name,
) -> Text:
    """The entries as a tree, one per line: label, id, title, tags

    Their ancestors are shown too (dimmed when not among the entries); the
    tags are those not shown by the parent.
    """
    shown = _with_ancestors(catalog, entries)
    selected = {id(entry) for entry in entries}
    present = {id(entry) for entry in shown}
    children: dict[int | None, list[Entry]] = {}
    for entry in shown:
        parent = catalog.parent(entry)
        key = id(parent) if parent is not None and id(parent) in present else None
        children.setdefault(key, []).append(entry)

    rows: list[tuple[str, Entry]] = []

    def walk(key: int | None, prefix: str):
        items = children.get(key, [])
        for index, entry in enumerate(items):
            last = index == len(items) - 1
            branch = ("└─ " if last else "├─ ") if key is not None else ""
            rows.append((prefix + branch, entry))
            below = ("   " if last else "│  ") if key is not None else ""
            walk(id(entry), prefix + below)

    walk(None, "")
    width = max(len(guide) + len(label(entry)) for guide, entry in rows)
    text = Text()
    for index, (guide, entry) in enumerate(rows):
        if index:
            text.append("\n")
        definition = entry.definition
        name = label(entry)
        text.append(guide, style="dim")
        text.append(name, style="bold" if id(entry) in selected else "dim")
        text.append(" " * (width - len(guide) - len(name)))
        text.append(f"  {definition.id}", style="green")
        if title := definition.effective_title:
            text.append(f"  {title}")
        parent_definition = entry.original.parent
        inherited = (
            set(parent_definition.tags) if parent_definition is not None else set()
        )
        if tags := [tag for tag in definition.tags if tag not in inherited]:
            text.append(f"  [{', '.join(tags)}]", style="cyan")
        if definition.abstract:
            text.append("  (abstract)", style="dim italic")
    return text
