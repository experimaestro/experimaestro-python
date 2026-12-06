"""Refactoring commands for experimaestro codebase patterns"""

import ast
import logging
import sys
from pathlib import Path
from collections.abc import Iterator

import click
from rich_click import RichGroup
from termcolor import cprint


class DefaultValueFinder(ast.NodeVisitor):
    """AST visitor to find class definitions with Param/Meta annotations"""

    def __init__(self, source_lines: list[str]):
        self.source_lines = source_lines
        self.findings: list[dict] = []
        self.current_class: str | None = None

    def visit_ClassDef(self, node: ast.ClassDef):
        old_class = self.current_class
        self.current_class = node.name

        # Check if this class might be a Config/Task (has annotations)
        for item in node.body:
            if isinstance(item, ast.AnnAssign):
                self._check_annotation(item, node)

        self.generic_visit(node)
        self.current_class = old_class

    def _check_annotation(self, node: ast.AnnAssign, _class_node: ast.ClassDef):
        """Check if an annotated assignment uses Param/Meta with bare default"""
        if not isinstance(node.target, ast.Name):
            return

        param_name = node.target.id

        # Check if annotation is Param[...] or Meta[...]
        annotation = node.annotation
        is_param_type = False

        if isinstance(annotation, ast.Subscript):
            if isinstance(annotation.value, ast.Name):
                if annotation.value.id in ("Param", "Meta"):
                    is_param_type = True

        if not is_param_type:
            return

        # Check if there's a default value
        if node.value is None:
            return

        # Check if the default is already wrapped in field()
        if isinstance(node.value, ast.Call):
            if isinstance(node.value.func, ast.Name):
                if node.value.func.id == "field":
                    return  # Already using field()

        # Found a bare default value
        self.findings.append(
            {
                "class_name": self.current_class,
                "param_name": param_name,
                "line": node.lineno,
                "col_offset": node.col_offset,
                "end_line": node.end_lineno,
                "end_col_offset": node.end_col_offset,
                "value_line": node.value.lineno,
                "value_col": node.value.col_offset,
                "value_end_line": node.value.end_lineno,
                "value_end_col": node.value.end_col_offset,
            }
        )


def find_bare_defaults(file_path: Path) -> list[dict]:
    """Find all bare default values in a Python file"""
    try:
        source = file_path.read_text()
        tree = ast.parse(source)
    except (SyntaxError, UnicodeDecodeError):
        return []

    source_lines = source.splitlines()
    finder = DefaultValueFinder(source_lines)
    finder.visit(tree)
    return finder.findings


def add_field_import(source: str) -> str:
    """Imports ``field`` from experimaestro in ``source`` if it is not already

    ``field`` is added to the first ``from experimaestro import ...`` statement
    (on one line or between parentheses), or imported on a new line after the
    last top-level import.
    """
    tree = ast.parse(source)
    experimaestro_imports = [
        node
        for node in tree.body
        if isinstance(node, ast.ImportFrom)
        and node.module in ("experimaestro", "experimaestro.core.arguments")
        and node.level == 0
    ]
    for node in experimaestro_imports:
        if any(alias.name == "field" and alias.asname is None for alias in node.names):
            return source

    lines = source.splitlines(keepends=True)
    for node in experimaestro_imports:
        if node.module != "experimaestro" or any(a.name == "*" for a in node.names):
            continue
        # Insert before the first imported name (works with parentheses)
        first = node.names[0]
        line = lines[first.lineno - 1]
        lines[first.lineno - 1] = (
            line[: first.col_offset] + "field, " + line[first.col_offset :]
        )
        return "".join(lines)

    imports = [
        node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    position = (imports[-1].end_lineno or 0) if imports else 0
    lines.insert(position, "from experimaestro import field\n")
    return "".join(lines)


def refactor_file(file_path: Path, perform: bool) -> int:
    """Refactor a single file, returns number of changes made/found"""
    findings = find_bare_defaults(file_path)
    if not findings:
        return 0

    source = file_path.read_text()
    source_lines = source.splitlines(keepends=True)

    # Sort findings by line number in reverse order (to not mess up offsets)
    findings.sort(key=lambda f: (f["line"], f["col_offset"]), reverse=True)

    changes_made = 0
    for finding in findings:
        class_name = finding["class_name"]
        param_name = finding["param_name"]
        line_num = finding["line"]

        # Get the line content
        line_idx = line_num - 1
        if line_idx >= len(source_lines):
            continue

        line = source_lines[line_idx]

        # Try to find and replace the pattern on this line
        # Pattern: `param_name: Param[...] = value` -> `param_name: Param[...] = field(ignore_default=value)`
        # We need to be careful with multi-line values

        # Simple case: value is on the same line
        if finding["value_line"] == finding["value_end_line"] == line_num:
            # Extract the value part
            value_start = finding["value_col"]
            value_end = finding["value_end_col"]

            # Get the original value string
            original_value = line[value_start:value_end]

            # Create the replacement
            new_value = f"field(default={original_value}, ignore_default=True)"

            # Replace in the line
            new_line = line[:value_start] + new_value + line[value_end:]
            source_lines[line_idx] = new_line

            if perform:
                cprint(
                    f"  {file_path}:{line_num}: {class_name}.{param_name} = {original_value} "
                    f"-> field(default={original_value}, ignore_default=True)",
                    "green",
                )
            else:
                cprint(
                    f"  {file_path}:{line_num}: {class_name}.{param_name} = {original_value} "
                    f"-> field(default={original_value}, ignore_default=True)",
                    "yellow",
                )

            changes_made += 1
        else:
            # Multi-line value - more complex handling needed
            # For now, just report it
            cprint(
                f"  {file_path}:{line_num}: {class_name}.{param_name} has multi-line default (manual fix required)",
                "red",
            )
            changes_made += 1

    if perform and changes_made > 0:
        file_path.write_text(add_field_import("".join(source_lines)))

    return changes_made


def find_python_files(path: Path) -> Iterator[Path]:
    """Find all Python files in a directory"""
    if path.is_file():
        if path.suffix == ".py":
            yield path
    else:
        for py_file in path.rglob("*.py"):
            # Skip common directories
            parts = py_file.parts
            if any(
                p in parts
                for p in ("__pycache__", ".git", ".venv", "venv", "node_modules")
            ):
                continue
            yield py_file


@click.group(cls=RichGroup)
def refactor():
    """Refactor codebase patterns"""
    pass


@refactor.command(name="default-values")
@click.option(
    "--perform",
    is_flag=True,
    help="Perform the refactoring (default is dry-run)",
)
@click.argument("path", type=click.Path(exists=True, path_type=Path), default=".")
def default_values(path: Path, perform: bool):
    """Fix ambiguous default values in configuration files.

    Converts `x: Param[int] = 23` to `x: Param[int] = field(default=23, ignore_default=True)`
    to make the behavior explicit.

    By default runs in dry-run mode. Use --perform to apply changes.
    """
    if not perform:
        cprint("DRY RUN MODE: No changes will be written", "yellow")
        cprint("Use --perform to apply changes\n", "yellow")

    total_changes = 0
    files_with_changes = 0

    for py_file in find_python_files(path):
        changes = refactor_file(py_file, perform)
        if changes > 0:
            total_changes += changes
            files_with_changes += 1

    if total_changes == 0:
        cprint("\nNo bare default values found.", "green")
    else:
        action = "Fixed" if perform else "Found"
        cprint(
            f"\n{action} {total_changes} bare default value(s) in {files_with_changes} file(s).",
            "green" if perform else "yellow",
        )
        if not perform:
            cprint("Run with --perform to apply changes.", "yellow")

    sys.exit(0 if perform or total_changes == 0 else 1)


def _remove_yaml(
    converter, paths: tuple[Path, ...], failures: list[Path], perform: bool, force: bool
) -> int:
    """Removes the converted YAML files; returns the number of those kept
    because git could not restore them"""
    from experimaestro.experiments.plan.from_yaml import (
        _relative,
        not_in_git,
        removable,
    )

    click.echo()
    kept = 0
    # Checked first: removing files does not change the answers
    files = [(path, not_in_git(path)) for path in removable(converter, paths, failures)]
    for path, reason in files:
        if reason is not None and not force:
            kept += 1
            cprint(f"{_relative(path)}: kept, {reason} (see --force-remove)", "red")
        elif perform:
            path.unlink()
            cprint(f"{_relative(path)}: removed", "green")
        else:
            cprint(f"{_relative(path)}: would be removed", "yellow")
    if not files:
        cprint("No YAML file to remove.", "yellow")
    return kept


@refactor.command(name="yaml-to-plan")
@click.option(
    "--perform",
    is_flag=True,
    help="Write the Python files (default is dry-run)",
)
@click.option(
    "--output",
    type=click.Path(file_okay=False, path_type=Path),
    help="Folder of the Python files (default: next to the YAML files)",
)
@click.option(
    "--force", is_flag=True, help="Replace the Python files of a previous conversion"
)
@click.option(
    "--remove-yaml",
    is_flag=True,
    help="Remove the converted YAML files (with --perform), if they are committed"
    " in git",
)
@click.option(
    "--force-remove",
    is_flag=True,
    help="With --remove-yaml: remove them even if they are not committed in git"
    " (they cannot be restored)",
)
@click.argument(
    "paths", nargs=-1, required=True, type=click.Path(exists=True, path_type=Path)
)
def yaml_to_plan(
    paths: tuple[Path, ...],
    perform: bool,
    output: Path | None,
    force: bool,
    remove_yaml: bool,
    force_remove: bool,
):
    """Convert YAML experiment files into Python experiments.

    PATHS are YAML files, or folders (all their YAML files are converted). The
    files they import are converted too.

    Run it from the folder experiments are run from (usually the root of the
    project): the modules of the experiments are imported, but nothing is run.
    By default runs in dry-run mode. Use --perform to write the files, and check
    that they give the same specifications as the YAML files.

    With --remove-yaml, the YAML files of PATHS are removed once converted and
    checked, unless another YAML file still imports them.
    """
    from experimaestro.experiments.plan.from_yaml import Converter, _relative, verify

    if force_remove and not remove_yaml:
        raise click.UsageError("--force-remove is only valid with --remove-yaml")

    # Only what the command reports
    for name in ("experimaestro.experiments.grid", "xpm.experiments.cli"):
        logging.getLogger(name).setLevel(logging.ERROR)

    converter = Converter(output)
    result = converter.convert(paths)

    for path, reason in result.skipped.items():
        cprint(f"{_relative(path)}: skipped ({reason})", "grey")
    for path, reason in result.errors.items():
        cprint(f"{_relative(path)}: NOT CONVERTED, {reason}", "red")

    existing = set() if force else {p for p in result.modules if p.exists()}
    if perform:
        for path, code in result.modules.items():
            if path in existing:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(code)
    failures = verify(result) if perform else {}
    for path, code in result.modules.items():
        kind = "experiment" if path in result.experiments else "shared values"
        if path in existing:
            kind += ", already converted"
        if path in failures:
            cprint(f"{_relative(path)}: CHECK FAILED, {failures[path]}", "red")
        else:
            cprint(f"{_relative(path)} ({kind})", "green" if perform else "yellow")
    if not perform and len(result.modules) == 1:
        click.echo("\n" + next(iter(result.modules.values())))

    if result.notes:
        cprint("\nTo check:", "yellow")
        for note in result.notes:
            cprint(f"- {note}", "yellow")

    kept = 0
    if remove_yaml:
        kept = _remove_yaml(converter, paths, list(failures), perform, force_remove)

    count = len(result.experiments)
    if perform:
        cprint(
            f"\n{count - len(failures)} experiment(s) converted and checked,"
            f" {len(failures)} with differences, {len(result.errors)} not converted.",
            "red" if failures or result.errors else "green",
        )
    else:
        cprint(
            f"\nDRY RUN: {count} experiment(s) can be converted,"
            f" {len(result.errors)} cannot. Run with --perform to write the files.",
            "yellow",
        )
    sys.exit(1 if failures or result.errors or kept else 0)
