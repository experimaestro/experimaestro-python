# flake8: noqa: T201
"""``experimaestro plan``: what ``run`` would run, without running it

The experiment is given as to ``run`` (a plan module or file, or a YAML file,
with ``-c``, ``--patch``, …); see
:func:`experimaestro.experiments.cli.target_options`.
"""

import json
import os
import sys

import click
from rich_click import RichGroup

from experimaestro.experiments.cli import load_target, merge_yaml, target_options

from . import RunCommand, root_config
from .project import dry_run_option, forwarded_args, remote_options
from .remote import RAW_ARGS


#: Key of the --color/--no-color choice in the click context metadata
COLOR = "experimaestro.plan.color"


@click.group(cls=RichGroup)
@click.option(
    "--color/--no-color",
    default=None,
    help="Colour the output (default: when it is a terminal and NO_COLOR is not set)",
)
@click.pass_context
def plan(ctx: click.Context, color: bool | None):
    """Show what run would run: the patches of a plan and their values"""
    ctx.meta[COLOR] = color


def _color_option() -> bool | None:
    return click.get_current_context().meta.get(COLOR)


def use_color() -> bool:
    """True if the output is coloured (see the --color option)"""
    if (color := _color_option()) is not None:
        return color
    return sys.stdout.isatty() and "NO_COLOR" not in os.environ


def emit(text, *, syntax: str | None = None):
    """Prints a rich text (or a string, highlighted as ``syntax``)

    Without colour, prints the plain text, unchanged.
    """
    from rich.console import Console
    from rich.syntax import Syntax

    if not use_color():
        print(text if isinstance(text, str) else text.plain)
        return
    if syntax is not None:
        text = Syntax(
            text, syntax, theme="ansi_dark", background_color="default"
        ).highlight(text)
        text.rstrip()
    Console(force_terminal=True, highlight=False, soft_wrap=True).print(text)


def _on_project(remote: str | None, sync: str | None, dry_run: bool):
    """Runs the command in the project folder of a remote host, if one is given"""
    cfg = root_config()
    cfg.set_project(remote, sync, dry_run=dry_run)
    if (project := cfg.project) is None:
        return
    ctx = click.get_current_context()
    assert ctx.info_name is not None
    # Given only when explicit (an older experimaestro does not know it)
    color = _color_option()
    args = [
        *cfg.root_args,
        "plan",
        *([] if color is None else ["--color" if color else "--no-color"]),
        ctx.info_name,
        *forwarded_args(ctx.meta[RAW_ARGS]),
    ]
    ctx.exit(project.run_attached(args))


def plan_command(callback) -> click.Command:
    """A ``plan`` subcommand: the experiment, and the remote project options"""
    command: click.Command = RunCommand(
        name=callback.__name__.removeprefix("plan_"),
        callback=callback,
        help=callback.__doc__,
    )
    command = target_options(command)
    command = remote_options(dry_run_option(command))
    plan.add_command(command)
    return command


@plan_command
def plan_list(remote, sync, dry_run, **target):
    """Print the ids of the patches of the plan

    The plan's expression comes first, as a comment; the ids are those of
    --patch. A YAML file of a single configuration has one
    patch, "default". When a module defines several experiments and none is
    given (MODULE:NAME), prints them instead, as a tree (their parents): their
    name, id, title and tags.
    """
    from experimaestro.experiments.plan.catalog import Catalog, format_tree
    from experimaestro.experiments.plan.runner import (
        SeveralDefinitions,
        resolve_plan,
        styled_patches,
    )

    _on_project(remote, sync, dry_run)
    try:
        loaded = load_target(**target)
    except SeveralDefinitions as e:
        catalog = Catalog()
        emit(format_tree(catalog, catalog.add_module(e.module)))
        return
    if loaded.definition is None:
        emit("default")
        return
    resolved = resolve_plan(loaded, list(target["extra_conf"]), target["patch_ids"])
    emit(styled_patches(resolved.plan, resolved.expression))


@plan_command
def plan_show(remote, sync, dry_run, **target):
    """Print the values of the experiment

    A plan: its expression (as a comment), the shared fields, then each patch;
    with a single patch (e.g. --patch ID), a YAML file running it alone. A YAML
    file: its merged configuration (with --pre-yaml, --post-yaml and -c), as
    JSON.
    """
    from experimaestro.experiments.plan.runner import (
        plan_target,
        resolve_plan,
        show_plan,
    )

    _on_project(remote, sync, dry_run)
    if plan_target(target["yaml_file"]) is None:
        configuration, _ = merge_yaml(
            target["yaml_file"],
            target["pre_yaml"],
            target["post_yaml"],
            target["extra_conf"],
        )
        emit(json.dumps(configuration), syntax="json")
        return
    loaded = load_target(**target)
    resolved = resolve_plan(loaded, list(target["extra_conf"]), target["patch_ids"])
    emit(show_plan(loaded, resolved), syntax="yaml")


@plan.command(name="search", cls=RunCommand)
@click.argument("terms", nargs=-1)
@click.option(
    "--in",
    "-i",
    "roots",
    multiple=True,
    metavar="ROOT",
    help="Where to search: a folder, a Python file, a module or a package"
    " (several allowed; default: the current folder)",
)
@click.option("--flat", is_flag=True, help="Only the MODULE:NAME, one per line")
@click.option("--json", "as_json", is_flag=True, help="The definitions, as JSON")
@remote_options
@dry_run_option
def plan_search(terms, roots, flat, as_json, remote, sync, dry_run):
    """Find experiment definitions

    TERMS are all matched (case ignored): a word (in the MODULE:NAME, id,
    path, title, description or tags), tag:T (a tag T, or k=...), tag:k=v,
    under:a/b (the definitions under a/b in the hierarchy given by their
    parents, a/b included). Prints the definitions found as a tree, with
    their ancestors, each one as MODULE:NAME (what run and plan take), id,
    title and tags. In a folder or a package, only the files containing
    "ExperimentDefinition" are imported; the files that fail to import are
    reported, and skipped.
    """
    from experimaestro.experiments.plan import catalog as catalogs

    _on_project(remote, sync, dry_run)
    if flat and as_json:
        raise click.UsageError("--flat and --json are exclusive")
    query = catalogs.parse_query(terms)
    catalog = catalogs.Catalog()
    entries: dict[int, catalogs.Entry] = {}
    for root in roots or ["."]:
        for entry in catalogs.collect(catalog, root):
            entries.setdefault(id(entry), entry)
    for where, error in catalog.errors:
        click.secho(f"warning: {where}: {error}", fg="yellow", err=True)

    found = catalogs.search(catalog, entries.values(), query)
    if as_json:
        print(json.dumps([catalogs.as_json(catalog, e) for e in found], indent=2))
    elif flat:
        for entry in found:
            print(entry.reference)
    elif found:
        emit(catalogs.format_tree(catalog, found, label=lambda e: e.reference))
    else:
        click.echo("No definition found", err=True)
