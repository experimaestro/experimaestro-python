# flake8: noqa: T201
"""``experimaestro plan``: what ``run`` would run, without running it

The experiment is given as to ``run`` (a plan module or file, or a YAML file,
with ``-c``, ``--patch``, …); see
:func:`experimaestro.experiments.cli.target_options`.
"""

import json

import click
from rich_click import RichGroup

from experimaestro.experiments.cli import load_target, merge_yaml, target_options

from . import RunCommand, root_config
from .project import dry_run_option, forwarded_args, remote_options
from .remote import RAW_ARGS


@click.group(cls=RichGroup)
def plan():
    """Show what run would run: the patches of a plan and their values"""


def _on_project(remote: str | None, sync: str | None, dry_run: bool):
    """Runs the command in the project folder of a remote host, if one is given"""
    cfg = root_config()
    cfg.set_project(remote, sync, dry_run=dry_run)
    if (project := cfg.project) is None:
        return
    ctx = click.get_current_context()
    assert ctx.info_name is not None
    args = [
        *cfg.root_args,
        "plan",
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
    given (MODULE:NAME), prints them instead: their name, id and title.
    """
    from experimaestro.experiments.plan.runner import (
        SeveralDefinitions,
        format_definitions,
        format_patches,
        resolve_plan,
    )

    _on_project(remote, sync, dry_run)
    try:
        loaded = load_target(**target)
    except SeveralDefinitions as e:
        print(format_definitions(e.definitions))
        return
    if loaded.definition is None:
        print("default")
        return
    resolved = resolve_plan(loaded, list(target["extra_conf"]), target["patch_ids"])
    print(format_patches(resolved.plan, resolved.expression))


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
        print(json.dumps(configuration))
        return
    loaded = load_target(**target)
    resolved = resolve_plan(loaded, list(target["extra_conf"]), target["patch_ids"])
    print(show_plan(loaded, resolved))
