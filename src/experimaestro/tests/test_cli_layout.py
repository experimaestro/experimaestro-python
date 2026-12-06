"""Command line layout: root workspace options and the old command names"""

import re

import pytest
from click.testing import CliRunner

from experimaestro.cli import cli


@pytest.fixture
def workspace(tmp_path):
    workspace = tmp_path / "workspace"
    (workspace / "experiments").mkdir(parents=True)
    (workspace / ".__experimaestro__").touch()
    return workspace


def invoke(*args):
    return CliRunner().invoke(cli, [str(arg) for arg in args])


def listed(name: str, output: str) -> bool:
    """Whether the help ``output`` lists the command ``name`` (in a panel)"""
    return re.search(rf"^\W*{re.escape(name)}\s", output, re.MULTILINE) is not None


def without_usage(output: str) -> list[str]:
    return [line for line in output.splitlines() if "Usage:" not in line]


def test_hidden_aliases_not_in_help():
    result = invoke("--help")
    assert result.exit_code == 0, result.output
    for name in ["run", "monitor", "experiments", "jobs", "workspace", "tools"]:
        assert listed(name, result.output)
    for name in ["run-experiment", "orphans", "rpyc-server", "parameters-difference"]:
        assert name not in result.output
    assert not listed("inspect", result.output)


def test_inspect_shortcut():
    """`inspect` is a (hidden, not deprecated) shortcut for `jobs inspect`"""
    shortcut, command = invoke("inspect", "--help"), invoke("jobs", "inspect", "--help")
    assert shortcut.exit_code == 0, shortcut.output
    assert "Usage: cli inspect " in shortcut.output
    # Same help, but for the usage line
    assert without_usage(shortcut.output) == without_usage(command.output)
    assert "Deprecated" not in shortcut.output
    assert listed("inspect", invoke("jobs", "--help").output)


@pytest.mark.parametrize(
    "alias,command",
    [
        (["dag"], ["experiments", "dag"]),
        (["xp", "list"], ["experiments", "list"]),
        (["ws", "list"], ["workspace", "list"]),
    ],
)
def test_short_names_have_the_same_options(alias, command):
    alias_help = invoke(*alias, "--help")
    command_help = invoke(*command, "--help")
    assert alias_help.exit_code == 0, alias_help.output
    assert command_help.exit_code == 0, command_help.output
    options = lambda text: [line for line in text.splitlines() if "--" in line]  # noqa: E731
    assert options(alias_help.output) == options(command_help.output)


@pytest.mark.parametrize(
    "old",
    [
        ["run-experiment"],
        ["parameters-difference"],
        ["cleanup"],
        ["workspaces"],
        ["orphans"],
        ["ssh-monitor"],
        ["check-documentation"],
        ["experiments", "history"],
        ["experiments", "monitor"],
        ["jobs", "stray"],
    ],
)
def test_old_names_are_removed(old):
    """The old command names were removed in 3.0"""
    result = invoke(*old, "--help")
    assert result.exit_code != 0
    assert "No such command" in result.output


@pytest.mark.parametrize(
    "args",
    [
        ["workspace", "orphans"],
        ["jobs", "list"],
        ["experiments", "list"],
    ],
)
def test_root_workdir(workspace, args):
    result = invoke("--workdir", workspace, *args)
    assert result.exit_code == 0, result.output
    assert "not an experimaestro working directory" not in result.output


def test_group_workdir_still_accepted(workspace):
    """The remote monitor runs `experiments --workdir PATH monitor-server`"""
    result = invoke("experiments", "--workdir", workspace, "list")
    assert result.exit_code == 0, result.output
    result = invoke("experiments", "--workdir", workspace, "monitor-server", "--help")
    assert result.exit_code == 0, result.output


def test_bad_root_workdir(tmp_path):
    result = invoke("--workdir", tmp_path, "workspace", "orphans")
    assert result.exit_code != 0
    assert "not an experimaestro working directory" in result.output


@pytest.mark.parametrize("flags,console", [(["--web"], False), (["--console"], True)])
def test_monitor_ui_flags(workspace, monkeypatch, flags, console):
    import sys

    monitor = sys.modules["experimaestro.cli.monitor"]
    calls = []
    monkeypatch.setattr(
        monitor,
        "_run_monitor_ui",
        lambda provider, workdir, ui, *a, **kw: calls.append(ui),
    )
    result = invoke("--workdir", workspace, "monitor", *flags)
    assert result.exit_code == 0, result.output
    assert calls == [console]


@pytest.mark.parametrize("flags", [[], ["--console", "--web"]])
def test_monitor_requires_one_ui(workspace, flags):
    """There is no default UI: exactly one of --console and --web"""
    result = invoke("--workdir", workspace, "monitor", *flags)
    assert result.exit_code == 2
    assert "Choose one of --console or --web" in result.output
