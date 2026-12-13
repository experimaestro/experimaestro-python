"""Projects on a remote host (``--remote`` and ``--sync``)

The remote host is the local one (see ``test_cli_remote``), and its home is a
temporary directory.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import click
import pytest
import yaml

from experimaestro.cli.project import (
    RemoteProject,
    RunEventReader,
    forwarded_args,
    ignored_patterns,
    output_name,
)
from experimaestro.cli.remote import SSHOptions

from .test_cli_remote import FAKE_SSH

EXPERIMENT = """
import sys
import time
from pathlib import Path
from experimaestro import Param, Task
from experimaestro.experiments import ExperimentHelper, configuration
from experimaestro.experiments.configuration import ConfigurationBase


@configuration
class Configuration(ConfigurationBase):
    mode: str = "ok"


class SyncedTask(Task):
    x: Param[int]

    def execute(self):
        pass


def run(helper: ExperimentHelper, cfg: Configuration):
    print("to stdout")
    print("to stderr", file=sys.stderr)
    if cfg.mode == "fail":
        sys.exit(3)
    while cfg.mode == "wait" and not Path("go").exists():
        time.sleep(0.1)
    SyncedTask.C(x=1).submit()
"""

#: Runs a command in another session: as with SSH, the remote command does not
#: get the signals of the local terminal, only the end of its standard input
SESSION = """
import signal, subprocess, sys
signal.signal(signal.SIGINT, signal.SIG_DFL)
command = ["/bin/sh", *sys.argv[1:]]
sys.exit(subprocess.Popen(command, start_new_session=True).wait())
"""


# --- Unit tests


@pytest.mark.parametrize(
    "args,expected",
    [
        (["--sync", "a", "xp.py", "-c", "x=1"], ["xp.py", "-c", "x=1"]),
        (["xp.py:n", "--remote=a", "--detach", "--dry-run"], ["xp.py:n"]),
        (
            ["--env", "A", "b", "--output-name", "o", "--patch=p", "xp.py"],
            ["--env", "A", "b", "--patch=p", "xp.py"],
        ),
        (["--sync", "a", "xp.py", "--", "--sync", "b"], ["xp.py", "--", "--sync", "b"]),
    ],
)
def test_forwarded_args(args, expected):
    assert forwarded_args(args) == expected


@pytest.mark.parametrize(
    "target,expected",
    [
        ("experiments/training/xps.py:debug", "training-xps-debug"),
        ("./xp.yaml", "xp"),
        ("pkg.module:name", "pkg.module-name"),
    ],
)
def test_output_name(target, expected):
    assert output_name(target).rsplit("-", 2)[0] == expected


def load(tmp_path, monkeypatch, content, name="there") -> RemoteProject:
    (tmp_path / "remote.yaml").write_text(yaml.safe_dump(content))
    monkeypatch.chdir(tmp_path)
    return RemoteProject.load(name)


@pytest.mark.parametrize(
    "content,message",
    [
        ({"other": {}}, "remotes: other"),
        ({"there": {"host": "h"}}, "folder"),
        ({"there": {"folder": "f"}}, "host or workspace"),
        ({"there": {"folder": "f", "host": "h", "hots": "x"}}, "hots"),
        ({"there": {"folder": "~/", "host": "h"}}, "project folder"),
        ({"there": {"folder": "f", "workspace": "unknown"}}, "unknown"),
    ],
)
def test_remote_file_errors(tmp_path, monkeypatch, content, message):
    with pytest.raises(click.UsageError, match=message):
        load(tmp_path, monkeypatch, content)


def test_no_remote_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(click.UsageError, match="No remote.yaml"):
        RemoteProject.load("there")


def test_project_workspace(tmp_path, monkeypatch):
    project = load(
        tmp_path,
        monkeypatch,
        {
            "there": {
                "host": "h",
                "folder": "~/my project",
                "workdir": "/ws",
                "shell_init": "module load uv",
            }
        },
    )
    assert project.workspace(SSHOptions()).command(["jobs", "list"])[-1] == (
        "module load uv; cd 'my project' || exit 1; "
        "uv run experimaestro --workdir /ws jobs list"
    )


def test_ignored_patterns(tmp_path):
    assert ignored_patterns(tmp_path) == []
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    (tmp_path / ".gitignore").write_text("build/\n*.log\n")
    (tmp_path / "build").mkdir()
    for name in ("build/x", "kept", "a[1].log", "b.log"):
        (tmp_path / name).touch()
    assert sorted(ignored_patterns(tmp_path)) == ["/a\\[1].log", "/b.log", "/build/"]


# --- End to end


class Setup:
    def __init__(self, tmp_path: Path):
        self.home = tmp_path / "home"
        self.workdir = tmp_path / "workdir"
        self.project = tmp_path / "project"
        self.folder = self.home / "projects" / "my project"
        for path in (self.home, self.project):
            path.mkdir()

        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        ssh = bin_dir / "ssh"
        session = bin_dir / "session.py"
        session.write_text(SESSION)
        ssh.write_text(
            FAKE_SSH.replace(
                "exec /bin/sh", f"cd '{self.home}'\nexec {sys.executable} '{session}'"
            )
        )
        ssh.chmod(0o755)
        self.env = {
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "PYTHONPATH": str(Path(__file__).parents[2]),
        }

        subprocess.run(["git", "init", "-q", self.project], check=True)
        (self.project / ".gitignore").write_text("*.log\n")
        (self.project / "ignored.log").touch()
        (self.project / "kept.log").touch()
        (self.project / "xp.py").write_text(EXPERIMENT)
        (self.project / "xp.yaml").write_text("id: synced-xp\nfile: xp\n")
        self.configure()

    def configure(self, **sync):
        remote = {
            "host": "localhost",
            "folder": "~/projects/my project",
            "workdir": str(self.workdir),
            "command": f"{sys.executable} -m experimaestro",
            "run_args": ["--workdir", str(self.workdir)],
            "sync": {"include": ["/kept.log"], **sync},
        }
        (self.project / "remote.yaml").write_text(yaml.safe_dump({"there": remote}))

    def popen(self, *args, **kwargs):
        return subprocess.Popen(
            [sys.executable, "-m", "experimaestro", *map(str, args)],
            env=self.env,
            cwd=self.project,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            **kwargs,
        )

    def xpm(self, *args):
        process = self.popen(*args)
        process.out, process.err = process.communicate(timeout=100)
        return process

    def output(self, suffix: str) -> Path:
        (path,) = (self.folder / "run").glob(f"*.{suffix}")
        return path

    def wait(self, condition, timeout=60):
        end = time.time() + timeout
        while not condition():
            assert time.time() < end, "timeout"
            time.sleep(0.1)


@pytest.fixture
def setup(tmp_path):
    if shutil.which("rsync") is None:
        pytest.skip("rsync is not installed")
    return Setup(tmp_path)


def test_sync_run(setup):
    result = setup.xpm("run", "--sync", "there", "xp.yaml")
    assert result.returncode == 0, result.err
    assert "to stdout" in result.out
    assert "to stderr" in result.err
    assert "to stdout" in setup.output("out").read_text()
    assert "to stderr" in setup.output("err").read_text()
    assert setup.output("exit").read_text() == "0\n"
    assert setup.output("out").name.startswith("xp-2")

    names = {path.name for path in setup.folder.iterdir()}
    assert {"xp.py", "kept.log", ".git"} <= names
    assert not {"ignored.log", "remote.yaml"} & names

    # The remote workspace, through the state provider and a remote command
    for args in (
        ["--remote", "there", "experiments", "list"],
        ["--remote", "there", "experiments", "runs", "list", "synced-xp"],
    ):
        result = setup.xpm(*args)
        assert result.returncode == 0, result.err
        assert "synced-xp" in result.out


def test_remote_does_not_sync(setup):
    """--remote uses the remote folder as it is, with every command"""
    result = setup.xpm("run", "--remote", "there", "xp.yaml")
    assert result.returncode != 0
    result = setup.xpm("monitor", "--remote", "there", "--events-viewer")
    assert result.returncode != 0
    assert not setup.folder.exists()


def test_sync_delete(setup):
    args = ("run", "--sync", "there", "--run-mode", "dry_run", "xp.yaml")
    (setup.project / "old").touch()
    assert setup.xpm(*args).returncode == 0
    # Attached: no output files
    assert not (setup.folder / "run").exists()

    (setup.project / "old").unlink()
    (setup.folder / "run").mkdir()
    assert setup.xpm(*args).returncode == 0
    assert (setup.folder / "old").exists()

    setup.configure(delete=True)
    assert setup.xpm(*args).returncode == 0
    assert not (setup.folder / "old").exists()
    assert (setup.folder / "run").exists()


def test_sync_extra(setup):
    """Default exclusions (not ignored by git here), and extra rsync options"""
    (setup.project / ".ruff_cache").mkdir()
    (setup.project / ".ruff_cache" / "x").touch()
    (setup.project / "skipped").touch()
    setup.configure(extra=["-v", "--exclude=/skipped"])
    result = setup.xpm("run", "--sync", "there", "--run-mode", "dry_run", "xp.yaml")
    assert result.returncode == 0, result.err
    # -v: the files are listed, on the standard error
    assert "xp.yaml" in result.err
    assert "xp.yaml" not in result.out
    names = {path.name for path in setup.folder.iterdir()}
    assert "xp.py" in names
    assert not {".ruff_cache", "skipped"} & names


def test_sync_options(setup):
    """Replacing the default rsync options, and the default exclusions"""
    (setup.project / "node_modules").mkdir()
    (setup.project / "node_modules" / "x").touch()
    (setup.folder / "run").mkdir(parents=True)
    setup.configure(options=["-a", "--exclude=kept.*"], delete=True, include=[])
    result = setup.xpm("run", "--sync", "there", "--run-mode", "dry_run", "xp.yaml")
    assert result.returncode == 0, result.err
    names = {path.name for path in setup.folder.iterdir()}
    assert {"xp.py", "ignored.log", "node_modules", "run"} <= names
    assert not {"kept.log", "remote.yaml"} & names


def test_sync_keeps_the_search_journals(setup):
    """The journals of the searches are never copied, nor deleted, whatever the
    options: the remote host keeps those of its runs"""
    local = setup.project / "tuning" / "search-1.xpm-journal.jsonl"
    local.parent.mkdir()
    local.write_text("local\n")
    remote = setup.folder / "tuning" / "search-1.xpm-journal.jsonl"
    remote.parent.mkdir(parents=True)
    remote.write_text("remote\n")
    only_remote = setup.folder / "tuning" / "search-2.xpm-journal.jsonl"
    only_remote.write_text("remote\n")
    lock = setup.folder / "tuning" / "search-2.xpm-journal.jsonl.lock"
    lock.touch()
    setup.configure(options=["-a"], delete=True, include=[])
    result = setup.xpm("run", "--sync", "there", "--run-mode", "dry_run", "xp.yaml")
    assert result.returncode == 0, result.err
    assert remote.read_text() == "remote\n"
    assert only_remote.exists() and lock.exists()


def test_dry_run(setup):
    """--dry-run explains what would be done, and changes nothing"""
    run = ("run", "--sync", "there", "--dry-run", "-c", "mode=fail", "xp.yaml")
    monitor = ("monitor", "--sync", "there", "--dry-run", "--web")
    for args in (run, monitor):
        result = setup.xpm(*args)
        assert result.returncode == 0, result.err
        assert not (setup.home / "projects").exists()

    # The remote folder exists: the changes are listed
    setup.folder.mkdir(parents=True)
    (setup.folder / "old").touch()
    setup.configure(delete=True)
    result = setup.xpm(*run)
    assert result.returncode == 0, result.err
    for text in (
        "copy xp.py\n",
        "delete old\n",
        "experimaestro run --workdir",
        "-c mode=fail xp.yaml\n",
        "run/xp-",
    ):
        assert text in result.out
    assert "copy ignored.log" not in result.out

    result = setup.xpm(*monitor)
    assert result.returncode == 0, result.err
    assert "copy xp.py\n" in result.out
    assert "monitor-server" in result.out

    # Without copy
    result = setup.xpm("run", "--remote", "there", "--dry-run", "xp.yaml")
    assert result.returncode == 0, result.err
    assert "copy" not in result.out.lower()
    assert [path.name for path in setup.folder.iterdir()] == ["old"]


def test_sync_plan(setup):
    """plan runs in the remote folder, in this terminal"""
    result = setup.xpm("plan", "show", "--remote", "there", "--dry-run", "xp.yaml")
    assert result.returncode == 0, result.err
    assert "experimaestro plan show xp.yaml" in result.out

    result = setup.xpm("plan", "show", "--sync", "there", "-c", "a=1", "xp.yaml")
    assert result.returncode == 0, result.err
    shown = json.loads(result.out)
    assert (shown["id"], shown["a"]) == ("synced-xp", "1")
    assert shown["file"] == str(setup.folder / "xp")
    assert (setup.folder / "xp.py").is_file()
    assert not (setup.folder / "run").exists()


def test_run_exit_code(setup):
    result = setup.xpm("run", "--sync", "there", "-c", "mode=fail", "xp.yaml")
    assert result.returncode == 3, result.err
    assert setup.output("exit").read_text() == "3\n"


def test_run_detach(setup):
    result = setup.xpm(
        *("run", "--sync", "there", "--detach", "--output-name", "my run"),
        *("-c", "mode=wait", "xp.yaml"),
    )
    assert result.returncode == 0, result.err
    assert "Started on" in result.err
    assert "The experiment is running" in result.err
    assert "@@xpm" not in result.err
    base = setup.folder / "run"
    setup.wait(lambda: "to stdout" in (base / "my run.out").read_text())
    assert not (base / "my run.exit").exists()
    (setup.folder / "go").touch()
    setup.wait((base / "my run.exit").exists)
    assert (base / "my run.exit").read_text() == "0\n"


def test_run_kill(setup):
    """The process ID is the one of the experiment"""
    setup.xpm("run", "--sync", "there", "--detach", "-c", "mode=wait", "xp.yaml")
    setup.wait(lambda: "to stdout" in setup.output("out").read_text())
    os.kill(int(setup.output("pid").read_text().split()[-1]), signal.SIGTERM)
    setup.wait(lambda: list((setup.folder / "run").glob("*.exit")))
    assert setup.output("exit").read_text() != "0\n"


def test_run_interrupt(setup):
    """Ctrl+C stops following, not the experiment"""
    process = setup.popen(
        *("run", "--sync", "there", "-c", "mode=wait", "xp.yaml"),
        start_new_session=True,
    )
    assert "to stdout" in process.stdout.readline()
    os.killpg(process.pid, signal.SIGINT)
    # The end of the outputs: no process is left following
    _, err = process.communicate(timeout=30)
    assert process.returncode == 130
    assert "Not following the output anymore" in err
    assert "The experiment is running" in err
    assert "PID" in err and ".{out,err}" in err
    assert "@@xpm" not in err

    assert not list((setup.folder / "run").glob("*.exit"))
    (setup.folder / "go").touch()
    setup.wait(lambda: list((setup.folder / "run").glob("*.exit")))
    assert setup.output("exit").read_text() == "0\n"


def wait_locked(process):
    """Reads the standard error of a run until it waits for the lock"""
    lines = []
    for line in process.stderr:
        lines.append(line)
        if "Experiment is locked" in line:
            return
    raise AssertionError("".join(lines))


@pytest.mark.parametrize("detach", [False, True])
def test_run_stop_locked(setup, detach):
    """Ctrl+C stops a run waiting for the experiment lock"""
    first = setup.xpm(
        *("run", "--sync", "there", "--detach", "--output-name", "first"),
        *("-c", "mode=wait", "xp.yaml"),
    )
    assert first.returncode == 0, first.err

    process = setup.popen(
        *("run", "--remote", "there", "--output-name", "second"),
        *(["--detach"] if detach else []),
        "xp.yaml",
        start_new_session=True,
    )
    wait_locked(process)
    os.killpg(process.pid, signal.SIGINT)
    out, err = process.communicate(timeout=30)
    assert process.returncode == 130, err
    assert "before the experiment started" in err
    assert "waiting for the lock" in err
    assert "@@xpm" not in err

    base = setup.folder / "run"
    setup.wait((base / "second.exit").exists)
    assert (base / "second.exit").read_text() != "0\n"
    assert "to stdout" not in (base / "second.out").read_text()

    # The first run goes on
    assert not (base / "first.exit").exists()
    (setup.folder / "go").touch()
    setup.wait((base / "first.exit").exists)
    assert (base / "first.exit").read_text() == "0\n"


@pytest.mark.parametrize("size", [1, 3, 7, 1000])
def test_run_event_reader(size):
    """Event lines are separated from the output, whatever the chunks"""
    data = (
        b"progress 10%\rprogress 20%"
        b'@@xpm {"event": "ready", "pid": 3}\n'
        b"a line\n@@x not an event\n"
        b'@@xpm {"event": "started"}\nend @@'
    )
    output, events = [], []
    reader = RunEventReader(output.append, events.append)
    for start in range(0, len(data), size):
        reader.feed(data[start : start + size])
    reader.close()
    assert b"".join(output) == (
        b"progress 10%\rprogress 20%a line\n@@x not an event\nend @@"
    )
    assert events == [{"event": "ready", "pid": 3}, {"event": "started"}]


@pytest.mark.parametrize(
    "args,message",
    [
        (["run", "--sync", "there", "--web", "xp.yaml"], "monitor --remote there"),
        (["run", "--sync", "there", "--remote", "there", "xp.yaml"], "only be given"),
        (["--sync", "there", "run", "--sync", "there", "xp.yaml"], "only be given"),
        (["--ssh", "h:/p", "--remote", "there", "jobs", "list"], "--ssh cannot"),
        (["-w", "x", "--remote", "there", "jobs", "list"], "--workspace cannot"),
        (["run", "--dry-run", "xp.yaml"], "--dry-run needs"),
        (["monitor", "--web", "--dry-run"], "--dry-run needs"),
        (["run", "--detach", "xp.yaml"], "need --remote or --sync"),
    ],
)
def test_usage_errors(setup, args, message):
    result = setup.xpm(*args)
    assert result.returncode == 2
    assert message in result.err
    assert not setup.folder.exists()
