"""Projects synchronised with a remote host (``--sync`` and ``--remote``)

The remotes of a project are described in the ``remote.yaml`` file of its folder
(not versioned). ``--sync NAME`` copies the project to the remote host (rsync)
before using it, ``--remote NAME`` uses the remote folder as it is. Then:

- ``run`` runs the experiment in the remote folder (:meth:`RemoteProject.run`);
- the other commands use the remote workspace (see :mod:`.remote`), with the
  experimaestro of the remote folder, i.e. the version used by the project.
"""

__lazy_modules__ = [  # PEP 810 (Python 3.15+)
    "yaml",
    "pydantic",
    "experimaestro.cli.project_config",
]

import datetime
import json
import os
import queue
import re
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

import click
import yaml
from pydantic import ValidationError
from termcolor import cprint

from experimaestro.utils import run_events
from experimaestro.settings import SSHSettings, WorkspaceSettings, get_workspace

from .project_config import RemoteConfiguration
from .remote import RemoteWorkspace, SSHOptions

REMOTE_FILE = "remote.yaml"

#: The journals of the searches (hyperparameter tuning), never copied (nor
#: their lock and temporary files)
JOURNAL_SUFFIX = ".xpm-journal.jsonl"

#: Default rsync options
DEFAULT_OPTIONS = ["-az"]

#: Not sent to the remote host by default (rsync patterns)
DEFAULT_EXCLUDES = [
    ".venv/",
    "__pycache__/",
    "*.pyc",
    ".ruff_cache/",
    ".mypy_cache/",
    ".pytest_cache/",
    "node_modules/",
    ".DS_Store",
    ".claude/",
    ".codegraph/",
    "/.git/worktrees/",
]


def remote_options(f):
    """The ``--remote`` and ``--sync`` options"""
    f = click.option(
        "--sync",
        metavar="NAME",
        default=None,
        help=f"As --remote, after copying the current folder (rsync) to this remote "
        f"of {REMOTE_FILE}",
    )(f)
    return click.option(
        "--remote",
        metavar="NAME",
        default=None,
        help=f"Use the project folder of this remote of {REMOTE_FILE}, as it is",
    )(f)


def dry_run_option(f):
    return click.option(
        "--dry-run",
        is_flag=True,
        help="With --remote or --sync: explain what would be done (the files to "
        "copy, the remote command), without doing it",
    )(f)


def run_options(f):
    """The options of ``run`` for remote projects"""
    f = click.option(
        "--output-name",
        metavar="NAME",
        default=None,
        help="With --remote or --sync: name of the output files "
        "(default: experiment and time)",
    )(f)
    f = click.option(
        "--detach",
        is_flag=True,
        help="With --remote or --sync: follow the output only until the experiment "
        "has started (Ctrl+C before stops the run)",
    )(f)
    return remote_options(dry_run_option(f))


def forwarded_args(args: list[str]) -> list[str]:
    """The arguments of ``run`` without its options for remote projects"""

    @click.command(context_settings={"ignore_unknown_options": True})
    @run_options
    def parser(**kwargs):
        pass

    end = args.index("--") if "--" in args else len(args)
    ctx = click.Context(parser, **parser.context_settings)
    _, kept, _ = parser.make_parser(ctx).parse_args(args[:end])
    return [*kept, *args[end:]]


def output_name(target: str) -> str:
    """Name of the output files for an experiment (argument of ``run``)"""
    name = re.sub(r"\.(py|ya?ml)(?=:|$)", "", target)
    name = name.removeprefix("./").removeprefix("experiments/")
    name = re.sub(r"[^\w.]+", "-", name).strip("-.") or "experiment"
    return f"{name}-{datetime.datetime.now():%Y%m%d-%H%M%S}"


def ignored_patterns(folder: Path) -> list[str]:
    """The files of a folder ignored by git, as rsync patterns"""
    try:
        result = subprocess.run(
            ["git", "ls-files", "-z", "--others", "--ignored"]
            + ["--exclude-standard", "--directory"],
            cwd=folder,
            capture_output=True,
        )
    except FileNotFoundError:
        return []
    if result.returncode != 0:
        # Not a git repository
        return []

    patterns = []
    for name in result.stdout.split(b"\0"):
        path = name.decode(errors="surrogateescape")
        # "./": the folder itself is ignored by an enclosing repository
        if not path or path == "./":
            continue
        # (rsync: the backslash is an escape only if there is a wildcard)
        if re.search(r"[*?[]", path):
            path = re.sub(r"([*?\[\\])", r"\\\1", path)
        patterns.append(f"/{path}")
    return patterns


class RemoteProject:
    """The current folder on a remote host"""

    def __init__(
        self, name: str, config: RemoteConfiguration, path: Path, sync: bool = False
    ):
        """
        Args:
            path: The local folder
            sync: Whether to copy the local folder before using the remote one
        """
        self.name = name
        self.config = config
        self.path = path
        self._to_sync = sync

        #: Explain what would be done instead of doing it
        self.dry_run = False

        ssh = SSHSettings()
        workdir = None
        if config.workspace is not None:
            settings = get_workspace(config.workspace)
            if settings is None or settings.ssh is None or not settings.is_remote:
                raise click.UsageError(
                    f"{REMOTE_FILE}: {name}: {config.workspace!r} is not a remote "
                    "workspace of settings.yaml"
                )
            ssh, workdir = settings.ssh, settings._raw_path

        self.ssh = ssh
        self.workdir = config.workdir or workdir
        self.shell_init = config.shell_init or ssh.shell_init
        self.options = ssh.options if config.options is None else config.options
        self.host = config.host or ssh.host
        if not self.host:
            raise click.UsageError(f"{REMOTE_FILE}: {name}: host or workspace required")

        # Not expanded when quoted: SSH commands start in the home directory
        self.folder = config.folder.removeprefix("~/").rstrip("/")
        if self.folder in ("", "~", "."):
            raise click.UsageError(
                f"{REMOTE_FILE}: {name}: folder must be a project folder "
                f"(not {config.folder!r})"
            )

    @staticmethod
    def load(name: str, *, sync: bool = False) -> "RemoteProject":
        """Reads a remote from the ``remote.yaml`` file of the current folder"""
        path = Path.cwd()
        file = path / REMOTE_FILE
        if not file.is_file():
            raise click.UsageError(f"No {REMOTE_FILE} file in {path}")
        try:
            content = yaml.safe_load(file.read_text()) or {}
        except yaml.YAMLError as e:
            raise click.UsageError(f"{file}: {e}")
        if not isinstance(content, dict):
            raise click.UsageError(f"{file}: a mapping (name: remote) is expected")
        if name not in content:
            names = ", ".join(map(str, content)) or "none"
            raise click.UsageError(f"{file}: no remote {name!r} (remotes: {names})")
        try:
            config = RemoteConfiguration.model_validate(content[name])
        except ValidationError as e:
            errors = "; ".join(
                f"{'.'.join(map(str, error['loc'])) or name}: {error['msg']}"
                for error in e.errors()
            )
            raise click.UsageError(f"{file}: {name}: {errors}")
        return RemoteProject(name, config, path, sync=sync)

    def _shell_init(self, init: str | None) -> str:
        cd = f"cd {shlex.quote(self.folder)} || exit 1"
        return f"{init}; {cd}" if init else cd

    def workspace(
        self, options: SSHOptions, workdir: str | None = None
    ) -> RemoteWorkspace:
        """The remote workspace, used through the experimaestro of the project"""
        path = workdir or self.workdir
        if path is None:
            raise click.UsageError(
                f"{REMOTE_FILE}: {self.name}: workdir (or workspace) is required "
                "by this command"
            )
        self.sync()
        ssh = SSHSettings(
            host=self.host,
            shell_init=self.shell_init,
            xpm_path=self.config.command,
            options=self.options,
            log_levels=self.ssh.log_levels,
            reconnect=self.ssh.reconnect,
            connect_timeout=self.ssh.connect_timeout,
        )
        settings = WorkspaceSettings(self.name, Path(path), ssh=ssh)
        workspace = RemoteWorkspace.resolve(options, settings)
        workspace.shell_init = self._shell_init(workspace.shell_init)
        return workspace

    # --- Copy

    def sync(self) -> None:
        """Copies the local folder to the remote one (if asked, and once)"""
        if not self._to_sync:
            return

        config = self.config.sync
        # Always: --delete must not remove the outputs of the experiments,
        # and the journals of the searches recorded on the remote host must
        # not be replaced by the local copies
        excludes = [f"/{REMOTE_FILE}", f"*{JOURNAL_SUFFIX}*", *config.exclude]
        if not Path(self.config.output).is_absolute():
            excludes.append(f"/{self.config.output.removeprefix('./').rstrip('/')}/")
        options = config.options
        if options is None:
            options = DEFAULT_OPTIONS
            excludes.extend(DEFAULT_EXCLUDES)
            excludes.extend(ignored_patterns(self.path))

        # (the first matching rule is used)
        command = ["rsync", *config.extra, *options]
        command.extend(f"--include={pattern}" for pattern in config.include)
        command.append("--exclude-from=-")
        if config.delete:
            command.append("--delete")
        if self.options:
            command.extend(["-e", shlex.join(["ssh", *self.options])])
        paths = [f"{self.path}/", f"{self.host}:{self.folder}/"]
        rules = "".join(f"{p}\n" for p in excludes).encode(errors="surrogateescape")
        if self.dry_run:
            self._to_sync = False
            self._explain_sync([*command, *paths], rules, excludes)
            return
        command.append(f"--rsync-path=mkdir -p {shlex.quote(self.folder)} && rsync")
        command.extend(paths)

        cprint(f"Copying to {self.host}:{self.folder}...", "yellow", file=sys.stderr)
        try:
            code = subprocess.run(
                command,
                input=rules,
                # The standard output is the one of the command
                stdout=sys.stderr,
            ).returncode
        except FileNotFoundError:
            raise click.ClickException("rsync is not installed")
        # 24: some files vanished while copying
        if code not in (0, 24):
            raise click.ClickException(f"The copy failed (rsync exit code {code})")
        self._to_sync = False

    def _explain_sync(self, command: list[str], rules: bytes, excludes: list[str]):
        """Shows what would be copied (asking rsync: nothing is changed)"""
        explain(f"Copy {self.path} to {self.host}:{self.folder}", shlex.join(command))
        click.echo(f"  (excluded: {' '.join(excludes)})")
        try:
            result = subprocess.run(
                [*command[:1], "--dry-run", "--out-format=%i %n", *command[1:]],
                input=rules,
                capture_output=True,
            )
        except FileNotFoundError:
            raise click.ClickException("rsync is not installed")
        if result.returncode not in (0, 24):
            error = result.stderr.decode(errors="replace").strip()
            click.echo(
                "  The files to copy cannot be listed (the remote folder may not "
                f"exist yet): {error}"
            )
            return

        # Itemized changes (%i): the files sent and deleted
        files, git = [], 0
        for line in result.stdout.decode(errors="replace").splitlines():
            change, _, name = line.partition(" ")
            if change == "*deleting":
                change = "delete"
            elif re.match(r"[<>c][fLDS]", change):
                change = "copy"
            else:
                continue
            name = name.strip()
            if name.startswith(".git/"):
                git += 1
            else:
                files.append(f"  {change} {name}")
        for line in files:
            click.echo(line)
        if git:
            click.echo(f"  ({git} files of .git)")
        if not files and not git:
            click.echo("  (no file to copy)")

    # --- Run

    def _explain_run(self, args: list[str], how: str):
        explain(
            f"Run on {self.host} ({how})",
            f"{self._shell_init(self.shell_init)}; {self._xpm(args)}",
        )

    def explain_monitor(self, workspace: RemoteWorkspace) -> None:
        """Shows how the remote workspace would be monitored"""
        from experimaestro.scheduler.remote.transport import remote_shell_command

        server = ["experiments", "--workdir", workspace.path, "monitor-server"]
        command = [*shlex.split(workspace.xpm_path or ""), *server]
        explain(
            f"Run the monitoring server on {workspace.host}",
            remote_shell_command(command, workspace.shell_init),
        )
        click.echo("Run the user interface here")

    def _ssh(self, script: str, *, tty: bool = False) -> list[str]:
        """SSH command running a (POSIX) shell script in the remote folder"""
        init = self._shell_init(self.shell_init)
        return [
            "ssh",
            *(["-t"] if tty else []),
            *self.options,
            self.host,
            f"{init}; exec sh -c {shlex.quote(script)}",
        ]

    def _xpm(self, args: list[str]) -> str:
        return shlex.join([*shlex.split(self.config.command), *args])

    def run_attached(self, args: list[str]) -> int:
        """Runs ``experimaestro ARGS`` in the remote folder, in this terminal"""
        self.sync()
        if self.dry_run:
            self._explain_run(args, "in this terminal")
            return 0
        try:
            return subprocess.run(
                self._ssh(f"exec {self._xpm(args)}", tty=sys.stdin.isatty())
            ).returncode
        except KeyboardInterrupt:
            return 130

    def run(self, args: list[str], name: str, *, detach: bool = False) -> int:
        """Runs ``experimaestro ARGS`` in the remote folder

        The process does not depend on the SSH connection. Its output goes to
        ``<output>/<name>.out`` and ``.err``, its host and process ID to
        ``.pid``, and its exit code to ``.exit``. The output is followed until
        the end, or until the experiment has started (``detach``); Ctrl+C stops
        the run if the experiment has not started yet (it may be waiting for
        the experiment lock), and otherwise only stops following.

        Args:
            detach: Returns once the experiment is started
        """
        self.sync()
        base = f"{self.config.output.rstrip('/')}/{name}"
        location = f"{base}.{{out,err}}"
        if not base.startswith("/"):
            location = f"{self.folder}/{location}"
        if self.dry_run:
            self._explain_run(args, "in the background")
            click.echo(f"Output in {self.host}:{location}")
            click.echo(
                "Follow the output until the experiment starts"
                if detach
                else "Follow the output"
            )
            return 0

        # The remote script stops following when its standard input is closed;
        # in its own process group, so that Ctrl+C is only received here
        process = subprocess.Popen(
            self._ssh(
                start_script(base, self._xpm(args), location) + follow_script(base)
            ),
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
            process_group=0,
        )
        run = RunFollower(process)
        try:
            ended = run.wait(detach=detach)
        except KeyboardInterrupt:
            ended = self._interrupted(run)
        if not ended:
            run.leave()
        return self._report(run, ended, detach, location)

    def _interrupted(self, run: "RunFollower") -> bool:
        """Ctrl+C: stops the run if its experiment has not started

        Returns whether the run has ended
        """
        if run.started or run.ended:
            return run.ended
        host = run.host or self.host
        if run.pid is None:
            message = (
                f"Stopping the run on {host} once it can be (Ctrl+C again to leave "
                "it running: an older experimaestro cannot be stopped this way)"
            )
        else:
            message = f"Stopping the run on {host} (the experiment has not started)"
        cprint(message, "yellow", file=sys.stderr)
        run.stop()
        try:
            return run.wait(detach=True)
        except KeyboardInterrupt:
            return run.ended

    def _report(
        self, run: "RunFollower", ended: bool, detach: bool, location: str
    ) -> int:
        """Says what has become of the run, and returns the exit code"""
        host = run.host or self.host
        process = f"{host}, PID {run.pid}" if run.pid else host
        output = f"Output: {host}:{location}"

        if run.stopped:
            holder = f" held by {run.holder}" if run.holder else ""
            waiting = f" (it was waiting for the lock{holder})" if run.waiting else ""
            message = (
                f"Stopped the run on {host} before the experiment started"
                f"{waiting}: nothing was run"
            )
            cprint(message, "yellow", file=sys.stderr)
            return 130
        code = run.returncode
        if ended:
            if code == 255:
                message = f"SSH error: the run may go on ({process}). {output}"
                cprint(message, "yellow", file=sys.stderr)
            return code if code is not None else 1

        if run.started:
            state = f"The experiment is running ({process})"
        elif run.ready:
            holder = f" held by {run.holder}" if run.holder else ""
            state = (
                f"The run is waiting for the experiment lock{holder} ({process}); "
                f"to stop it: ssh {host} kill {run.pid}"
                if run.waiting
                else f"The experiment has not started yet ({process})"
            )
        else:
            state = (
                f"The run goes on ({process}); whether its experiment has started "
                "is unknown (an older experimaestro does not report it)"
            )
        message = f"{state}. {output}"
        if detach and run.started:
            click.echo(message, err=True)
            return 0
        prefix = "" if detach else "Not following the output anymore. "
        cprint(f"\n{prefix}{message}", "yellow", file=sys.stderr)
        return 0 if detach else 130


class RunEventReader:
    """Separates the event lines of a run (see :mod:`experimaestro.utils.run_events`)
    from its output"""

    PREFIX = run_events.PREFIX.encode()

    def __init__(self, write, on_event):
        self._write = write
        self._on_event = on_event
        self._buffer = b""

    def feed(self, data: bytes) -> None:
        buffer = self._buffer + data
        while (start := buffer.find(self.PREFIX)) >= 0:
            self._write(buffer[:start])
            end = buffer.find(b"\n", start)
            if end < 0:
                self._buffer = buffer[start:]
                return
            try:
                event = json.loads(buffer[start + len(self.PREFIX) : end])
            except ValueError:
                event = None
            if isinstance(event, dict):
                self._on_event(event)
            buffer = buffer[end + 1 :]

        # Keeps what could be the start of an event line
        keep = next(
            (
                n
                for n in range(len(self.PREFIX) - 1, 0, -1)
                if buffer.endswith(self.PREFIX[:n])
            ),
            0,
        )
        self._write(buffer[: len(buffer) - keep])
        self._buffer = buffer[len(buffer) - keep :]

    def close(self) -> None:
        self._write(self._buffer)
        self._buffer = b""


class RunFollower:
    """Follows a run started by :meth:`RemoteProject.run`: shows its standard
    error without the event lines, and keeps its state from them"""

    #: With ``detach``, returns after this delay (s) if the run does not say
    #: whether its experiment has started (older experimaestro)
    DETACH_TIMEOUT = 60.0

    def __init__(self, process: subprocess.Popen):
        self.process = process
        self.host: str | None = None
        self.pid: int | None = None
        #: The run reports its state and can be stopped
        self.ready = False
        self.waiting = False
        self.holder: str | None = None
        self.started = False
        self.stopped = False
        self.ended = False
        self.returncode: int | None = None
        self._stop_requested = False
        self._stop_sent = False
        # Ctrl+C interrupts wait(), so it does not wait on a Condition: one
        # interrupted while its lock is released fails to release it again
        # ("cannot release un-acquired lock") instead of raising
        # KeyboardInterrupt. The lock is only held to read or change the
        # state, and the changes are signalled through a queue.
        self._lock = threading.Lock()
        self._changes: queue.SimpleQueue[None] = queue.SimpleQueue()
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self) -> None:
        def write(data: bytes):
            if data:
                sys.stderr.buffer.write(data)
                sys.stderr.buffer.flush()

        reader = RunEventReader(write, self._on_event)
        assert self.process.stderr is not None
        fd = self.process.stderr.fileno()
        while data := os.read(fd, 65536):
            reader.feed(data)
        reader.close()
        code = self.process.wait()
        with self._lock:
            self.returncode = code
            self.ended = True
        self._changes.put(None)

    def _on_event(self, event: dict) -> None:
        with self._lock:
            match event.get("event"):
                case "runner":
                    # From the start script: the process started by nohup
                    self.host = self.host or event.get("host")
                    self.pid = self.pid or event.get("pid")
                case "ready":
                    self.ready = True
                    self.host, self.pid = event.get("host"), event.get("pid")
                    if self._stop_requested:
                        self._send_stop()
                case "waiting":
                    self.waiting = True
                    self.holder = event.get("holder")
                case "started":
                    self.started = True
                case "stopped":
                    self.stopped = True
        self._changes.put(None)

    def _send_stop(self) -> None:
        if self._stop_sent or not isinstance(self.pid, int):
            return
        self._stop_sent = True
        try:
            assert self.process.stdin is not None
            self.process.stdin.write(f"hup {self.pid}\n".encode())
            self.process.stdin.flush()
        except OSError:
            pass

    def stop(self) -> None:
        """Asks the run to stop (only done if its experiment has not started)"""
        with self._lock:
            self._stop_requested = True
            if self.ready:
                self._send_stop()

    def wait(self, *, detach: bool = False) -> bool:
        """Waits until the run has ended (returns True) or, with ``detach``,
        until its experiment has started (returns False)"""
        deadline = time.monotonic() + self.DETACH_TIMEOUT
        while True:
            with self._lock:
                if self.ended:
                    break
                if detach and (
                    self.started or (not self.ready and time.monotonic() > deadline)
                ):
                    return False
            try:
                self._changes.get(timeout=1.0)
            except queue.Empty:
                pass
        self._thread.join()
        return True

    def leave(self) -> None:
        """Stops following (the remote script ends with its standard input)"""
        try:
            assert self.process.stdin is not None
            self.process.stdin.close()
        except OSError:
            pass
        self.wait()


def explain(message: str, command: str) -> None:
    click.echo(f"{message}:\n  {command}")


def start_script(base: str, command: str, location: str) -> str:
    """Shell script starting a command in the background

    The process ID in the ``.pid`` file is the one of the command, so that it
    can be killed.
    """
    out, err, pid, exit_code = (
        shlex.quote(f"{base}.{suffix}") for suffix in ("out", "err", "pid", "exit")
    )
    wrapper = f"""\
PYTHONUNBUFFERED=1 {run_events.ENV}=1 {command} &
echo "$(hostname) $!" > {pid}
wait $!
echo $? > {exit_code}.tmp
mv {exit_code}.tmp {exit_code}
"""
    started = shlex.quote(f": {location}")
    return f"""\
mkdir -p "$(dirname {out})" || exit 1
rm -f {exit_code} {pid}
: > {out} && : > {err} || exit 1
nohup sh -c {shlex.quote(wrapper)} < /dev/null >> {out} 2>> {err} &
runner=$!
echo "Started on $(hostname)"{started} >&2
"""


def follow_script(base: str) -> str:
    """Shell script showing the output of the command, until it ends (or the
    standard input is closed)

    It first tells which process runs the command (an event line, see
    :mod:`experimaestro.utils.run_events`); ``hup PID`` lines on its standard
    input send ``SIGHUP`` to that process (which stops if its experiment has
    not started).
    """
    out, err, pid, exit_code = (
        shlex.quote(f"{base}.{suffix}") for suffix in ("out", "err", "pid", "exit")
    )
    runner_event = shlex.quote(
        run_events.PREFIX + '{"event": "runner", "host": "%s", "pid": %s}\\n'
    )
    return f"""\
while [ ! -s {pid} ] && kill -0 $runner 2> /dev/null; do sleep 0.1; done
[ -s {pid} ] && printf {runner_event} $(cat {pid}) >&2
exec 3<&0
tail -n +1 -f {out} &
tails=$!
tail -n +1 -f {err} >&2 &
tails="$tails $!"
(while read -r command target <&3; do
  case "$command:$target" in hup:*[!0-9]*|hup:) ;; hup:*) kill -HUP "$target";; esac
done; kill -TERM $$) > /dev/null 2>&1 &
watcher=$!
exec 3<&-
trap 'kill $tails $watcher 2> /dev/null; exit 130' TERM HUP INT
while [ ! -e {exit_code} ] && kill -0 $runner 2> /dev/null; do sleep 1; done
sleep 1
kill $tails $watcher 2> /dev/null
[ -e {exit_code} ] || exit 1
exit "$(cat {exit_code})"
"""
