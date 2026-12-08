"""Projects synchronised with a remote host (``--sync`` and ``--remote``)

The remotes of a project are described in the ``remote.yaml`` file of its folder
(not versioned). ``--sync NAME`` copies the project to the remote host (rsync)
before using it, ``--remote NAME`` uses the remote folder as it is. Then:

- ``run`` runs the experiment in the remote folder (:meth:`RemoteProject.run`);
- the other commands use the remote workspace (see :mod:`.remote`), with the
  experimaestro of the remote folder, i.e. the version used by the project.
"""

import datetime
import re
import shlex
import subprocess
import sys
from pathlib import Path

import click
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from termcolor import cprint

from experimaestro.settings import SSHSettings, WorkspaceSettings, get_workspace

from .remote import RemoteWorkspace, SSHOptions

REMOTE_FILE = "remote.yaml"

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


class SyncConfiguration(BaseModel):
    """What is sent to the remote host"""

    model_config = ConfigDict(extra="forbid")

    exclude: list[str] = Field(default_factory=list)
    """Files not to send (rsync patterns)"""

    include: list[str] = Field(default_factory=list)
    """Files to send even if excluded or ignored by git (rsync patterns)"""

    delete: bool = False
    """Delete the remote files that do not exist locally (except the excluded
    ones)"""

    options: list[str] | None = None
    """rsync options replacing the default ones, including the default
    exclusions (``DEFAULT_EXCLUDES`` and the files ignored by git)"""

    extra: list[str] = Field(default_factory=list)
    """Additional rsync options (given first: their filters take precedence)"""


class RemoteConfiguration(BaseModel):
    """A remote of ``remote.yaml``"""

    model_config = ConfigDict(extra="forbid")

    folder: str
    """The project folder on the remote host (relative to the home)"""

    host: str | None = None
    """SSH host"""

    workdir: str | None = None
    """Path of the workspace on the remote host"""

    workspace: str | None = None
    """A remote workspace of ``settings.yaml``, giving the default value of the
    host, workdir, shell_init and options"""

    command: str = "uv run experimaestro"
    """The command running experimaestro in the remote folder"""

    shell_init: str | None = None
    """Shell commands to run first"""

    options: list[str] | None = None
    """Additional SSH options"""

    output: str = "run"
    """Folder of the outputs of the experiments"""

    run_args: list[str] = Field(default_factory=list)
    """Arguments added to ``experimaestro run``"""

    sync: SyncConfiguration = Field(default_factory=SyncConfiguration)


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
        help="With --remote or --sync: do not follow the output",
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
        # Always: --delete must not remove the outputs of the experiments
        excludes = [f"/{REMOTE_FILE}", *config.exclude]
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
        ``.pid``, and its exit code to ``.exit``.

        Args:
            detach: Returns once started (instead of following the output)
        """
        self.sync()
        base = f"{self.config.output.rstrip('/')}/{name}"
        location = f"{base}.{{out,err}}"
        if not base.startswith("/"):
            location = f"{self.folder}/{location}"
        if self.dry_run:
            self._explain_run(args, "in the background")
            click.echo(f"Output in {self.host}:{location}")
            if not detach:
                click.echo("Follow the output")
            return 0
        script = start_script(base, self._xpm(args), location)
        if detach:
            return subprocess.run(
                self._ssh(script), stdin=subprocess.DEVNULL
            ).returncode

        # The remote script stops following when its standard input is closed
        process = subprocess.Popen(
            self._ssh(script + follow_script(base)), stdin=subprocess.PIPE
        )
        try:
            code = process.wait()
        except KeyboardInterrupt:
            process.terminate()
            process.wait()
            code = None
        finally:
            assert process.stdin is not None
            process.stdin.close()

        if code is None or code == 255:
            reason = "SSH error" if code else "Not following the output anymore"
            cprint(
                f"\n{reason}: if it was started, the experiment is still running "
                f"(output: {self.host}:{location})",
                "yellow",
                file=sys.stderr,
            )
        return 130 if code is None else code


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
PYTHONUNBUFFERED=1 {command} &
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
    standard input is closed)"""
    out, err, exit_code = (
        shlex.quote(f"{base}.{suffix}") for suffix in ("out", "err", "exit")
    )
    return f"""\
exec 3<&0
tail -n +1 -f {out} &
tails=$!
tail -n +1 -f {err} >&2 &
tails="$tails $!"
(cat <&3; kill -TERM $$) > /dev/null 2>&1 &
watcher=$!
exec 3<&-
trap 'kill $tails $watcher 2> /dev/null; exit 130' TERM HUP INT
while [ ! -e {exit_code} ] && kill -0 $runner 2> /dev/null; do sleep 1; done
sleep 1
kill $tails $watcher 2> /dev/null
[ -e {exit_code} ] || exit 1
exit "$(cat {exit_code})"
"""
