"""Runtime checker of the filesystem protocol, for the tests

The checker watches the file operations of the process (through an audit hook,
see :func:`sys.addaudithook`) and the file locks it holds (by wrapping
:class:`filelock.UnixFileLock`), and records a :class:`Violation` whenever an
operation breaks a rule of ``docs/source/development/filesystem-protocol.md``,
e.g. a job marker written without the job lock (I3) or a run's ``status.json``
rewritten without ``.status.json.lock`` (I6).

It is inactive unless :func:`install` is called; the test suite calls it in
its ``conftest.py`` and sets ``XPM_PROTOCOL_CHECK`` to a directory so that
the job processes (:class:`experimaestro.run.TaskRunner`) install it too and
append their violations to ``<dir>/violations-<pid>.jsonl``.

Only operations made by experimaestro's own code are checked: those made by
the tests (e.g. to set up a workspace in a given state) are not, nor those of
the task code.

Lock holding is tracked per process (``flock`` locks belong to an open file,
so two threads of a process share their locks).
"""

import json
import os
import re
import sys
import sysconfig
import threading
from contextlib import contextmanager
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import FrameType
from collections.abc import Callable

#: Environment variable naming the directory where processes report violations
ENV_PROTOCOL_CHECK = "XPM_PROTOCOL_CHECK"


@dataclass
class Violation:
    rule: str
    """Rule identifier (e.g. ``I6``)"""

    message: str
    path: str
    operation: str
    role: str
    location: str
    """file:line of the experimaestro code that made the operation"""

    function: str = ""
    """Qualified name of the function at ``location``"""

    pid: int = field(default_factory=os.getpid)
    deviation: str | None = None
    """Known deviation (``D-xx``) this rule is about, if any"""

    def __str__(self):
        deviation = f" [{self.deviation}]" if self.deviation else ""
        return (
            f"{self.rule}{deviation} ({self.role}, pid {self.pid}): {self.message}"
            f" — {self.operation} {self.path} at {self.location}"
        )


@dataclass
class Rule:
    """A file whose modification requires holding a lock"""

    name: str
    pattern: re.Pattern
    lock: Callable[[re.Match], str]
    """The path of the lock that must be held, from the match"""

    message: str
    roles: tuple[str, ...] = ("experiment", "job", "monitor")
    deviation: str | None = None


def _job_lock(m: re.Match) -> str:
    return f"{m['dir']}/{m['name']}.lock"


#: A job directory: ``.../jobs/<task id>/<hash>``
_JOBDIR = r"(?P<dir>.*/jobs/[^/]+/[0-9a-f]{64})"

RULES: list[Rule] = [
    Rule(
        "I3",
        re.compile(_JOBDIR + r"/(?P<name>[^/]+)\.(done|failed)$"),
        _job_lock,
        "job marker modified without the job lock",
    ),
    Rule(
        "I1-pid",
        re.compile(_JOBDIR + r"/(?P<name>[^/]+)\.pid$"),
        _job_lock,
        "pid file modified without the job lock",
    ),
    Rule(
        "I6",
        re.compile(r"(?P<run>.*/experiments/[^/]+/[^/]+)/status\.json$"),
        lambda m: f"{m['run']}/.status.json.lock",
        "run status.json written without .status.json.lock",
        deviation="D-10",
    ),
    Rule(
        "I10",
        re.compile(r"(?P<token>.*/tokens/[^/]+\.counter)/jobs/[^/]+\.json$"),
        lambda m: f"{m['token']}/ipc.lock",
        "token holder file modified without the token ipc.lock",
    ),
]

#: Suffixes of the files the rules are about (fast filter)
_SUFFIXES = (".done", ".failed", ".pid", ".json")

#: Job outcome markers (I2)
_MARKER = re.compile(_JOBDIR + r"/(?P<name>[^/]+)\.(?P<ext>pid|lock)$")


def _realpath(path: str) -> str:
    """Real path of ``path``, or of its parent when it does not exist"""
    try:
        return os.path.realpath(path)
    except OSError:
        return path


class ProtocolChecker:
    def __init__(
        self, role: str, report_dir: Path | None = None, *, attribute: bool = True
    ):
        """
        :param attribute: when False, every operation is checked, whatever
            the code that makes it (to test the checker itself)
        """
        self.role = role
        self.attribute = attribute
        self.report_dir = report_dir
        self.violations: list[Violation] = []
        self.enabled = True

        self._held: Counter[str] = Counter()
        self._lock = threading.Lock()
        self._local = threading.local()

        # Frames from these files are skipped when attributing an operation
        package = Path(__file__).resolve().parents[1]
        self._package = str(package) + os.sep
        self._tests = str(package / "tests") + os.sep
        # (the primitives, the standard library and third-party packages)
        skipped = {
            str(Path(__file__).resolve()),
            str(package / "utils" / "atomic.py"),
        }
        for key in ("stdlib", "platstdlib", "purelib", "platlib"):
            path = sysconfig.get_paths()[key]
            skipped.update((path + os.sep, os.path.realpath(path) + os.sep))
        self._skipped = tuple(skipped)

    # --- Locks

    def acquired(self, lock_file: str):
        with self._lock:
            self._held[_realpath(lock_file)] += 1

    def released(self, lock_file: str):
        path = _realpath(lock_file)
        if self.role == "job":
            self._check_release(lock_file)
        with self._lock:
            self._held[path] -= 1
            if self._held[path] <= 0:
                del self._held[path]

    def holds(self, lock_file: str) -> bool:
        with self._lock:
            return self._held.get(_realpath(lock_file), 0) > 0

    # --- Operations

    def _location(self) -> tuple[str, str] | None:
        """Location of the experimaestro code doing the operation

        Returns None if the operation should not be checked (test code, task
        code, or third-party code)"""
        if not self.attribute:
            return "?", "?"
        frame: FrameType | None = sys._getframe(2)
        while frame is not None:
            filename = frame.f_code.co_filename
            if not filename.startswith(self._skipped) and not filename.startswith("<"):
                if filename.startswith(self._tests) or not filename.startswith(
                    self._package
                ):
                    return None
                return (
                    f"{filename[len(self._package) :]}:{frame.f_lineno}",
                    frame.f_code.co_qualname,
                )
            frame = frame.f_back
        return None

    def _report(self, rule: str, message: str, path: str, operation: str, **kw):
        located = self._location()
        if located is None:
            return
        location, function = located
        violation = Violation(
            rule, message, path, operation, self.role, location, function, **kw
        )
        with self._lock:
            self.violations.append(violation)
        if self.report_dir is not None:
            report = self.report_dir / f"violations-{os.getpid()}.jsonl"
            with report.open("a") as fp:
                fp.write(json.dumps(asdict(violation)) + "\n")

    def modified(self, operation: str, path: str):
        """Checks a modification (write, removal, creation) of ``path``"""
        for rule in RULES:
            if self.role not in rule.roles:
                continue
            if m := rule.pattern.match(path):
                if not self.holds(rule.lock(m)):
                    self._report(
                        rule.name,
                        rule.message,
                        path,
                        operation,
                        deviation=rule.deviation,
                    )

        if self.role == "job" and operation == "remove":
            # I2: the pid file is removed after the outcome is published
            if (m := _MARKER.match(path)) and m["ext"] == "pid":
                self._check_outcome(m, path, "remove", "pid file removed")

    def _check_release(self, lock_file: str):
        # I2: the job lock is released after the outcome is published
        if (m := _MARKER.match(lock_file)) and m["ext"] == "lock":
            self._check_outcome(m, lock_file, "release", "job lock released")

    def _check_outcome(self, m: re.Match, path: str, operation: str, what: str):
        base = f"{m['dir']}/{m['name']}"
        if not os.path.isdir(m["dir"]):
            # The job folder was removed: no outcome can be published
            return
        if not (os.path.exists(f"{base}.done") or os.path.exists(f"{base}.failed")):
            self._report("I2", f"{what} before .done/.failed", path, operation)

    # --- Audit hook

    def audit(self, event: str, args: tuple):
        if not self.enabled or getattr(self._local, "busy", False):
            return
        match event:
            case "open":
                path, mode, flags = args
                if not isinstance(path, (str, bytes, os.PathLike)):
                    return
                if mode is not None:
                    if not any(c in mode for c in "wax+"):
                        return
                elif not flags & (
                    os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
                ):
                    return
                operation = "write"
            case "os.rename":
                path, operation = args[1], "rename"
            case "os.link" | "os.symlink":
                path, operation = args[1], "link"
            case "os.remove":
                path, operation = args[0], "remove"
            case _:
                return

        if not isinstance(path, (str, os.PathLike)):
            return
        path = os.fspath(path)
        if not path.endswith(_SUFFIXES):
            return
        self._local.busy = True
        try:
            self.modified(operation, _realpath(path))
        finally:
            self._local.busy = False


_CHECKER: ProtocolChecker | None = None


def checker() -> ProtocolChecker | None:
    return _CHECKER


def _audit(event: str, args: tuple):
    if _CHECKER is not None:
        _CHECKER.audit(event, args)


_HOOKED = False


def _hook():
    """Installs the audit hook and wraps the file locks (once per process)"""
    global _HOOKED
    if _HOOKED:
        return
    _HOOKED = True

    from filelock import UnixFileLock

    acquire, release = UnixFileLock._acquire, UnixFileLock._release

    def _acquire(self):
        acquire(self)
        if _CHECKER is not None and self._context.lock_file_fd is not None:
            _CHECKER.acquired(self.lock_file)

    def _release(self):
        if _CHECKER is not None:
            _CHECKER.released(self.lock_file)
        release(self)

    UnixFileLock._acquire = _acquire
    UnixFileLock._release = _release
    sys.addaudithook(_audit)


@contextmanager
def replaced(check: ProtocolChecker | None):
    """Temporarily replaces the checker of this process (tests of the checker)"""
    global _CHECKER
    _hook()
    previous, _CHECKER = _CHECKER, check
    try:
        yield check
    finally:
        _CHECKER = previous


def install(role: str, report_dir: Path | None = None) -> ProtocolChecker:
    """Installs the checker in this process (once; audit hooks stay)"""
    global _CHECKER
    if _CHECKER is not None:
        _CHECKER.role = role
        _CHECKER.report_dir = report_dir
        return _CHECKER

    _CHECKER = ProtocolChecker(role, report_dir)
    _hook()
    return _CHECKER


def install_from_env(role: str) -> ProtocolChecker | None:
    """Installs the checker if ``XPM_PROTOCOL_CHECK`` is set"""
    if report_dir := os.environ.get(ENV_PROTOCOL_CHECK):
        return install(role, Path(report_dir))
    return None


def read_reports(report_dir: Path) -> list[Violation]:
    """Reads (and removes) the violations reported by other processes"""
    violations = []
    for path in sorted(report_dir.glob("violations-*.jsonl")):
        with path.open() as fp:
            for line in fp:
                if line.endswith("\n"):
                    violations.append(Violation(**json.loads(line)))
        path.unlink()
    return violations
