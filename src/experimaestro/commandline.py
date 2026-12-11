"""Command line jobs"""

import io
import os
import socket
import sys
from pathlib import Path
from collections.abc import Callable
import itertools
from experimaestro.core.context import SerializationContext
from experimaestro.scheduler.workspace import RunMode

from experimaestro.utils import logger
from experimaestro.utils.atomic import atomic_open, atomic_write_json
from experimaestro.utils.crashpoints import crashpoint
from .scheduler import Job, JobState
from .connectors import Redirect, RedirectType, Connector
from .scheduler import Workspace
from .core.objects import Config


# 5 seconds wait for locking file
LOCKFILE_WAIT_DURATION = 5


class NamedPipeRedirections:
    """List of named pipes"""

    def __init__(self):
        self.outputRedirections: list[Path] = []
        self.errorRedirections: list[Path] = []

    def redirections(self):
        return itertools.chain(self.outputRedirections, self.errorRedirections)


EMPTY_REDIRECTIONS = NamedPipeRedirections()


class CommandPart:
    def __init__(self):
        self.inputRedirect = Redirect.inherit()
        self.outputRedirect = Redirect.inherit()
        self.errorRedirect = Redirect.inherit()

    def forEach(self, f: Callable[["CommandPart"], None]):
        f(self)

    def output(self, context: "CommandContext", out: io.TextIOBase):
        raise NotImplementedError("output for %s" % self.__class__)


class AbstractCommandComponent(CommandPart):
    pass


class CommandContext(SerializationContext):
    def __init__(
        self,
        workspace: Workspace,
        connector: Connector,
        path: Path,
        name: str,
        config: Config,
    ):
        super().__init__()
        self.workspace = workspace
        self.connector = connector
        self.path = path
        self.name = name
        self.config = config
        self.namedPipeRedirectionsMap: dict["CommandPart", NamedPipeRedirections] = {}
        self.auxiliary: dict[str, int] = {}

        # Anchors used by ``_outputjsonvalue`` to encode paths relatively
        self.job_path = path
        self.workspace_path = workspace.path

    def getAuxiliaryFile(self, name, suffix):
        ix = self.auxiliary.get(name, 0) + 1
        self.auxiliary[name] = ix
        if ix == 1:
            return self.path / ("%s%s" % (name, suffix))
        return self.path / ("%s-%d%s" % (name, ix, suffix))

    def relpath(self, path):
        return self.connector.resolve(path, self.path)

    def getNamedRedirections(
        self, key: "CommandPart", create: bool
    ) -> NamedPipeRedirections:
        x = self.namedPipeRedirectionsMap.get(key, None)
        if x:
            return x

        if not create:
            return EMPTY_REDIRECTIONS

        x = NamedPipeRedirections()
        self.namedPipeRedirectionsMap[key] = x
        return x

    def writeRedirection(self, out, redirect, stream):
        raise NotImplementedError()

    def printRedirections(
        self, stream: int, out, outputRedirect: Redirect, outputRedirects
    ):
        raise NotImplementedError()


class CommandPath(AbstractCommandComponent):
    def __init__(self, path: Path | str):
        super().__init__()
        self.path = Path(path)

    def output(self, context, out):
        out.write(context.relpath(self.path))

    def __repr__(self):
        return "Path({})".format(self.path)


class CommandString(AbstractCommandComponent):
    def __init__(self, string: str):
        super().__init__()
        self.string = string

    def output(self, context, out):
        out.write(self.string)

    def __repr__(self):
        return "String({})".format(self.string)


class CommandParameters(AbstractCommandComponent):
    def output(self, context: CommandContext, out: io.TextIOBase):
        path = context.getAuxiliaryFile("params", ".json")
        with atomic_open(path, fsync=True) as fileout:
            context.config.__xpm__.outputjson(fileout, context)
        out.write(context.relpath(path))


class AbstractCommand(CommandPart):
    def reorder(self):
        raise NotImplementedError()

    def output(self, context: CommandContext, out: io.TextIOBase):
        list = self.reorder()
        detached = 0

        if len(list) > 1:
            out.write("(\n")

        for command in list:
            # Write files
            namedRedirections = context.getNamedRedirections(command, False)

            # Write named pipes
            def mkfifo(file: Path):
                out.write(" mkfifo {}".format(context.relpath(file)))

            for file in namedRedirections.redirections():
                mkfifo(file)

            if command.inputRedirect.type == RedirectType.FILE:
                out.write(
                    " cat {} | ".format(context.relpath(command.inputRedirect.path))
                )

            command.output(context, out)

            context.printRedirections(
                1, out, command.outputRedirect, namedRedirections.outputRedirections
            )
            context.printRedirections(
                2, out, command.errorRedirect, namedRedirections.errorRedirections
            )

            out.write('|| checkerror "${PIPESTATUS[@]}" || exit $?')

        # Monitors detached jobs
        for i in range(detached):
            out.write("wait $CHILD_{} || exit $?%\n".format(i))

        if len(list) > 1:
            out.write(")\n")


class Command(AbstractCommand):
    def __init__(self):
        super().__init__()
        self.components = []

    def add(self, component: AbstractCommandComponent):
        self.components.append(component)

    def __repr__(self):
        return "Command({})".format(",".join(str(c) for c in self.components))

    def output(self, context, out):
        first = True
        for c in self.components:
            if first:
                first = False
            else:
                out.write(" ")
            c.output(context, out)

    def forEach(self, f: Callable[["CommandPart"], None]):
        f(self)
        for c in self.components:
            c.forEach(f)


class CommandLine(AbstractCommand):
    """A command line is composed of one or more commands"""

    def __init__(self):
        super().__init__()
        self.commands = []

    def add(self, command: Command):
        self.commands.append(command)

    def forEach(self, f: Callable[["CommandPart"], None]):
        f(self)
        for command in self.commands:
            command.forEach(f)

    def reorder(self):
        return self.commands


class CommandLineJob(Job):
    def __init__(
        self,
        commandline: CommandLine,
        parameters,
        workspace: Workspace | None = None,
        launcher=None,
        run_mode: RunMode = None,
        max_retries=None,
        transient=None,
        backup=None,
    ):
        super().__init__(
            parameters,
            workspace=workspace,
            launcher=launcher,
            run_mode=run_mode,
            max_retries=max_retries,
            transient=transient,
            backup=backup,
        )
        self.commandline = commandline

    @property
    def notificationURL(self):
        if self.launcher and self.launcher.notificationURL:
            return self.launcher.notificationURL
        return self.workspace.notificationURL

    def prepare(self, overwrite=False):
        """Prepare all files before starting a task

        :param overwrite: if True, overwrite files even if the task has been run
        """
        logger.debug("Preparing job %s...", self)

        assert self.launcher is not None, "No launcher defined for this job"

        scriptbuilder = self.launcher.scriptbuilder()
        self.path.mkdir(parents=True, exist_ok=True)

        # Now we can write the script
        scriptbuilder.lockfiles.append(self.lockpath)
        scriptbuilder.command = self.commandline
        scriptbuilder.notificationURL = self.notificationURL
        return scriptbuilder.write(self)

    async def aio_run(self):
        if self._process:
            return self._process

        # Prepare the files to be run
        scriptPath = self.prepare()

        # OK, now starts the process
        logger.debug("Starting job %s", self.path)
        processbuilder = self.launcher.processbuilder()
        processbuilder.environ = self.environ
        processbuilder.workingDirectory = self.workspace.path

        script_command = self.launcher.connector.resolve(scriptPath)

        # Windows does not honor shebang lines for local execution, so the
        # Python interpreter has to be supplied explicitly. Remote launchers
        # (SSH, SLURM) execute the script on the target system, where the
        # local OS does not matter.
        if os.name == "nt":
            from experimaestro.connectors.local import LocalConnector

            if isinstance(self.launcher.connector, LocalConnector):
                processbuilder.command.append(sys.executable)

        processbuilder.command.append(script_command)
        processbuilder.stderr = Redirect.file(self.stderr)
        processbuilder.stdout = Redirect.file(self.stdout)
        self._process = processbuilder.start(True)
        crashpoint("scheduler.process_started")

        # The host is recorded so that a monitor running elsewhere knows that
        # it cannot check a host-dependent process identifier (see #270)
        spec = self._process.tospec()
        spec.setdefault("host", socket.gethostname())
        atomic_write_json(self.pidpath, spec)
        crashpoint("scheduler.pid_written")

        # Write status with process info (started_process identifies the run
        # once it ended)
        self.started_process = spec
        self.state = JobState.SCHEDULED
        atomic_write_json(self.status_path, self.state_dict())

        logger.info("Process started (%s)", self._process)
        return self._process


class CommandLineTask:
    def __init__(self, commandline: CommandLine):
        self.commandline = commandline

    def __call__(
        self,
        pyobject,
        *,
        launcher=None,
        workspace=None,
        run_mode=None,
        max_retries=None,
        transient=None,
        backup=None,
    ) -> Job:
        return CommandLineJob(
            self.commandline,
            pyobject,
            launcher=launcher,
            workspace=workspace,
            run_mode=run_mode,
            max_retries=max_retries,
            transient=transient,
            backup=backup,
        )
