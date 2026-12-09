"""State of a run started by ``run --remote`` / ``run --sync``

The client starting the run (:meth:`experimaestro.cli.project.RemoteProject.run`)
sets :data:`ENV`. The run then writes its state on its standard error, as lines
``@@xpm {json}`` that the client reads (and does not show):

- ``ready``: the run can be stopped (``pid``: the process to send ``SIGHUP``);
- ``waiting``: the experiment is locked by another run (``holder``: its host);
- ``started``: the experiment is locked by this run, its jobs can be submitted;
- ``stopped``: stopped by ``SIGHUP`` before the experiment started.

Until the experiment is started, ``SIGHUP`` stops the run; it is ignored after
(as with ``nohup``): the run decides, so that a stop request sent just as the
experiment starts does not stop it. An experimaestro version that does not know
:data:`ENV` writes nothing, and keeps ignoring ``SIGHUP``.
"""

import json
import os
import signal
import socket
import sys

#: Set by the client (to any non-empty value) to get the events
ENV = "XPM_RUN_EVENTS"

#: Start of the event lines
PREFIX = "@@xpm "

#: Exit code of a run stopped before its experiment started
STOPPED_EXIT_CODE = 129

#: Whether events are written (the stop handler is then installed)
_active = False


def emit(event: str, **fields) -> None:
    """Writes an event line, if asked for"""
    if _active:
        line = json.dumps({"event": event, **fields})
        sys.stderr.write(f"{PREFIX}{line}\n")
        sys.stderr.flush()


def _stop(signum, frame):
    emit("stopped")
    sys.stderr.write("Stopped before the experiment started: nothing was run\n")
    sys.stderr.flush()
    os._exit(STOPPED_EXIT_CODE)


def install() -> None:
    """Writes the events if the client asked for them (in the main thread)"""
    global _active
    if not os.environ.pop(ENV, ""):
        # (not inherited by the processes this run starts)
        return
    _active = True
    signal.signal(signal.SIGHUP, _stop)
    emit("ready", host=socket.gethostname(), pid=os.getpid())


def waiting(holder: str | None) -> None:
    """The experiment is locked by another run"""
    emit("waiting", holder=holder)


def started() -> None:
    """The experiment is locked by this run: it cannot be stopped anymore"""
    if _active:
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        emit("started")
