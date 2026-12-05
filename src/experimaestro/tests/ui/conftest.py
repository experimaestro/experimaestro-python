"""Fixtures running each UI feature test on every interface

Tests take the ``ui`` fixture (a :class:`~.drivers.UIDriver`) and the
``provider`` it reads (a :class:`~.scenario.ScenarioProvider`). They run once
per driver: ``tui``, ``web`` (WebSocket protocol) and ``browser`` (the web UI
in Chromium, enabled by ``XPM_TEST_BROWSER=1``). Test modules are marked
``pytest.mark.anyio`` (Textual and the drivers are asynchronous).

Each test also runs on both providers: ``local`` (the scenario itself) and
``remote`` (the scenario behind a remote server, read by the remote client
over pipes): what the interfaces show must not depend on where the workspace
is. On the remote provider, the workspace is fenced off from the interfaces:
reading or writing a file of the workspace from their code fails the test
(they must go through the requests of the provider, see
:mod:`experimaestro.scheduler.provider_api`).

Markers name interfaces (``tui``, ``web`` — which covers both web drivers),
drivers (``browser`` alone) or providers (``remote``):

- ``@pytest.mark.ui("tui")``: the feature only exists in these interfaces
- ``@pytest.mark.ui_gap("web", reason=...)``: known defect of an interface (or
  of the interfaces on a remote workspace, with ``remote``); a strict xfail,
  which fails once the gap is closed so that the marker is removed
- ``@pytest.mark.local_provider(reason=...)``: not run on the remote provider
  (the test is about the provider itself)
"""

import os
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from types import FrameType

import pytest

from experimaestro.scheduler.remote.client import RemoteStateProviderClient
from experimaestro.scheduler.remote.transport import PipeTransport

from .scenario import ScenarioProvider
from .tui_driver import TuiDriver
from .web_driver import WebDriver

DRIVERS = {"tui": TuiDriver, "web": WebDriver}

#: Interface tested by each driver
INTERFACES = {"tui": "tui", "web": "web", "browser": "web"}

#: Set to run the tests in a real browser too (see ``browser_driver.py``)
BROWSER = bool(os.environ.get("XPM_TEST_BROWSER"))


def _browser_driver():
    if not BROWSER:
        pytest.skip("browser tests are enabled by XPM_TEST_BROWSER=1")
    from .browser_driver import BrowserDriver

    return BrowserDriver


@pytest.fixture
def anyio_backend():
    # Textual runs on asyncio
    return "asyncio"


@pytest.fixture
def provider(tmp_path):
    provider = ScenarioProvider(tmp_path / "workspace")
    yield provider
    # Stop the services a test started
    for services in provider.services.values():
        for service in services:
            service.to_service().stop()


# --- The remote provider, and the fence around its workspace

#: Code that must not access the files of a remote workspace (the interfaces,
#: and what runs on their side for a remote workspace)
FENCED_CODE = tuple(
    f"{os.sep}experimaestro{os.sep}{part}"
    for part in (
        f"tui{os.sep}",
        f"webui{os.sep}",
        f"ui{os.sep}",
        f"logs{os.sep}",
        os.path.join("scheduler", "remote", "client.py"),
        os.path.join("scheduler", "provider_api.py"),
        os.path.join("scheduler", "job_operations.py"),
        os.path.join("scheduler", "service_operations.py"),
        os.path.join("scheduler", "action_operations.py"),
    )
)

#: Audit events of file accesses (the first argument is the path; os.stat is
#: not audited)
FILE_EVENTS = {"open", "os.listdir", "os.scandir", "os.remove", "os.rename"}


@dataclass
class Fence:
    """Records the accesses to the files of a workspace from the fenced
    code, out of the thread of the server"""

    roots: tuple[str, ...]
    server_thread: str
    violations: list[str] = field(default_factory=list)

    def check(self, event: str, args: tuple) -> None:
        if event not in FILE_EVENTS or not args:
            return
        path = args[0]
        if not isinstance(path, (str, bytes, os.PathLike)):
            return  # a file descriptor
        path = os.path.abspath(os.fsdecode(path))
        if not path.startswith(self.roots):
            return
        if threading.current_thread().name == self.server_thread:
            return
        frame: FrameType | None = sys._getframe(2)
        while frame is not None:
            filename = frame.f_code.co_filename
            if any(part in filename for part in FENCED_CODE):
                self.violations.append(
                    f"{event} {path} from {filename}:{frame.f_lineno}"
                )
                raise PermissionError(f"{path}: fenced off (remote workspace)")
            frame = frame.f_back


#: The fence of the running test (audit hooks cannot be removed)
_fence: Fence | None = None


def _audit(event: str, args: tuple) -> None:
    if (fence := _fence) is not None:
        fence.check(event, args)


sys.addaudithook(_audit)


@pytest.fixture(params=["local", "remote"])
def ui_provider(request, provider):
    """The provider the interfaces read: the scenario, or a remote client of
    a server on the scenario"""
    global _fence
    if request.param == "local":
        yield provider
        return
    if (marker := request.node.get_closest_marker("local_provider")) is not None:
        pytest.skip(marker.kwargs["reason"])
    workspace = Path(provider.workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    client = RemoteStateProviderClient(PipeTransport(provider, workspace))
    client._notify_interval = 0.05
    client.connect()
    fence = Fence(
        roots=tuple({f"{workspace}{os.sep}", f"{workspace.resolve()}{os.sep}"}),
        server_thread="PipeServer",
    )
    _fence = fence
    try:
        yield client
    finally:
        _fence = None
        client.disconnect()
    assert not fence.violations, "the interfaces accessed the remote workspace:\n" + (
        "\n".join(fence.violations)
    )


@pytest.fixture(params=[*sorted(DRIVERS), "browser"])
async def ui(request, ui_provider):
    names = {request.param, INTERFACES[request.param]}
    marker = request.node.get_closest_marker("ui")
    if marker is not None and not names & set(marker.args):
        pytest.skip(f"not available through the {request.param} driver")
    provider_name = "remote" if ui_provider.is_remote else "local"
    for gap in request.node.iter_markers("ui_gap"):
        if (names | {provider_name}) & set(gap.args):
            request.node.add_marker(
                pytest.mark.xfail(reason=gap.kwargs["reason"], strict=True)
            )
    driver_class = (
        _browser_driver() if request.param == "browser" else DRIVERS[request.param]
    )
    async with driver_class(ui_provider) as driver:
        yield driver
