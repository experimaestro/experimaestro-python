"""The layers of the state provider interface (see
:mod:`experimaestro.scheduler.provider_api`): what the UIs call works the
same for a remote workspace

Completed at run time by the UI tests on a remote provider
(``tests/ui/conftest.py``: the workspace is fenced off from the UIs).
"""

import ast
import inspect
import textwrap

from experimaestro.scheduler.provider_api import ClientSide, Derived, RemoteAPI
from experimaestro.scheduler.remote.client import (
    RemoteStateProviderClient,
    SSHStateProviderClient,
)
from experimaestro.scheduler.remote.remote_method import remote_methods
from experimaestro.scheduler.state_provider import StateProvider

LAYERS = (RemoteAPI, ClientSide, Derived)


def public_names(cls: type) -> set[str]:
    return {
        name
        for name in dir(cls)
        if not name.startswith("_") and not name.isupper()  # constants
    }


def declared_by(name: str) -> type:
    """The class first declaring a member of the state providers"""
    return next(cls for cls in reversed(StateProvider.__mro__) if name in vars(cls))


def test_every_method_is_in_a_layer():
    """Each public method of the state providers is declared by a layer: its
    working for remote workspaces is told by where it is declared"""
    unclassified = {
        name for name in public_names(StateProvider) if declared_by(name) not in LAYERS
    }
    assert not unclassified, (
        f"declare {sorted(unclassified)} in RemoteAPI (with @remote), "
        "ClientSide or Derived (provider_api.py)"
    )


def test_remote_api_is_what_the_server_answers():
    """The requests are the public methods of RemoteAPI: the actions declared
    @remote there, and the cached queries whose _fetch_* hook is"""
    declared = {
        name for name in public_names(StateProvider) if declared_by(name) is RemoteAPI
    }
    answered = {spec.server_attr for spec in remote_methods().values()}
    assert declared == answered


def test_derived_uses_the_public_interface_only():
    """The derived methods use the layers above through their public methods
    (the type checker sees nothing else; this catches what it lets through,
    e.g. getattr)"""
    own = set(vars(Derived))
    for name, member in vars(Derived).items():
        function = getattr(member, "__func__", member)
        if not inspect.isfunction(function):
            continue
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in ("self", "cls", "Derived")
                and node.attr.startswith("_")
            ):
                assert node.attr in own, f"Derived.{name} uses {node.attr}"
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) in (
                "getattr",
                "hasattr",
                "vars",
            ):
                raise AssertionError(f"Derived.{name} calls {node.func.id}")


def test_remote_client_overrides_client_side_only():
    """The remote client answers the requests with the generated methods
    (sending them to the server), and the derived methods as the local
    providers do: it only implements the client side"""
    for cls in (RemoteStateProviderClient, SSHStateProviderClient):
        for name in public_names(StateProvider) & set(vars(cls)):
            layer = declared_by(name)
            member = vars(cls)[name]
            if layer is RemoteAPI:
                continue  # checked on the _fetch_* hooks and the actions
            assert layer is ClientSide, f"{cls.__name__} overrides {name}"
        for spec in remote_methods().values():
            member = vars(RemoteStateProviderClient).get(spec.attr)
            assert getattr(member, "__remote_proxy__", None) is spec, (
                f"{spec.attr} is not sent to the server"
            )
