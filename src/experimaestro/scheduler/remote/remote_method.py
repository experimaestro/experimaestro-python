"""Methods of the state providers that remote clients call on the server

A method of :class:`~experimaestro.scheduler.state_provider.StateProvider`
(or of :class:`~experimaestro.scheduler.state_provider.OfflineStateProvider`)
declared with :func:`remote` is answered, for a remote workspace, by the
server: the server handles it by calling the method on its own provider, and
the remote client gets a method sending the request (see
:func:`~experimaestro.scheduler.remote.client.RemoteStateProviderClient`). The
arguments and the answer are encoded following the type hints of the
declaration, by pydantic (see :mod:`~experimaestro.scheduler.remote.codec`).

A cached query (``get_jobs``) is declared on the hook that reads its answer on
a cache miss (``_fetch_jobs``): the client keeps answering from its cache,
and asks the server -- which answers from its own cache -- only on a miss::

    @remote
    def _fetch_jobs(self, experiment_id: str | None, ...) -> list[BaseJob]:
        ...  # local implementation (called get_jobs on the server)

The method body is the local implementation, used by local providers.
"""

import inspect
import typing
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache, cached_property
from typing import Any

from pydantic import TypeAdapter
from pydantic.errors import PydanticSchemaGenerationError

from experimaestro.scheduler.remote import codec

#: Marks the default of :attr:`RemoteMethodSpec.missing_job`
RAISE = object()


@dataclass
class RemoteMethodSpec:
    """A method answered by the remote server (see :func:`remote`)"""

    #: Name of the request
    name: str
    #: Method of the client sending the request
    attr: str
    #: Method of the server's provider answering it
    server_attr: str
    function: Callable
    #: Answer when a job given as argument does not exist (raises otherwise)
    missing_job: Any = RAISE
    #: Whether the request changes the workspace (unless its ``perform``
    #: argument is false): the client then drops its cached answers, as the
    #: local providers do
    mutates: bool = False
    #: Whether the method returns an iterator, whose items are sent as they
    #: come (partial answers, see the server); the answer type is then the
    #: type of the items
    stream: bool = False
    #: Encoding options (e.g. ``experiments="summary"``)
    options: dict[str, Any] = field(default_factory=dict)

    @cached_property
    def signature(self) -> inspect.Signature:
        signature = inspect.signature(self.function)
        parameters = list(signature.parameters.values())[1:]  # self
        return signature.replace(parameters=parameters)

    @cached_property
    def hints(self) -> dict[str, Any]:
        """Type hints of the parameters and of the answer (``return``)"""
        return typing.get_type_hints(
            self.function, localns=_namespace(), include_extras=True
        )

    @cached_property
    def returns_entities(self) -> bool:
        """Whether the answer holds jobs or experiments (read into the
        client's caches as they are received)"""
        return codec.contains_entities(self.hints.get("return", Any))

    @cached_property
    def adapters(self) -> dict[str, TypeAdapter]:
        """Encoders/decoders of the parameters and of the answer (``return``)

        Raises:
            TypeError: when a parameter or the answer cannot be encoded
        """
        hints = self.hints
        adapters = {}
        for name, parameter in self.signature.parameters.items():
            if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
                raise TypeError(f"{self.attr}: *{name} is not supported")
            if name not in hints:
                raise TypeError(f"{self.attr}: no type hint for {name}")
            adapters[name] = self._adapter(hints[name], f"{self.attr}({name})")
        if "return" not in hints:
            raise TypeError(f"{self.attr}: no type hint for the answer")
        answer = hints["return"]
        if self.stream:
            # Iterator[X]: the answers are the items
            (answer,) = typing.get_args(answer)
        adapters["return"] = self._adapter(answer, f"{self.attr} answer")
        return adapters

    @staticmethod
    def _adapter(hint, where: str) -> TypeAdapter:
        try:
            return TypeAdapter(hint)
        except PydanticSchemaGenerationError as e:
            raise TypeError(f"{where}: cannot encode {hint}") from e

    def encode_arguments(
        self, arguments: dict[str, Any], context: codec.CodecContext
    ) -> dict[str, Any]:
        """The parameters of the request"""
        adapters = self.adapters
        return {
            name: adapters[name].dump_python(
                value, mode="json", context=context, warnings="error"
            )
            for name, value in arguments.items()
        }

    def decode_arguments(
        self, params: dict[str, Any], context: codec.CodecContext
    ) -> dict[str, Any]:
        """The arguments of the method, from the parameters of a request"""
        adapters = self.adapters
        arguments = {}
        for name, parameter in self.signature.parameters.items():
            if name in params:
                arguments[name] = adapters[name].validate_python(
                    params[name], context=context
                )
            elif parameter.default is parameter.empty:
                raise TypeError(f"{self.name}: {name} is required")
        return arguments

    def encode_answer(self, value: Any, context: codec.CodecContext) -> Any:
        # A value not matching the type hint is an error (the other side
        # would not decode it)
        return self.adapters["return"].dump_python(
            value, mode="json", context=context, warnings="error"
        )

    def decode_answer(self, raw: Any, context: codec.CodecContext) -> Any:
        return self.adapters["return"].validate_python(raw, context=context)


def remote(
    function: Callable | None = None,
    *,
    server: str | None = None,
    missing_job: Any = RAISE,
    mutates: bool = False,
    stream: bool = False,
    **options,
):
    """Declares a method answered by the remote server

    Args:
        server: Method of the server's provider answering the request; by
            default, the method itself, or ``get_X`` for a ``_fetch_X`` hook.
            It names the request too.
        missing_job: Answer when a job given as argument does not exist on
            the server (by default, the request fails)
        mutates: Whether the request changes the workspace (see
            :attr:`RemoteMethodSpec.mutates`)
        stream: Whether the method returns an iterator, whose items are sent
            as they come (see :attr:`RemoteMethodSpec.stream`); for a server
            that does not handle the request (an older version), the client
            calls the method body instead (which may send other requests)
        options: Encoding options (see the server)
    """

    def decorate(function: Callable) -> Callable:
        attr = function.__name__
        if server is not None:
            server_attr = server
        elif attr.startswith("_fetch_"):
            server_attr = "get_" + attr.removeprefix("_fetch_")
        else:
            server_attr = attr
        spec = RemoteMethodSpec(
            name=server_attr,
            attr=attr,
            server_attr=server_attr,
            function=function,
            missing_job=missing_job,
            mutates=mutates,
            stream=stream,
            options=options,
        )
        setattr(function, "__remote__", spec)
        return function

    if function is not None:
        return decorate(function)
    return decorate


@cache
def _namespace() -> dict[str, Any]:
    """Names the type hints of the declarations may use (imported under
    TYPE_CHECKING by their modules)"""
    from experimaestro.carbon.base import CarbonAggregateData
    from experimaestro.scheduler import interfaces, provider_api, state_provider
    from experimaestro.scheduler.state_status import WarningEvent

    return {
        **vars(interfaces),
        **vars(provider_api),
        **vars(state_provider),
        "CarbonAggregateData": CarbonAggregateData,
        "WarningEvent": WarningEvent,
        "WorkspacePath": codec.WorkspacePath,
    }


@cache
def remote_methods() -> dict[str, RemoteMethodSpec]:
    """The remote methods, by request name (checked once)"""
    from experimaestro.scheduler.state_provider import OfflineStateProvider

    specs: dict[str, RemoteMethodSpec] = {}
    for cls in reversed(OfflineStateProvider.__mro__):
        for value in vars(cls).values():
            if (spec := getattr(value, "__remote__", None)) is not None:
                spec.adapters  # checks the hints
                specs[spec.name] = spec
    return specs
