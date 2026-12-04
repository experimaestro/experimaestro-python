"""Encoding of the arguments and answers of the remote methods

The values are encoded to (and decoded from) JSON by pydantic, following the
type hints of the remote methods (see
:mod:`~experimaestro.scheduler.remote.remote_method`): JSON values,
containers, ``X | None``, ``datetime``, dataclasses (and events),
``Base64Bytes``, ...

The values whose encoding depends on the side of the connection go through
the :class:`CodecContext` given to pydantic (``context``):

- jobs, experiments and services (the *entities*, see
  :func:`entity_schema`): the client sends a job by its identifiers, which the
  server reads back with ``get_job``; the server answers with the state of the
  entities, which the client reads into its cached instances;
- :data:`WorkspacePath`: a path of the workspace, sent relative to it (the
  server refuses a path outside of it).
"""

import enum
import typing
from pathlib import Path
from typing import Annotated, Any

from pydantic import PlainSerializer, PlainValidator
from pydantic_core import core_schema


class Entity(enum.Enum):
    """The values that a provider owns (and caches)"""

    JOB = "job"
    EXPERIMENT = "experiment"
    SERVICE = "service"


class CodecContext:
    """What the side of the connection encoding or decoding values decides

    Given to pydantic as ``context``; the client and the server each
    implement it.
    """

    def encode_entity(self, kind: Entity, value: Any) -> Any:
        raise NotImplementedError

    def decode_entity(self, kind: Entity, raw: Any) -> Any:
        raise NotImplementedError

    def encode_path(self, path: Path) -> str:
        return path.as_posix()

    def decode_path(self, raw: str) -> Path:
        return Path(raw)


def _context(info) -> CodecContext:
    context = info.context
    if not isinstance(context, CodecContext):
        raise TypeError("Remote values are encoded with a CodecContext")
    return context


def entity_schema(kind: Entity) -> core_schema.CoreSchema:
    """The pydantic schema of an entity (``__get_pydantic_core_schema__`` of
    the job, experiment and service classes)"""
    return core_schema.with_info_plain_validator_function(
        lambda raw, info: _context(info).decode_entity(kind, raw),
        serialization=core_schema.plain_serializer_function_ser_schema(
            lambda value, info: _context(info).encode_entity(kind, value),
            info_arg=True,
        ),
    )


#: A path of the workspace: local providers use it as it is; remote ones send
#: it relative to the workspace, and the server refuses a path outside of it
WorkspacePath = Annotated[
    Path,
    PlainValidator(lambda raw, info: _context(info).decode_path(raw)),
    PlainSerializer(lambda path, info: _context(info).encode_path(Path(path))),
]


def contains_entities(hint) -> bool:
    """Whether values of this hint hold jobs or experiments (which the client
    reads into its caches as the answers are received)"""
    from experimaestro.scheduler.interfaces import BaseExperiment, BaseJob

    if isinstance(hint, type) and issubclass(hint, (BaseJob, BaseExperiment)):
        return True
    return any(contains_entities(arg) for arg in typing.get_args(hint))
