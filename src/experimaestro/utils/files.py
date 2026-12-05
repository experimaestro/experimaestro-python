"""The files of a folder, as shown by the file browser of the web UI

The type of the files (MIME) is detected from their content by the ``file``
command (where the files are: on the remote host for remote workspaces), or
guessed from their name when it is not available.
"""

import logging
import mimetypes
import os
import shutil
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path

from pydantic import Base64Bytes

logger = logging.getLogger("xpm.files")

#: Most bytes read by :func:`read_file_range`
MAX_RANGE = 1024 * 1024

#: Files given at once to the ``file`` command
FILE_BATCH = 200

#: Seconds the ``file`` command may take for a batch
FILE_TIMEOUT = 10

#: Types of the extensions :mod:`mimetypes` may not know
EXTENSION_TYPES = {
    ".jsonl": "application/jsonl",
    ".ndjson": "application/jsonl",
    ".tsv": "text/tab-separated-values",
    ".csv": "text/csv",
    ".log": "text/plain",
    ".out": "text/plain",
    ".err": "text/plain",
    ".yaml": "application/yaml",
    ".yml": "application/yaml",
    ".md": "text/markdown",
}

#: Other names of the types (given by some versions of the ``file`` command)
TYPE_ALIASES = {
    "application/x-ndjson": "application/jsonl",
    "application/ndjson": "application/jsonl",
}

#: Types too generic to be kept when the name tells more (e.g. ``text/plain``
#: for a CSV file)
GENERIC_TYPES = {
    "text/plain",
    "application/octet-stream",
    "inode/x-empty",
    "application/x-empty",
    "application/json",  # for a JSON lines file
}


@dataclass
class FileEntry:
    """A file (or folder) of a folder"""

    name: str
    #: ``dir`` or ``file`` (symbolic links are followed)
    kind: str
    size: int
    #: Modification time (seconds since the epoch)
    mtime: float
    #: MIME type (None for folders)
    mime: str | None = None


@dataclass
class FileRange:
    """Bytes of a file"""

    #: Size of the whole file
    size: int
    data: Base64Bytes
    #: MIME type (when read from the start of the file)
    mime: str | None = None


def guess_mime_type(name: str) -> str | None:
    """The type of a file, from its name"""
    suffix = Path(name).suffix.lower()
    if suffix in EXTENSION_TYPES:
        return EXTENSION_TYPES[suffix]
    return mimetypes.guess_type(name, strict=False)[0]


def _run_file(folder: Path, names: list[str]) -> dict[str, str]:
    """Types of files of a folder, detected by the ``file`` command"""
    process = subprocess.run(
        ["file", "--mime-type", "--print0", "--", *names],
        cwd=folder,
        capture_output=True,
        timeout=FILE_TIMEOUT,
        check=False,
    )
    detected = {}
    for line in process.stdout.decode(errors="replace").splitlines():
        # "<name>\0: <type>"; other lines (e.g. one per architecture of a
        # universal binary) have no \0
        name, sep, rest = line.partition("\0")
        if sep:
            mime = rest.removeprefix(":").strip()
            detected[name] = TYPE_ALIASES.get(mime, mime)
    return detected


def detect_mime_types(folder: Path, names: list[str]) -> dict[str, str | None]:
    """Types of files of a folder: detected from their content by the
    ``file`` command, unless the type it gives is generic and the name tells
    more"""
    detected: dict[str, str] = {}
    # Names that cannot be told apart in the output of file
    usable = [name for name in names if "\n" not in name and "\0" not in name]
    if usable and shutil.which("file") is not None:
        for start in range(0, len(usable), FILE_BATCH):
            try:
                detected.update(_run_file(folder, usable[start : start + FILE_BATCH]))
            except (OSError, subprocess.SubprocessError) as e:
                logger.debug("Cannot detect the file types in %s: %s", folder, e)
                break

    types: dict[str, str | None] = {}
    for name in names:
        mime = detected.get(name)
        if mime is None or mime in GENERIC_TYPES or mime.startswith("cannot"):
            mime = guess_mime_type(name) or mime
        types[name] = None if mime is None or mime.startswith("cannot") else mime
    return types


def list_dir(path: Path) -> list[FileEntry]:
    """The files of a folder, folders first, then by name"""
    entries: list[FileEntry] = []
    with os.scandir(path) as scan:
        for found in scan:
            try:
                info = found.stat()  # follows symbolic links
            except OSError:
                # A broken symbolic link
                info = found.stat(follow_symlinks=False)
            kind = "dir" if stat.S_ISDIR(info.st_mode) else "file"
            entries.append(
                FileEntry(found.name, kind, info.st_size, info.st_mtime, None)
            )
    files = [entry.name for entry in entries if entry.kind == "file"]
    types = detect_mime_types(path, files)
    for entry in entries:
        if entry.kind == "file":
            entry.mime = types[entry.name]
    entries.sort(key=lambda entry: (entry.kind != "dir", entry.name.lower()))
    return entries


def read_file_range(path: Path, offset: int, length: int) -> FileRange:
    """Bytes of a file (at most :data:`MAX_RANGE`); the type of the file is
    given when reading from its start"""
    if offset < 0 or length < 0:
        raise ValueError("The offset and the length must be positive")
    with path.open("rb") as f:
        size = os.fstat(f.fileno()).st_size
        f.seek(offset)
        data = f.read(min(length, MAX_RANGE))
    mime = None
    if offset == 0:
        mime = detect_mime_types(path.parent, [path.name])[path.name]
    return FileRange(size, data, mime)
