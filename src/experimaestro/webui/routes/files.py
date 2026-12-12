"""File browser routes for the WebUI: the files of a job or of an experiment run

The files are listed and read through the state provider (``list_dir``,
``read_file_range``), so that they are read where they are: on the remote host
for remote workspaces (through the SSH connection of the monitor, by blocks);
whole files (downloads, images) are copied with rsync when the transport can
(``sync_file``), so that large files do not hold the connection. As for the
logs, the routes are synchronous functions, run by FastAPI in a thread pool.
"""

import dataclasses
import logging
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from urllib.parse import quote

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse, Response

from experimaestro.scheduler.action_operations import run_experiment
from experimaestro.scheduler.remote.protocol import RemoteError
from experimaestro.utils.files import MAX_RANGE
from experimaestro.webui.routes.logs import _check_auth, _int_param

logger = logging.getLogger("xpm.webui.files")

router = APIRouter()

#: Most bytes sent for a file
MAX_FILE_SIZE = 20 * 1024 * 1024

#: HTTP status of the errors raised when reading a file
_ERROR_STATUS = {
    "FileNotFoundError": 404,
    "NotADirectoryError": 400,
    "IsADirectoryError": 400,
    "PermissionError": 403,
    "ValueError": 400,
}


class _BadPath(Exception):
    pass


def _job_folder(request: Request, task_id: str, job_id: str) -> Path:
    job = request.app.state.server.state_provider.get_job(task_id, job_id)
    if job is None or job.path is None:
        raise _BadPath("job not found")
    return Path(job.path)


def _run_folder(request: Request, experiment_id: str) -> Path:
    """The folder of an experiment run (``runId``: the current one by default)"""
    run = run_experiment(
        request.app.state.server.state_provider,
        experiment_id,
        request.query_params.get("runId") or None,
    )
    if run is None:
        raise _BadPath("experiment run not found")
    return Path(run.workdir)


def _requested_path(request: Request, folder: Callable[[], Path]) -> Path:
    """The file given by the ``path`` parameter (relative to the folder, within
    it)"""
    raw = request.query_params.get("path", "")
    relative = PurePosixPath(raw)
    if relative.is_absolute() or ".." in relative.parts:
        raise PermissionError(f"{raw} is not a path in the folder")
    return folder() / relative


def _error(e: Exception, path: str) -> JSONResponse:
    if isinstance(e, _BadPath):
        return JSONResponse({"error": str(e)}, status_code=404)
    name = e.remote_type if isinstance(e, RemoteError) else type(e).__name__
    status = _ERROR_STATUS.get(name or "", 502)
    if status == 502:
        logger.warning("Cannot read %s: %s", path, e)
    return JSONResponse({"error": str(e)}, status_code=status)


@router.get("/api/jobs/{task_id}/{job_id}/files")
def job_files(request: Request, task_id: str, job_id: str):
    """The files of a folder of a job (``path``: relative to the job folder)"""
    return _list_files(request, lambda: _job_folder(request, task_id, job_id))


@router.get("/api/experiments/{experiment_id}/files")
def experiment_files(request: Request, experiment_id: str):
    """The files of a folder of an experiment run (``path``: relative to the
    run folder; ``runId``: the current run by default)"""
    return _list_files(request, lambda: _run_folder(request, experiment_id))


def _list_files(request: Request, folder: Callable[[], Path]) -> Response:
    if not _check_auth(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    provider = request.app.state.server.state_provider
    try:
        path = _requested_path(request, folder)
        entries = provider.list_dir(path)
    except Exception as e:
        return _error(e, request.query_params.get("path", ""))
    return JSONResponse([dataclasses.asdict(entry) for entry in entries])


@router.get("/api/jobs/{task_id}/{job_id}/file")
def job_file(request: Request, task_id: str, job_id: str):
    """The content of a file of a job (``path``: relative to the job folder),
    see :func:`_send_file`"""
    return _send_file(request, lambda: _job_folder(request, task_id, job_id))


@router.get("/api/experiments/{experiment_id}/file")
def experiment_file(request: Request, experiment_id: str):
    """The content of a file of an experiment run (``path``: relative to the
    run folder; ``runId``: the current run by default), see
    :func:`_send_file`"""
    return _send_file(request, lambda: _run_folder(request, experiment_id))


def _send_file(request: Request, folder: Callable[[], Path]) -> Response:
    """The content of a file, whole or its first ``length`` bytes

    The type of the file is given as ``Content-Type``, and its size as
    ``X-File-Size``. A whole file is sent from a local file: the file itself
    for a local workspace, its copy (with rsync) for a remote one. When the
    transport cannot copy files, it is read through the connection by blocks,
    and files larger than :data:`MAX_FILE_SIZE` are then refused (413).
    """
    if not _check_auth(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    provider = request.app.state.server.state_provider
    length = _int_param(request, "length")
    try:
        path = _requested_path(request, folder)
        # Checks the file, and gives its size and type
        first = provider.read_file_range(
            path, 0, 0 if length is None else min(length, MAX_RANGE)
        )
        headers = _file_headers(request, path, first.size)
        media_type = first.mime or "application/octet-stream"
        if length is None:
            local = provider.sync_file(path) if provider.is_remote else path
            if local is not None:
                return FileResponse(local, media_type=media_type, headers=headers)
        wanted = first.size if length is None else min(length, first.size)
        if wanted > MAX_FILE_SIZE:
            return JSONResponse(
                {"error": f"the file is too large ({first.size} bytes)"},
                status_code=413,
            )
        chunks = [first.data]
        read = len(first.data)
        while read < wanted:
            chunk = provider.read_file_range(
                path, read, min(wanted - read, MAX_RANGE)
            ).data
            if not chunk:  # The file was truncated
                break
            chunks.append(chunk)
            read += len(chunk)
    except Exception as e:
        return _error(e, request.query_params.get("path", ""))
    return Response(b"".join(chunks), media_type=media_type, headers=headers)


def _file_headers(request: Request, path: Path, size: int) -> dict[str, str]:
    headers = {
        "X-File-Size": str(size),
        "Cache-Control": "no-store",
        # The files are not pages of the web UI (an HTML or SVG file opened
        # directly must not run scripts in its origin)
        "Content-Security-Policy": "sandbox",
        "X-Content-Type-Options": "nosniff",
    }
    if request.query_params.get("download"):
        headers["Content-Disposition"] = (
            f"attachment; filename*=UTF-8''{quote(path.name)}"
        )
    return headers
