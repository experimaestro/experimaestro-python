"""Environment capture utilities for experiment reproducibility

This module provides functions to capture the full Python environment state
when experiments are run, including:
- Git information for editable (development) packages
- Commit of the packages installed from a git repository
- Version information for all installed Python packages
- Run information (hostname, start time) for experiment runs
"""

import json
import os
import sys
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from importlib.metadata import Distribution, distributions
from urllib.parse import urlsplit, urlunsplit
from urllib.request import url2pathname

from experimaestro.utils.git import get_git_info
from experimaestro.utils.atomic import atomic_write_json

logger = logging.getLogger("xpm.environment")


@dataclass
class ExperimentRunInfo:
    """Information about a single experiment run"""

    hostname: str | None = None
    started_at: str | None = None
    ended_at: str | None = None
    status: str | None = None  # 'completed' or 'failed'

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return {
            "hostname": self.hostname,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperimentRunInfo":
        """Create from dictionary"""
        return cls(
            hostname=data.get("hostname"),
            started_at=data.get("started_at"),
            ended_at=data.get("ended_at"),
            status=data.get("status"),
        )


@dataclass
class ExperimentEnvironment:
    """Experiment environment stored in environment.json

    This combines Python environment info with experiment run metadata.
    """

    python_version: str | None = None
    packages: dict[str, str] = field(default_factory=dict)
    editable_packages: dict[str, Any] = field(default_factory=dict)
    git_packages: dict[str, Any] = field(default_factory=dict)
    run: ExperimentRunInfo | None = None
    projects: list[dict[str, Any]] = field(
        default_factory=list
    )  # Git info for projects

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        result: dict[str, Any] = {
            "python_version": self.python_version,
            "packages": self.packages,
            "editable_packages": self.editable_packages,
            "git_packages": self.git_packages,
        }
        if self.run is not None:
            result["run"] = self.run.to_dict()
        if self.projects:
            result["projects"] = self.projects
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperimentEnvironment":
        """Create from dictionary"""
        run_data = data.get("run")
        run = ExperimentRunInfo.from_dict(run_data) if run_data else None
        return cls(
            python_version=data.get("python_version"),
            packages=data.get("packages", {}),
            editable_packages=data.get("editable_packages", {}),
            git_packages=data.get("git_packages", {}),
            run=run,
            projects=data.get("projects", []),
        )

    @classmethod
    def load(cls, path: Path) -> "ExperimentEnvironment":
        """Load from a JSON file"""
        if not path.exists():
            return cls()
        try:
            with path.open("r") as f:
                data = json.load(f)
            return cls.from_dict(data)
        except (json.JSONDecodeError, Exception) as e:
            logger.warning("Failed to read environment.json: %s", e)
            return cls()

    def save(self, path: Path) -> None:
        """Save to a JSON file"""
        atomic_write_json(path, self.to_dict(), indent=2)


def _direct_url(dist: Distribution) -> dict[str, Any]:
    """Where a package was installed from (PEP 610), empty if from an index"""
    content = dist.read_text("direct_url.json")
    if content is None:
        return {}
    try:
        return json.loads(content)
    except json.JSONDecodeError as e:
        logger.debug(
            "Error reading direct_url.json for %s: %s", dist.metadata["Name"], e
        )
        return {}


def _without_credentials(url: str) -> str:
    """Removes the user and password of an HTTP(S) URL (might be a token)"""
    parts = urlsplit(url)
    if not parts.scheme.endswith(("http", "https")):
        return url
    return urlunsplit(parts._replace(netloc=parts.netloc.rpartition("@")[2]))


def _editable_info(name: str, version: str, direct_url: dict[str, Any]) -> dict | None:
    """Version, path and git state of a package in editable mode (otherwise None)"""
    url = direct_url.get("url", "")
    if not direct_url.get("dir_info", {}).get("editable", False):
        return None
    if not url.startswith("file://"):
        return None
    path = Path(url2pathname(url.removeprefix("file://")))
    return {
        "version": version,
        "path": str(path),
        "git": get_git_info(path),
    }


def _git_package_info(version: str, direct_url: dict[str, Any]) -> dict | None:
    """Version, repository and commit of a package from git (otherwise None)"""
    vcs_info = direct_url.get("vcs_info", {})
    if vcs_info.get("vcs") != "git":
        return None
    return {
        "version": version,
        "url": _without_credentials(direct_url.get("url", "")),
        "commit": vcs_info.get("commit_id"),
        "requested_revision": vcs_info.get("requested_revision"),
    }


#: Name, version and PEP 610 information of the installed distributions, by
#: path and modification time of their metadata directory (parsing the
#: metadata of every package takes about 0.1 s)
_DISTRIBUTIONS: dict[tuple[str, int], tuple[str, str, dict[str, Any]]] = {}


def _distribution(dist: Distribution) -> tuple[str, str, dict[str, Any]]:
    path = getattr(dist, "_path", None)
    key = None
    if path is not None:
        try:
            key = (str(path), os.stat(path).st_mtime_ns)
        except OSError:
            pass
        else:
            if (info := _DISTRIBUTIONS.get(key)) is not None:
                return info

    metadata = dist.metadata
    info = (metadata["Name"], metadata["Version"], _direct_url(dist))
    if key is not None:
        _DISTRIBUTIONS[key] = info
    return info


def _distributions() -> list[tuple[str, str, dict[str, Any]]]:
    """Name, version and PEP 610 information of the installed distributions"""
    return [_distribution(dist) for dist in distributions()]


def get_environment_info() -> dict:
    """Capture complete environment information for reproducibility

    Returns:
        Dictionary containing:
        - python_version: Python interpreter version
        - packages: Dict of package_name -> version for all installed packages
        - editable_packages: Dict of package_name -> {version, path, git_info}
          for packages installed in editable mode
        - git_packages: Dict of package_name -> {version, url, commit,
          requested_revision} for packages installed from a git repository
    """
    packages = {}
    editable_packages = {}
    git_packages = {}

    for name, version, direct_url in _distributions():
        packages[name] = version
        if editable := _editable_info(name, version, direct_url):
            editable_packages[name] = editable
        elif git_package := _git_package_info(version, direct_url):
            git_packages[name] = git_package

    return {
        "python_version": ".".join(str(x) for x in sys.version_info[:3]),
        "packages": packages,
        "editable_packages": editable_packages,
        "git_packages": git_packages,
    }


def get_editable_packages_git_info() -> dict:
    """Get git information for all editable packages

    This is a lighter-weight function that only captures git info for
    editable packages, without listing all installed packages.

    Returns:
        Dictionary mapping package_name -> {version, path, git}
        for packages installed in editable mode
    """
    return {
        name: info
        for name, version, direct_url in _distributions()
        if (info := _editable_info(name, version, direct_url))
    }


def get_current_environment() -> ExperimentEnvironment:
    """Get current environment as an ExperimentEnvironment object

    Returns:
        ExperimentEnvironment with current Python version, packages, etc.
    """
    current_info = get_environment_info()
    return ExperimentEnvironment(
        python_version=current_info["python_version"],
        packages=current_info["packages"],
        editable_packages=current_info["editable_packages"],
        git_packages=current_info["git_packages"],
    )


def load_environment_info(path: Path) -> ExperimentEnvironment | None:
    """Load environment information from a JSON file

    Args:
        path: Path to the environment info JSON file

    Returns:
        ExperimentEnvironment if file exists and is valid, None otherwise
    """
    if not path.exists():
        return None

    return ExperimentEnvironment.load(path)
