"""Git utilities for tracking repository state during experiments

This module provides functions to capture git repository information
when experiments are run, enabling reproducibility by recording
which code version was used.
"""

import subprocess
from pathlib import Path
import logging

logger = logging.getLogger("xpm.git")


def get_git_info(cwd: Path | None = None) -> dict | None:
    """Get git repository information for a directory

    Args:
        cwd: Working directory to check (defaults to current working directory)

    Returns:
        Dictionary with git info if in a git repository, None otherwise.
        The dictionary contains:
        - path: Root of the repository
        - commit: Full commit hash (40 characters)
        - commit_short: Short commit hash (7 characters)
        - branch: Current branch name (None if detached HEAD)
        - dirty: True if working directory has uncommitted changes
        - message: First line of commit message
        - author: Author of the commit
        - date: Commit date in ISO format
    """
    if cwd is None:
        cwd = Path.cwd()

    def git(*args: str, check: bool = True) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, cwd=cwd, check=check
        )

    try:
        # Root of the repository (fails outside of a work tree)
        result = git("rev-parse", "--show-toplevel", check=False)
        if result.returncode != 0:
            logger.debug("Not a git repository: %s", cwd)
            return None
        path = result.stdout.strip()

        # Commit (fails if there is no commit yet)
        fields = git(
            "log", "-1", "--format=%H%x00%h%x00%s%x00%an <%ae>%x00%aI"
        ).stdout.rstrip("\n")
        commit, commit_short, message, author, date = fields.split("\0")

        # Branch (None for a detached HEAD) and uncommitted changes, including
        # untracked files
        branch = None
        dirty = False
        for line in git("status", "--porcelain=v2", "--branch").stdout.splitlines():
            if line.startswith("# branch.head "):
                head = line.removeprefix("# branch.head ")
                branch = None if head == "(detached)" else head
            elif not line.startswith("#"):
                dirty = True

        return {
            "path": path,
            "commit": commit,
            "commit_short": commit_short,
            "branch": branch,
            "dirty": dirty,
            "message": message,
            "author": author,
            "date": date,
        }

    except FileNotFoundError:
        logger.debug("Git command not found")
        return None
    except subprocess.CalledProcessError as e:
        logger.warning("Error getting git info: %s", e)
        return None
