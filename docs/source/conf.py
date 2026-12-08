# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# Mock mkdocs module if not installed (mkdocs is only needed for mkdocs builds)
import json
import re
import sys
from pathlib import Path
from unittest.mock import MagicMock
from urllib.parse import quote

try:
    import mkdocs  # noqa: F401
except ImportError:
    sys.modules["mkdocs"] = MagicMock()
    sys.modules["mkdocs.config"] = MagicMock()
    sys.modules["mkdocs.config.config_options"] = MagicMock()
    sys.modules["mkdocs.structure"] = MagicMock()
    sys.modules["mkdocs.structure.pages"] = MagicMock()
    sys.modules["mkdocs.plugins"] = MagicMock()

import experimaestro

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "Experimaestro"
copyright = "2024, Benjamin Piwowarski"
author = "Benjamin Piwowarski"
release = experimaestro.__version__

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    # Custom experimaestro extension for Config/Task documentation
    "experimaestro.sphinx",
    # Markdown support
    "myst_parser",
    # Theme
    "sphinx_rtd_theme",
    # API documentation
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    # Cross-project linking
    "sphinx.ext.intersphinx",
    # Google/NumPy style docstrings
    "sphinx.ext.napoleon",
    # Auto-link code in code blocks to documentation
    "sphinx_codeautolink",
    # Copy button for code blocks
    "sphinx_copybutton",
]

# Optional dependencies of documented modules (not installed with the docs)
autodoc_mock_imports = ["huggingface_hub"]

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# The root document.
root_doc = "index"

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
exclude_patterns: list[str] = []

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "sphinx_rtd_theme"

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ["_static"]
html_css_files = ["custom.css"]

# Add an "Edit on GitHub" link at the top of every page (sphinx_rtd_theme).
html_context = {
    "display_github": True,
    "github_user": "experimaestro",
    "github_repo": "experimaestro-python",
    "github_version": "master",
    "conf_py_path": "/docs/source/",
}

# -- Intersphinx configuration -----------------------------------------------
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
}

# -- MyST Parser configuration -----------------------------------------------
# Enable colon fence for compatibility with MkDocs admonitions
myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "substitution",
]

# {{ version_badge }} in Markdown pages expands to a badge with the documented
# version (shields.io escapes "-" and "_" by doubling them)
_badge_version = quote(release.replace("-", "--").replace("_", "__"))
myst_substitutions = {
    "version_badge": (
        f"![version {release}]"
        f"(https://img.shields.io/badge/version-{_badge_version}-blue)"
    )
}

# Enable heading anchors for cross-reference support (down to H4)
myst_heading_anchors = 4

# The anchor of a heading is its identifier in the HTML page, so that the
# fragment of a link (`page.md#anchor`) is also valid in the URL of the page
# (announcements/post.py relies on it)
myst_heading_slug_func = "docutils.nodes.make_id"

# The "title" of the front matter is the page title (used by the announcements)
myst_title_to_header = True

# -- Announcements ------------------------------------------------------------
# The pages of announcements/ are also posted as GitHub discussions by
# announcements/post.py (at the root of the repository), which records them in
# posted.json: the pages posted end with a link to their discussion

_POSTED = Path(__file__).parents[2] / "announcements" / "posted.json"


_SINCE_RE = re.compile(
    r"\A(---\n.*?^since: *\"?([\w.]+)\"? *\n.*?^---\n)", re.MULTILINE | re.DOTALL
)
_TITLE_RE = re.compile(r"^title: *\"?(.+?)\"? *$", re.MULTILINE)
_LIST_MARKER = "% announcements"


def _announcements_list(app) -> str:
    """The announcements, from the latest version to the earliest"""
    entries = []
    for path in sorted((Path(app.srcdir) / "announcements").glob("[0-9]*.md")):
        app.env.note_dependency(str(path))
        text = path.read_text(encoding="utf-8")
        since = match[2] if (match := _SINCE_RE.match(text)) else "0"
        version = tuple(int(part) for part in re.findall(r"\d+", since))
        entries.append((version, since, path.stem, _TITLE_RE.search(text)[1]))
    # Stable sort: the announcements of a version keep the order of the files
    entries.sort(key=lambda entry: entry[0], reverse=True)

    items = "\n".join(
        f"- [{title}]({stem}.md), *since v{since}*" for _, since, stem, title in entries
    )
    names = "\n".join(stem for _, _, stem, _ in entries)
    return f"{items}\n\n```{{toctree}}\n:hidden:\n\n{names}\n```\n"


def _announcement(app, docname: str, source: list[str]):
    """Adds the version of an announcement and the link to its discussion,
    and the list of announcements to their index"""
    folder, _, name = docname.rpartition("/")
    if folder != "announcements":
        return

    if name == "index":
        source[0] = source[0].replace(_LIST_MARKER, _announcements_list(app))
        return

    # The version of the front matter ("since"), below the title
    if match := _SINCE_RE.match(source[0]):
        source[0] = f"{match[1]}\n*Since v{match[2]}*\n\n{source[0][match.end() :]}"

    if _POSTED.is_file():
        app.env.note_dependency(str(_POSTED))
        posted = json.loads(_POSTED.read_text(encoding="utf-8"))
        if entry := posted.get(f"{name}.md"):
            source[0] = (
                f"{source[0].rstrip()}\n\n---\n\n"
                f"*[Discuss this announcement on GitHub]({entry['url']}).*\n"
            )


def _announcements_outdated(app, env, added, changed, removed) -> list[str]:
    """The index lists the announcements: read it again when one is added or removed"""
    if any(name.startswith("announcements/") for name in added | removed):
        return ["announcements/index"]
    return []


def setup(app):
    app.connect("source-read", _announcement)
    app.connect("env-get-outdated", _announcements_outdated)
