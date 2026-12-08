#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["pyyaml>=6", "docutils"]
# ///
# A command line tool: printing is intended
# ruff: noqa: T201
"""Post the announcements of the documentation as GitHub Discussions.

The announcements are the ``NN-slug.md`` pages of ``docs/source/announcements``.
Each starts with a YAML front matter block giving the discussion ``title``,
its ``category`` (default: ``announcements``) and the ``docs_version`` its
links point to (default: ``stable``; use ``latest`` when announcing what is
not released yet); ``since`` is only used by the documentation. The rest of
the file is the discussion body.

The pages are written for the documentation: their relative links to other
pages (``../cli.md#anchor``) are posted as links to the online documentation,
the other relative links (images) as links to the files on GitHub, and the
links to a section of the page (``#anchor``, the identifier of the section in
the HTML page) with the anchor GitHub gives to its heading.

Discussions are created with ``gh api graphql``, so ``gh`` must be logged in
with an account that can create discussions in the repository.

Without ``--post``, nothing is created: the announcement is only shown (dry
run). What was posted is recorded in ``posted.json``, and an announcement is
never posted twice.

Examples::

    ./post.py --list            # the announcements, and which were posted
    ./post.py --next            # dry run of the next announcement
    ./post.py --next --post     # post it
    ./post.py 03-remote-workspaces.md --post
"""

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import yaml
from docutils.nodes import make_id

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent / "docs" / "source"
FOLDER = DOCS / "announcements"
POSTED = HERE / "posted.json"
OWNER, NAME = "experimaestro", "experimaestro-python"
DEFAULT_CATEGORY = "announcements"
DEFAULT_DOCS_VERSION = "stable"
DOCS_URL = "https://experimaestro-python.readthedocs.io/en"
RAW_URL = f"https://raw.githubusercontent.com/{OWNER}/{NAME}/master/docs/source"
FILE_RE = re.compile(r"^\d\d-.+\.md$")
FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
# A fenced code block
CODE = r"^(?P<fence>```+|~~~+).*?^(?P=fence)[ \t]*$"
CODE_RE = re.compile(CODE, re.DOTALL | re.MULTILINE)
# A fenced code block (kept as is), or the target of a link or image
LINK_RE = re.compile(
    rf"(?P<code>{CODE})|\]\((?P<target>[^()\s]+)\)", re.DOTALL | re.MULTILINE
)
HEADING_RE = re.compile(r"^#+ +(.+?) *$", re.MULTILINE)

REPOSITORY_QUERY = """
query($owner: String!, $name: String!) {
  repository(owner: $owner, name: $name) {
    id
    hasDiscussionsEnabled
    discussionCategories(first: 50) { nodes { id name slug } }
  }
}
"""

CREATE_MUTATION = """
mutation($repositoryId: ID!, $categoryId: ID!, $title: String!, $body: String!) {
  createDiscussion(input: {
    repositoryId: $repositoryId, categoryId: $categoryId,
    title: $title, body: $body
  }) {
    discussion { url number }
  }
}
"""


@dataclass
class Announcement:
    path: Path
    title: str
    category: str
    body: str

    @property
    def name(self) -> str:
        return self.path.name


def github_anchors(body: str) -> dict[str, str]:
    """The anchor GitHub gives to each heading, by its anchor in the documentation

    They differ, e.g. "Upgrading from 2.x" is ``upgrading-from-2-x`` in the
    documentation (the identifier in the HTML page) and ``upgrading-from-2x``
    on GitHub.
    """
    headings = HEADING_RE.findall(CODE_RE.sub("", body))
    return {
        make_id(heading): re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")
        for heading in headings
    }


def absolute_target(
    target: str, path: Path, docs_version: str, anchors: dict[str, str]
) -> str:
    """The URL of a link target of a documentation page

    Links to documentation pages go to the online documentation, links to
    other files (images) to the file on GitHub, links within the page to the
    anchor GitHub gives to the heading; URLs are kept.
    """
    if re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:", target):
        return target
    if target.startswith("#"):
        if target[1:] not in anchors:
            raise SystemExit(f"{path.name}: no heading for the link {target}")
        return f"#{anchors[target[1:]]}"
    file, _, fragment = target.partition("#")
    resolved = (path.parent / file).resolve()
    if not resolved.is_file() or not resolved.is_relative_to(DOCS):
        raise SystemExit(f"{path.name}: {target} is not a file of the documentation")
    relative = resolved.relative_to(DOCS)
    if relative.suffix != ".md":
        return f"{RAW_URL}/{relative.as_posix()}"
    url = f"{DOCS_URL}/{docs_version}/{relative.with_suffix('.html').as_posix()}"
    return f"{url}#{fragment}" if fragment else url


def absolute_links(body: str, path: Path, docs_version: str) -> str:
    """Makes the relative links of a documentation page absolute"""

    anchors = github_anchors(body)

    def replace(match: re.Match) -> str:
        if match["code"]:
            return match[0]
        target = absolute_target(match["target"], path, docs_version, anchors)
        return f"]({target})"

    return LINK_RE.sub(replace, body)


def parse(path: Path) -> Announcement:
    text = path.read_text(encoding="utf-8")
    match = FRONT_MATTER_RE.match(text)
    if not match:
        raise SystemExit(f"{path.name}: no front matter (--- ... ---) at the start")
    meta = yaml.safe_load(match.group(1)) or {}
    if not meta.get("title"):
        raise SystemExit(f"{path.name}: the front matter has no title")
    docs_version = str(meta.get("docs_version") or DEFAULT_DOCS_VERSION)
    body = absolute_links(text[match.end() :].strip() + "\n", path, docs_version)
    return Announcement(
        path=path,
        title=str(meta["title"]),
        category=str(meta.get("category") or DEFAULT_CATEGORY),
        body=body,
    )


def announcements() -> list[Announcement]:
    files = sorted(p for p in FOLDER.iterdir() if FILE_RE.match(p.name))
    return [parse(p) for p in files]


def load_posted() -> dict[str, dict]:
    if POSTED.exists():
        return json.loads(POSTED.read_text(encoding="utf-8"))
    return {}


def save_posted(posted: dict[str, dict]) -> None:
    POSTED.write_text(json.dumps(posted, indent=2, sort_keys=True) + "\n")


def graphql(query: str, **variables: str) -> dict:
    """Runs a GraphQL query with ``gh api graphql`` (string variables)."""
    command = ["gh", "api", "graphql", "-f", f"query={query}"]
    for key, value in variables.items():
        # -f: raw string, never interpreted (no @file, no type conversion)
        command += ["-f", f"{key}={value}"]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"gh api graphql failed:\n{result.stderr.strip()}")
    data = json.loads(result.stdout)
    if data.get("errors"):
        raise SystemExit(f"GraphQL errors: {json.dumps(data['errors'], indent=2)}")
    return data["data"]


def lookup(category: str) -> tuple[str, str]:
    """Returns the ids of the repository and of the discussion category."""
    repository = graphql(REPOSITORY_QUERY, owner=OWNER, name=NAME)["repository"]
    if not repository["hasDiscussionsEnabled"]:
        raise SystemExit(f"Discussions are not enabled on {OWNER}/{NAME}")
    categories = repository["discussionCategories"]["nodes"]
    wanted = category.casefold()
    for node in categories:
        if wanted in (node["slug"].casefold(), node["name"].casefold()):
            return repository["id"], node["id"]
    known = ", ".join(node["slug"] for node in categories)
    raise SystemExit(f"Unknown discussion category {category!r} (known: {known})")


def show_list(items: list[Announcement], posted: dict[str, dict]) -> None:
    for item in items:
        if entry := posted.get(item.name):
            status = f"posted {entry['date']}  {entry['url']}"
        else:
            status = "not posted"
        print(f"{item.name:40} {status}")
        print(f"    {item.title}  [{item.category}]")


def publish(item: Announcement, posted: dict[str, dict], post: bool) -> None:
    if item.name in posted:
        raise SystemExit(
            f"{item.name} was already posted: {posted[item.name]['url']}"
            f" (remove it from {POSTED.name} to post it again)"
        )

    # Read-only lookup, also in a dry run: checks the category exists
    repository_id, category_id = lookup(item.category)

    print(f"File:     {item.name}")
    print(f"Title:    {item.title}")
    print(f"Category: {item.category} ({category_id})")
    print(f"Body:     {len(item.body)} characters")
    print("-" * 72)
    print(item.body)
    print("-" * 72)

    if not post:
        print("Dry run: nothing was posted (use --post to create the discussion)")
        return

    data = graphql(
        CREATE_MUTATION,
        repositoryId=repository_id,
        categoryId=category_id,
        title=item.title,
        body=item.body,
    )
    discussion = data["createDiscussion"]["discussion"]
    posted[item.name] = {
        "title": item.title,
        "url": discussion["url"],
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    save_posted(posted)
    print(f"Posted: {discussion['url']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("file", nargs="?", help="the announcement to post")
    which.add_argument(
        "--next", action="store_true", help="the next announcement not posted yet"
    )
    which.add_argument(
        "--list", action="store_true", help="list the announcements and their status"
    )
    parser.add_argument(
        "--post",
        action="store_true",
        help="really create the discussion (default: dry run)",
    )
    args = parser.parse_args()

    items = announcements()
    posted = load_posted()

    if args.list:
        show_list(items, posted)
        return

    if args.next:
        pending = [item for item in items if item.name not in posted]
        if not pending:
            print("All the announcements were posted")
            return
        item = pending[0]
    else:
        name = Path(args.file).name
        matches = [item for item in items if item.name == name]
        if not matches:
            raise SystemExit(f"No announcement {name} in {FOLDER}")
        item = matches[0]

    publish(item, posted, args.post)


if __name__ == "__main__":
    sys.exit(main())
