# Announcements

A series of GitHub Discussions announcing experimaestro 3.0 (and what changed since 2.0),
posted one at a time in the *Announcements* category of
[experimaestro/experimaestro-python](https://github.com/experimaestro/experimaestro-python/discussions).

- `NN-slug.md`: one announcement each, posted in the order of `NN`. The file
  starts with a front matter block giving the discussion title and category
  (`announcements` by default); the rest is the discussion body (GitHub
  Markdown).
- `post.py`: posts them with `gh api graphql` (`gh` must be logged in with an
  account that can create discussions in the repository).
- `posted.json`: written by `post.py`, records what was posted (file name,
  discussion URL, date). An announcement found there is never posted again;
  commit it after each post.

## Workflow

```bash
./post.py --list            # the announcements, and which were posted (with their URL)
./post.py --next            # dry run: shows the next announcement not posted yet
./post.py --next --post     # creates the discussion, and records it in posted.json
```

Post one announcement per run, spaced out (e.g. one or two a week), starting
with `00-whats-new.md`, which lists the whole series by title. A given file can
also be shown or posted with `./post.py 03-remote-workspaces.md [--post]`.

Without `--post`, nothing is created; the dry run still queries the repository
(read only) to check that the category exists.

Before posting, check that the links work (most point to the `latest`
documentation) and update the versions mentioned if a release happened in the
meantime (e.g. plans and the job file browser are announced for "the next
release").
