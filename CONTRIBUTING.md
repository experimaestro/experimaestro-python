# Contributing to experimaestro

## Setting up

```bash
git clone https://github.com/experimaestro/experimaestro-python.git
cd experimaestro-python
uv sync --all-extras
```

## Pre-commit hooks (required)

All contributions must pass the [pre-commit](https://pre-commit.com) hooks
defined in `.pre-commit-config.yaml`. Install them once after cloning:

```bash
uv tool install pre-commit   # or: pipx install pre-commit
pre-commit install           # installs both the pre-commit and commit-msg hooks
```

The hooks then run on every `git commit`:

- **ruff** (lint with `--fix`) and **ruff-format**
- **mypy** on the whole package (see [Type checking](#type-checking))
- YAML check, end-of-file and trailing-whitespace fixers
- no blanket `# noqa`, no `eval()`, no `FIXME:`/`TODO:` markers
- **web UI build sync**: if you change `app/` (even a file that does not
  change the bundle, such as `package-lock.json`), rebuild with
  `cd app && npm run build` and stage `src/experimaestro/webui/data/` in the
  same commit. The build writes in `webui/data/build-stamp` the hash of the
  sources it was built from (`scripts/webui-source-hash.sh`), and the hook
  checks that it is the hash of the staged sources
- **Conventional Commits** for the commit message (see below)

When a hook modifies files (e.g. formatting), the commit is aborted: stage the
changes and commit again. A convenient pattern is:

```bash
git add <files> && pre-commit; git add -u && git commit -m "fix: ..."
```

Before opening a pull request, run the hooks on every file you touched:

```bash
pre-commit run --all-files
```

Do not bypass the hooks with `--no-verify`.

## Commit messages

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org)
— they are used to generate the changelog with git-cliff:

```
feat(scheduler): add per-task retry limit
fix: release the lock when a job is cancelled
docs: document workspace triggers
```

Common types: `feat`, `fix`, `docs`, `perf`, `refactor`, `test`, `chore`,
`ci`, `build`.

## Type checking

mypy (with the experimaestro plugin) checks the whole package in pre-commit
(for the minimum supported Python version) and in CI (for each supported
version). Modules that do not type-check yet are listed in the last
`[[tool.mypy.overrides]]` of `pyproject.toml` (`ignore_errors = true`): this
list may only shrink. New modules must type-check; when you make a listed
module clean, remove it from the list.

```bash
uv run mypy src/experimaestro
```

## Workarounds

When the code works around a problem of another project, link the upstream
GitHub issue in a comment next to it:

```python
# Needed until <what is missing>: https://github.com/<owner>/<repo>/issues/<number>
```

A weekly workflow (`.github/workflows/closed-references.yml`) opens an issue
when a linked issue or pull request is closed, so do not link one that is
already closed. Write `!!` right after a link to ignore it (a link that no
longer exists makes the workflow fail), or list the file in
`.reference-ignore`.

## Tests

```bash
uv run pytest -n auto                           # all tests, in parallel
uv run pytest                                   # all tests, sequentially
uv run pytest src/experimaestro/tests/test_identifier.py   # one file
```

Add tests for bug fixes and new features. Test data must not contain personal
information (real names, emails, …): use made-up values.

### UI feature tests

Features of the monitoring interfaces (TUI and web UI) are tested once, for
both, in `src/experimaestro/tests/ui/`. Each test drives a
[`UIDriver`](https://github.com/experimaestro/experimaestro-python/blob/master/src/experimaestro/tests/ui/drivers.py) — what a user does (open an
experiment, type a filter, kill a job) and what the interface shows — and runs
with every driver:

| Driver | What it runs |
|---|---|
| `tui` | the Textual app, under `App.run_test()` |
| `web` | the web server, through its WebSocket protocol |
| `browser` | the web UI in headless Chromium (Playwright), opt-in |

All of them read the same made-up workspace
([`scenario.py`](https://github.com/experimaestro/experimaestro-python/blob/master/src/experimaestro/tests/ui/scenario.py)). When you add or
change a UI feature:

1. add the operation to `UIDriver` and implement it in every driver;
2. write the test once, against the `ui` fixture;
3. if an interface does not have the feature, mark the test
   `@pytest.mark.ui("tui")`; if it has a known defect, mark it
   `@pytest.mark.ui_gap("web", reason="...")` (a strict xfail: it fails once
   the defect is fixed, so that the marker gets removed).

Logic shared by the interfaces belongs outside of them (e.g.
`scheduler/job_operations.py` for kill/delete, `cli/filter.py` for the filter
language), so that the tests check the same behaviour everywhere.

The browser tests use the committed frontend build
(`src/experimaestro/webui/data/`, rebuild it after changing `app/`), and need
the `browser` dependency group and Chromium; they run in a dedicated CI job:

```bash
uv sync --all-extras --group browser
uv run playwright install chromium
XPM_TEST_BROWSER=1 uv run pytest src/experimaestro/tests/ui
```

## Remote workspaces: the provider interface

The UIs (TUI, web UI) read a workspace through a state provider. For a remote
(SSH) workspace, it is `RemoteStateProviderClient`, which sends requests to a
`StateProviderServer` running on the remote host. What the UIs may call is
declared in `scheduler/provider_api.py`, in three layers that tell how each
method works for a remote workspace:

- `RemoteAPI`: answered by the server. An action is declared there with
  `@remote` (`scheduler/remote/remote_method.py`) and type hints; a cached
  query `get_X` is a request through its `_fetch_X` hook, declared `@remote`
  in `OfflineStateProvider` (the client keeps its cache, the server answers
  from its own);
- `ClientSide`: runs where the UI is (listeners, connection, local paths, files
  synchronized with `sync_path`);
- `Derived`: computed from the two others only (mypy only lets it see what
  they declare).

```python
class RemoteAPI(ABC):
    @remote(missing_job=None)
    @abstractmethod
    def get_failure_details(self, job: BaseJob) -> FailureDetails | None: ...

    @remote(mutates=True)  # the client then drops its cached answers
    @abstractmethod
    def delete_experiment(
        self, experiment_id: str, delete_jobs: bool = False
    ) -> tuple[bool, str]: ...
```

A method returning an iterator is declared with `@remote(stream=True)` (type
hint `Iterator[X]`): the server sends each item as it comes (a
`notification.partial_result` with the request id, before the answer), and the
client method yields them as they are received. For a server that does not
handle it (an older version), the client calls the method body instead (e.g.
`_fetch_job_batches` reads the jobs with `_fetch_jobs`, in one batch).

Nothing else is written for the remote workspaces: the server handles the
request by calling the method on its own provider, and the client gets a
method sending it. The values are encoded by pydantic: primitives,
containers, dataclasses, jobs (sent as their identifiers, answered as objects
of the client's cache), experiments, services, and `WorkspacePath` (a path
checked to be in the workspace by the server).

Checks:

- `tests/test_provider_api.py`: every public method of `StateProvider` is in a
  layer, and the remote client implements nothing but its client side;
- `_sample_calls` in `tests/ui/test_remote.py`: add a sample call of each new
  remote method; the local and remote providers must answer the same;
- the UI feature tests (`tests/ui/`) run on a `local` and a `remote` provider;
  on the remote one, reading the workspace files from the UI code fails the
  test. Mark what does not work remotely yet with
  `@pytest.mark.ui_gap("remote", reason=...)`.

`PROTOCOL_VERSION` (`scheduler/remote/protocol.py`): adding a method is a minor
change (older servers refuse it, asking to upgrade experimaestro on the remote
host); changing the encoding of a method is a major one. On a major change,
record in `PROTOCOL_MIN_VERSIONS` the first experimaestro version speaking it:
the version following the last release (e.g. 2.13 after 2.12.x, or 3.0 for a
major release).

## Pull requests

- Keep each pull request focused on one change.
- Make sure `pre-commit run --all-files` and `uv run pytest` pass locally.
- Update the documentation (`docs/source/`) when you change the CLI or a
  public API.
- If you change the frontend (`app/`), commit the rebuilt assets in
  `src/experimaestro/webui/data/`.
