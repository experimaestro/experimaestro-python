"""Experimaestro CLI command for experiment dependency graphs"""

from __future__ import annotations

__lazy_modules__ = ["experimaestro.scheduler.state_provider"]  # PEP 810 (Python 3.15+)

import json
import logging
import os
import re
import sys
import tempfile
import webbrowser
from pathlib import Path

import click
from rich_click import RichCommand
from termcolor import cprint

from experimaestro.scheduler.state_provider import StateProvider

logger = logging.getLogger(__name__)


def _open_provider(workspace: str | None, experiment_id: str | None) -> StateProvider:
    """State provider for a workspace given by ID or path (or found from settings)"""
    from experimaestro.cli import root_config
    from experimaestro.settings import find_workspace, get_workspace

    cfg = root_config()
    if workspace:
        if get_workspace(workspace, include_remote=True) is not None:
            cfg.set_workspace(None, workspace)
        else:
            cfg.set_workspace(Path(workspace).expanduser(), None)
    if cfg.workspace_spec or cfg.remote is not None:
        return cfg.state_provider()

    # No workspace given: the experiment may select one (workspace triggers)
    from experimaestro.scheduler.workspace_state_provider import (
        WorkspaceStateProvider,
    )

    ws = find_workspace(experiment_id=experiment_id)
    return WorkspaceStateProvider(ws.path, no_cleanup=True)


# A Hugging Face repository ID (``owner/name``); a workspace job ID
# (``task/hash``) has the same form, so jobs are looked up first
_HF_REPO_ID = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")


def _hf_token() -> str | None:
    """The Hugging Face token, read as huggingface_hub does"""
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if token := os.environ.get(name):
            return token
    token_path = os.environ.get("HF_TOKEN_PATH")
    if token_path is None:
        hf_home = os.environ.get("HF_HOME") or os.path.join(
            os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"),
            "huggingface",
        )
        token_path = os.path.join(hf_home, "token")
    try:
        return Path(token_path).read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def _fetch_hf_json_via_http(repo_id: str) -> list | dict:
    """Fetch experimaestro.json from the Hugging Face Hub with httpx"""
    import httpx

    url = f"https://huggingface.co/{repo_id}/resolve/main/experimaestro.json"
    headers: dict[str, str] = {}
    if token := _hf_token():
        headers["Authorization"] = f"Bearer {token}"

    # Short connect timeout: hosts without internet access fail fast
    resp = httpx.get(
        url,
        headers=headers,
        follow_redirects=True,
        timeout=httpx.Timeout(30.0, connect=5.0),
    )
    resp.raise_for_status()
    return resp.json()


def _load_hf_graph(repo_id: str):
    """Load experimaestro.json from the Hugging Face Hub

    Returns ``(graph, None)`` on success, or ``(None, error_message)`` if the
    file could not be fetched. Exits if the file was fetched but could not be
    read as a serialized graph.
    """
    from experimaestro.ui.graph import load_serialized_graph

    # On stderr: the graph may be written on stdout (--mermaid -)
    cprint(
        f"Resolving experimaestro.json from Hugging Face Hub: {repo_id}...",
        "cyan",
        file=sys.stderr,
    )
    source: Path | list | dict
    try:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError:
            logger.debug(
                "huggingface_hub is not installed: downloading %s with httpx",
                repo_id,
            )
            source = _fetch_hf_json_via_http(repo_id)
        else:
            source = Path(
                hf_hub_download(repo_id=repo_id, filename="experimaestro.json")
            )
    except Exception as e:
        # Reported by the caller if the workspace does not match either
        logger.debug("Could not fetch experimaestro.json of %s: %s", repo_id, e)
        return None, str(e)

    try:
        return load_serialized_graph(source, experiment_id=repo_id), None
    except Exception as e:
        cprint(
            f"Error loading serialized graph from Hugging Face Hub ({repo_id}): {e}",
            "red",
            file=sys.stderr,
        )
        raise click.exceptions.Exit(1) from e


def _load_graph(
    target: str | None,
    run_id: str | None,
    workspace: str | None,
):
    """Resolve and load the graph from a file, job, HF repo or experiment"""
    from experimaestro.cli.experiments import _select_experiment
    from experimaestro.settings import NoWorkspaceError
    from experimaestro.ui.graph import (
        load_experiment_graph,
        load_serialized_graph,
        run_progress,
        run_statuses,
    )

    # 1. Local path: file or directory
    if target:
        p = Path(target).expanduser()
        if p.exists():
            try:
                graph = load_serialized_graph(p)
                statuses = {n.id: "done" for n in graph.nodes.values() if n.kind.is_job}
                return graph, statuses, {}
            except Exception as e:
                cprint(f"Error loading serialized graph from {target}: {e}", "red")
                raise click.exceptions.Exit(1)

    is_hf_repo = target is not None and _HF_REPO_ID.match(target) is not None
    try:
        provider = _open_provider(workspace, target)
    except NoWorkspaceError:
        if not is_hf_repo:
            raise
        provider = None

    try:
        # 2. Workspace job
        if provider is not None and target and (":" in target or "/" in target):
            try:
                from experimaestro.tools.inspect_params.discovery import (
                    find_job_params_file,
                )

                params_path = find_job_params_file(provider, target)
                graph = load_serialized_graph(params_path)
                statuses = {n.id: "done" for n in graph.nodes.values() if n.kind.is_job}
                return graph, statuses, {}
            except Exception as e:
                logger.debug("Job params lookup failed for %s: %s", target, e)

        # 3. Hugging Face repository ID (e.g. owner/model)
        hf_error: str | None = None
        if is_hf_repo:
            graph, hf_error = _load_hf_graph(target)
            if graph is not None:
                statuses = {n.id: "done" for n in graph.nodes.values() if n.kind.is_job}
                return graph, statuses, {}
            if provider is None:
                cprint(
                    f"Hugging Face Hub resolution for '{target}' failed: {hf_error}",
                    "red",
                )
                raise click.exceptions.Exit(1)

        # 4. Workspace experiment
        exp = _select_experiment(provider, target)
        if exp is None:
            if hf_error is not None:
                cprint(
                    f"Hugging Face Hub resolution for '{target}' also failed: "
                    f"{hf_error}",
                    "yellow",
                )
            raise click.exceptions.Exit(1)
        try:
            graph = load_experiment_graph(provider, exp.experiment_id, run_id)
        except FileNotFoundError as e:
            cprint(f"No dependency graph for this run: {e}", "red")
            raise click.exceptions.Exit(1)
        statuses = run_statuses(provider, exp.experiment_id, run_id)
        progress = run_progress(provider, exp.experiment_id, run_id)
        return graph, statuses, progress
    finally:
        if provider is not None:
            provider.close()


def _parse_filter(spec: str) -> dict[str, object]:
    """Parse ``key=value,...`` (values are read as JSON when possible)"""
    tags: dict[str, object] = {}
    for item in spec.split(","):
        key, sep, value = item.partition("=")
        if not sep:
            raise click.BadParameter(f"Expected key=value, got {item!r}")
        try:
            tags[key.strip()] = json.loads(value)
        except json.JSONDecodeError:
            tags[key.strip()] = value.strip()
    return tags


@click.command(name="dag", cls=RichCommand)
@click.argument("target", required=False, default=None)
@click.option("-r", "--run", "run_id", default=None, help="Run ID (default: current)")
@click.option(
    "-w",
    "--workspace",
    default=None,
    help="Workspace ID or directory (default: from the settings)",
)
@click.option(
    "--html",
    "html_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Save the graph as a standalone HTML page",
)
@click.option(
    "--mermaid",
    "mermaid_path",
    type=click.Path(path_type=Path, allow_dash=True),
    is_flag=False,
    flag_value="-",
    default=None,
    help="Save the graph as a Mermaid diagram ('-' for stdout)",
)
@click.option(
    "--json",
    "json_path",
    type=click.Path(path_type=Path, allow_dash=True),
    default=None,
    help="Save the graph and its views as JSON ('-' for the standard output)",
)
@click.option("-t", "--tree", is_flag=True, help="Print the graph, stage by stage")
@click.option(
    "--list-configs", is_flag=True, help="List the grid search configurations"
)
@click.option(
    "-c",
    "--config",
    "config_index",
    type=int,
    default=None,
    help="Restrict --tree to a configuration (see --list-configs)",
)
@click.option(
    "--filter",
    "filter_spec",
    default=None,
    help="Restrict --tree to the nodes with these tags (e.g. 'lr=0.001,seed=1')",
)
@click.option(
    "--all-nodes",
    is_flag=True,
    help="With --tree, also show the configurations (not only jobs)",
)
@click.option(
    "--stack/--no-stack",
    default=True,
    help="With --tree, stack similar nodes (default: stacked)",
)
def dag(
    target: str | None,
    run_id: str | None,
    workspace: str | None,
    html_path: Path | None,
    mermaid_path: Path | None,
    json_path: Path | None,
    tree: bool,
    list_configs: bool,
    config_index: int | None,
    filter_spec: str | None,
    all_nodes: bool,
    stack: bool,
) -> None:
    """Show the dependency graph of an experiment, serialized object, or model.

    TARGET can be an experiment ID, a path to a file (experimaestro.json,
    params.json, objects.jsonl), an exported model directory, or a Hugging
    Face model repository (e.g. 'VictorMorand/Mice-P-61m').

    By default, the graph is opened in the browser as a standalone page (the
    same view as the web UI graph).

    \b
    Examples:
      experimaestro dag my_experiment                     # Open in the browser
      experimaestro dag /path/to/experimaestro.json       # Inspect serialized object
      experimaestro dag VictorMorand/Mice-P-61m           # Inspect Hugging Face model
      experimaestro dag my_model/ --mermaid               # Output Mermaid flowchart
      experimaestro dag my_experiment --html dag.html     # Save a standalone page
      experimaestro dag my_experiment --tree -c 0         # Print configuration #0
      experimaestro dag my_experiment --json -            # Dump as JSON
    """
    from experimaestro.ui.graph import (
        NodeKind,
        export_state,
        standalone_html,
        to_mermaid,
    )

    graph, statuses, progress = _load_graph(target, run_id, workspace)

    if list_configs:
        for ix, config in enumerate(graph.configs):
            click.echo(f"{ix:>3}  " + ", ".join(f"{k}={v}" for k, v in config.items()))
        if not graph.configs:
            cprint("No grid search configuration", "yellow")
        return

    if json_path is not None:
        with click.open_file(str(json_path), "w") as out:
            json.dump(export_state(graph, statuses, progress), out)

    if mermaid_path is not None:
        has_tasks = any(n.kind == NodeKind.TASK for n in graph.nodes.values())
        view = graph.view(tasks_only=not all_nodes if has_tasks else False, stack=stack)
        mmd = to_mermaid(graph, view)
        if str(mermaid_path) == "-":
            click.echo(mmd)
        else:
            Path(mermaid_path).write_text(mmd, encoding="utf-8")
            cprint(f"Mermaid diagram saved to {mermaid_path}", "green")

    if html_path is not None:
        html_path.write_text(
            standalone_html(graph, statuses, progress), encoding="utf-8"
        )
        cprint(f"Graph saved to {html_path}", "green")

    if tree:
        config: int | dict | None = config_index
        if filter_spec:
            config = _parse_filter(filter_spec)
        elif config_index is not None and not 0 <= config_index < len(graph.configs):
            raise click.BadParameter(
                f"Configuration {config_index} does not exist (see --list-configs)"
            )
        has_tasks = any(n.kind == NodeKind.TASK for n in graph.nodes.values())
        view = graph.view(
            config, tasks_only=not all_nodes if has_tasks else False, stack=stack
        )
        for depth, stage in enumerate(graph.stages(view)):
            cprint(f"Stage {depth}", "cyan")
            for vn in stage:
                node = graph.nodes[vn.id]
                count = f" ×{len(vn.members)}" if len(vn.members) > 1 else ""
                tags = ", ".join(f"{k}={v}" for k, v in (vn.tags or node.tags).items())
                status = sorted({statuses.get(m, "") for m in vn.members} - {""})
                click.echo(
                    f"  {node.name}{count}"
                    + (f"  [{', '.join(status)}]" if status else "")
                    + (f"  {tags}" if tags else "")
                )

    if html_path is None and json_path is None and mermaid_path is None and not tree:
        with tempfile.NamedTemporaryFile(
            "w", suffix=".html", prefix="xpm-dag-", delete=False, encoding="utf-8"
        ) as out:
            out.write(standalone_html(graph, statuses, progress))
        cprint(f"Opening {out.name}", "green")
        webbrowser.open(Path(out.name).as_uri())
