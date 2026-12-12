"""UI driver for the web interface, at the WebSocket protocol level

Talks to the real FastAPI app (``create_app``) through Starlette's
``TestClient``, as the React client does: it sends the same requests and keeps
the jobs, experiments and orphans the server pushed, the way the Redux store
does. Logic implemented in the browser (sorting, grouping, formatting) is out
of reach at this level.

The server sends no acknowledgement, so after each request the driver sends a
*barrier* (an empty ``jobs.filter`` request, which is always answered) and
reads messages until its answer arrives: the connection handles messages in
order, so everything the request produced has been received by then.
"""

import itertools
from types import SimpleNamespace
from typing import Any, Literal

from starlette.testclient import TestClient

from experimaestro.scheduler.state_provider import StateProvider
from experimaestro.ui.experiments import UNTAGGED
from experimaestro.webui.app import create_app

from .drivers import (
    SEVERITIES,
    ActionRun,
    JobDetail,
    Notification,
    OrphanRow,
    ShownFile,
    append,
    log_file,
)

TOKEN = "test-token"


class WebDriver:
    name = "web"

    def __init__(self, provider: StateProvider):
        self.provider = provider
        server = SimpleNamespace(state_provider=provider, token=TOKEN)
        self.client = TestClient(create_app(server))
        self.client.cookies.set("experimaestro_token", TOKEN)
        self._request_ids = itertools.count(1)

        # Client state (what the Redux store holds)
        self.experiment_list: dict[str, dict[str, Any]] = {}
        self.jobs: dict[str, dict[str, Any]] = {}
        self.orphan_jobs: dict[str, dict[str, Any]] = {}
        #: Services by key ("<experiment>/<service>")
        self.services_by_key: dict[str, dict[str, Any]] = {}
        #: Actions of the run shown, by "<experiment>/<action>"
        self.actions_by_key: dict[str, dict[str, Any]] = {}
        #: Results of the executed actions
        self.action_results: list[dict[str, Any]] = []
        self.notifications: list[Notification] = []
        self._runs: dict[str, list[dict[str, Any]]] = {}
        self._filter: list[str] | None = None
        self._experiment: str | None = None
        self._run: str | None = None
        #: The job requests answered (experiment and run, as requested)
        self.jobs_loaded: list[tuple[str | None, str | None]] = []
        #: Last connection state of the provider sent by the server
        self.connection: dict[str, Any] | None = None

    async def __aenter__(self) -> "WebDriver":
        self.client.__enter__()
        self.ws = self.client.websocket_connect(f"/ws?token={TOKEN}").__enter__()
        await self._request("experiments")
        return self

    async def __aexit__(self, *exc) -> None:
        self.ws.__exit__(None, None, None)
        self.client.__exit__(None, None, None)

    # --- Protocol

    def _receive(self, message: dict[str, Any]) -> None:
        """Apply a server message to the client state"""
        payload = message.get("payload", {})
        match message["type"]:
            case "experiment.add":
                self.experiment_list[payload["experiment_id"]] = payload
            case "experiment.removed":
                self.experiment_list.pop(payload["experimentId"], None)
            case "experiment.runs":
                self._runs[payload["experimentId"]] = payload["runs"]
            case "job.add":
                self.jobs[payload["jobId"]] = payload
            case "jobs.add":
                for job in payload["jobs"]:
                    self.jobs[job["jobId"]] = job
            case "jobs.loaded":
                self.jobs_loaded.append((payload["experimentId"], payload.get("runId")))
            case "job.update":
                if payload["jobId"] in self.jobs:
                    self.jobs[payload["jobId"]].update(payload)
            case "job.removed":
                self.jobs.pop(payload["jobId"], None)
            case "orphans":
                self.orphan_jobs = {job["jobId"]: job for job in payload["jobs"]}
            case "orphan.removed":
                self.orphan_jobs.pop(payload["jobId"], None)
            case "service.add" | "service.update":
                self.services_by_key.setdefault(payload["key"], {}).update(payload)
            case "action.add":
                key = f"{payload['experimentId']}/{payload['actionId']}"
                self.actions_by_key[key] = payload
            case "action.result":
                self.action_results.append(payload)
            case "notify":
                self.notifications.append(
                    Notification(SEVERITIES[payload["severity"]], payload["message"])
                )
            case "error":
                self.notifications.append(Notification("error", payload["message"]))
            case "connection.state":
                previous, self.connection = self.connection, payload
                if (
                    payload["state"] == "connected"
                    and previous is not None
                    and previous["state"] != "connected"
                ):
                    # The client requests the state again (answered later)
                    self.ws.send_json({"type": "experiments", "payload": {}})
                    if self._experiment is not None:
                        jobs = {"experimentId": self._experiment}
                        if self._run is not None:
                            jobs["runId"] = self._run
                        self.ws.send_json({"type": "jobs", "payload": jobs})

    async def _request(self, msg_type: str | None, **payload) -> list[dict[str, Any]]:
        """Send a request (only the barrier when None); returns the messages
        received in response"""
        if msg_type is not None:
            self.ws.send_json({"type": msg_type, "payload": payload})
        barrier = next(self._request_ids)
        self.ws.send_json(
            {"type": "jobs.filter", "payload": {"query": "", "requestId": barrier}}
        )
        received = []
        while True:
            message = self.ws.receive_json()
            if (
                message["type"] == "jobs.filter"
                and message["payload"]["requestId"] == barrier
            ):
                return received
            received.append(message)
            self._receive(message)

    async def _notification(self, msg_type: str, **payload) -> Notification:
        start = len(self.notifications)
        await self._request(msg_type, **payload)
        if msg_type == "service.start":
            # Started in the background: the outcome comes later
            while len(self.notifications) == start:
                self._receive(self.ws.receive_json())
        new = self.notifications[start:]
        assert new, f"no notification for {msg_type}"
        return new[-1]

    def _task_id(self, job_id: str) -> str:
        job = self.jobs.get(job_id) or self.orphan_jobs[job_id]
        return job["taskId"]

    # --- Experiments

    async def experiments(self) -> dict[str, str]:
        await self._request("experiments")
        return {
            xp_id: payload["statusCategory"]
            for xp_id, payload in self.experiment_list.items()
        }

    async def runs(self, experiment_id: str) -> list[str]:
        await self._request("experiment.runs", experimentId=experiment_id)
        return [run["run_id"] for run in self._runs[experiment_id]]

    async def open_experiment(
        self, experiment_id: str, run_id: str | None = None
    ) -> None:
        # As the client does when switching experiment/run
        self.jobs.clear()
        self._filter = None
        self._experiment, self._run = experiment_id, run_id
        payload = {"experimentId": experiment_id}
        if run_id is not None:
            payload["runId"] = run_id
        await self._request("jobs", **payload)

    async def run_started(self) -> str:
        raise NotImplementedError("the date is formatted by the browser client")

    async def copy_experiment(
        self, experiment_id: str, *, folder: bool = False
    ) -> str | None:
        raise NotImplementedError("copying is done by the browser client")

    async def kill_experiment(self, experiment_id: str) -> Notification:
        return await self._notification("experiment.kill", experimentId=experiment_id)

    async def delete_experiment(self, experiment_id: str) -> Notification:
        return await self._notification("experiment.delete", experimentId=experiment_id)

    # --- Jobs

    async def visible_jobs(self) -> set[str]:
        assert self._experiment is not None, "no experiment open"
        job_ids = {
            job_id
            for job_id, job in self.jobs.items()
            if self._experiment in job["experimentIds"]
        }
        if self._filter is not None:
            job_ids &= set(self._filter)
        return job_ids

    # Sorting, grouping and searching experiments are done by the client: see
    # the browser driver

    async def experiment_order(self) -> list[str]:
        raise NotImplementedError("experiment order is set by the browser client")

    async def sort_experiments(self, column: Literal["status", "started", "id"]):
        raise NotImplementedError("sorting is done by the browser client")

    async def search_experiments(self, text: str) -> None:
        raise NotImplementedError("searching is done by the browser client")

    async def experiment_tags(self) -> dict[str, set[str]]:
        await self._request("experiments")
        return {
            xp_id: set(payload["tags"])
            for xp_id, payload in self.experiment_list.items()
        }

    async def group_experiments(
        self, grouping: Literal["none", "prefix", "tag"]
    ) -> dict[str, set[str]]:
        raise NotImplementedError("grouping is done by the browser client")

    async def group_carbon(self) -> dict[str, float]:
        # As the client does once it has grouped the experiments by tag
        await self._request("experiments")
        groups: dict[str, list[str]] = {}
        for xp_id, payload in self.experiment_list.items():
            for tag in payload["tags"] or [UNTAGGED]:
                groups.setdefault(tag, []).append(xp_id)
        messages = await self._request("experiments.carbon", requestId=1, groups=groups)
        answer = next(m for m in messages if m["type"] == "experiments.carbon")
        return {
            name: total["co2kg"]
            for name, total in answer["payload"]["totals"].items()
            if total["co2kg"] > 0
        }

    async def job_order(self) -> list[str]:
        raise NotImplementedError("job order is set by the browser client")

    async def sort_by(self, column: Literal["task", "status"]) -> None:
        raise NotImplementedError("sorting is done by the browser client")

    async def group_by(self, key: Literal["status", "task"]) -> dict[str, set[str]]:
        raise NotImplementedError("grouping is done by the browser client")

    async def hide_tags(self, keys: set[str]) -> dict[str, set[str]]:
        raise NotImplementedError("the tags shown are chosen by the browser client")

    async def set_filter(self, query: str) -> str | None:
        request_id = next(self._request_ids)
        payload = {"query": query, "requestId": request_id}
        if self._experiment is not None:
            payload["experimentId"] = self._experiment
        if self._run is not None:
            payload["runId"] = self._run
        (response,) = [
            m["payload"]
            for m in await self._request("jobs.filter", **payload)
            if m["type"] == "jobs.filter" and m["payload"]["requestId"] == request_id
        ]
        if response["error"]:
            return response["error"]
        self._filter = response["jobIds"]
        return None

    async def _complete(self, query: str) -> dict[str, Any]:
        request_id = next(self._request_ids)
        payload = {"query": query, "cursor": len(query), "requestId": request_id}
        if self._experiment is not None:
            payload["experimentId"] = self._experiment
        if self._run is not None:
            payload["runId"] = self._run
        (response,) = [
            m["payload"]
            for m in await self._request("jobs.complete", **payload)
            if m["type"] == "jobs.complete" and m["payload"]["requestId"] == request_id
        ]
        return response

    async def filter_completions(self, query: str) -> list[str]:
        return [item["label"] for item in (await self._complete(query))["items"]]

    async def accept_filter_completion(self, query: str, label: str) -> str:
        # Replaces the completed range, as the client does
        response = await self._complete(query)
        (text,) = [i["text"] for i in response["items"] if i["label"] == label]
        return query[: response["start"]] + text + query[response["end"] :]

    async def job_detail(self, job_id: str) -> JobDetail:
        await self._request("job.details", jobId=job_id, taskId=self._task_id(job_id))
        job = self.jobs[job_id]
        deps = [self.jobs.get(dep) for dep in job["dependsOn"]]
        return JobDetail(
            job_id=job["jobId"],
            task_id=job["taskId"],
            state=job["status"],
            tags={key: value for key, value in job["tags"]},
            dependencies={
                dep_id: dep["status"] if dep else None
                for dep_id, dep in zip(job["dependsOn"], deps)
            },
            failure=job["failureReason"],
            dependency_failures={
                dep_id: dep["failureReason"]
                for dep_id, dep in zip(job["dependsOn"], deps)
                if dep and dep["failureReason"]
            },
            failure_message=(job.get("failure") or {}).get("message"),
            failure_location=(job.get("failure") or {}).get("location"),
            failure_job_message=(job.get("failure") or {}).get("job_message"),
            execution=(job.get("execution") or {}).get("summary"),
            pending=(job.get("pending") or {}).get("reason"),
            pending_stuck=(job.get("pending") or {}).get("stuck", False),
        )

    async def follow_dependency(self, job_id: str, dependency_id: str) -> JobDetail:
        # The link needs the job of the dependency (for its task)
        assert dependency_id in (await self.job_detail(job_id)).dependencies
        assert dependency_id in self.jobs
        return await self.job_detail(dependency_id)

    async def back_from_dependency(
        self, job_id: str, dependency_id: str
    ) -> JobDetail | None:
        raise NotImplementedError("navigation is done by the browser")

    async def logs_offered(self, job_id: str) -> bool:
        await self.job_detail(job_id)
        return self.jobs[job_id]["started"]

    async def job_log(self, job_id: str, stream: Literal["stdout", "stderr"]) -> str:
        response = self.client.get(
            f"/api/jobs/{self._task_id(job_id)}/{job_id}/logs/{stream}"
        )
        response.raise_for_status()
        return response.json()["content"]

    async def follow_log(
        self, job_id: str, stream: Literal["stdout", "stderr"], chunks: list[str]
    ) -> list[str]:
        task_id = self._task_id(job_id)
        path = log_file(self.provider, task_id, job_id, stream)
        url = f"/api/jobs/{task_id}/{job_id}/logs/{stream}"
        # As the React client does: the first poll reads the tail of the log,
        # the next ones read from the offset returned; the completed lines
        # are appended, the line being written (partial) is replaced
        data = self.client.get(url).json()
        content, offset = data["content"], data["offset"]
        for chunk in chunks:
            append(path, chunk)
            data = self.client.get(url, params={"offset": offset}).json()
            content += data["content"]
            offset = data["offset"]
        content += data["partial"]
        return [line.rstrip() for line in content.splitlines()]

    async def read_whole_log(
        self, job_id: str, stream: Literal["stdout", "stderr"]
    ) -> list[str]:
        url = f"/api/jobs/{self._task_id(job_id)}/{job_id}/logs/{stream}"
        # As the React client does: the end of the log, then the lines before
        # what is shown
        data = self.client.get(url).json()
        content, start = data["content"] + data["partial"], data["start"]
        while start > 0:
            earlier = self.client.get(
                url, params={"before": start, "generation": data["generation"]}
            ).json()
            content, start = earlier["content"] + content, earlier["start"]
        return [line.rstrip() for line in content.splitlines()]

    async def log_streams(self, job_id: str) -> list[str]:
        raise NotImplementedError("the log tabs are shown by the browser client")

    async def job_path(self, job_id: str) -> str:
        await self._request("job.details", jobId=job_id, taskId=self._task_id(job_id))
        return self.jobs[job_id]["locator"]

    async def job_files(self, job_id: str, folder: str = "") -> dict[str, str]:
        response = self.client.get(
            f"/api/jobs/{self._task_id(job_id)}/{job_id}/files",
            params={"path": folder},
        )
        response.raise_for_status()
        return {entry["name"]: entry["kind"] for entry in response.json()}

    async def job_file(self, job_id: str, path: str) -> ShownFile:
        return self._shown_file(self.file_response(job_id, path))

    @staticmethod
    def _shown_file(response) -> ShownFile:
        response.raise_for_status()
        mime = response.headers["content-type"].split(";")[0].strip()
        try:
            text = response.content.decode("utf-8")
        except UnicodeDecodeError:
            text = None
        return ShownFile(None if mime == "application/octet-stream" else mime, text)

    async def experiment_files(
        self, experiment_id: str, folder: str = "", run_id: str | None = None
    ) -> dict[str, str]:
        response = self.experiment_response(
            "files", experiment_id, path=folder, run_id=run_id
        )
        response.raise_for_status()
        return {entry["name"]: entry["kind"] for entry in response.json()}

    async def experiment_file(
        self, experiment_id: str, path: str, run_id: str | None = None
    ) -> ShownFile:
        return self._shown_file(
            self.experiment_response(
                "file", experiment_id, path=path, run_id=run_id, length=1024 * 1024
            )
        )

    def experiment_response(
        self, request: str, experiment_id: str, run_id: str | None = None, **params
    ):
        """Answer of the server to a request (``files`` or ``file``) about the
        files of an experiment run"""
        if run_id is not None:
            params["runId"] = run_id
        return self.client.get(
            f"/api/experiments/{experiment_id}/{request}", params=params
        )

    def file_response(self, job_id: str, path: str, **params):
        """Answer of the server to the request of a file of a job (as the
        React client sends it to preview the file)"""
        return self.client.get(
            f"/api/jobs/{self._task_id(job_id)}/{job_id}/file",
            params={"path": path, "length": 1024 * 1024, **params},
        )

    async def copy_job_id(self, job_id: str, *, shift: bool = False) -> str | None:
        raise NotImplementedError("copying is done by the browser client")

    async def kill_job(self, job_id: str) -> Notification:
        return await self._notification(
            "job.kill", jobId=job_id, taskId=self._task_id(job_id)
        )

    async def delete_job(self, job_id: str) -> Notification:
        return await self._notification(
            "job.delete", jobId=job_id, taskId=self._task_id(job_id)
        )

    # --- Orphans

    async def orphans(self) -> dict[str, OrphanRow]:
        await self._request("orphans")
        return {
            job_id: OrphanRow(stray=job["isStray"], size=job["sizeBytes"])
            for job_id, job in self.orphan_jobs.items()
        }

    async def kill_orphan(self, job_id: str) -> Notification:
        return await self._notification(
            "orphan.kill", jobId=job_id, taskId=self._task_id(job_id)
        )

    async def delete_orphan(self, job_id: str) -> Notification:
        return await self._notification(
            "orphan.delete", jobId=job_id, taskId=self._task_id(job_id)
        )

    async def kill_all_strays(self) -> Notification:
        return await self._notification("orphans.kill")

    async def delete_all_orphans(self) -> Notification:
        return await self._notification("orphans.delete")

    # --- Graph

    async def graph(
        self, experiment_id: str, *, tasks_only: bool = True, stack: bool = True
    ) -> set[frozenset[str]]:
        request_id = next(self._request_ids)
        (response,) = [
            m["payload"]
            for m in await self._request(
                "experiment.graph",
                requestId=request_id,
                experimentId=experiment_id,
                config=None,
                tasksOnly=tasks_only,
                stack=stack,
            )
            if m["type"] == "experiment.graph"
            and m["payload"]["requestId"] == request_id
        ]
        nodes = response["graph"]["nodes"]
        return {
            frozenset(nodes[ix]["id"] for ix in node["members"])
            for node in response["view"]["nodes"]
        }

    # --- Services

    async def services(
        self, experiment_id: str, run_id: str | None = None
    ) -> dict[str, str]:
        self.services_by_key.clear()
        payload = {"experimentId": experiment_id}
        if run_id is not None:
            payload["runId"] = run_id
        await self._request("services", **payload)
        return {
            service["id"]: service["state"].lower()
            for service in self.services_by_key.values()
            if service["experimentId"] == experiment_id
        }

    async def active_services(self) -> dict[str, str]:
        raise NotImplementedError("the services strip is shown by the browser client")

    async def start_service(
        self, experiment_id: str, service_id: str, run_id: str | None = None
    ) -> Notification:
        payload = {"experimentId": experiment_id, "id": service_id}
        if run_id is not None:
            payload["runId"] = run_id
        return await self._notification("service.start", **payload)

    async def stop_service(
        self, experiment_id: str, service_id: str, run_id: str | None = None
    ) -> Notification:
        payload = {"experimentId": experiment_id, "id": service_id}
        if run_id is not None:
            payload["runId"] = run_id
        return await self._notification("service.stop", **payload)

    # --- Actions

    async def actions(
        self, experiment_id: str, run_id: str | None = None
    ) -> dict[str, str]:
        # As the client does when showing the actions of a run
        self.actions_by_key.clear()
        payload = {"experimentId": experiment_id}
        if run_id is not None:
            payload["runId"] = run_id
        await self._request("actions", **payload)
        return {
            action["actionId"]: action["description"]
            for action in self.actions_by_key.values()
            if action["experimentId"] == experiment_id
        }

    async def run_action(
        self,
        experiment_id: str,
        action_id: str,
        run_id: str | None = None,
        *,
        confirm: bool = True,
    ) -> ActionRun:
        await self.actions(experiment_id, run_id)
        action = self.actions_by_key[f"{experiment_id}/{action_id}"]
        # The client asks for a confirmation for the action of a former run
        warning = action["pastRunWarning"] if action["pastRun"] else None
        if warning is not None and not confirm:
            return ActionRun(warning, None)
        start = len(self.action_results)
        payload = {"experimentId": experiment_id, "actionId": action_id}
        if action["runId"]:
            payload["runId"] = action["runId"]
        await self._request("action.execute", inputs={}, **payload)
        (result,) = self.action_results[start:]
        return ActionRun(warning, "info" if result["ok"] else "error")

    async def connection_state(self) -> str | None:
        # Receives what the server pushed
        await self._request(None)
        assert self.connection is not None, "connection state not sent"
        state = self.connection["state"]
        return None if state == "connected" else state
