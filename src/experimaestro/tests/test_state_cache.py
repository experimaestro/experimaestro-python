"""Tests for the state provider query cache

Read queries are answered from the cache by default; the state is read again
only when an event says it changed, when a mutation occurs, or when the caller
asks for a full refresh (``refresh=True``).
"""

import threading
from collections import Counter
from datetime import datetime
from pathlib import Path

import pytest

from experimaestro.scheduler.query_cache import MISSING, QueryCache
from experimaestro.scheduler.services import ServiceState
from experimaestro.scheduler.state_provider import MockExperiment, MockJob, MockService
from experimaestro.scheduler.state_provider import OfflineStateProvider
from experimaestro.scheduler.state_status import (
    ActionAddedEvent,
    ExperimentJobStateEvent,
    ExperimentUpdatedEvent,
    JobStateChangedEvent,
    JobTag,
    RunUpdatedEvent,
    ServiceAddedEvent,
    ServiceStateChangedEvent,
)


class CountingProvider(OfflineStateProvider):
    """State provider that counts how often the state is actually read"""

    def __init__(self, experiment_ids=("exp1", "exp2")):
        super().__init__()
        self.calls: Counter = Counter()
        self.experiment_ids = list(experiment_ids)
        # Stored services, by (experiment, run)
        self.services: dict[tuple[str, str], list[MockService]] = {}

    def _make_job(self, experiment_id: str) -> MockJob:
        return MockJob(
            identifier=f"{experiment_id}-job",
            task_id="task",
            path=None,
            state="done",
            starttime=None,
            endtime=None,
            progress=[],
            updated_at="",
        )

    def _fetch_experiments(self, since=None, *, refresh=False):
        self.calls["experiments"] += 1
        return [
            MockExperiment(workdir=None, run_id="run1", experiment_id_override=exp_id)
            for exp_id in self.experiment_ids
        ]

    def _fetch_experiment(self, experiment_id, *, refresh=False):
        self.calls[f"experiment:{experiment_id}"] += 1
        return MockExperiment(
            workdir=None, run_id="run1", experiment_id_override=experiment_id
        )

    def _fetch_experiment_runs(self, experiment_id, *, refresh=False):
        self.calls[f"runs:{experiment_id}"] += 1
        return []

    def _fetch_current_run(self, experiment_id, *, refresh=False):
        self.calls[f"current_run:{experiment_id}"] += 1
        return "run1"

    def _fetch_jobs(
        self,
        experiment_id=None,
        run_id=None,
        task_id=None,
        state=None,
        tags=None,
        since=None,
        *,
        refresh=False,
    ):
        self.calls[f"jobs:{experiment_id}"] += 1
        return [self._make_job(experiment_id or "all")]

    def _fetch_job(self, task_id, job_id, *, refresh=False):
        self.calls[f"job:{job_id}"] += 1
        return self._make_job(job_id)

    def _fetch_all_jobs(self, state=None, tags=None, since=None, *, refresh=False):
        self.calls["all_jobs"] += 1
        return [self._make_job(exp_id) for exp_id in self.experiment_ids]

    def _fetch_tags_map(self, experiment_id, run_id=None, *, refresh=False):
        self.calls[f"tags:{experiment_id}"] += 1
        return {f"{experiment_id}-job": {"tag": "value"}}

    def _fetch_dependencies_map(self, experiment_id, run_id=None, *, refresh=False):
        self.calls[f"deps:{experiment_id}"] += 1
        return {}

    def _fetch_experiment_job_info(self, experiment_id, run_id=None, *, refresh=False):
        self.calls[f"job_info:{experiment_id}"] += 1
        return {}

    def _fetch_run_objects(self, experiment_id, run_id):
        self.calls[f"objects:{experiment_id}:{run_id}"] += 1
        return []

    def _fetch_orphan_jobs(self, *, refresh=False, **kwargs):
        self.calls["orphans"] += 1
        return []

    def _fetch_services_from_storage(self, experiment_id, run_id):
        self.calls[f"services:{experiment_id}"] += 1
        return list(self.services.get((experiment_id, run_id), []))

    def _create_job(self, full_id, *args, **kwargs):
        return self._make_job(full_id)

    def _create_experiment(self, *args, **kwargs):
        return MockExperiment(workdir=None, run_id="run1")

    def kill_job(self, job, perform=False):
        return False

    def clean_job(self, job, perform=False):
        return False

    def close(self):
        pass


@pytest.fixture
def provider():
    return CountingProvider()


def test_queries_are_cached(provider):
    """The same query is answered from the cache"""
    for _ in range(3):
        provider.get_experiments()
        provider.get_jobs("exp1")
        provider.get_tags_map("exp1")
        provider.get_experiment_job_info("exp1")
        provider.get_orphan_jobs()

    assert provider.calls["experiments"] == 1
    assert provider.calls["jobs:exp1"] == 1
    assert provider.calls["tags:exp1"] == 1
    assert provider.calls["job_info:exp1"] == 1
    assert provider.calls["orphans"] == 1


def test_query_arguments_are_part_of_the_key(provider):
    """Different arguments are different queries"""
    provider.get_jobs("exp1")
    provider.get_jobs("exp2")
    provider.get_jobs("exp1", state="done")

    assert provider.calls["jobs:exp1"] == 2
    assert provider.calls["jobs:exp2"] == 1


def test_refresh_forces_a_reread(provider):
    """refresh=True bypasses the cache"""
    provider.get_jobs("exp1")
    provider.get_jobs("exp1")
    assert provider.calls["jobs:exp1"] == 1

    provider.get_jobs("exp1", refresh=True)
    assert provider.calls["jobs:exp1"] == 2

    # ... and the fresh value is cached again
    provider.get_jobs("exp1")
    assert provider.calls["jobs:exp1"] == 2


def test_job_state_event_does_not_invalidate(provider):
    """Job objects are updated in place, so the queries stay valid"""
    provider.get_jobs("exp1")
    provider.get_experiments()

    provider.apply_event(
        JobStateChangedEvent(job_id="exp1-job", task_id="task", state="running")
    )

    provider.get_jobs("exp1")
    provider.get_experiments()
    assert provider.calls["jobs:exp1"] == 1
    assert provider.calls["experiments"] == 1


def submitted(experiment_id="exp1", job_id="new-job", task_id="task", **kwargs):
    return ExperimentJobStateEvent(
        experiment_id=experiment_id,
        job_id=job_id,
        task_id=task_id,
        scheduler_state="submitted",
        **kwargs,
    )


def test_new_job_extends_the_cached_answers(provider):
    """A submitted job is added to the cached lists, without reading again"""
    provider.get_jobs("exp1")
    provider.get_jobs("exp2")
    provider.get_all_jobs()
    provider.get_experiments()

    provider.apply_event(submitted())

    assert [j.identifier for j in provider.get_jobs("exp1")] == [
        "exp1-job",
        "new-job",
    ]
    assert [j.identifier for j in provider.get_jobs("exp2")] == ["exp2-job"]
    assert "new-job" in [j.identifier for j in provider.get_all_jobs()]

    assert provider.calls["jobs:exp1"] == 1, "the answer was updated, not re-read"
    assert provider.calls["jobs:exp2"] == 1
    assert provider.calls["all_jobs"] == 1
    assert provider.calls["experiments"] == 1, "a job does not change the experiments"


def test_new_job_extends_the_cached_maps(provider):
    """The event payload feeds the tags/dependencies/job info maps"""
    provider.get_tags_map("exp1")
    provider.get_dependencies_map("exp1")
    provider.get_experiment_job_info("exp1")

    provider.apply_event(
        submitted(tags=[JobTag(key="fold", value="1")], depends_on=["exp1-job"])
    )

    assert provider.get_tags_map("exp1")["new-job"] == {"fold": "1"}
    assert provider.get_dependencies_map("exp1")["new-job"] == ["exp1-job"]
    assert provider.get_experiment_job_info("exp1")["new-job"].task_id == "task"

    assert provider.calls["tags:exp1"] == 1, "the answers were updated, not re-read"
    assert provider.calls["deps:exp1"] == 1
    assert provider.calls["job_info:exp1"] == 1


def test_new_job_respects_query_filters(provider):
    """A job is only added to the queries it belongs to"""
    provider.get_jobs("exp1", task_id="other-task")
    provider.get_jobs("exp1", state="done")
    provider.get_jobs("exp1", tags={"fold": "2"})
    provider.get_jobs("exp1", tags={"fold": "1"})

    provider.apply_event(submitted(tags=[JobTag(key="fold", value="1")]))

    assert "new-job" not in [
        j.identifier for j in provider.get_jobs("exp1", task_id="other-task")
    ]
    assert "new-job" not in [
        j.identifier for j in provider.get_jobs("exp1", state="done")
    ]
    assert "new-job" not in [
        j.identifier for j in provider.get_jobs("exp1", tags={"fold": "2"})
    ]
    # ... but it does belong to the query matching its tags
    assert "new-job" in [
        j.identifier for j in provider.get_jobs("exp1", tags={"fold": "1"})
    ]

    assert provider.calls["jobs:exp1"] == 4, "no query had to be read again"


def test_undecidable_query_is_dropped(provider):
    """A query the event cannot be checked against is read again"""
    provider.get_jobs("exp1", since=datetime(2026, 1, 1))
    provider.apply_event(submitted())

    provider.get_jobs("exp1", since=datetime(2026, 1, 1))
    assert provider.calls["jobs:exp1"] == 2


def test_job_of_another_run_is_ignored(provider):
    provider.get_jobs("exp1", run_id="run1")
    provider.apply_event(submitted(run_id="run2"))

    assert "new-job" not in [
        j.identifier for j in provider.get_jobs("exp1", run_id="run1")
    ]
    assert provider.calls["jobs:exp1"] == 1


def test_run_objects_follow_the_run(provider):
    """New jobs and actions add objects to a run: they are read again"""

    def read_all():
        for experiment_id in ("exp1", "exp2"):
            for run_id in ("run1", "run2"):
                provider.get_run_objects(experiment_id, run_id)

    read_all()
    provider.apply_event(submitted(run_id="run1"))
    provider.apply_event(
        ActionAddedEvent(experiment_id="exp2", run_id="run2", action_id="a1")
    )
    read_all()

    assert provider.calls["objects:exp1:run1"] == 2
    assert provider.calls["objects:exp2:run2"] == 2
    # The other runs keep their cached objects
    assert provider.calls["objects:exp1:run2"] == 1
    assert provider.calls["objects:exp2:run1"] == 1


def test_services_use_the_same_cache(provider):
    """Services are a read query like the others"""
    provider.get_services("exp1")
    provider.get_services("exp1")
    assert provider.calls["services:exp1"] == 1

    provider.get_services("exp1", refresh=True)
    assert provider.calls["services:exp1"] == 2

    # ... and they are dropped with the rest of the experiment
    provider.apply_event(ExperimentUpdatedEvent(experiment_id="exp1"))
    provider.get_services("exp1")
    assert provider.calls["services:exp1"] == 3


def test_experiment_event_invalidates_only_that_experiment(provider):
    provider.get_tags_map("exp1")
    provider.get_tags_map("exp2")

    provider.apply_event(ExperimentUpdatedEvent(experiment_id="exp1"))

    provider.get_tags_map("exp1")
    provider.get_tags_map("exp2")
    assert provider.calls["tags:exp1"] == 2
    assert provider.calls["tags:exp2"] == 1


def test_results_are_copies(provider):
    """Callers sorting or filtering a result must not corrupt the cache"""
    jobs = provider.get_jobs("exp1")
    jobs.clear()
    assert len(provider.get_jobs("exp1")) == 1

    tags = provider.get_tags_map("exp1")
    tags.clear()
    assert provider.get_tags_map("exp1") == {"exp1-job": {"tag": "value"}}

    assert provider.calls["jobs:exp1"] == 1, "no re-read happened"


def test_invalidate_caches(provider):
    provider.get_experiments()
    provider.get_jobs("exp1")

    provider.invalidate_caches("exp1")
    provider.get_experiments()
    provider.get_jobs("exp1")

    # exp1 and the workspace-wide queries are dropped
    assert provider.calls["jobs:exp1"] == 2
    assert provider.calls["experiments"] == 2


def test_none_is_a_cacheable_value():
    """A query answering None is cached, and not re-run as a miss"""

    class NoExperiment(CountingProvider):
        def _fetch_experiment(self, experiment_id, *, refresh=False):
            self.calls[f"experiment:{experiment_id}"] += 1
            return None

    provider = NoExperiment()
    assert provider.get_experiment("exp1") is None
    assert provider.get_experiment("exp1") is None
    assert provider.calls["experiment:exp1"] == 1


def test_concurrent_misses_fetch_once():
    """A query asked while it is being fetched waits for that fetch (e.g. the
    web UI warming its cache when a client connects)"""
    started, release = threading.Event(), threading.Event()

    class SlowProvider(CountingProvider):
        def _fetch_experiments(self, since=None, *, refresh=False):
            started.set()
            release.wait(5)
            return super()._fetch_experiments(since, refresh=refresh)

    provider = SlowProvider()
    first = threading.Thread(target=provider.get_experiments)
    first.start()
    assert started.wait(5)
    second = threading.Thread(target=provider.get_experiments)
    second.start()
    release.set()
    first.join(5)
    second.join(5)
    assert provider.calls["experiments"] == 1


# --- Events applied while a query is answered


def test_answer_missing_a_submitted_job_is_not_cached():
    """A job submitted while a query is answered cannot be added to the
    answer (not cached yet), which might miss it: it is not cached"""

    class Provider(CountingProvider):
        event_pending = True

        def state_read(self):
            # The event is applied once the state has been read
            if self.event_pending:
                self.event_pending = False
                self.apply_event(submitted(tags=[JobTag(key="fold", value="1")]))

        def _fetch_jobs(self, experiment_id=None, *args, **kwargs):
            jobs = super()._fetch_jobs(experiment_id, *args, **kwargs)
            self.state_read()
            return jobs

        def _fetch_tags_map(self, experiment_id, run_id=None, *, refresh=False):
            tags = super()._fetch_tags_map(experiment_id, run_id, refresh=refresh)
            self.state_read()
            return tags

    provider = Provider()
    provider.get_jobs("exp1")
    provider.get_jobs("exp1")
    assert provider.calls["jobs:exp1"] == 2, "the first answer was cached"
    provider.get_jobs("exp1")
    assert provider.calls["jobs:exp1"] == 2

    provider.event_pending = True
    provider.get_tags_map("exp1")
    provider.get_tags_map("exp1")
    assert provider.calls["tags:exp1"] == 2, "the first answer was cached"


def test_answer_missing_a_service_state_is_not_cached():
    """Same for the state of the services read while a query is answered"""

    class Provider(CountingProvider):
        def _fetch_services_from_storage(self, experiment_id, run_id):
            services = super()._fetch_services_from_storage(experiment_id, run_id)
            if self.calls[f"services:{experiment_id}"] == 1:
                self.apply_event(
                    ServiceStateChangedEvent(
                        experiment_id="exp1",
                        run_id="run1",
                        service_id="s1",
                        state="RUNNING",
                    )
                )
            return services

    provider = Provider()
    provider.services[("exp1", "run1")] = [_service("s1", "run1")]
    provider.get_services("exp1", run_id="run1")
    provider.get_services("exp1", run_id="run1")
    assert provider.calls["services:exp1"] == 2


def test_experiment_read_while_events_are_applied():
    """The jobs, services and actions of an experiment can be read (by the
    UIs, by the queries) while events add some, from another thread"""
    exp = MockExperiment(workdir=None, run_id="run1", experiment_id_override="exp1")

    def add(index: int):
        exp.apply_event(
            submitted(job_id=f"job-{index}", tags=[JobTag(key="fold", value="1")])
        )
        exp.apply_event(
            ServiceAddedEvent(
                experiment_id="exp1", run_id="run1", service_id=f"service-{index}"
            )
        )
        exp.apply_event(
            ActionAddedEvent(
                experiment_id="exp1", run_id="run1", action_id=f"action-{index}"
            )
        )

    add(0)
    add(1)
    for index, _ in enumerate(exp.job_infos.items(), start=2):
        add(index)
    for index, _ in enumerate(exp.services.items(), start=4):
        add(index)
    for index, _ in enumerate(exp.actions.items(), start=8):
        add(index)
    for index, _ in enumerate(exp.job_states.items(), start=16):
        add(index)

    assert len(exp.job_infos) == len(exp.services) == len(exp.actions) == 32
    assert exp.total_jobs == 32
    assert set(exp.tags) == set(exp.job_infos) == set(exp.state_dict()["job_states"])


def test_experiment_read_by_a_thread_while_events_are_applied():
    """Same, with a thread reading the experiment as fast as it can"""
    exp = MockExperiment(workdir=None, run_id="run1", experiment_id_override="exp1")
    done = threading.Event()
    errors: list[Exception] = []

    def read():
        try:
            while not done.is_set():
                for _ in exp.job_infos.items():
                    pass
                exp.state_dict()
                # (jobs are only added: read in this order)
                tagged = len(exp.tags)
                assert exp.total_jobs >= tagged
        except Exception as error:
            errors.append(error)

    reader = threading.Thread(target=read)
    reader.start()
    try:
        for index in range(2000):
            exp.apply_event(
                submitted(job_id=f"job-{index}", tags=[JobTag(key="fold", value="1")])
            )
    finally:
        done.set()
        reader.join(10)
    assert not errors
    assert exp.total_jobs == 2000


class TestQueryCache:
    def test_put_after_touch_is_not_stored(self):
        """An answer computed before the state changed is not stored"""
        cache = QueryCache()
        generation = cache.generation
        cache.touch()
        value = cache.put(
            ("a",), [1], experiment_id=None, generation=generation, copy=list
        )
        assert value == [1]
        assert cache.get(("a",)) is MISSING

        cache.put(("a",), [1], experiment_id=None, generation=cache.generation)
        assert cache.get(("a",)) == [1]

    def test_miss_returns_sentinel(self):
        cache = QueryCache()
        assert cache.get(("a",)) is MISSING

    def test_ttl_expiry(self, monkeypatch):
        cache = QueryCache(ttl=10.0)
        now = [1000.0]
        monkeypatch.setattr(
            "experimaestro.scheduler.query_cache.time.monotonic", lambda: now[0]
        )

        cache.put(("a",), "value", experiment_id=None)
        assert cache.get(("a",)) == "value"

        now[0] += 11.0
        assert cache.get(("a",)) is MISSING

    def test_invalidate_global_keeps_experiments(self):
        cache = QueryCache()
        cache.put(("experiments",), [], experiment_id=None)
        cache.put(("jobs", "exp1"), [], experiment_id="exp1")

        cache.invalidate_global()
        assert cache.get(("experiments",)) is MISSING
        assert cache.get(("jobs", "exp1")) == []

    def test_invalidate_experiment_drops_global_too(self):
        cache = QueryCache()
        cache.put(("experiments",), [], experiment_id=None)
        cache.put(("jobs", "exp1"), [], experiment_id="exp1")
        cache.put(("jobs", "exp2"), [], experiment_id="exp2")

        cache.invalidate("exp1")
        assert cache.get(("experiments",)) is MISSING
        assert cache.get(("jobs", "exp1")) is MISSING
        assert cache.get(("jobs", "exp2")) == []

    def test_hit_and_miss_counters(self):
        cache = QueryCache()
        cache.get(("a",))
        cache.put(("a",), 1, experiment_id=None)
        cache.get(("a",))
        assert (cache.hits, cache.misses) == (1, 1)


def test_datetime_arguments_are_hashable(provider):
    """Queries taking a datetime can be cached"""
    since = datetime(2026, 1, 1)
    provider.get_experiments(since=since)
    provider.get_experiments(since=since)
    assert provider.calls["experiments"] == 1


def test_current_run_invalidated_on_new_run_event(provider):
    """When a new run event arrives, cached current_run is dropped"""
    provider.get_current_run("exp1")
    assert provider.calls["current_run:exp1"] == 1

    provider.get_current_run("exp1")
    assert provider.calls["current_run:exp1"] == 1

    provider.apply_event(RunUpdatedEvent(experiment_id="exp1", run_id="run2"))
    provider.get_current_run("exp1")
    assert provider.calls["current_run:exp1"] == 2


def test_service_added_event_invalidates_services_cache(provider):
    """A new service drops the cached services of its run"""
    provider.get_services("exp1", run_id="run1")
    assert provider.calls["services:exp1"] == 1

    provider.get_services("exp1", run_id="run1")
    assert provider.calls["services:exp1"] == 1

    provider.apply_event(
        ServiceAddedEvent(experiment_id="exp1", run_id="run1", service_id="s1")
    )
    provider.get_services("exp1", run_id="run1")
    assert provider.calls["services:exp1"] == 2


def _service(service_id: str, run_id: str) -> MockService:
    return MockService(
        service_id=service_id,
        description_text="",
        state_dict_data={},
        experiment_id="exp1",
        run_id=run_id,
        state="STOPPED",
    )


class LiveService:
    """Stands for the live service of a service started by this process"""

    def __init__(self, url: str = "http://localhost:6006"):
        self.state = ServiceState.RUNNING
        self.url = url

    def get_url(self) -> str:
        return self.url


def _start(service: MockService, url: str = "http://localhost:6006") -> LiveService:
    """Marks a service read from storage as started by this process"""
    service._live_service = LiveService(url)
    return service._live_service


def test_service_added_event_keeps_other_runs(provider):
    """A new service keeps the cached services of the other runs, and those
    that already list it (the same instances are returned)"""
    provider.services[("exp1", "run1")] = [_service("s1", "run1")]
    provider.services[("exp1", "run2")] = [_service("s1", "run2")]
    run1 = provider.get_services("exp1", run_id="run1")
    run2 = provider.get_services("exp1", run_id="run2")
    assert provider.calls["services:exp1"] == 2

    # Already known (e.g. replayed event), or added to another run
    provider.apply_event(
        ServiceAddedEvent(experiment_id="exp1", run_id="run1", service_id="s1")
    )
    provider.apply_event(
        ServiceAddedEvent(experiment_id="exp1", run_id="run3", service_id="s2")
    )
    assert provider.get_services("exp1", run_id="run1")[0] is run1[0]
    assert provider.get_services("exp1", run_id="run2")[0] is run2[0]
    assert provider.calls["services:exp1"] == 2


def test_service_state_changed_updates_cached_services(provider):
    """A service state change updates the cached service in place"""
    provider.services[("exp1", "run1")] = [_service("s1", "run1")]
    (service,) = provider.get_services("exp1", run_id="run1")

    provider.apply_event(
        ServiceStateChangedEvent(
            experiment_id="exp1", run_id="run1", service_id="s1", state="RUNNING"
        )
    )
    (cached,) = provider.get_services("exp1", run_id="run1")
    assert cached is service
    assert cached.state.name == "RUNNING"
    assert provider.calls["services:exp1"] == 1


def _write_run_status(workspace: Path, exp_id: str, run_id: str) -> Path:
    import json

    run_dir = workspace / "experiments" / exp_id / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    status = {
        "experiment_id": exp_id,
        "run_id": run_id,
        "status": "running",
        "jobs": {},
        "services": {},
        "actions": {},
        "events_count": 0,
    }
    (run_dir / "status.json").write_text(json.dumps(status))
    return run_dir


def test_workspace_provider_service_added_invalidates_services_cache(tmp_path):
    """WorkspaceStateProvider._on_experiment_event drops cached services on ServiceAddedEvent

    Regression test: if get_services() is queried for a relaunched run before
    ServiceAddedEvent arrives, the cached empty list must be invalidated when
    the service is later registered.
    """
    from experimaestro.scheduler.workspace_state_provider import WorkspaceStateProvider

    _write_run_status(tmp_path, "exp1", "run1")
    (tmp_path / "experiments" / "exp1" / "current").symlink_to("run1")

    provider = WorkspaceStateProvider(tmp_path, no_cleanup=True)
    try:
        assert provider.get_services("exp1", "run1") == []

        provider._on_experiment_event(
            "exp1",
            ServiceAddedEvent(
                experiment_id="exp1",
                run_id="run1",
                service_id="tensorboard",
                description="TensorBoard",
                service_class="xpmir.TensorboardService",
                state_dict={},
            ),
        )

        services = provider.get_services("exp1", "run1")
        assert [s.id for s in services] == ["tensorboard"]

        provider._on_experiment_event(
            "exp1",
            ServiceStateChangedEvent(
                experiment_id="exp1",
                run_id="run1",
                service_id="tensorboard",
                state="RUNNING",
            ),
        )
        (svc,) = provider.get_services("exp1", "run1")
        assert svc.state.name == "RUNNING"
    finally:
        provider.close()


def test_workspace_provider_refresh_resolves_updated_current_run(tmp_path):
    """Explicit refresh=True re-reads the current run symlink on WorkspaceStateProvider"""
    from experimaestro.scheduler.workspace_state_provider import WorkspaceStateProvider

    _write_run_status(tmp_path, "exp1", "run1")
    _write_run_status(tmp_path, "exp1", "run2")
    current_link = tmp_path / "experiments" / "exp1" / "current"
    current_link.symlink_to("run1")

    provider = WorkspaceStateProvider(tmp_path, no_cleanup=True)
    try:
        exp = provider.get_experiment("exp1")
        assert exp is not None
        assert exp.run_id == "run1"

        current_link.unlink()
        current_link.symlink_to("run2")

        refreshed = provider.get_experiment("exp1", refresh=True)
        assert refreshed is not None
        assert refreshed.run_id == "run2"
    finally:
        provider.close()


def test_started_service_survives_experiment_cache_invalidation(provider):
    """Started services in _service_cache survive experiment/run invalidations
    (e.g. killing, finishing, or relaunching an experiment)"""
    from experimaestro.scheduler.state_status import RunCompletedEvent

    provider.services[("exp1", "run1")] = [_service("tensorboard", "run1")]
    (service,) = provider.get_services("exp1", run_id="run1")
    live = _start(service)

    # Simulate storage returning a fresh STOPPED instance on re-read
    provider.services[("exp1", "run1")] = [_service("tensorboard", "run1")]

    for event in (
        ExperimentUpdatedEvent(experiment_id="exp1"),
        RunUpdatedEvent(experiment_id="exp1", run_id="run1"),
        RunCompletedEvent(experiment_id="exp1", run_id="run1"),
    ):
        provider.apply_event(event)
        assert provider.get_started_services() == [service]
        (fetched,) = provider.get_services("exp1", run_id="run1")
        assert fetched is service
        assert fetched.state.name == "RUNNING"

    # Once stopped, get_started_services drops it and refresh replaces it
    live.state = ServiceState.STOPPED
    assert provider.get_started_services() == []
    (fresh,) = provider.get_services("exp1", run_id="run1", refresh=True)
    assert fresh is not service
    assert fresh.state.name == "STOPPED"


def test_started_service_survives_service_added_and_refresh(provider):
    """Adding another service to the same run or refreshing preserves running services"""
    provider.services[("exp1", "run1")] = [_service("s1", "run1")]
    (running_s1,) = provider.get_services("exp1", run_id="run1")
    _start(running_s1)

    # Storage now has a fresh STOPPED s1 and a newly added s2
    provider.services[("exp1", "run1")] = [
        _service("s1", "run1"),
        _service("s2", "run1"),
    ]
    provider.apply_event(
        ServiceAddedEvent(experiment_id="exp1", run_id="run1", service_id="s2")
    )

    services = provider.get_services("exp1", run_id="run1")
    assert [s.id for s in services] == ["s1", "s2"]
    assert services[0] is running_s1
    assert services[0].state.name == "RUNNING"

    refreshed = provider.get_services("exp1", run_id="run1", refresh=True)
    assert refreshed[0] is running_s1


def test_service_read_running_follows_events(provider):
    """A service read from storage is not kept once its cached lists are
    dropped, and its state follows the events meanwhile"""
    provider.services[("exp1", "run1")] = [_service("viewer", "run1")]
    (service,) = provider.get_services("exp1", run_id="run1")
    provider.apply_event(
        ServiceStateChangedEvent(
            experiment_id="exp1", run_id="run1", service_id="viewer", state="RUNNING"
        )
    )
    assert provider.get_started_services() == [service]

    # The services list is dropped (the run was updated), then the service stops
    provider._query_cache.drop(("services", "exp1", "run1"))
    provider.apply_event(
        ServiceStateChangedEvent(
            experiment_id="exp1", run_id="run1", service_id="viewer", state="STOPPED"
        )
    )
    assert provider.get_started_services() == []

    provider.services[("exp1", "run1")] = [_service("viewer", "run1")]
    provider.apply_event(RunUpdatedEvent(experiment_id="exp1", run_id="run1"))
    (fresh,) = provider.get_services("exp1", run_id="run1")
    assert fresh is not service
    assert provider._service_cache == {("exp1", "run1", "viewer"): fresh}


def test_current_run_shares_cache_key_with_explicit_run_id(provider):
    """run_id=None resolves to get_current_run() so Current run and explicit run_id
    share the exact same cache entry"""
    provider.get_jobs("exp1")
    provider.get_jobs("exp1", run_id="run1")
    assert provider.calls["jobs:exp1"] == 1

    provider.get_tags_map("exp1")
    provider.get_tags_map("exp1", run_id="run1")
    assert provider.calls["tags:exp1"] == 1

    provider.get_dependencies_map("exp1")
    provider.get_dependencies_map("exp1", run_id="run1")
    assert provider.calls["deps:exp1"] == 1

    provider.get_experiment_job_info("exp1")
    provider.get_experiment_job_info("exp1", run_id="run1")
    assert provider.calls["job_info:exp1"] == 1

    provider.get_run_objects("exp1")
    provider.get_run_objects("exp1", run_id="run1")
    assert provider.calls["objects:exp1:run1"] == 1


def test_state_bridge_broadcasts_job_add_on_submitted_experiment_job_state(provider):
    """StateBridge sends job.add for ExperimentJobStateEvent(scheduler_state='submitted')
    and job.update for subsequent states"""
    import asyncio
    from experimaestro.webui.state_bridge import StateBridge

    sent: list[tuple[str, dict]] = []

    class FakeWSHandler:
        def recipients(self, event):
            return ["ws1"]

        async def send_event(self, event, msg_type, payload, recipients=None):
            sent.append((msg_type, payload))

    bridge = StateBridge.__new__(StateBridge)
    bridge.state_provider = provider
    bridge.ws_handler = FakeWSHandler()

    asyncio.run(
        bridge._handle_experiment_job_state(
            ExperimentJobStateEvent(
                job_id="exp1-job",
                task_id="task.a",
                experiment_id="exp1",
                run_id="run1",
                scheduler_state="submitted",
            )
        )
    )
    asyncio.run(
        bridge._handle_experiment_job_state(
            ExperimentJobStateEvent(
                job_id="exp1-job",
                task_id="task.a",
                experiment_id="exp1",
                run_id="run1",
                scheduler_state="running",
            )
        )
    )

    assert [msg_type for msg_type, _ in sent] == ["job.add", "job.update"]
    assert sent[0][1]["jobId"] == sent[1][1]["jobId"]
    assert sent[0][1]["experimentIds"] == ["exp1"]


def test_submitted_job_without_tags_or_deps_is_added_to_experiment_and_get_job(
    provider,
):
    """ExperimentJobStateEvent(scheduler_state='submitted') with no tags/deps
    populates MockExperiment.job_infos and makes get_job() return the cached job
    even before its directory exists on disk"""
    exp = MockExperiment(workdir=None, run_id="run1", experiment_id_override="exp1")
    event = ExperimentJobStateEvent(
        job_id="root-job",
        task_id="task.root",
        experiment_id="exp1",
        run_id="run1",
        scheduler_state="submitted",
        tags=[],
        depends_on=[],
    )
    exp.apply_event(event)
    assert "root-job" in exp.job_infos
    assert exp.job_infos["root-job"].task_id == "task.root"

    # Simulate _fetch_job returning None (directory not yet created on disk)
    provider._fetch_job = lambda task_id, job_id, *, refresh=False: None
    assert provider.get_job("task.root", "root-job") is None

    provider.apply_event(event)
    job = provider.get_job("task.root", "root-job")
    assert job is not None
    assert job.identifier == "root-job"


def test_proxy_service_url_falls_back_to_started_service_after_relaunch(provider):
    """When an experiment relaunches (current_run=run2, STOPPED), proxy sub-requests
    without runId still resolve to the RUNNING service from run1"""
    from types import SimpleNamespace
    from experimaestro.webui.routes.proxy import _service_url

    svc_run0 = _service("tensorboard", "run0")
    svc_run1 = _service("tensorboard", "run1")
    svc_run2 = _service("tensorboard", "run2")
    # The service of run2 cannot be recreated (to_service() returns it)
    svc_run2.to_service = lambda: svc_run2

    provider.services[("exp1", "run0")] = [svc_run0]
    provider.services[("exp1", "run1")] = [svc_run1]
    provider.services[("exp1", "run2")] = [svc_run2]

    # The services of run0 and run1 were started (the latest is used)
    provider.get_services("exp1", run_id="run1")
    provider.get_services("exp1", run_id="run0")
    _start(svc_run0, "http://localhost:54818")
    _start(svc_run1, "http://localhost:54819")
    # Switch current run to run2
    provider._fetch_current_run = lambda exp_id, *, refresh=False: "run2"
    provider.apply_event(RunUpdatedEvent(experiment_id="exp1", run_id="run2"))

    server = SimpleNamespace(state_provider=provider)
    url, err = _service_url(server, "exp1", "tensorboard", None)
    assert err is None
    assert url == "http://localhost:54819"

    # Explicit run_id=run1 also resolves directly
    url_explicit, err_explicit = _service_url(server, "exp1", "tensorboard", "run1")
    assert err_explicit is None
    assert url_explicit == "http://localhost:54819"
