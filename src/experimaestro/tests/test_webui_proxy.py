"""Tests for the service proxy of the web UI"""

import threading
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from websockets.sync.server import serve

from experimaestro.webui.routes import proxy


@pytest.fixture
def echo_service():
    """A websocket service answering each message with its path and content"""

    def handler(connection):
        for message in connection:
            if isinstance(message, bytes):
                connection.send(message[::-1])
            else:
                connection.send(f"{connection.request.path}:{message}")

    with serve(handler, "localhost", 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        yield f"http://localhost:{server.socket.getsockname()[1]}"
        server.shutdown()


@pytest.fixture
def client(echo_service, monkeypatch):
    monkeypatch.setattr(proxy, "_service_url", lambda *_: (echo_service, None))
    app = FastAPI()
    app.state.server = SimpleNamespace(token="secret")
    app.include_router(proxy.router)
    return TestClient(app)


def test_websocket_proxy(client):
    client.cookies.set("experimaestro_token", "secret")
    with client.websocket_connect("/services/xp/viewer/websocket?runId=1") as ws:
        ws.send_text("hello")
        assert ws.receive_text() == "/websocket?runId=1:hello"
        ws.send_bytes(b"abc")
        assert ws.receive_bytes() == b"cba"


def test_websocket_proxy_requires_token(client):
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/services/xp/viewer/websocket"):
            pass


@pytest.fixture
def asked(monkeypatch):
    """Runs of the services asked to the proxy (which answers 404)"""
    runs: list = []

    def service_url(server, experiment_id, service_id, run_id):
        runs.append((experiment_id, service_id, run_id))
        return None, (404, "not found")

    monkeypatch.setattr(proxy, "_service_url", service_url)
    app = FastAPI()
    app.state.server = SimpleNamespace(token="secret")
    app.include_router(proxy.router)
    return TestClient(app), runs


def test_run_in_path(asked):
    """The run is part of the path of the service of a run (so that relative
    requests keep it)"""
    client, runs = asked
    client.get("/services/xp/_runs/20260101_120000/viewer/data/plugins")
    client.get("/services/xp/viewer/data?runId=20260101_120000")
    client.get("/services/xp/viewer/data")
    assert runs == [
        ("xp", "viewer", "20260101_120000"),
        ("xp", "viewer", "20260101_120000"),
        ("xp", "viewer", None),
    ]


def test_run_from_referer(asked):
    """The relative requests of a page opened with ``?runId=`` get the run
    from their referer (only if it is a page of the same service)"""
    client, runs = asked
    page = "http://testserver/services/xp/viewer/?runId=r1"
    other = "http://testserver/services/xp/other/?runId=r2"
    client.get("/services/xp/viewer/data", headers={"Referer": page})
    client.get("/services/xp/viewer/data", headers={"Referer": other})
    assert runs == [("xp", "viewer", "r1"), ("xp", "viewer", None)]


def test_redirects_encode_ids(asked):
    """The redirections to the service root encode the ids and keep the query"""
    client, _ = asked
    response = client.get(
        "/services/my%20xp/_runs/r%201/view%2Ber", follow_redirects=False
    )
    assert response.headers["location"] == "/services/my%20xp/_runs/r%201/view%2Ber/"
    response = client.get("/services/xp/viewer?runId=r1", follow_redirects=False)
    assert response.headers["location"] == "/services/xp/viewer/?runId=r1"
