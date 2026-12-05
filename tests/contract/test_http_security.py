"""HTTP transport security contract tests."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from starlette.testclient import TestClient

from mcppaw_qdrant.config.loader import CliOverrides, load_config
from mcppaw_qdrant.config.models import AppConfig
from mcppaw_qdrant.runtime.ids import Uuid4Generator
from mcppaw_qdrant.transport.context import (
    CallCancellationRegistry,
    CallContextFactory,
)
from mcppaw_qdrant.transport.server import build_http_app, build_server
from tests.unit.tools.test_handlers_validation import (
    FakeLifecycle,
    FakeSearch,
    _handlers,
    _search_result,
    _upload_result,
)

_MINIMAL = Path(__file__).resolve().parents[1] / "fixtures" / "configs" / "minimal.toml"
_BASE_HEADERS = {
    "Host": "127.0.0.1:8787",
    "Content-Type": "application/json",
    "Accept": "application/json, text/event-stream",
}
_INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-03-26",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "0"},
    },
}


def _config(*, max_sessions: int | None = None) -> AppConfig:
    config = load_config(
        cli=CliOverrides(config_path=_MINIMAL),
        env={},
        cwd=_MINIMAL.parent,
    )
    if max_sessions is not None:
        config = config.model_copy(
            update={
                "concurrency": config.concurrency.model_copy(
                    update={"max_sessions": max_sessions}
                )
            }
        )
    return config


@contextmanager
def _client(*, max_sessions: int | None = None) -> Iterator[TestClient]:
    config = _config(max_sessions=max_sessions)
    handlers, clock = _handlers(
        lifecycle=FakeLifecycle(upload_result=_upload_result()),
        search=FakeSearch(result=_search_result([])),
    )
    registry = CallCancellationRegistry()
    server = build_server(
        config=config,
        handlers=handlers,
        ctx_factory=CallContextFactory(
            config=config,
            ids=Uuid4Generator(),
            clock=clock,
        ),
        cancellation_registry=registry,
        logger=logging.getLogger("test.http_security"),
    )
    app = build_http_app(
        config=config,
        server=server,
        logger=logging.getLogger("test.http_security"),
        cancellation_registry=registry,
    )
    with TestClient(app) as client:
        yield client


def test_malicious_origin_or_host_is_403() -> None:
    with _client() as client:
        bad_origin = client.post(
            "/mcp",
            headers={**_BASE_HEADERS, "Origin": "http://evil.example"},
            json={},
        )
        bad_host = client.post(
            "/mcp",
            headers={**_BASE_HEADERS, "Host": "evil.example:8787"},
            json={},
        )
    assert bad_origin.status_code == 403
    assert bad_origin.json()["code"] == "ORIGIN_REJECTED"
    assert "access-control-allow-origin" not in bad_origin.headers
    assert bad_host.status_code == 403


def test_wrong_method_is_405_with_allow() -> None:
    with _client() as client:
        response = client.put("/mcp", headers=_BASE_HEADERS)
    assert response.status_code == 405
    assert response.headers["allow"] == "POST, GET, DELETE"
    assert response.content == b""


def test_24_mib_plus_one_is_413() -> None:
    with _client() as client:
        response = client.post(
            "/mcp",
            headers={**_BASE_HEADERS, "Content-Length": "25165825"},
            content=b"",
        )
    assert response.status_code == 413
    assert response.json()["code"] == "REQUEST_TOO_LARGE"


def test_loopback_initialize_reaches_mcp() -> None:
    with _client() as client:
        response = client.post("/mcp", headers=_BASE_HEADERS, json=_INITIALIZE)
    assert response.status_code == 200
    assert response.headers.get("mcp-session-id")


def test_new_session_over_limit_is_429() -> None:
    with _client(max_sessions=1) as client:
        first = client.post("/mcp", headers=_BASE_HEADERS, json=_INITIALIZE)
        second = client.post("/mcp", headers=_BASE_HEADERS, json=_INITIALIZE)
    assert first.status_code == 200
    assert second.status_code == 429
    assert second.headers["retry-after"] == "5"
    assert second.json()["scope"] == "session"
    assert json.loads(second.text)["code"] == "BUSY"
