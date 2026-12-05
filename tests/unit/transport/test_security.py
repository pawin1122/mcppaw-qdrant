"""HTTP security middleware tests."""

from __future__ import annotations

import asyncio
import json
from typing import Any, cast

import pytest

from mcppaw_qdrant.config.models import HttpConfig
from mcppaw_qdrant.transport.context import CallCancellationRegistry
from mcppaw_qdrant.transport.security import (
    BodySizeLimitMiddleware,
    OriginHostGuard,
    SessionConcurrencyMiddleware,
)

Scope = dict[str, Any]
Message = dict[str, Any]


def _scope(
    *,
    method: str = "POST",
    path: str = "/mcp",
    headers: dict[str, str] | None = None,
) -> Scope:
    return {
        "type": "http",
        "method": method,
        "path": path,
        "headers": [
            (key.lower().encode("latin-1"), value.encode("latin-1"))
            for key, value in (headers or {}).items()
        ],
    }


async def _call(
    app: Any,
    scope: Scope,
    *,
    body_messages: list[Message] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    sent: list[Message] = []
    messages = list(body_messages or [{"type": "http.request", "body": b"", "more_body": False}])

    async def receive() -> Message:
        if messages:
            return messages.pop(0)
        return {"type": "http.disconnect"}

    async def send(message: Message) -> None:
        sent.append(message)

    await app(scope, receive, send)
    start = next(message for message in sent if message["type"] == "http.response.start")
    body = b"".join(
        message.get("body", b"")
        for message in sent
        if message["type"] == "http.response.body"
    )
    headers = {
        key.decode("latin-1").lower(): value.decode("latin-1")
        for key, value in start.get("headers", [])
    }
    return int(start["status"]), headers, body


class _Downstream:
    def __init__(
        self,
        *,
        status: int = 200,
        response_headers: dict[str, str] | None = None,
        capture_receive: bool = False,
    ) -> None:
        self.status = status
        self.response_headers = response_headers or {}
        self.capture_receive = capture_receive
        self.called = False
        self.body = b""
        self.received: list[Message] = []

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        self.called = True
        while True:
            message = await receive()
            self.received.append(message)
            if message["type"] != "http.request":
                break
            self.body += message.get("body", b"")
            if not message.get("more_body", False):
                break
        await send(
            {
                "type": "http.response.start",
                "status": self.status,
                "headers": [
                    (key.encode("latin-1"), value.encode("latin-1"))
                    for key, value in self.response_headers.items()
                ],
            }
        )
        await send({"type": "http.response.body", "body": b"ok"})


def _json(body: bytes) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(body.decode("utf-8")))


@pytest.mark.asyncio
async def test_valid_host_and_origin_reach_downstream() -> None:
    downstream = _Downstream()
    guard = OriginHostGuard(downstream, http=HttpConfig())
    status, _, _ = await _call(
        guard,
        _scope(
            headers={
                "Host": "127.0.0.1:8787",
                "Origin": "http://127.0.0.1:8787",
            }
        ),
    )
    assert status == 200
    assert downstream.called


@pytest.mark.asyncio
async def test_invalid_host_is_rejected() -> None:
    downstream = _Downstream()
    guard = OriginHostGuard(downstream, http=HttpConfig())
    status, headers, body = await _call(
        guard,
        _scope(headers={"Host": "evil.example:8787"}),
    )
    assert status == 403
    assert _json(body)["code"] == "ORIGIN_REJECTED"
    assert "access-control-allow-origin" not in headers
    assert not downstream.called


@pytest.mark.asyncio
async def test_missing_host_is_rejected() -> None:
    downstream = _Downstream()
    guard = OriginHostGuard(downstream, http=HttpConfig())
    status, _, _ = await _call(guard, _scope())
    assert status == 403
    assert not downstream.called


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "origin",
    [
        "null",
        "https://127.0.0.1:8787",
        "http://[::1]:8787",
        "http://192.0.2.10:8787",
    ],
)
async def test_bad_origins_are_rejected(origin: str) -> None:
    downstream = _Downstream()
    guard = OriginHostGuard(downstream, http=HttpConfig())
    status, _, _ = await _call(
        guard,
        _scope(headers={"Host": "127.0.0.1:8787", "Origin": origin}),
    )
    assert status == 403
    assert not downstream.called


@pytest.mark.asyncio
async def test_allowed_origins_replace_builtin_set() -> None:
    http = HttpConfig(allowed_origins=("http://127.0.0.1:9999",))
    downstream = _Downstream()
    guard = OriginHostGuard(downstream, http=http)
    status, _, _ = await _call(
        guard,
        _scope(
            headers={
                "Host": "127.0.0.1:8787",
                "Origin": "http://127.0.0.1:8787",
            }
        ),
    )
    assert status == 403
    status, _, _ = await _call(
        _Downstream(),
        _scope(
            headers={
                "Host": "127.0.0.1:8787",
                "Origin": "http://127.0.0.1:9999",
            }
        ),
    )
    assert status == 200


@pytest.mark.asyncio
async def test_method_and_path_rules() -> None:
    downstream = _Downstream()
    guard = OriginHostGuard(downstream, http=HttpConfig())
    status, headers, body = await _call(
        guard,
        _scope(method="PUT", headers={"Host": "127.0.0.1:8787"}),
    )
    assert status == 405
    assert headers["allow"] == "POST, GET, DELETE"
    assert body == b""
    status, _, _ = await _call(
        guard,
        _scope(method="PUT", path="/other", headers={"Host": "127.0.0.1:8787"}),
    )
    assert status == 200


@pytest.mark.asyncio
async def test_body_size_content_length_and_chunked() -> None:
    downstream = _Downstream()
    limit = BodySizeLimitMiddleware(downstream, max_body_bytes=4)
    status, _, body = await _call(
        limit,
        _scope(headers={"Host": "127.0.0.1:8787", "Content-Length": "5"}),
    )
    assert status == 413
    assert _json(body)["code"] == "REQUEST_TOO_LARGE"
    assert not downstream.called

    status, _, _ = await _call(
        limit,
        _scope(headers={"Host": "127.0.0.1:8787", "Content-Length": "4"}),
        body_messages=[
            {"type": "http.request", "body": b"abcd", "more_body": False}
        ],
    )
    assert status == 200
    assert downstream.body == b"abcd"

    downstream = _Downstream()
    limit = BodySizeLimitMiddleware(downstream, max_body_bytes=4)
    status, _, body = await _call(
        limit,
        _scope(headers={"Host": "127.0.0.1:8787"}),
        body_messages=[
            {"type": "http.request", "body": b"abc", "more_body": True},
            {"type": "http.request", "body": b"de", "more_body": False},
        ],
    )
    assert status == 413
    assert _json(body)["code"] == "REQUEST_TOO_LARGE"
    assert "5 B" in _json(body)["message"]
    assert not downstream.called


@pytest.mark.asyncio
async def test_session_limit_and_release() -> None:
    downstream = _Downstream(
        response_headers={"mcp-session-id": "s1"},
    )
    middleware = SessionConcurrencyMiddleware(
        downstream,
        max_sessions=1,
        path="/mcp",
    )
    status, headers, _ = await _call(
        middleware,
        _scope(headers={"Host": "127.0.0.1:8787"}),
    )
    assert status == 200
    assert headers["mcp-session-id"] == "s1"

    status, headers, body = await _call(
        middleware,
        _scope(headers={"Host": "127.0.0.1:8787"}),
    )
    assert status == 429
    assert headers["retry-after"] == "5"
    assert _json(body)["scope"] == "session"

    status, _, _ = await _call(
        _Downstream(),
        _scope(headers={"Host": "127.0.0.1:8787", "mcp-session-id": "s1"}),
    )
    assert status == 200


@pytest.mark.asyncio
async def test_delete_releases_session() -> None:
    downstream = _Downstream(response_headers={"mcp-session-id": "s1"})
    middleware = SessionConcurrencyMiddleware(downstream, max_sessions=1, path="/mcp")
    await _call(middleware, _scope(headers={"Host": "127.0.0.1:8787"}))
    status, _, _ = await _call(
        middleware,
        _scope(method="DELETE", headers={"Host": "127.0.0.1:8787", "mcp-session-id": "s1"}),
    )
    assert status == 200
    # s1 was already tracked and DELETE release makes room for a new session.
    downstream2 = _Downstream(response_headers={"mcp-session-id": "s2"})
    middleware._app = cast(Any, downstream2)
    status, _, _ = await _call(
        middleware,
        _scope(headers={"Host": "127.0.0.1:8787"}),
    )
    assert status == 200


@pytest.mark.asyncio
async def test_concurrent_new_sessions_are_atomic() -> None:
    class DelayedDownstream:
        def __init__(self) -> None:
            self.counter = 0

        async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
            self.counter += 1
            session_id = f"s{self.counter}"
            await asyncio.sleep(0.05)
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"mcp-session-id", session_id.encode())],
                }
            )
            await send({"type": "http.response.body", "body": b""})

    middleware = SessionConcurrencyMiddleware(
        cast(Any, DelayedDownstream()),
        max_sessions=1,
        path="/mcp",
    )
    first, second = await asyncio.gather(
        _call(middleware, _scope(headers={"Host": "127.0.0.1:8787"})),
        _call(middleware, _scope(headers={"Host": "127.0.0.1:8787"})),
    )
    assert sorted([first[0], second[0]]) == [200, 429]


@pytest.mark.asyncio
async def test_downstream_404_releases_tracked_session() -> None:
    downstream = _Downstream(response_headers={"mcp-session-id": "s1"})
    middleware = SessionConcurrencyMiddleware(downstream, max_sessions=1, path="/mcp")
    await _call(middleware, _scope(headers={"Host": "127.0.0.1:8787"}))

    downstream404 = _Downstream(status=404)
    middleware._app = cast(Any, downstream404)
    status, _, _ = await _call(
        middleware,
        _scope(headers={"Host": "127.0.0.1:8787", "mcp-session-id": "s1"}),
    )
    assert status == 404

    downstream2 = _Downstream(response_headers={"mcp-session-id": "s2"})
    middleware._app = cast(Any, downstream2)
    status, _, _ = await _call(
        middleware,
        _scope(headers={"Host": "127.0.0.1:8787"}),
    )
    assert status == 200


@pytest.mark.asyncio
async def test_http_disconnect_cancels_scope_request_ids() -> None:
    registry = CallCancellationRegistry()
    created: list[asyncio.Event] = []

    async def downstream(scope: Scope, receive: Any, send: Any) -> None:
        created.append(registry.new("r1"))
        await receive()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    middleware = SessionConcurrencyMiddleware(
        cast(Any, downstream),
        max_sessions=1,
        path="/mcp",
        cancellation_registry=registry,
    )
    await _call(
        middleware,
        _scope(headers={"Host": "127.0.0.1:8787"}),
        body_messages=[{"type": "http.disconnect"}],
    )
    assert created[0].is_set()
