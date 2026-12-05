"""HTTP security middleware."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

from starlette.responses import JSONResponse, Response

from mcppaw_qdrant.config.models import HttpConfig
from mcppaw_qdrant.transport.context import (
    CallCancellationRegistry,
    bind_call_scope,
    reset_call_scope,
)

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

_ALLOWED_METHODS = ("POST", "GET", "DELETE")
_ALLOW_HEADER = "POST, GET, DELETE"


def _headers(scope: Scope) -> dict[str, str]:
    raw = scope.get("headers", [])
    return {
        key.decode("latin-1").lower(): value.decode("latin-1")
        for key, value in raw
    }


async def _send_origin_rejected(
    scope: Scope,
    receive: Receive,
    send: Send,
) -> None:
    response = JSONResponse(
        status_code=403,
        content={
            "code": "ORIGIN_REJECTED",
            "message": "请求来源被拒绝：仅允许本机回环地址访问。",
        },
    )
    await response(scope, receive, send)


async def _send_request_too_large(
    scope: Scope,
    receive: Receive,
    send: Send,
    *,
    actual_bytes: int,
    max_bytes: int,
) -> None:
    response = JSONResponse(
        status_code=413,
        content={
            "code": "REQUEST_TOO_LARGE",
            "message": f"请求体过大（{actual_bytes} B，上限 {max_bytes} B）。",
        },
    )
    await response(scope, receive, send)


async def _send_busy_session(
    scope: Scope,
    receive: Receive,
    send: Send,
) -> None:
    response = JSONResponse(
        status_code=429,
        content={
            "code": "BUSY",
            "message": "服务繁忙（并发上限），请稍后重试。",
            "scope": "session",
        },
        headers={"Retry-After": "5"},
    )
    await response(scope, receive, send)


class OriginHostGuard:
    """Validate Host, Origin, method and path before the MCP app."""

    def __init__(self, app: ASGIApp, *, http: HttpConfig) -> None:
        self._app = app
        self._path = http.path
        self._port = http.port
        self._hosts = frozenset(
            {
                f"127.0.0.1:{self._port}",
                f"localhost:{self._port}",
                f"[::1]:{self._port}",
            }
        )
        if http.allowed_origins:
            self._origins = frozenset(origin.lower() for origin in http.allowed_origins)
        else:
            self._origins = frozenset(
                {
                    f"http://127.0.0.1:{self._port}",
                    f"http://localhost:{self._port}",
                }
            )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        headers = _headers(scope)
        host = headers.get("host", "").lower()
        if host not in self._hosts:
            await _send_origin_rejected(scope, receive, send)
            return
        origin = headers.get("origin")
        if origin is not None and origin.lower() not in self._origins:
            await _send_origin_rejected(scope, receive, send)
            return
        if scope.get("path") == self._path:
            method = str(scope.get("method", "")).upper()
            if method not in _ALLOWED_METHODS:
                response = Response(
                    status_code=405,
                    headers={"Allow": _ALLOW_HEADER},
                )
                await response(scope, receive, send)
                return
        await self._app(scope, receive, send)


class BodySizeLimitMiddleware:
    """Enforce the inbound request body limit before the MCP app."""

    def __init__(self, app: ASGIApp, *, max_body_bytes: int) -> None:
        self._app = app
        self._max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        headers = _headers(scope)
        content_length = headers.get("content-length")
        if content_length is not None and content_length.isdigit():
            declared = int(content_length)
            if declared > self._max_body_bytes:
                await _send_request_too_large(
                    scope,
                    receive,
                    send,
                    actual_bytes=declared,
                    max_bytes=self._max_body_bytes,
                )
                return
        messages: list[Message] = []
        total = 0
        while True:
            message = await receive()
            if message["type"] != "http.request":
                messages.append(message)
                break
            body = message.get("body", b"")
            total += len(body)
            if total > self._max_body_bytes:
                await _send_request_too_large(
                    scope,
                    receive,
                    send,
                    actual_bytes=total,
                    max_bytes=self._max_body_bytes,
                )
                return
            messages.append(message)
            if not message.get("more_body", False):
                break

        async def replay() -> Message:
            if messages:
                return messages.pop(0)
            return await receive()

        await self._app(scope, replay, send)


class SessionConcurrencyMiddleware:
    """Track MCP sessions and reject new sessions over the configured limit."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        max_sessions: int,
        path: str = "/mcp",
        cancellation_registry: CallCancellationRegistry | None = None,
    ) -> None:
        self._app = app
        self._max_sessions = max_sessions
        self._path = path
        self._registry = cancellation_registry
        self._sessions: set[str] = set()
        self._reservations: set[str] = set()
        self._lock = asyncio.Lock()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("path") != self._path:
            await self._app(scope, receive, send)
            return
        headers = _headers(scope)
        session_id = headers.get("mcp-session-id")
        reservation: str | None = None
        if session_id is None:
            busy = False
            async with self._lock:
                if (
                    len(self._sessions) + len(self._reservations)
                    >= self._max_sessions
                ):
                    busy = True
                else:
                    reservation = uuid.uuid4().hex
                    self._reservations.add(reservation)
            if busy:
                await _send_busy_session(scope, receive, send)
                return

        member_scope: set[str] = set()
        token = (
            bind_call_scope(member_scope)
            if self._registry is not None
            else None
        )

        async def receive_wrapper() -> Message:
            message = await receive()
            if message["type"] == "http.disconnect" and self._registry is not None:
                for request_id in list(member_scope):
                    self._registry.cancel(request_id)
            return message

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                status = int(message.get("status", 0))
                response_headers = {
                    key.decode("latin-1").lower(): value.decode("latin-1")
                    for key, value in message.get("headers", [])
                }
                issued = response_headers.get("mcp-session-id")
                method = str(scope.get("method", "")).upper()
                async with self._lock:
                    if reservation is not None:
                        self._reservations.discard(reservation)
                    if issued is not None and status < 400:
                        self._sessions.add(issued)
                    if session_id is not None and (
                        status == 404 or (method == "DELETE" and status < 400)
                    ):
                        self._sessions.discard(session_id)
            await send(message)

        try:
            await self._app(scope, receive_wrapper, send_wrapper)
        finally:
            if reservation is not None:
                async with self._lock:
                    self._reservations.discard(reservation)
            if token is not None:
                reset_call_scope(token)


__all__ = [
    "BodySizeLimitMiddleware",
    "OriginHostGuard",
    "SessionConcurrencyMiddleware",
]
