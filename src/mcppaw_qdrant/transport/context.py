"""Per-call context factory and cancellation registry (/10.7)."""

from __future__ import annotations

import asyncio
from contextvars import ContextVar, Token
from typing import Literal

from mcppaw_qdrant.config.defaults import select_tool_budget
from mcppaw_qdrant.config.models import AppConfig
from mcppaw_qdrant.runtime.clock import Clock
from mcppaw_qdrant.runtime.ids import IdGenerator
from mcppaw_qdrant.tools.context import ToolCallContext

_CALL_SCOPE: ContextVar[set[str] | None] = ContextVar(
    "mcppaw_qdrant_call_scope",
    default=None,
)


def current_call_scope() -> set[str] | None:
    """Return the request-scoped set of in-flight request ids, if bound."""

    return _CALL_SCOPE.get()


def bind_call_scope(scope: set[str]) -> Token[set[str] | None]:
    return _CALL_SCOPE.set(scope)


def reset_call_scope(token: Token[set[str] | None]) -> None:
    _CALL_SCOPE.reset(token)


class CallContextFactory:
    """Build a frozen ToolCallContext using the single budget resolver."""

    def __init__(
        self,
        *,
        config: AppConfig,
        ids: IdGenerator,
        clock: Clock,
    ) -> None:
        self._config = config
        self._ids = ids
        self._clock = clock

    def create(
        self,
        tool_name: str,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> ToolCallContext:
        budget, source = select_tool_budget(self._config, tool_name)
        return ToolCallContext(
            request_id=self._ids.request_id(),
            tool_name=tool_name,
            received_at=self._clock.now_utc(),
            deadline_ms=self._clock.monotonic_ms() + budget,
            budget_ms=budget,
            deadline_source=source,
            cancel_event=cancel_event,
        )

    def budget_ms(self, tool_name: str) -> int:
        return select_tool_budget(self._config, tool_name)[0]

    def deadline_source(
        self,
        tool_name: str,
    ) -> Literal["tool", "total"]:
        return select_tool_budget(self._config, tool_name)[1]


class CallCancellationRegistry:
    """Request-id → cancel-event registry shared by stdio and HTTP."""

    def __init__(self, *, available: bool = True) -> None:
        self._available = available
        self._events: dict[str, asyncio.Event] = {}

    @property
    def available(self) -> bool:
        return self._available

    def new(self, request_id: str) -> asyncio.Event:
        event = asyncio.Event()
        self._events[request_id] = event
        scope = current_call_scope()
        if scope is not None:
            scope.add(request_id)
        return event

    def cancel(self, request_id: str) -> None:
        event = self._events.get(request_id)
        if event is not None:
            event.set()

    def discard(self, request_id: str) -> None:
        self._events.pop(request_id, None)


__all__ = [
    "CallCancellationRegistry",
    "CallContextFactory",
    "bind_call_scope",
    "current_call_scope",
    "reset_call_scope",
]
