"""Tool gate, cancellation, and ContextVar tests."""

from __future__ import annotations

import asyncio
import logging
from typing import cast

import pytest

from mcppaw_qdrant.config.models import AppConfig
from mcppaw_qdrant.domain.dto import CollectionContext
from mcppaw_qdrant.lifecycle.service import DocumentLifecycleService
from mcppaw_qdrant.retrieval.search import SearchService
from mcppaw_qdrant.runtime.ids import Uuid4Generator
from mcppaw_qdrant.runtime.logging import current_request_id, request_context
from mcppaw_qdrant.runtime.redact import Redactor
from mcppaw_qdrant.tools.context import ToolCallContext
from mcppaw_qdrant.tools.handlers import ToolHandlers
from mcppaw_qdrant.tools.registry import get_spec
from mcppaw_qdrant.transport.context import (
    CallCancellationRegistry,
    CallContextFactory,
)
from mcppaw_qdrant.transport.server import ToolAdapter
from tests.unit.tools.test_handlers_validation import (
    FakeClock,
    FakeLifecycle,
    FakeSearch,
    _config,
    _search_result,
    _upload_result,
)


def _handlers_for(
    *,
    config: AppConfig,
    lifecycle: FakeLifecycle,
    clock: FakeClock,
) -> ToolHandlers:
    return ToolHandlers(
        config=config,
        context=CollectionContext(knowledge_base="kb", collection="c"),
        lifecycle=cast(DocumentLifecycleService, lifecycle),
        search=cast(SearchService, FakeSearch(result=_search_result([]))),
        clock=clock,
        logger=logging.getLogger("test.concurrency_cancel"),
        redactor=Redactor(),
    )


def _ctx() -> ToolCallContext:
    return ToolCallContext(
        request_id="req-1",
        tool_name="upload_document",
        received_at=FakeClock().now_utc(),
        deadline_ms=10_000,
        budget_ms=10_000,
        deadline_source="tool",
        cancel_event=None,
    )


@pytest.mark.asyncio
async def test_ninth_tool_call_returns_busy() -> None:
    config = _config()
    config = config.model_copy(
        update={
            "concurrency": config.concurrency.model_copy(
                update={"max_tool_calls": 8, "acquire_timeout_ms": 100}
            )
        }
    )
    clock = FakeClock()
    lifecycle = FakeLifecycle(upload_result=_upload_result(), delay=0.2)
    handlers = _handlers_for(config=config, lifecycle=lifecycle, clock=clock)
    running = [
        asyncio.create_task(
            handlers.invoke_tool(
                "upload_document",
                {"filename": f"{index}.md", "content": "x"},
                _ctx(),
            )
        )
        for index in range(8)
    ]
    await asyncio.sleep(0.02)
    ninth = await handlers.invoke_tool(
        "upload_document",
        {"filename": "ninth.md", "content": "y"},
        _ctx(),
    )
    assert ninth.is_error is True
    error = ninth.envelope["error"]
    assert isinstance(error, dict)
    assert error["code"] == "BUSY"
    details = error["details"]
    assert isinstance(details, dict)
    assert details["scope"] == "tool"
    outcomes = await asyncio.gather(*running)
    assert all(outcome.is_error is False for outcome in outcomes)


@pytest.mark.asyncio
async def test_call_cancellation_registry_cancels_adapter() -> None:
    config = _config()
    clock = FakeClock()
    lifecycle = FakeLifecycle(upload_result=_upload_result(), delay=0.2)
    handlers = _handlers_for(config=config, lifecycle=lifecycle, clock=clock)
    registry = CallCancellationRegistry()
    adapter = ToolAdapter(
        spec=get_spec("upload_document"),
        handlers=handlers,
        ctx_factory=CallContextFactory(
            config=config,
            ids=Uuid4Generator(),
            clock=clock,
        ),
        cancellation_registry=registry,
    )
    task = asyncio.create_task(
        adapter(filename="a.md", content="x")
    )
    await asyncio.sleep(0.01)
    request_id = next(iter(registry._events))
    registry.cancel(request_id)
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_request_context_is_reset_after_call() -> None:
    config = _config()
    clock = FakeClock()
    lifecycle = FakeLifecycle(upload_result=_upload_result())
    handlers = _handlers_for(config=config, lifecycle=lifecycle, clock=clock)
    with request_context("outer"):
        outcome = await handlers.invoke_tool(
            "upload_document",
            {"filename": "a.md", "content": "x"},
            _ctx(),
        )
        assert outcome.is_error is False
        assert current_request_id() == "outer"
    assert current_request_id() is None
