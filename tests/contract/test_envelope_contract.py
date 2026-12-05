"""Envelope contract tests for success/empty/business-error."""

from __future__ import annotations

import json
from typing import Any, cast

import pytest

from mcppaw_qdrant.runtime.errors import ErrorCode, StorageError
from mcppaw_qdrant.tools.envelope import compact_json
from tests.unit.tools.test_handlers_validation import (
    FakeLifecycle,
    FakeSearch,
    _ctx,
    _data,
    _error,
    _handlers,
    _search_result,
    _upload_result,
)


@pytest.mark.asyncio
async def test_success_envelope_is_ok_and_not_error() -> None:
    handlers, _ = _handlers(
        lifecycle=FakeLifecycle(upload_result=_upload_result()),
        search=FakeSearch(),
    )
    outcome = await handlers.invoke_tool(
        "upload_document",
        {"filename": "a.md", "content": "x"},
        _ctx("upload_document"),
    )
    assert outcome.is_error is False
    assert outcome.envelope["ok"] is True
    assert compact_json(outcome.envelope) == json.dumps(
        outcome.envelope,
        ensure_ascii=False,
        separators=(",", ":"),
    )


@pytest.mark.asyncio
async def test_empty_result_is_ok_not_error() -> None:
    handlers, _ = _handlers(
        lifecycle=FakeLifecycle(),
        search=FakeSearch(result=_search_result([])),
    )
    outcome = await handlers.invoke_tool(
        "search",
        {"query": "没有结果"},
        _ctx("search"),
    )
    assert outcome.is_error is False
    data = _data(outcome)
    assert data["results"] == []
    assert data["count"] == 0


@pytest.mark.asyncio
async def test_business_error_uses_error_envelope_and_whitelist() -> None:
    handlers, _ = _handlers(
        lifecycle=FakeLifecycle(
            error=StorageError(
                ErrorCode.QDRANT_TIMEOUT,
                "Qdrant 响应超时（3000 ms）。可重试。",
                details={"stage": "upload", "timeout_ms": 3000, "content": "secret"},
            )
        ),
        search=FakeSearch(),
    )
    outcome = await handlers.invoke_tool(
        "upload_document",
        {"filename": "a.md", "content": "x"},
        _ctx("upload_document"),
    )
    assert outcome.is_error is True
    assert outcome.envelope["ok"] is False
    error = _error(outcome)
    assert error["code"] == "QDRANT_TIMEOUT"
    details = cast(dict[str, Any], error["details"])
    assert details == {"stage": "upload", "timeout_ms": 3000}
