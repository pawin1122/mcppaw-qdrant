"""Pagination/cursor boundary contract tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from mcppaw_qdrant.lifecycle.dto import DownloadOutcome, ReadOutcome
from mcppaw_qdrant.tools.schemas import DownloadDocumentInput, ReadDocumentInput
from tests.unit.tools.test_handlers_validation import (
    FakeLifecycle,
    FakeSearch,
    _ctx,
    _data,
    _download_result,
    _handlers,
    _page_result,
    _read_result,
)

_UUID = "00000000-0000-4000-8000-000000000000"


def test_page_size_boundaries() -> None:
    assert ReadDocumentInput(document_id=_UUID, page_size=4096)
    assert ReadDocumentInput(document_id=_UUID, page_size=262144)
    with pytest.raises(ValidationError):
        ReadDocumentInput(document_id=_UUID, page_size=4095)
    with pytest.raises(ValidationError):
        ReadDocumentInput(document_id=_UUID, page_size=262145)
    assert DownloadDocumentInput(document_id=_UUID, page_size=4096)
    with pytest.raises(ValidationError):
        DownloadDocumentInput(document_id=_UUID, page_size=262145)


@pytest.mark.asyncio
async def test_read_page_size_is_passed_to_service() -> None:
    lifecycle = FakeLifecycle(
        read_outcome=ReadOutcome(state="document", result=_read_result(), count=1)
    )
    handlers, _ = _handlers(lifecycle=lifecycle, search=FakeSearch())
    await handlers.invoke_tool(
        "read_document",
        {"document_id": _UUID, "page_size": 4096},
        _ctx("read_document"),
    )
    _, page = lifecycle.read_calls[0]
    assert page.page_bytes == 4096
    assert page.cursor is None


@pytest.mark.asyncio
async def test_read_cursor_is_opaque_and_page_bytes_omitted() -> None:
    lifecycle = FakeLifecycle(
        read_outcome=ReadOutcome(state="document", result=_read_result(), count=1)
    )
    handlers, _ = _handlers(lifecycle=lifecycle, search=FakeSearch())
    await handlers.invoke_tool(
        "read_document",
        {"cursor": "opaque-cursor"},
        _ctx("read_document"),
    )
    ref, page = lifecycle.read_calls[0]
    assert ref is None
    assert page.cursor == "opaque-cursor"
    assert page.page_bytes is None


@pytest.mark.asyncio
async def test_download_cursor_is_opaque_and_page_bytes_omitted() -> None:
    lifecycle = FakeLifecycle(
        download_outcome=DownloadOutcome(
            state="document",
            result=_download_result(),
        )
    )
    handlers, _ = _handlers(lifecycle=lifecycle, search=FakeSearch())
    await handlers.invoke_tool(
        "download_document",
        {"document_id": _UUID, "cursor": "opaque-cursor"},
        _ctx("download_document"),
    )
    document_id, page = lifecycle.download_calls[0]
    assert document_id == _UUID
    assert page.cursor == "opaque-cursor"
    assert page.page_bytes is None


@pytest.mark.asyncio
async def test_list_cursor_roundtrip_is_opaque() -> None:
    lifecycle = FakeLifecycle(
        list_result=_page_result(next_cursor="next", has_more=True)
    )
    handlers, _ = _handlers(lifecycle=lifecycle, search=FakeSearch())
    first = await handlers.invoke_tool(
        "list_documents",
        {},
        _ctx("list_documents"),
    )
    data = _data(first)
    assert data["next_cursor"] == "next"
    assert data["has_more"] is True

    lifecycle.list_result = _page_result(next_cursor=None, has_more=False)
    second = await handlers.invoke_tool(
        "list_documents",
        {"cursor": data["next_cursor"]},
        _ctx("list_documents"),
    )
    assert _data(second)["next_cursor"] is None
    assert lifecycle.list_calls[-1][0] == "next"


@pytest.mark.asyncio
async def test_has_more_is_derived_from_next_cursor() -> None:
    lifecycle = FakeLifecycle(
        list_result=_page_result(next_cursor=None, has_more=True)
    )
    handlers, _ = _handlers(lifecycle=lifecycle, search=FakeSearch())
    outcome = await handlers.invoke_tool(
        "list_documents",
        {},
        _ctx("list_documents"),
    )
    data = _data(outcome)
    assert data["next_cursor"] is None
    assert data["has_more"] is False
    assert data["truncated_reason"] is None
