"""Read integrity, page budget, and continuation tests."""

from __future__ import annotations

from typing import Any

import pytest

from mcppaw_qdrant.domain.ids import content_hash as text_sha256
from mcppaw_qdrant.lifecycle.dto import (
    DocumentRef,
    PageRequest,
    UploadDocumentRequest,
)
from mcppaw_qdrant.lifecycle.read import ReadWorkflow
from mcppaw_qdrant.runtime.errors import (
    DataInconsistentError,
    InvalidArgumentError,
    InvalidCursorError,
)
from tests.unit.lifecycle.conftest import UploadHarness


async def _upload(harness: UploadHarness, content: str, filename: str = "read.md") -> str:
    result = await harness.workflow.upload_document(
        UploadDocumentRequest(filename=filename, content=content)
    )
    return result.document_id


async def test_read_page_budget_cursor_and_concatenation(
    harness: UploadHarness, reader: ReadWorkflow
) -> None:
    content = "中" * 3000 + "tail"
    document_id = await _upload(harness, content)
    first = await reader.read(
        DocumentRef(document_id=document_id),
        PageRequest(page_bytes=4096),
    )
    assert first.state == "document"
    assert first.result is not None
    page = first.result
    assert page.page_index == 1
    assert page.page_bytes == 4095
    assert page.has_more is True
    assert page.next_cursor is not None
    assert page.total_chars == len(content)
    assert page.total_bytes == len(content.encode())
    assert page.next_offset is not None

    pieces = [page.content]
    cursor: str | None = page.next_cursor
    expected_index = 2
    while cursor is not None:
        outcome = await reader.read(None, PageRequest(cursor=cursor))
        assert outcome.result is not None
        current = outcome.result
        assert current.page_index == expected_index
        assert current.offset == page.next_offset
        assert len(current.content.encode("utf-8")) <= 4096
        assert current.has_more == (current.next_cursor is not None)
        pieces.append(current.content)
        cursor = current.next_cursor
        page = current
        expected_index += 1
    assert "".join(pieces) == content


async def test_read_repeated_cursor_is_stable(harness: UploadHarness, reader: ReadWorkflow) -> None:
    document_id = await _upload(harness, "x" * 7000)
    first = await reader.read(
        DocumentRef(document_id=document_id),
        PageRequest(page_bytes=4096),
    )
    assert first.result is not None
    assert first.result.next_cursor is not None
    cursor = first.result.next_cursor
    one = await reader.read(None, PageRequest(cursor=cursor))
    two = await reader.read(None, PageRequest(cursor=cursor))
    assert one.result is not None and two.result is not None
    assert one.result.content == two.result.content
    assert one.result.offset == two.result.offset


async def test_read_offset_and_page_size_validation(
    harness: UploadHarness, reader: ReadWorkflow
) -> None:
    document_id = await _upload(harness, "short")
    with pytest.raises(InvalidArgumentError) as too_large_offset:
        await reader.read(DocumentRef(document_id=document_id), PageRequest(offset=6))
    assert too_large_offset.value.details["reason"] == "offset_out_of_range"

    with pytest.raises(InvalidArgumentError):
        await reader.read(DocumentRef(document_id=document_id), PageRequest(page_bytes=4095))
    with pytest.raises(InvalidArgumentError):
        await reader.read(
            DocumentRef(document_id=document_id),
            PageRequest(page_bytes=262145),
        )

    end = await reader.read(DocumentRef(document_id=document_id), PageRequest(offset=5))
    assert end.result is not None
    assert end.result.content == ""
    assert end.result.has_more is False
    assert end.result.next_cursor is None


@pytest.mark.parametrize("field", ["content", "content_hash", "normalized_bytes"])
async def test_read_integrity_failures(
    harness: UploadHarness, reader: ReadWorkflow, field: str
) -> None:
    document_id = await _upload(harness, "integrity body")
    document = harness.repo.documents[document_id]
    update: dict[str, Any]
    if field == "content":
        update = {"content": None}
    elif field == "content_hash":
        update = {"content": "different"}
    else:
        update = {"normalized_bytes": document.normalized_bytes + 1}
    harness.repo.documents[document_id] = document.model_copy(update=update)
    with pytest.raises(DataInconsistentError) as exc:
        await reader.read(DocumentRef(document_id=document_id), PageRequest())
    assert exc.value.details["field"] == field


async def test_read_cursor_content_changed(harness: UploadHarness, reader: ReadWorkflow) -> None:
    document_id = await _upload(harness, "a" * 7000)
    first = await reader.read(
        DocumentRef(document_id=document_id),
        PageRequest(page_bytes=4096),
    )
    assert first.result is not None
    assert first.result.next_cursor is not None
    changed = "b" * 6000
    document = harness.repo.documents[document_id]
    harness.repo.documents[document_id] = document.model_copy(
        update={
            "content": changed,
            "content_hash": text_sha256(changed),
            "normalized_bytes": len(changed.encode("utf-8")),
        }
    )
    with pytest.raises(InvalidCursorError) as exc:
        await reader.read(None, PageRequest(cursor=first.result.next_cursor))
    assert exc.value.details["reason"] == "content_changed"
