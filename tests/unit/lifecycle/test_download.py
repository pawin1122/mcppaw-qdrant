"""Download selection, continuation, and cursor operation tests."""

from __future__ import annotations

import uuid

import pytest

from mcppaw_qdrant.lifecycle.dto import (
    DocumentRef,
    DownloadResult,
    PageRequest,
    UploadDocumentRequest,
)
from mcppaw_qdrant.lifecycle.read import ReadWorkflow
from mcppaw_qdrant.runtime.errors import InvalidArgumentError, InvalidCursorError
from tests.unit.lifecycle.conftest import UploadHarness


async def _upload(harness: UploadHarness, content: str, filename: str = "download.md") -> str:
    result = await harness.workflow.upload_document(
        UploadDocumentRequest(filename=filename, content=content)
    )
    return result.document_id


async def test_download_by_document_id(harness: UploadHarness, reader: ReadWorkflow) -> None:
    document_id = await _upload(harness, "download body", "file.txt")
    outcome = await reader.download(document_id, PageRequest())
    assert outcome.state == "document"
    assert outcome.result is not None
    result = outcome.result
    assert isinstance(result, DownloadResult)
    assert result.document.document_id == document_id
    assert result.filename == "file.txt"
    assert result.encoding == "utf-8"
    assert result.content == "download body"
    assert result.has_more is False


async def test_download_not_found_and_invalid_id(
    harness: UploadHarness, reader: ReadWorkflow
) -> None:
    missing = await reader.download(str(uuid.uuid4()), PageRequest())
    assert missing.state == "NOT_FOUND"
    assert missing.result is None
    with pytest.raises(InvalidArgumentError):
        await reader.download("not-a-uuid", PageRequest())


async def test_download_pagination_concatenates(
    harness: UploadHarness, reader: ReadWorkflow
) -> None:
    content = "中" * 3000
    document_id = await _upload(harness, content)
    first = await reader.download(document_id, PageRequest(page_bytes=4096))
    assert first.result is not None
    assert first.result.next_cursor is not None
    pieces = [first.result.content]
    cursor: str | None = first.result.next_cursor
    page_index = 2
    while cursor is not None:
        current = await reader.download(document_id, PageRequest(cursor=cursor))
        assert current.result is not None
        assert current.result.page_index == page_index
        assert current.result.has_more == (current.result.next_cursor is not None)
        pieces.append(current.result.content)
        cursor = current.result.next_cursor
        page_index += 1
    assert "".join(pieces) == content


async def test_download_cursor_must_be_download_op(
    harness: UploadHarness, reader: ReadWorkflow
) -> None:
    document_id = await _upload(harness, "a" * 7000)
    read_page = await reader.read(
        DocumentRef(document_id=document_id),
        PageRequest(page_bytes=4096),
    )
    assert read_page.result is not None
    assert read_page.result.next_cursor is not None
    with pytest.raises(InvalidCursorError) as exc:
        await reader.download(
            document_id,
            PageRequest(cursor=read_page.result.next_cursor),
        )
    assert exc.value.details["reason"] == "op_mismatch"
    assert exc.value.details["expected_op"] == "download"


async def test_read_cursor_must_be_read_op(harness: UploadHarness, reader: ReadWorkflow) -> None:
    document_id = await _upload(harness, "a" * 7000)
    download_page = await reader.download(document_id, PageRequest(page_bytes=4096))
    assert download_page.result is not None
    assert download_page.result.next_cursor is not None
    with pytest.raises(InvalidCursorError) as exc:
        await reader.read(None, PageRequest(cursor=download_page.result.next_cursor))
    assert exc.value.details["reason"] == "op_mismatch"
    assert exc.value.details["expected_op"] == "read"


async def test_download_cursor_document_mismatch(
    harness: UploadHarness, reader: ReadWorkflow
) -> None:
    first_id = await _upload(harness, "a" * 7000, "first.md")
    second_id = await _upload(harness, "b" * 7000, "second.md")
    first = await reader.read(DocumentRef(document_id=first_id), PageRequest(page_bytes=4096))
    assert first.result is not None
    assert first.result.next_cursor is not None
    with pytest.raises(InvalidCursorError) as exc:
        await reader.download(
            second_id,
            PageRequest(cursor=first.result.next_cursor),
        )
    assert exc.value.details["reason"] == "malformed"


async def test_download_cursor_page_fields_must_be_omitted(
    harness: UploadHarness, reader: ReadWorkflow
) -> None:
    document_id = await _upload(harness, "a" * 7000)
    first = await reader.download(document_id, PageRequest(page_bytes=4096))
    assert first.result is not None
    cursor = first.result.next_cursor
    assert cursor is not None
    with pytest.raises(InvalidArgumentError):
        await reader.download(document_id, PageRequest(cursor=cursor, page_bytes=4096))
    with pytest.raises(InvalidArgumentError):
        await reader.download(document_id, PageRequest(cursor=cursor, offset=1))
