"""Keyset list and list-cursor tests."""

from __future__ import annotations

import pytest

from mcppaw_qdrant.config.collection import resolve_collection
from mcppaw_qdrant.domain.dto import ListCursor
from mcppaw_qdrant.lifecycle.dto import UploadDocumentRequest
from mcppaw_qdrant.lifecycle.pagination import CursorCodec, ReadCursor
from mcppaw_qdrant.lifecycle.service import DocumentLifecycleService
from mcppaw_qdrant.runtime.errors import InvalidArgumentError, InvalidCursorError
from tests.unit.lifecycle.conftest import FIXED_NOW, UploadHarness


async def _upload(harness: UploadHarness, content: str) -> str:
    result = await harness.workflow.upload_document(
        UploadDocumentRequest(filename=f"{content}.md", content=content)
    )
    return result.document_id


def test_list_cursor_round_trip(harness: UploadHarness) -> None:
    collection = resolve_collection(
        knowledge_base_name=harness.config.knowledge_base.name,
        override=harness.config.qdrant.collection,
    )
    codec = CursorCodec(collection=collection, clock=harness.clock)
    cursor = ListCursor(
        created_at=FIXED_NOW,
        document_id="189f27b5-8888-57d0-9cee-156d3c51c12f",
    )
    decoded = codec.decode_list(codec.encode_list(cursor))
    assert decoded.created_at == cursor.created_at
    assert decoded.document_id == cursor.document_id


async def test_list_keyset_no_duplicates(
    harness: UploadHarness, service: DocumentLifecycleService
) -> None:
    ids = {await _upload(harness, f"item-{index}") for index in range(5)}
    seen: list[str] = []
    cursor: str | None = None
    while True:
        page = await service.list_documents(cursor, 2)
        assert page.count == len(page.documents)
        assert page.has_more == (page.next_cursor is not None)
        seen.extend(document.document_id for document in page.documents)
        cursor = page.next_cursor
        if cursor is None:
            break
    assert len(seen) == len(set(seen)) == 5
    assert set(seen) == ids


async def test_list_cursor_survives_deleted_position(
    harness: UploadHarness, service: DocumentLifecycleService
) -> None:
    await _upload(harness, "a")
    await _upload(harness, "b")
    await _upload(harness, "c")
    first = await service.list_documents(None, 1)
    assert first.next_cursor is not None
    assert first.documents
    await harness.repo.delete_document(first.documents[0].document_id)
    second = await service.list_documents(first.next_cursor, 10)
    assert second.count >= 1
    assert second.has_more is False


async def test_list_invalid_arguments(
    harness: UploadHarness, service: DocumentLifecycleService
) -> None:
    with pytest.raises(InvalidArgumentError):
        await service.list_documents(None, 101)
    with pytest.raises(InvalidCursorError) as exc:
        await service.list_documents("not-a-cursor", 10)
    assert exc.value.details["reason"] == "malformed"


async def test_list_rejects_read_cursor(
    harness: UploadHarness, service: DocumentLifecycleService
) -> None:
    collection = resolve_collection(
        knowledge_base_name=harness.config.knowledge_base.name,
        override=harness.config.qdrant.collection,
    )
    codec = CursorCodec(collection=collection, clock=harness.clock)
    read_cursor = codec.encode_read(
        ReadCursor(
            v=1,
            op="read",
            collection=collection,
            document_id="189f27b5-8888-57d0-9cee-156d3c51c12f",
            offset=0,
            page_no=1,
            total=10,
            content_hash="a" * 64,
            page_size=4096,
            iat=FIXED_NOW,
        )
    )
    with pytest.raises(InvalidCursorError) as exc:
        await service.list_documents(read_cursor, 10)
    assert exc.value.details["reason"] == "malformed"


async def test_list_only_ready(harness: UploadHarness, service: DocumentLifecycleService) -> None:
    document_id = await _upload(harness, "state")
    document = harness.repo.documents[document_id]
    harness.repo.documents[document_id] = document.model_copy(
        update={"status": document.status.FAILED, "visible": False}
    )
    page = await service.list_documents(None, 20)
    assert all(item.document_id != document_id for item in page.documents)
