"""Unit tests for the cross-module DTOs."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from mcppaw_qdrant.domain.constants import CHUNKER_VERSION, SCHEMA_VERSION, TEXT_NORMALIZATION_ID
from mcppaw_qdrant.domain.dto import (
    CollectionContext,
    DocumentSummary,
    FindPage,
    FindQuery,
    ListCursor,
    Page,
    RepairItem,
    RepairReport,
)
from mcppaw_qdrant.domain.enums import DocumentStatus, RecordType
from mcppaw_qdrant.domain.fingerprints import embedding_fingerprint_hash
from mcppaw_qdrant.domain.models import DocumentRecord, EmbeddingFingerprint

FIXED_NOW = datetime(2026, 12, 1, 9, 30, 0, 123456, tzinfo=UTC)


def _document_record() -> DocumentRecord:
    fingerprint = EmbeddingFingerprint(
        provider="openai_embeddings",
        model="Qwen3-Embedding-0.6B-mxfp8",
        revision="",
        quantization="",
        dim=8,
        normalize=False,
        query_prefix="",
        document_prefix="",
        max_length=0,
        text_normalization=TEXT_NORMALIZATION_ID,
    )
    payload: dict[str, Any] = {
        "record_type": RecordType.DOCUMENT,
        "schema_version": SCHEMA_VERSION,
        "document_id": "04e44108-b914-51bd-9a12-f1ed5260aac5",
        "knowledge_base": "default",
        "filename": "note.md",
        "filename_lower": "note.md",
        "title": "Note",
        "title_lower": "note",
        "source": "upload",
        "metadata": {"lang": "zh"},
        "tags": ["a", "b"],
        "content": None,
        "content_hash": "0" * 64,
        "size_bytes": 5,
        "normalized_bytes": 5,
        "encoding": "utf-8",
        "status": DocumentStatus.READY,
        "visible": True,
        "chunk_count": 1,
        "embedding_model": fingerprint.model,
        "embedding_dim": fingerprint.dim,
        "embedding_fingerprint": fingerprint,
        "embedding_fingerprint_hash": embedding_fingerprint_hash(fingerprint),
        "chunker_version": CHUNKER_VERSION,
        "chunker_fingerprint": "1" * 64,
        "vector_name": "dense",
        "created_at": FIXED_NOW,
        "updated_at": FIXED_NOW,
        "owner_instance_id": "3a3fc6fe-ddab-5292-9d08-6bdbc7950989",
        "writer_token": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
        "lease_expires_at": None,
        "heartbeat_at": None,
        "deleting_at": None,
        "error": None,
    }
    return DocumentRecord.model_validate(payload)


def test_page_truncated_reason() -> None:
    plain: Page[int] = Page[int](
        items=[1, 2],
        next_cursor=None,
        truncated=False,
        truncated_reason=None,
    )
    assert plain.truncated_reason is None

    cursor = ListCursor(created_at=FIXED_NOW, document_id="04e44108-b914-51bd-9a12-f1ed5260aac5")
    capped: Page[str] = Page[str](
        items=["a"],
        next_cursor=cursor,
        truncated=True,
        truncated_reason="LIST_TIE_LIMIT",
    )
    assert capped.truncated_reason == "LIST_TIE_LIMIT"
    assert capped.next_cursor == cursor

    for reason in ("OTHER", "list_tie_limit", ""):
        with pytest.raises(ValidationError):
            Page[int](
                items=[],
                next_cursor=None,
                truncated=True,
                truncated_reason=reason,
            )

    with pytest.raises(ValidationError):
        Page[int].model_validate(
            {
                "items": [],
                "next_cursor": None,
                "truncated": True,
                "truncated_reason": 123,
            }
        )


def test_document_summary_requires_ready() -> None:
    summary = DocumentSummary(
        document_id="04e44108-b914-51bd-9a12-f1ed5260aac5",
        filename="note.md",
        title="Note",
        source="upload",
        tags=["a"],
        size_bytes=5,
        normalized_bytes=5,
        chunk_count=1,
        created_at=FIXED_NOW,
        updated_at=FIXED_NOW,
        status=DocumentStatus.READY,
    )
    assert summary.status is DocumentStatus.READY
    assert summary.model_dump(mode="json")["status"] == "ready"

    for status in (
        DocumentStatus.PROCESSING,
        DocumentStatus.FAILED,
        DocumentStatus.DELETING,
    ):
        with pytest.raises(ValidationError):
            DocumentSummary.model_validate({**summary.model_dump(), "status": status})

    with pytest.raises(ValidationError):
        DocumentSummary.model_validate(
            {**summary.model_dump(), "document_id": "not-a-uuid"}
        )


def test_find_query_and_find_page() -> None:
    query = FindQuery(filename="note.md", limit=20)
    assert query.title is None
    assert FindQuery(limit=1).filename is None

    record = _document_record()
    page = FindPage(items=[record], has_more=True, truncated=False)
    assert page.items == [record]
    assert page.has_more is True
    assert page.truncated is False

    with pytest.raises(ValidationError):
        FindQuery.model_validate({"limit": 10, "unknown": 1})


def test_collection_context_and_repairs() -> None:
    context = CollectionContext(knowledge_base="default", collection="mcppaw_default")
    assert context.collection == "mcppaw_default"

    item = RepairItem(kind="chunk_index_gap", count=2)
    assert item.document_id is None
    assert item.model_dump(mode="json") == {
        "kind": "chunk_index_gap",
        "count": 2,
        "document_id": None,
    }

    report = RepairReport(
        status="dry_run",
        items=[item],
        pending=1,
        scanned=10,
        truncated=False,
        duration_ms=25,
    )
    assert report.status == "dry_run"
    with pytest.raises(ValidationError):
        RepairItem.model_validate({"kind": "unknown_kind", "count": 1})
    with pytest.raises(ValidationError):
        RepairItem.model_validate(
            {"kind": "visibility_fixed", "count": 1, "document_id": "not-a-uuid"}
        )
    with pytest.raises(ValidationError):
        RepairReport.model_validate(
            {
                "status": "unknown_status",
                "items": [],
                "pending": 0,
                "scanned": 0,
                "truncated": False,
                "duration_ms": 0,
            }
        )


def test_dto_frozen_and_forbid_extra() -> None:
    context = CollectionContext(knowledge_base="default", collection="mcppaw_default")
    with pytest.raises(ValidationError):
        context.collection = "other"
    with pytest.raises(ValidationError):
        CollectionContext.model_validate(
            {"knowledge_base": "default", "collection": "mcppaw_default", "extra": 1}
        )

    cursor = ListCursor(created_at=FIXED_NOW, document_id="04e44108-b914-51bd-9a12-f1ed5260aac5")
    assert cursor.created_at == FIXED_NOW
    assert cursor.model_dump(mode="json")["created_at"] == "2026-12-01T09:30:00.123456Z"
    with pytest.raises(ValidationError):
        ListCursor(created_at=FIXED_NOW, document_id="not-a-uuid")
