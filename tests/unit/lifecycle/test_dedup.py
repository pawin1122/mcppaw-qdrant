"""Deduplication matrix tests."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from mcppaw_qdrant.domain.enums import ChunkStrategy, DocumentStatus
from mcppaw_qdrant.domain.models import DocumentError
from mcppaw_qdrant.lifecycle.dto import UploadDocumentRequest
from mcppaw_qdrant.lifecycle.upload import UploadWorkflow
from mcppaw_qdrant.runtime.errors import (
    CompatibilityError,
    ConflictError,
    DuplicateError,
    ErrorCode,
)
from tests.unit.lifecycle.conftest import (
    UploadHarness,
    build_harness,
    load_config_for,
    make_params,
)


async def test_duplicate_ready_returns_existing(harness: UploadHarness) -> None:
    first = await harness.workflow.upload_document(
        UploadDocumentRequest(filename="same.md", content="dedup body")
    )
    second = await harness.workflow.upload_document(
        UploadDocumentRequest(filename="same.md", content="dedup body")
    )
    assert second.duplicate is True
    assert second.document_id == first.document_id
    assert second.chunk_count == first.chunk_count
    assert len(harness.repo.documents) == 1


async def test_dedup_disabled_creates_new_ids(tmp_path: Path) -> None:
    config = load_config_for(tmp_path, dedup_enabled=False)
    harness = build_harness(config)
    first = await harness.workflow.upload_document(
        UploadDocumentRequest(filename="same.md", content="same")
    )
    second = await harness.workflow.upload_document(
        UploadDocumentRequest(filename="same.md", content="same")
    )
    assert first.document_id != second.document_id
    assert first.duplicate is False
    assert second.duplicate is False
    assert len(harness.repo.documents) == 2


async def test_retry_failed_reuses_created_at(harness: UploadHarness) -> None:
    first = await harness.workflow.upload_document(
        UploadDocumentRequest(filename="same.md", content="dedup body")
    )
    document = harness.repo.documents[first.document_id]
    harness.repo.documents[first.document_id] = document.model_copy(
        update={
            "status": DocumentStatus.FAILED,
            "visible": False,
            "chunk_count": 0,
            "lease_expires_at": None,
            "heartbeat_at": None,
            "error": DocumentError(
                code=ErrorCode.QDRANT_UNAVAILABLE.value,
                message="failed",
                retryable=True,
                at=harness.clock.now_utc(),
            ),
        }
    )
    second = await harness.workflow.upload_document(
        UploadDocumentRequest(filename="same.md", content="dedup body")
    )
    assert second.duplicate is False
    assert second.created_at == first.created_at
    assert harness.repo.documents[second.document_id].status is DocumentStatus.READY
    assert await harness.repo.count_chunks(second.document_id, True) >= 1


async def test_retry_own_expired_processing(harness: UploadHarness) -> None:
    first = await harness.workflow.upload_document(
        UploadDocumentRequest(filename="same.md", content="dedup body")
    )
    document = harness.repo.documents[first.document_id]
    harness.repo.documents[first.document_id] = document.model_copy(
        update={
            "status": DocumentStatus.PROCESSING,
            "visible": False,
            "lease_expires_at": harness.clock.now_utc() - timedelta(seconds=1),
            "heartbeat_at": harness.clock.now_utc() - timedelta(seconds=2),
        }
    )
    second = await harness.workflow.upload_document(
        UploadDocumentRequest(filename="same.md", content="dedup body")
    )
    assert second.duplicate is False
    assert harness.repo.documents[second.document_id].status is DocumentStatus.READY
    assert harness.repo.documents[second.document_id].writer_token != document.writer_token


async def test_conflict_processing_other_instance(harness: UploadHarness) -> None:
    first = await harness.workflow.upload_document(
        UploadDocumentRequest(filename="same.md", content="dedup body")
    )
    document = harness.repo.documents[first.document_id]
    harness.repo.documents[first.document_id] = document.model_copy(
        update={
            "status": DocumentStatus.PROCESSING,
            "visible": False,
            "owner_instance_id": "11111111-1111-4111-8111-111111111111",
            "lease_expires_at": harness.clock.now_utc() + timedelta(minutes=5),
        }
    )
    with pytest.raises(ConflictError) as exc:
        await harness.workflow.upload_document(
            UploadDocumentRequest(filename="same.md", content="dedup body")
        )
    assert exc.value.code is ErrorCode.CONFLICT
    assert exc.value.details["state"] == "processing"


async def test_conflict_deleting(harness: UploadHarness) -> None:
    first = await harness.workflow.upload_document(
        UploadDocumentRequest(filename="same.md", content="dedup body")
    )
    document = harness.repo.documents[first.document_id]
    harness.repo.documents[first.document_id] = document.model_copy(
        update={
            "status": DocumentStatus.DELETING,
            "visible": False,
            "deleting_at": harness.clock.now_utc(),
            "lease_expires_at": None,
            "heartbeat_at": None,
        }
    )
    with pytest.raises(ConflictError) as exc:
        await harness.workflow.upload_document(
            UploadDocumentRequest(filename="same.md", content="dedup body")
        )
    assert exc.value.details["state"] == "deleting"


async def test_ready_incomplete_is_duplicate_error(harness: UploadHarness) -> None:
    first = await harness.workflow.upload_document(
        UploadDocumentRequest(filename="same.md", content="dedup body")
    )
    document = harness.repo.documents[first.document_id]
    harness.repo.documents[first.document_id] = document.model_copy(update={"chunk_count": 0})
    with pytest.raises(DuplicateError):
        await harness.workflow.upload_document(
            UploadDocumentRequest(filename="same.md", content="dedup body")
        )


async def test_chunker_mismatch(harness: UploadHarness) -> None:
    first = await harness.workflow.upload_document(
        UploadDocumentRequest(filename="same.md", content="dedup body")
    )
    other_params = make_params(ChunkStrategy.FIXED, size=500, overlap=50, min_size=20)
    other = build_harness(
        harness.config,
        repo=harness.repo,
        params=other_params,
    )
    with pytest.raises(CompatibilityError) as exc:
        await other.workflow.upload_document(
            UploadDocumentRequest(filename="same.md", content="dedup body")
        )
    assert exc.value.code is ErrorCode.CHUNKER_MISMATCH
    assert exc.value.details["expected_short"] != exc.value.details["actual_short"]
    assert first.document_id in harness.repo.documents


def test_upload_workflow_is_the_owner_symbol() -> None:
    assert UploadWorkflow.__name__ == "UploadWorkflow"
