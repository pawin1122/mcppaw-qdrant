"""Nested stats mapping tests."""

from __future__ import annotations

import pytest

from mcppaw_qdrant.domain.enums import DocumentStatus
from mcppaw_qdrant.lifecycle.dto import UploadDocumentRequest
from mcppaw_qdrant.lifecycle.service import DocumentLifecycleService
from mcppaw_qdrant.runtime.errors import CompatibilityError, ErrorCode
from tests.unit.lifecycle.conftest import UploadHarness


async def _upload(harness: UploadHarness, name: str) -> str:
    result = await harness.workflow.upload_document(
        UploadDocumentRequest(filename=f"{name}.md", content=name)
    )
    return result.document_id


async def test_nested_stats_mapping(
    harness: UploadHarness, service: DocumentLifecycleService
) -> None:
    ready_id = await _upload(harness, "ready")
    processing_id = await _upload(harness, "processing")
    failed_id = await _upload(harness, "failed")
    deleting_id = await _upload(harness, "deleting")
    now = harness.clock.now_utc()

    processing = harness.repo.documents[processing_id]
    harness.repo.documents[processing_id] = processing.model_copy(
        update={
            "status": DocumentStatus.PROCESSING,
            "visible": False,
            "lease_expires_at": None,
            "heartbeat_at": None,
        }
    )
    failed = harness.repo.documents[failed_id]
    harness.repo.documents[failed_id] = failed.model_copy(
        update={"status": DocumentStatus.FAILED, "visible": False}
    )
    deleting = harness.repo.documents[deleting_id]
    harness.repo.documents[deleting_id] = deleting.model_copy(
        update={
            "status": DocumentStatus.DELETING,
            "visible": False,
            "deleting_at": now,
            "lease_expires_at": None,
            "heartbeat_at": None,
        }
    )
    for chunk_id, chunk in list(harness.repo.chunks.items()):
        if chunk.document_id == ready_id:
            harness.repo.chunks[chunk_id] = chunk.model_copy(update={"visible": False})

    stats = await service.get_stats()
    assert stats.collection
    assert stats.knowledge_base == harness.config.knowledge_base.name
    assert stats.documents.ready == 1
    assert stats.documents.processing == 1
    assert stats.documents.failed == 1
    assert stats.documents.deleting == 1
    assert stats.documents.total == 4
    assert stats.chunks.total == 4
    assert stats.chunks.visible == 3
    assert stats.embedding.dim == 4
    assert stats.embedding.model == harness.config.embedding.model
    assert len(stats.embedding.fingerprint_short) == 16
    assert len(stats.chunker_fingerprint_short) == 16
    assert stats.schema_version == 1
    assert stats.payload_index_version == 1
    assert stats.program_version == harness.config.program_version
    assert stats.latest_ready_created_at is not None
    assert stats.latest_ready_updated_at is not None


async def test_stats_manifest_missing(
    harness: UploadHarness, service: DocumentLifecycleService
) -> None:
    harness.repo.manifest = None
    with pytest.raises(CompatibilityError) as exc:
        await service.get_stats()
    assert exc.value.code is ErrorCode.MANIFEST_MISSING
