"""Crash-window recovery-entry tests for upload."""

from __future__ import annotations

import uuid

import pytest

from mcppaw_qdrant.chunking import chunk
from mcppaw_qdrant.domain.enums import DocumentStatus
from mcppaw_qdrant.lifecycle.dto import UploadDocumentRequest
from mcppaw_qdrant.runtime.errors import ConflictError
from tests.unit.lifecycle.conftest import UploadHarness


async def test_crash_ready_before_visible_is_repaired_by_compensation(
    harness: UploadHarness,
) -> None:
    result = await harness.workflow.upload_document(
        UploadDocumentRequest(filename="crash.md", content="# H\n\ncrash body")
    )
    document = harness.repo.documents[result.document_id]
    for chunk_id, record in list(harness.repo.chunks.items()):
        harness.repo.chunks[chunk_id] = record.model_copy(update={"visible": False})
    drafts = chunk(document.content or "", harness.params)
    repaired = await harness.workflow._compensate_duplicate(document, drafts, document.document_id)
    assert repaired.duplicate is True
    assert await harness.repo.count_chunks(document.document_id, True) == (document.chunk_count)


async def test_delete_during_commit_returns_conflict_without_visible_chunks(
    harness: UploadHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = harness.workflow._write_chunks

    async def mark_deleting(**kwargs: object) -> None:
        await original(**kwargs)  # type: ignore[arg-type]
        document = next(iter(harness.repo.documents.values()))
        harness.repo.documents[document.document_id] = document.model_copy(
            update={
                "status": DocumentStatus.DELETING,
                "visible": False,
                "deleting_at": harness.clock.now_utc(),
                "lease_expires_at": None,
                "heartbeat_at": None,
            }
        )

    monkeypatch.setattr(harness.workflow, "_write_chunks", mark_deleting)
    with pytest.raises(ConflictError) as exc:
        await harness.workflow.upload_document(
            UploadDocumentRequest(filename="crash.md", content="crash body")
        )
    assert exc.value.details["state"] == "deleting"
    document = next(iter(harness.repo.documents.values()))
    assert document.status is DocumentStatus.DELETING
    assert await harness.repo.count_chunks(document.document_id, True) == 0


async def test_compensation_deletes_other_writer_groups(
    harness: UploadHarness,
) -> None:
    result = await harness.workflow.upload_document(
        UploadDocumentRequest(filename="crash.md", content="crash body")
    )
    document = harness.repo.documents[result.document_id]
    first_chunk = next(iter(harness.repo.chunks.values()))
    orphan = first_chunk.model_copy(
        update={
            "chunk_id": str(uuid.UUID(int=9999)),
            "chunk_index": 9999,
            "writer_token": str(uuid.UUID(int=8888)),
            "visible": False,
        }
    )
    harness.repo.chunks[orphan.chunk_id] = orphan
    drafts = chunk(document.content or "", harness.params)
    repaired = await harness.workflow._compensate_duplicate(document, drafts, document.document_id)
    assert repaired.duplicate is True
    assert orphan.chunk_id not in harness.repo.chunks
    assert await harness.repo.count_chunks(document.document_id, True) == (document.chunk_count)
