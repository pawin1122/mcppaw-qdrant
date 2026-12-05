"""Startup recovery tests."""

from __future__ import annotations

import logging
import uuid
from datetime import timedelta

import pytest

from mcppaw_qdrant.domain.enums import DocumentStatus
from mcppaw_qdrant.domain.ids import chunk_point_id
from mcppaw_qdrant.lifecycle.dto import UploadDocumentRequest
from mcppaw_qdrant.lifecycle.recovery import RecoveryService
from tests.unit.lifecycle.conftest import FIXED_NOW, UploadHarness


def _recovery(harness: UploadHarness) -> RecoveryService:
    return RecoveryService(
        config=harness.config,
        repo=harness.repo,
        clock=harness.clock,
        logger=logging.getLogger("tests.lifecycle.recovery"),
    )


async def _upload(harness: UploadHarness, content: str = "recovery body") -> str:
    result = await harness.workflow.upload_document(
        UploadDocumentRequest(filename="recovery.md", content=content)
    )
    return result.document_id


async def test_r1_finishes_deleting_document(harness: UploadHarness) -> None:
    document_id = await _upload(harness)
    document = harness.repo.documents[document_id]
    harness.repo.documents[document_id] = document.model_copy(
        update={
            "status": DocumentStatus.DELETING,
            "visible": False,
            "deleting_at": FIXED_NOW,
            "lease_expires_at": None,
            "heartbeat_at": None,
        }
    )
    report = await _recovery(harness).run(budget_ms=60_000)
    assert report.deleted_deleting == 1
    assert report.incomplete is False
    assert await harness.repo.get_document(document_id, False) is None
    assert await harness.repo.count_chunks(document_id, None) == 0


async def test_r2_fails_own_stale_processing(harness: UploadHarness) -> None:
    document_id = await _upload(harness)
    document = harness.repo.documents[document_id]
    harness.repo.documents[document_id] = document.model_copy(
        update={
            "status": DocumentStatus.PROCESSING,
            "visible": False,
            "lease_expires_at": FIXED_NOW - timedelta(seconds=1),
            "heartbeat_at": FIXED_NOW - timedelta(seconds=2),
        }
    )
    report = await _recovery(harness).run(budget_ms=60_000)
    assert report.failed_cleaned >= 1
    recovered = harness.repo.documents[document_id]
    assert recovered.status is DocumentStatus.FAILED
    assert recovered.error is not None
    assert await harness.repo.count_chunks(document_id, None) == 0


async def test_r2_does_not_preempt_foreign_processing(harness: UploadHarness) -> None:
    document_id = await _upload(harness)
    document = harness.repo.documents[document_id]
    harness.repo.documents[document_id] = document.model_copy(
        update={
            "status": DocumentStatus.PROCESSING,
            "visible": False,
            "owner_instance_id": "11111111-1111-4111-8111-111111111111",
            "lease_expires_at": FIXED_NOW - timedelta(seconds=1),
            "heartbeat_at": FIXED_NOW - timedelta(seconds=2),
        }
    )
    report = await _recovery(harness).run(budget_ms=60_000)
    assert harness.repo.documents[document_id].status is DocumentStatus.PROCESSING
    assert report.failed_cleaned == 0


async def test_r3_promotes_matching_token_and_r3a_fails_zero_chunks(
    harness: UploadHarness,
) -> None:
    document_id = await _upload(harness)
    for chunk_id, chunk in list(harness.repo.chunks.items()):
        harness.repo.chunks[chunk_id] = chunk.model_copy(update={"visible": False})
    report = await _recovery(harness).run(budget_ms=60_000)
    assert report.visibility_fixed >= 1
    assert await harness.repo.count_chunks(document_id, True) == 1

    zero_id = await _upload(harness, "zero chunk")
    for chunk_id, chunk in list(harness.repo.chunks.items()):
        if chunk.document_id == zero_id:
            del harness.repo.chunks[chunk_id]
    harness.repo.documents[zero_id] = harness.repo.documents[zero_id].model_copy(
        update={"chunk_count": 0}
    )
    await _recovery(harness).run(budget_ms=60_000)
    zero = harness.repo.documents[zero_id]
    assert zero.status is DocumentStatus.FAILED
    assert zero.error is not None
    assert zero.error.code == "NO_VISIBLE_CHUNKS"


async def test_r3_deletes_orphan_chunks(harness: UploadHarness) -> None:
    source_id = await _upload(harness)
    source_chunk = next(
        chunk for chunk in harness.repo.chunks.values() if chunk.document_id == source_id
    )
    orphan_id = str(uuid.uuid4())
    orphan = source_chunk.model_copy(
        update={
            "document_id": orphan_id,
            "chunk_id": chunk_point_id(orphan_id, 0),
            "chunk_index": 0,
            "visible": False,
        }
    )
    harness.repo.chunks[orphan.chunk_id] = orphan
    await _recovery(harness).run(budget_ms=60_000)
    assert orphan.chunk_id not in harness.repo.chunks


async def test_r4_cleans_old_failed_residue(harness: UploadHarness) -> None:
    document_id = await _upload(harness)
    document = harness.repo.documents[document_id]
    harness.repo.documents[document_id] = document.model_copy(
        update={
            "status": DocumentStatus.FAILED,
            "visible": False,
            "updated_at": FIXED_NOW - timedelta(hours=1),
            "lease_expires_at": None,
            "heartbeat_at": None,
        }
    )
    report = await _recovery(harness).run(budget_ms=60_000)
    assert report.failed_cleaned >= 1
    assert await harness.repo.count_chunks(document_id, None) == 0


async def test_recovery_scanned_counts_valid_processing(
    harness: UploadHarness,
) -> None:
    document_id = await _upload(harness)
    document = harness.repo.documents[document_id]
    harness.repo.documents[document_id] = document.model_copy(
        update={
            "status": DocumentStatus.PROCESSING,
            "visible": False,
            "lease_expires_at": FIXED_NOW + timedelta(hours=1),
            "heartbeat_at": FIXED_NOW,
        }
    )
    report = await _recovery(harness).run(budget_ms=60_000)
    assert report.scanned == 1
    assert report.failed_cleaned == 0


async def test_recovery_scanned_r3_groups_and_r3a_docs(
    harness: UploadHarness,
) -> None:
    document_id = await _upload(harness)
    for chunk_id, chunk in list(harness.repo.chunks.items()):
        if chunk.document_id == document_id:
            harness.repo.chunks[chunk_id] = chunk.model_copy(update={"visible": False})
    report = await _recovery(harness).run(budget_ms=60_000)
    # One invisible group in recovery, then one ready document scanned by R3a.
    assert report.scanned == 2
    assert report.visibility_fixed == 1


async def test_recovery_budget_zero_is_incomplete(harness: UploadHarness) -> None:
    report = await _recovery(harness).run(budget_ms=0)
    assert report.incomplete is True


async def test_r1_scanned_counts_collected_documents_before_deadline(
    harness: UploadHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    document_id = await _upload(harness)
    document = harness.repo.documents[document_id]
    service = _recovery(harness)

    async def fake_collect(_deadline: int) -> list[object]:
        return [document]

    monkeypatch.setattr(service, "_collect_deleting", fake_collect)
    monkeypatch.setattr(service, "_expired", lambda _deadline: True)
    report = await service.run(budget_ms=0)
    assert report.scanned == 1
    assert report.deleted_deleting == 0
