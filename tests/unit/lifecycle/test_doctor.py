"""Doctor repair algorithm tests."""

from __future__ import annotations

import logging
from datetime import timedelta

import pytest

from mcppaw_qdrant.domain.enums import DocumentStatus
from mcppaw_qdrant.domain.ids import chunk_point_id
from mcppaw_qdrant.lifecycle.dto import UploadDocumentRequest
from mcppaw_qdrant.lifecycle.recovery import DoctorService
from tests.unit.lifecycle.conftest import FIXED_NOW, UploadHarness


def _doctor(harness: UploadHarness) -> DoctorService:
    return DoctorService(
        config=harness.config,
        repo=harness.repo,
        clock=harness.clock,
        logger=logging.getLogger("tests.lifecycle.doctor"),
    )


async def _upload(harness: UploadHarness, content: str = "doctor body") -> str:
    result = await harness.workflow.upload_document(
        UploadDocumentRequest(filename="doctor.md", content=content)
    )
    return result.document_id


def _deadline(harness: UploadHarness) -> int:
    return harness.clock.monotonic_ms() + 60_000


async def test_doctor_dry_run_has_no_writes(harness: UploadHarness) -> None:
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
    before_docs = {key: value.model_dump() for key, value in harness.repo.documents.items()}
    before_chunks = {key: value.model_dump() for key, value in harness.repo.chunks.items()}
    report = await _doctor(harness).run(
        dry_run=True,
        max_docs=100,
        max_chunks=1000,
        deadline_ms=_deadline(harness),
    )
    assert report.status == "dry_run"
    assert report.pending > 0
    assert {key: value.model_dump() for key, value in harness.repo.documents.items()} == before_docs
    assert {key: value.model_dump() for key, value in harness.repo.chunks.items()} == before_chunks


async def test_doctor_repairs_stale_processing_and_deleting(
    harness: UploadHarness,
) -> None:
    stale_id = await _upload(harness)
    stale = harness.repo.documents[stale_id]
    harness.repo.documents[stale_id] = stale.model_copy(
        update={
            "status": DocumentStatus.PROCESSING,
            "visible": False,
            "lease_expires_at": FIXED_NOW - timedelta(seconds=1),
            "heartbeat_at": FIXED_NOW - timedelta(seconds=2),
        }
    )
    deleting_id = await _upload(harness, "deleting body")
    deleting = harness.repo.documents[deleting_id]
    harness.repo.documents[deleting_id] = deleting.model_copy(
        update={
            "status": DocumentStatus.DELETING,
            "visible": False,
            "deleting_at": FIXED_NOW,
            "lease_expires_at": None,
            "heartbeat_at": None,
        }
    )
    report = await _doctor(harness).run(
        dry_run=False,
        max_docs=100,
        max_chunks=1000,
        deadline_ms=_deadline(harness),
    )
    assert report.status == "repaired"
    assert report.pending == 0
    assert harness.repo.documents[stale_id].status is DocumentStatus.FAILED
    assert await harness.repo.get_document(deleting_id, False) is None


async def test_doctor_deletes_orphan_and_reports_gap(
    harness: UploadHarness,
) -> None:
    document_id = await _upload(harness)
    source = next(
        chunk for chunk in harness.repo.chunks.values() if chunk.document_id == document_id
    )
    orphan_id = "22222222-2222-4222-8222-222222222222"
    orphan = source.model_copy(
        update={
            "document_id": orphan_id,
            "chunk_id": chunk_point_id(orphan_id, 0),
            "chunk_index": 0,
            "visible": False,
        }
    )
    harness.repo.chunks[orphan.chunk_id] = orphan
    gap = source.model_copy(
        update={
            "chunk_id": chunk_point_id(document_id, 2),
            "chunk_index": 2,
            "visible": True,
        }
    )
    harness.repo.chunks[gap.chunk_id] = gap
    harness.repo.documents[document_id] = harness.repo.documents[document_id].model_copy(
        update={"chunk_count": 2}
    )

    report = await _doctor(harness).run(
        dry_run=False,
        max_docs=100,
        max_chunks=1000,
        deadline_ms=_deadline(harness),
    )
    assert orphan.chunk_id not in harness.repo.chunks
    assert gap.chunk_id in harness.repo.chunks
    assert any(item.kind == "chunk_index_gap" for item in report.items)
    assert report.pending >= 1
    assert report.status == "partial"


async def test_doctor_chunk_count_and_zero_ready(harness: UploadHarness) -> None:
    mismatch_id = await _upload(harness, "mismatch")
    harness.repo.documents[mismatch_id] = harness.repo.documents[mismatch_id].model_copy(
        update={"chunk_count": 99}
    )
    zero_id = await _upload(harness, "zero")
    for chunk_id, chunk in list(harness.repo.chunks.items()):
        if chunk.document_id == zero_id:
            del harness.repo.chunks[chunk_id]
    harness.repo.documents[zero_id] = harness.repo.documents[zero_id].model_copy(
        update={"chunk_count": 0}
    )

    dry = await _doctor(harness).run(
        dry_run=True,
        max_docs=100,
        max_chunks=1000,
        deadline_ms=_deadline(harness),
    )
    assert any(item.kind == "failed_cleanup" for item in dry.items)

    report = await _doctor(harness).run(
        dry_run=False,
        max_docs=100,
        max_chunks=1000,
        deadline_ms=_deadline(harness),
    )
    assert harness.repo.documents[mismatch_id].chunk_count == 1
    assert harness.repo.documents[zero_id].status is DocumentStatus.FAILED
    assert report.status == "repaired"
    assert any(item.kind == "failed_cleanup" for item in report.items)


async def test_doctor_truncated_chunk_scan_never_rewrites_chunk_count(
    harness: UploadHarness,
) -> None:
    document_id = await _upload(harness, "three chunks")
    base = next(chunk for chunk in harness.repo.chunks.values() if chunk.document_id == document_id)
    for index in (1, 2):
        extra = base.model_copy(
            update={
                "chunk_id": chunk_point_id(document_id, index),
                "chunk_index": index,
                "visible": True,
            }
        )
        harness.repo.chunks[extra.chunk_id] = extra
    harness.repo.documents[document_id] = harness.repo.documents[document_id].model_copy(
        update={"chunk_count": 3}
    )
    report = await _doctor(harness).run(
        dry_run=False,
        max_docs=100,
        max_chunks=1,
        deadline_ms=_deadline(harness),
    )
    assert harness.repo.documents[document_id].chunk_count == 3
    assert report.truncated is True
    assert report.pending >= 1
    assert report.status == "partial"
    assert not any(item.kind == "chunk_count_fixed" for item in report.items)


async def test_doctor_exact_limits_are_not_truncated(harness: UploadHarness) -> None:
    await _upload(harness, "one")
    report = await _doctor(harness).run(
        dry_run=False,
        max_docs=1,
        max_chunks=1,
        deadline_ms=_deadline(harness),
    )
    assert report.truncated is False
    assert report.status == "ok"


async def test_doctor_deadline_partial(harness: UploadHarness) -> None:
    await _upload(harness)
    report = await _doctor(harness).run(
        dry_run=False,
        max_docs=100,
        max_chunks=1000,
        deadline_ms=0,
    )
    assert report.truncated is True
    assert report.status == "partial"


async def test_doctor_execute_deadline_counts_pending(
    harness: UploadHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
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
    doctor = _doctor(harness)
    scan = await doctor._scan(
        max_docs=100,
        max_chunks=1000,
        deadline_ms=_deadline(harness),
    )

    async def return_scan(**_kwargs: object) -> object:
        return scan

    monkeypatch.setattr(doctor, "_scan", return_scan)
    report = await doctor.run(
        dry_run=False,
        max_docs=100,
        max_chunks=1000,
        deadline_ms=0,
    )
    assert report.pending >= 1
    assert report.status == "partial"
    assert harness.repo.documents[document_id].status is DocumentStatus.PROCESSING


async def test_doctor_never_rewrites_non_ready_chunk_count(
    harness: UploadHarness,
) -> None:
    processing_id = await _upload(harness, "processing")
    harness.repo.documents[processing_id] = harness.repo.documents[processing_id].model_copy(
        update={
            "status": DocumentStatus.PROCESSING,
            "visible": False,
            "chunk_count": 0,
            "lease_expires_at": FIXED_NOW + timedelta(hours=1),
            "heartbeat_at": FIXED_NOW,
        }
    )
    failed_id = await _upload(harness, "failed")
    harness.repo.documents[failed_id] = harness.repo.documents[failed_id].model_copy(
        update={
            "status": DocumentStatus.FAILED,
            "visible": False,
            "chunk_count": 0,
        }
    )
    report = await _doctor(harness).run(
        dry_run=False,
        max_docs=100,
        max_chunks=1000,
        deadline_ms=_deadline(harness),
    )
    assert harness.repo.documents[processing_id].chunk_count == 0
    assert harness.repo.documents[failed_id].chunk_count == 0
    assert harness.repo.documents[processing_id].status is DocumentStatus.PROCESSING
    assert harness.repo.documents[failed_id].status is DocumentStatus.FAILED
    assert report.status != "repaired"
    assert report.pending >= 1
    assert not any(item.kind == "chunk_count_fixed" for item in report.items)


async def test_doctor_dry_run_skips_processing_visibility(
    harness: UploadHarness,
) -> None:
    document_id = await _upload(harness, "processing visibility")
    harness.repo.documents[document_id] = harness.repo.documents[document_id].model_copy(
        update={
            "status": DocumentStatus.PROCESSING,
            "visible": False,
            "lease_expires_at": FIXED_NOW + timedelta(hours=1),
            "heartbeat_at": FIXED_NOW,
        }
    )
    for chunk_id, chunk in list(harness.repo.chunks.items()):
        if chunk.document_id == document_id:
            harness.repo.chunks[chunk_id] = chunk.model_copy(update={"visible": False})
    report = await _doctor(harness).run(
        dry_run=True,
        max_docs=100,
        max_chunks=1000,
        deadline_ms=_deadline(harness),
    )
    assert not any(item.kind == "visibility_fixed" for item in report.items)
    assert not any(item.kind == "orphan_deleted" for item in report.items)
    assert report.status == "ok"
