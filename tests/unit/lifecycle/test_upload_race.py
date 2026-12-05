"""Writer fencing and competition compensation tests."""

from __future__ import annotations

import asyncio
import uuid

import pytest

from mcppaw_qdrant.chunking import chunk
from mcppaw_qdrant.config.models import AppConfig
from mcppaw_qdrant.domain.enums import DocumentStatus
from mcppaw_qdrant.domain.models import DocumentRecord, ManifestRecord
from mcppaw_qdrant.lifecycle.dto import UploadDocumentRequest
from mcppaw_qdrant.runtime.errors import (
    ChannelError,
    ConflictError,
    ErrorCode,
    render_message,
)
from tests.unit.lifecycle.conftest import (
    FakeIds,
    LifecycleRepository,
    UploadHarness,
    build_harness,
    make_manifest,
    make_params,
)


class _PausedClaimRepository(LifecycleRepository):
    """Pause one claim immediately before its atomic insert/update."""

    def __init__(self, manifest: ManifestRecord) -> None:
        super().__init__(exists=True, manifest=manifest)
        self.entered = asyncio.Event()
        self.resume = asyncio.Event()
        self.pause_next_claim = False

    async def claim_processing_document(
        self,
        doc: DocumentRecord,
        *,
        retry_from: DocumentRecord | None = None,
    ) -> DocumentRecord | None:
        if self.pause_next_claim:
            self.pause_next_claim = False
            self.entered.set()
            await self.resume.wait()
        return await super().claim_processing_document(doc, retry_from=retry_from)


async def test_heartbeat_fence(harness: UploadHarness, monkeypatch: pytest.MonkeyPatch) -> None:
    no_sleep_calls = 0

    async def no_sleep(_seconds: float) -> None:
        nonlocal no_sleep_calls
        no_sleep_calls += 1

    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    harness.repo.fail_next("update_document")
    harness.repo.fail_next("update_document")
    fence_lost = asyncio.Event()
    await harness.workflow._heartbeat_loop(
        "00000000-0000-4000-8000-000000000001",
        str(uuid.UUID(int=7)),
        fence_lost,
    )
    assert no_sleep_calls == 2
    assert fence_lost.is_set()
    assert harness.workflow._heartbeat_interval_ms() == (
        harness.config.processing.stale_timeout // 3
    )


async def test_fence_loss_maps_to_conflict_and_cleans_chunks(
    harness: UploadHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = harness.workflow._write_chunks

    async def set_fence_after_chunks(**kwargs: object) -> None:
        await original(**kwargs)  # type: ignore[arg-type]
        fence_lost = kwargs["fence_lost"]
        assert isinstance(fence_lost, asyncio.Event)
        fence_lost.set()

    monkeypatch.setattr(harness.workflow, "_write_chunks", set_fence_after_chunks)
    with pytest.raises(ConflictError) as exc:
        await harness.workflow.upload_document(
            UploadDocumentRequest(filename="race.md", content="race body")
        )
    assert exc.value.code is ErrorCode.CONFLICT
    assert exc.value.retryable is True
    assert harness.repo.documents
    document = next(iter(harness.repo.documents.values()))
    assert document.status is DocumentStatus.FAILED
    assert document.visible is False
    assert await harness.repo.count_chunks(document.document_id, True) == 0


async def test_compensate_duplicate_repairs_visibility(
    harness: UploadHarness,
) -> None:
    result = await harness.workflow.upload_document(
        UploadDocumentRequest(filename="race.md", content="# H\n\nbody")
    )
    document = harness.repo.documents[result.document_id]
    for chunk_id, record in list(harness.repo.chunks.items()):
        harness.repo.chunks[chunk_id] = record.model_copy(update={"visible": False})
    drafts = chunk(document.content or "", harness.params)
    compensated = await harness.workflow._compensate_duplicate(
        document, drafts, document.document_id
    )
    assert compensated.duplicate is True
    assert await harness.repo.count_chunks(document.document_id, True) == (document.chunk_count)


async def test_two_writer_interleaving_failure_does_not_downgrade_ready(
    config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    params = make_params()
    repo = LifecycleRepository(exists=True, manifest=make_manifest(config, params))
    slow = build_harness(
        config,
        repo=repo,
        params=params,
        ids=FakeIds(counter=100),
    )
    fast = build_harness(config, repo=repo, params=params)
    slow.vectorization.fail_with = ChannelError(
        ErrorCode.EMBEDDING_TIMEOUT,
        render_message(ErrorCode.EMBEDDING_TIMEOUT, timeout_ms=1, batch_index=0),
        retryable=True,
        details={"timeout_ms": 1, "batch_index": 0},
    )
    original = slow.workflow._write_processing
    entered = asyncio.Event()
    resume = asyncio.Event()

    async def paused(
        document: DocumentRecord,
        writer_token: str,
        *,
        existing: DocumentRecord | None,
    ) -> DocumentRecord | None:
        entered.set()
        await resume.wait()
        return await original(document, writer_token, existing=existing)

    monkeypatch.setattr(slow.workflow, "_write_processing", paused)
    request = UploadDocumentRequest(filename="race.md", content="race body")
    slow_task = asyncio.create_task(slow.workflow.upload_document(request))
    await asyncio.wait_for(entered.wait(), timeout=1)
    fast_result = await fast.workflow.upload_document(request)
    resume.set()
    slow_result = await asyncio.wait_for(slow_task, timeout=1)

    assert slow_result.duplicate is True
    assert slow_result.document_id == fast_result.document_id
    assert slow.vectorization.batches == []
    document = repo.documents[fast_result.document_id]
    assert document.status is DocumentStatus.READY
    assert document.visible is True
    assert await repo.count_chunks(document.document_id, True) == document.chunk_count


async def test_cas_claim_window_does_not_downgrade_ready(
    config: AppConfig,
) -> None:
    params = make_params()
    repo = _PausedClaimRepository(make_manifest(config, params))
    slow = build_harness(
        config,
        repo=repo,
        params=params,
        ids=FakeIds(counter=200),
    )
    fast = build_harness(config, repo=repo, params=params)
    slow.vectorization.fail_with = ChannelError(
        ErrorCode.EMBEDDING_TIMEOUT,
        render_message(ErrorCode.EMBEDDING_TIMEOUT, timeout_ms=1, batch_index=0),
        retryable=True,
        details={"timeout_ms": 1, "batch_index": 0},
    )
    repo.pause_next_claim = True
    request = UploadDocumentRequest(filename="cas.md", content="cas body")
    slow_task = asyncio.create_task(slow.workflow.upload_document(request))
    await asyncio.wait_for(repo.entered.wait(), timeout=1)
    fast_result = await fast.workflow.upload_document(request)
    repo.resume.set()
    slow_result = await asyncio.wait_for(slow_task, timeout=1)

    assert slow_result.duplicate is True
    assert slow_result.document_id == fast_result.document_id
    assert slow.vectorization.batches == []
    document = repo.documents[fast_result.document_id]
    assert document.status is DocumentStatus.READY
    assert document.visible is True
    assert await repo.count_chunks(document.document_id, True) == document.chunk_count
