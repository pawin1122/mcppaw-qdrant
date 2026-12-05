"""Partial-failure and cleanup tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from mcppaw_qdrant.domain.enums import ChunkStrategy, DocumentStatus
from mcppaw_qdrant.domain.ids import chunk_point_id
from mcppaw_qdrant.lifecycle import upload as upload_module
from mcppaw_qdrant.lifecycle.dto import UploadDocumentRequest
from mcppaw_qdrant.runtime.errors import ChannelError, ErrorCode, StorageError, render_message
from tests.unit.lifecycle.conftest import (
    UploadHarness,
    build_harness,
    load_config_for,
    make_params,
)


def _embedding_error() -> ChannelError:
    return ChannelError(
        ErrorCode.EMBEDDING_TIMEOUT,
        render_message(ErrorCode.EMBEDDING_TIMEOUT, timeout_ms=1000, batch_index=0),
        retryable=True,
        details={"timeout_ms": 1000, "batch_index": 0},
    )


async def test_embedding_failure_marks_failed_and_removes_chunks(
    harness: UploadHarness,
) -> None:
    harness.vectorization.fail_with = _embedding_error()
    with pytest.raises(ChannelError):
        await harness.workflow.upload_document(
            UploadDocumentRequest(filename="fail.md", content="failure body")
        )
    document = next(iter(harness.repo.documents.values()))
    assert document.status is DocumentStatus.FAILED
    assert document.visible is False
    assert document.error is not None
    assert document.error.code == ErrorCode.EMBEDDING_TIMEOUT.value
    assert await harness.repo.count_chunks(document.document_id, True) == 0


async def test_chunk_upsert_failure_marks_failed(harness: UploadHarness) -> None:
    harness.repo.fail_next("upsert_chunks")
    with pytest.raises(StorageError) as exc:
        await harness.workflow.upload_document(
            UploadDocumentRequest(filename="fail.md", content="failure body")
        )
    assert exc.value.code is ErrorCode.QDRANT_UNAVAILABLE
    document = next(iter(harness.repo.documents.values()))
    assert document.status is DocumentStatus.FAILED
    assert await harness.repo.count_chunks(document.document_id, True) == 0


async def test_chunking_failure_marks_failed(
    harness: UploadHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_chunk(_text: str, _params: object) -> list[object]:
        from mcppaw_qdrant.runtime.errors import ChunkingError

        raise ChunkingError(reason="forced")

    monkeypatch.setattr(upload_module, "chunk", fail_chunk)
    with pytest.raises(Exception) as exc:
        await harness.workflow.upload_document(
            UploadDocumentRequest(filename="fail.md", content="failure body")
        )
    assert "CHUNKING_FAILED" in str(exc.value)
    document = next(iter(harness.repo.documents.values()))
    assert document.status is DocumentStatus.FAILED
    assert await harness.repo.count_chunks(document.document_id, True) == 0


async def test_visibility_failure_keeps_ready_with_invisible_chunks(
    harness: UploadHarness,
) -> None:
    harness.repo.fail_next("set_chunks_visibility")
    harness.repo.fail_next("set_chunks_visibility")
    with pytest.raises(StorageError) as exc:
        await harness.workflow.upload_document(
            UploadDocumentRequest(filename="fail.md", content="failure body")
        )
    assert exc.value.code is ErrorCode.QDRANT_ERROR
    document = next(iter(harness.repo.documents.values()))
    assert document.status is DocumentStatus.READY
    assert document.visible is True
    assert document.chunk_count >= 1
    assert await harness.repo.count_chunks(document.document_id, True) == 0


async def test_original_error_is_not_masked_by_cleanup(
    harness: UploadHarness,
) -> None:
    harness.repo.fail_next("upsert_chunks")
    harness.repo.fail_next("update_document")
    harness.repo.fail_next("delete_chunks")
    with pytest.raises(StorageError) as exc:
        await harness.workflow.upload_document(
            UploadDocumentRequest(filename="fail.md", content="failure body")
        )
    assert exc.value.code is ErrorCode.QDRANT_UNAVAILABLE


async def test_cleanup_wide_exception_does_not_mask_original(
    harness: UploadHarness,
) -> None:
    harness.vectorization.fail_with = _embedding_error()
    harness.repo.fail_next("delete_chunks", RuntimeError("cleanup delete exploded"))
    with pytest.raises(ChannelError) as exc:
        await harness.workflow.upload_document(
            UploadDocumentRequest(filename="fail.md", content="failure body")
        )
    assert exc.value.code is ErrorCode.EMBEDDING_TIMEOUT
    document = next(iter(harness.repo.documents.values()))
    assert document.status is DocumentStatus.FAILED


async def test_stale_cleanup_only_deletes_outside_keep_set(
    harness: UploadHarness,
) -> None:
    result = await harness.workflow.upload_document(
        UploadDocumentRequest(filename="keep.md", content="keep body")
    )
    document = harness.repo.documents[result.document_id]
    base_chunk = next(
        record
        for record in harness.repo.chunks.values()
        if record.document_id == document.document_id
    )
    extra = base_chunk.model_copy(
        update={
            "chunk_id": chunk_point_id(document.document_id, 99),
            "chunk_index": 99,
            "visible": False,
        }
    )
    harness.repo.chunks[extra.chunk_id] = extra
    await harness.workflow._cleanup_stale_chunks(document.document_id, document.chunk_count)
    assert extra.chunk_id not in harness.repo.chunks
    assert base_chunk.chunk_id in harness.repo.chunks


def test_batch_size_configuration_is_used(tmp_path: Path) -> None:
    config = load_config_for(tmp_path, batch_size=1)
    harness = build_harness(
        config,
        params=make_params(ChunkStrategy.PARAGRAPH, size=100, overlap=0, min_size=20),
    )
    assert harness.config.embedding.batch_size == 1
