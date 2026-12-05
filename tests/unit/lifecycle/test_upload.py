"""Upload/add_text success, rejection, and serialization tests."""

from __future__ import annotations

import pytest

from mcppaw_qdrant.domain.enums import DocumentStatus
from mcppaw_qdrant.lifecycle.dto import AddTextRequest, UploadDocumentRequest
from mcppaw_qdrant.lifecycle.upload import (
    _normalize_metadata,
    _serialized_payload_size,
)
from mcppaw_qdrant.runtime.errors import (
    EmptyContentError,
    ErrorCode,
    FileTooLargeError,
    InvalidArgumentError,
    StorageError,
    UnsupportedFileTypeError,
)
from tests.unit.lifecycle.conftest import UploadHarness


async def test_upload_success_and_metadata(harness: UploadHarness) -> None:
    result = await harness.workflow.upload_document(
        UploadDocumentRequest(
            filename="notes.md",
            content="# 标题\n\n正文内容",
            title=None,
            source="manual",
            metadata={"priority": 1, "owner": "user"},
            tags=[" a ", "b", "a"],
        )
    )
    assert result.status == "ready"
    assert result.duplicate is False
    assert result.filename == "notes.md"
    assert result.title == "标题"
    assert result.source == "manual"
    assert result.tags == ["a", "b"]
    assert result.chunk_count >= 1
    assert result.size_bytes == len("# 标题\n\n正文内容".encode())
    document = harness.repo.documents[result.document_id]
    assert document.status is DocumentStatus.READY
    assert document.visible is True
    assert document.metadata == {"priority": 1, "owner": "user"}
    assert await harness.repo.count_chunks(result.document_id, True) == result.chunk_count


async def test_add_text_uses_virtual_filename_and_text_defaults(
    harness: UploadHarness,
) -> None:
    result = await harness.workflow.add_text(AddTextRequest(text="# 第一行\n\n正文"))
    assert result.filename == f"text-{result.document_id}.md"
    assert result.title == "第一行"
    assert result.source == "text"
    assert result.duplicate is False
    assert result.chunk_count >= 1


async def test_upload_rejects_unsupported_file_without_writes(
    harness: UploadHarness,
) -> None:
    with pytest.raises(UnsupportedFileTypeError):
        await harness.workflow.upload_document(
            UploadDocumentRequest(filename="notes.pdf", content="hello")
        )
    assert harness.repo.documents == {}
    assert harness.repo.chunks == {}


async def test_validation_order_content_before_metadata_fields(
    harness: UploadHarness,
) -> None:
    with pytest.raises(UnsupportedFileTypeError):
        await harness.workflow.upload_document(
            UploadDocumentRequest(
                filename="notes.pdf",
                content="hello",
                title="x" * 513,
            )
        )
    with pytest.raises(EmptyContentError):
        await harness.workflow.add_text(AddTextRequest(text="   ", title="x" * 513))
    assert harness.repo.documents == {}
    assert harness.repo.chunks == {}


def test_metadata_limits() -> None:
    valid = {f"k{index:02d}": None for index in range(32)}
    assert _normalize_metadata(valid) == valid
    assert _normalize_metadata({"k": "x" * 1024}) == {"k": "x" * 1024}

    invalid: tuple[dict[str, object], ...] = (
        {"": 1},
        {"k" * 65: 1},
        {f"k{index}": index for index in range(33)},
        {"k": "x" * 1025},
        {"k": float("nan")},
        {"k": float("inf")},
        {"k": [1, 2]},
        {f"k{index}": "x" * 300 for index in range(32)},
    )
    for value in invalid:
        with pytest.raises(InvalidArgumentError):
            _normalize_metadata(value)  # type: ignore[arg-type]


async def test_serialized_limit_24_28mib(harness: UploadHarness) -> None:
    result = await harness.workflow.upload_document(
        UploadDocumentRequest(filename="base.md", content="base")
    )
    base = harness.repo.documents[result.document_id]
    warn_content = "中" * 4_300_000
    warning_doc = base.model_copy(
        update={
            "content": warn_content,
            "normalized_bytes": len(warn_content.encode("utf-8")),
        }
    )
    warning_size = _serialized_payload_size(warning_doc)
    assert 24 * 1024 * 1024 < warning_size <= 28 * 1024 * 1024
    with pytest.raises(FileTooLargeError) as warning_exc:
        harness.workflow._check_serialized_size(warning_doc)
    assert warning_exc.value.code is ErrorCode.FILE_TOO_LARGE
    assert warning_exc.value.details["limit_kind"] == "serialized"

    hard_content = "中" * 5_000_000
    hard_doc = base.model_copy(
        update={
            "content": hard_content,
            "normalized_bytes": len(hard_content.encode("utf-8")),
        }
    )
    hard_size = _serialized_payload_size(hard_doc)
    assert hard_size > 28 * 1024 * 1024
    with pytest.raises(StorageError) as hard_exc:
        harness.workflow._check_serialized_size(hard_doc)
    assert hard_exc.value.code is ErrorCode.QDRANT_REQUEST_TOO_LARGE
    assert hard_exc.value.retryable is False


async def test_serialized_rejection_is_before_document_write(
    harness: UploadHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "mcppaw_qdrant.lifecycle.upload._serialized_payload_size",
        lambda _doc: 24 * 1024 * 1024 + 1,
    )
    with pytest.raises(FileTooLargeError):
        await harness.workflow.upload_document(
            UploadDocumentRequest(filename="small.md", content="small")
        )
    assert harness.repo.documents == {}
    assert harness.repo.chunks == {}


async def test_upload_result_source_tags(harness: UploadHarness) -> None:
    first = await harness.workflow.upload_document(
        UploadDocumentRequest(
            filename="same.md",
            content="same body",
            title="First",
            source="first-source",
            tags=["first-tag"],
        )
    )
    second = await harness.workflow.upload_document(
        UploadDocumentRequest(
            filename="same.md",
            content="same body",
            title="Second",
            source="second-source",
            tags=["second-tag"],
        )
    )
    assert second.duplicate is True
    assert second.source == first.source == "first-source"
    assert second.tags == first.tags == ["first-tag"]
    assert second.title == first.title == "First"

    other = await harness.workflow.add_text(AddTextRequest(text="same body", source="third"))
    assert other.document_id == first.document_id
    assert other.duplicate is True
