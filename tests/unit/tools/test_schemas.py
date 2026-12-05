"""Schema contract tests for the nine tools (step 1)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from mcppaw_qdrant.tools.schemas import (
    AddTextData,
    AddTextInput,
    ChunksStats,
    DeleteDocumentInput,
    DocumentsStats,
    DocumentSummary,
    DownloadDocumentData,
    DownloadDocumentInput,
    EmbeddingStats,
    FindDocumentsData,
    FindDocumentsInput,
    GetStatsData,
    GetStatsInput,
    ListDocumentsData,
    ListDocumentsInput,
    ReadDocumentBody,
    ReadDocumentData,
    ReadDocumentInput,
    SearchInput,
    UploadDocumentData,
    UploadDocumentInput,
    _Input,
    tool_input_schema,
)

_UUID = "00000000-0000-4000-8000-000000000000"
_HASH = "0" * 64
_NOW = datetime(2026, 1, 2, 3, 4, 5, 123456, tzinfo=UTC)


def _upload_data(**overrides: Any) -> UploadDocumentData:
    values: dict[str, Any] = {
        "knowledge_base": "kb",
        "collection": "mcppaw_kb_ec4fc4861953",
        "document_id": _UUID,
        "filename": "会议纪要.md",
        "title": "周会纪要",
        "source": "manual",
        "tags": ["会议"],
        "chunk_count": 1,
        "status": "ready",
        "size_bytes": 12,
        "normalized_bytes": 10,
        "content_hash": _HASH,
        "created_at": _NOW,
        "updated_at": _NOW,
        "duplicate": None,
    }
    values.update(overrides)
    return UploadDocumentData(**values)


def _summary(**overrides: Any) -> DocumentSummary:
    values: dict[str, Any] = {
        "document_id": _UUID,
        "filename": "会议纪要.md",
        "title": "周会纪要",
        "source": "manual",
        "tags": ["会议"],
        "size_bytes": 12,
        "normalized_bytes": 10,
        "chunk_count": 1,
        "created_at": _NOW,
        "updated_at": _NOW,
        "status": "ready",
    }
    values.update(overrides)
    return DocumentSummary(**values)


def test_upload_input_rejects_path_separators() -> None:
    with pytest.raises(ValidationError):
        UploadDocumentInput(filename="目录/会议.md", content="x")


def test_upload_input_rejects_extra_fields() -> None:
    with pytest.raises(ValidationError):
        UploadDocumentInput(  # type: ignore[call-arg]
            filename="a.md", content="x", unknown=1
        )


def test_upload_input_rejects_non_string_content() -> None:
    with pytest.raises(ValidationError):
        UploadDocumentInput(filename="a.md", content=1)  # type: ignore[arg-type]


def test_metadata_limits_and_strict_values() -> None:
    with pytest.raises(ValidationError):
        UploadDocumentInput(
            filename="a.md",
            content="x",
            metadata={"key": {"nested": True}},  # type: ignore[dict-item]
        )
    too_many: dict[str, Any] = {f"k{index}": index for index in range(33)}
    with pytest.raises(ValidationError):
        UploadDocumentInput(filename="a.md", content="x", metadata=too_many)


def test_tags_schema_declares_unique_items() -> None:
    schema = tool_input_schema(UploadDocumentInput)
    tags = schema["properties"]["tags"]
    assert tags["uniqueItems"] is True


def test_upload_duplicate_is_omitted_when_none() -> None:
    assert "duplicate" not in _upload_data().model_dump(mode="json")


def test_upload_duplicate_is_kept_when_set() -> None:
    dumped = _upload_data(duplicate=True).model_dump(mode="json")
    assert dumped["duplicate"] is True


def test_add_text_inherits_duplicate_serializer() -> None:
    data = AddTextData(**_upload_data().model_dump(mode="json"))
    dumped = data.model_dump(mode="json")
    assert "duplicate" not in dumped
    assert dumped["filename"] == "会议纪要.md"


def test_utc_datetime_serializes_fixed_microseconds() -> None:
    body = ReadDocumentBody(
        document_id=_UUID,
        filename="a.md",
        title="a",
        source="manual",
        tags=[],
        metadata={},
        size_bytes=1,
        normalized_bytes=1,
        content_hash=_HASH,
        hash_algorithm="sha256",
        chunk_count=1,
        created_at=_NOW,
        updated_at=_NOW,
        status="ready",
        content="x",
        encoding="utf-8",
        mime_type="text/markdown",
        page_index=1,
        page_bytes=1,
        total_chars=1,
        total_bytes=1,
        has_more=False,
        next_cursor=None,
    )
    dumped = body.model_dump(mode="json")
    assert dumped["created_at"] == "2026-01-02T03:04:05.123456Z"
    assert dumped["next_cursor"] is None


def test_read_document_data_is_discriminated_union() -> None:
    data = ReadDocumentData.model_validate(
        {
            "state": "candidates",
            "knowledge_base": "kb",
            "collection": "c",
            "ref": {"document_id": None, "filename": "a.md"},
            "candidates": [_summary().model_dump(mode="json")],
            "count": 1,
            "has_more": False,
            "message": "同名文档有多篇，请使用 document_id 精确读取。",
        }
    )
    dumped = data.model_dump(mode="json")
    assert dumped["state"] == "candidates"
    assert "root" not in dumped
    assert dumped["candidates"][0]["status"] == "ready"


def test_download_document_data_is_discriminated_union() -> None:
    data = DownloadDocumentData.model_validate(
        {
            "state": "NOT_FOUND",
            "knowledge_base": "kb",
            "collection": "c",
            "document_id": _UUID,
            "message": "文档不存在、已删除或尚未 ready。",
        }
    )
    assert data.model_dump(mode="json")["state"] == "NOT_FOUND"


def test_input_schemas_have_no_default_leaks() -> None:
    models = (
        UploadDocumentInput,
        AddTextInput,
        SearchInput,
        ReadDocumentInput,
        DownloadDocumentInput,
        DeleteDocumentInput,
        FindDocumentsInput,
        ListDocumentsInput,
        GetStatsInput,
    )
    for model in models:
        schema = tool_input_schema(model)
        for name, field in schema.get("properties", {}).items():
            assert "default" not in field, f"{model.__name__}.{name} leaks default"


def test_optional_nullable_input_stays_nullable() -> None:
    schema = tool_input_schema(UploadDocumentInput)
    title = schema["properties"]["title"]
    types = {entry["type"] for entry in title["anyOf"]}
    assert types == {"string", "null"}


def test_search_input_schema_removes_defaults() -> None:
    schema = tool_input_schema(SearchInput)
    properties = schema["properties"]
    for name in ("top_k", "candidate_limit", "rerank_candidate_limit"):
        assert "default" not in properties[name]


def test_search_input_bounds() -> None:
    with pytest.raises(ValidationError):
        SearchInput(query="x", top_k=51)
    with pytest.raises(ValidationError):
        SearchInput(query="x", candidate_limit=201)
    with pytest.raises(ValidationError):
        SearchInput(query="x", rerank_candidate_limit=101)


def test_find_documents_data_has_public_fields() -> None:
    data = FindDocumentsData(
        knowledge_base="kb",
        collection="c",
        documents=[_summary()],
        count=1,
        limit=20,
        has_more=False,
        truncated=False,
    )
    dumped = data.model_dump(mode="json")
    assert set(dumped) >= {"documents", "count", "limit", "has_more", "truncated"}


def test_list_documents_data_has_truncated_reason() -> None:
    data = ListDocumentsData(
        knowledge_base="kb",
        collection="c",
        documents=[],
        count=0,
        limit=20,
        next_cursor=None,
        has_more=False,
        truncated=True,
        truncated_reason="LIST_TIE_LIMIT",
    )
    assert data.model_dump(mode="json")["truncated_reason"] == "LIST_TIE_LIMIT"


def test_get_stats_input_schema_is_empty_object() -> None:
    schema = tool_input_schema(GetStatsInput)
    assert schema["properties"] == {}
    assert schema["additionalProperties"] is False


def test_get_stats_data_roundtrip() -> None:
    data = GetStatsData(
        knowledge_base="kb",
        collection="c",
        schema_version=1,
        payload_index_version=1,
        program_version="test-version",
        documents=DocumentsStats(
            ready=1,
            processing=0,
            failed=0,
            deleting=0,
            total=1,
        ),
        chunks=ChunksStats(visible=1, total=1),
        latest_ready_created_at=None,
        latest_ready_updated_at=None,
        embedding=EmbeddingStats(
            model="m",
            dim=4,
            fingerprint_short="0" * 16,
            vector_name="dense",
            distance="Cosine",
        ),
        chunker_fingerprint_short="0" * 16,
    )
    dumped = data.model_dump(mode="json")
    assert dumped["documents"]["ready"] == 1
    assert dumped["embedding"]["distance"] == "Cosine"


def test_all_inputs_forbid_extra_fields() -> None:
    for model in (UploadDocumentInput, AddTextInput, SearchInput, FindDocumentsInput):
        assert model.model_config.get("extra") == "forbid"
    assert _Input.model_config.get("strict") is True
