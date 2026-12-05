"""Envelope tests (step 2)."""

from __future__ import annotations

import json

from mcppaw_qdrant.domain.fingerprints import JSONValue
from mcppaw_qdrant.runtime.errors import ErrorCode
from mcppaw_qdrant.tools.envelope import compact_json, failure, success
from mcppaw_qdrant.tools.schemas import (
    ChunksStats,
    DocumentsStats,
    EmbeddingStats,
    ErrorBody,
    GetStatsData,
)


def _stats() -> GetStatsData:
    return GetStatsData(
        knowledge_base="kb",
        collection="mcppaw_kb_ec4fc4861953",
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


def test_success_structure() -> None:
    outcome = success(_stats())
    assert outcome.is_error is False
    assert outcome.envelope["ok"] is True
    data = outcome.envelope["data"]
    assert isinstance(data, dict)
    assert data["knowledge_base"] == "kb"


def test_failure_structure() -> None:
    body = ErrorBody(
        code=ErrorCode.QDRANT_TIMEOUT,
        message="Qdrant 响应超时（3000 ms）。可重试。",
        retryable=True,
        details={"stage": "search", "timeout_ms": 3000},
    )
    outcome = failure(body)
    assert outcome.is_error is True
    assert outcome.envelope["ok"] is False
    error = outcome.envelope["error"]
    assert isinstance(error, dict)
    assert error["code"] == "QDRANT_TIMEOUT"
    assert error["retryable"] is True


def test_is_error_is_strictly_ok_false() -> None:
    assert success(_stats()).is_error == (
        success(_stats()).envelope["ok"] is False
    )
    body = ErrorBody(
        code=ErrorCode.INTERNAL_ERROR,
        message="内部错误（请求 ID：r）。请查看日志或联系维护者。",
        retryable=False,
        details={"request_id": "r"},
    )
    assert failure(body).is_error == (
        failure(body).envelope["ok"] is False
    )


def test_compact_json_keeps_chinese_and_is_compact() -> None:
    value: JSONValue = {"message": "中文", "ok": True}
    assert compact_json(value) == '{"message":"中文","ok":true}'


def test_compact_json_preserves_insertion_order() -> None:
    value: JSONValue = {"ok": True, "data": {"b": 1, "a": 2}}
    assert compact_json(value) == '{"ok":true,"data":{"b":1,"a":2}}'


def test_envelope_text_and_structured_share_one_dict() -> None:
    outcome = success(_stats())
    text = compact_json(outcome.envelope)
    assert json.loads(text) == outcome.envelope


def test_failure_details_is_object_even_when_empty() -> None:
    body = ErrorBody(
        code=ErrorCode.EMPTY_CONTENT,
        message="内容为空或仅包含空白字符，未写入。",
        retryable=False,
        details={},
    )
    outcome = failure(body)
    error = outcome.envelope["error"]
    assert isinstance(error, dict)
    assert error["details"] == {}
