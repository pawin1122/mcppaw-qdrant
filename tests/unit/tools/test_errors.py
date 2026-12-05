"""Error mapping tests (step 2)."""

from __future__ import annotations

import logging

import pytest
from pydantic import ValidationError

from mcppaw_qdrant.runtime.errors import (
    ALLOWED_DETAIL_KEYS,
    ConflictError,
    EmptyContentError,
    ErrorCode,
    InternalError,
    InvalidArgumentError,
    StorageError,
    UnsupportedFileTypeError,
)
from mcppaw_qdrant.runtime.redact import Redactor
from mcppaw_qdrant.tools.errors import _validation_to_error, map_error
from mcppaw_qdrant.tools.schemas import UploadDocumentInput


def test_allowed_detail_keys_covers_all_public_codes() -> None:
    assert set(ALLOWED_DETAIL_KEYS) == set(ErrorCode)
    assert len(ALLOWED_DETAIL_KEYS) == 36


def test_map_error_filters_unknown_detail_keys() -> None:
    exc = StorageError(
        ErrorCode.QDRANT_TIMEOUT,
        "Qdrant 响应超时（3000 ms）。可重试。",
        details={"stage": "search", "timeout_ms": 3000, "content": "secret"},
    )
    body = map_error(exc, redactor=Redactor(), max_detail_chars=300)
    assert body.details == {"stage": "search", "timeout_ms": 3000}


def test_map_error_preserves_zero_and_false() -> None:
    exc = StorageError(
        ErrorCode.QDRANT_ERROR,
        "Qdrant 操作失败（阶段：search，HTTP 状态：0）。",
        retryable=True,
        details={"stage": "search", "http_status": 0, "qdrant_status": False},
    )
    body = map_error(exc, redactor=Redactor(), max_detail_chars=300)
    assert body.details["http_status"] == 0
    assert body.details["qdrant_status"] is False


def test_map_error_truncates_and_redacts_strings() -> None:
    redactor = Redactor()
    redactor.register_secret("supersecret")
    exc = InvalidArgumentError(reason="supersecret-supersecret", field="filename")
    body = map_error(exc, redactor=redactor, max_detail_chars=8)
    reason = body.details["reason"]
    assert isinstance(reason, str)
    assert "supersecret" not in reason
    assert reason.endswith("…")
    assert "supersecret" not in body.message


def test_internal_error_keeps_request_id() -> None:
    exc = InternalError(request_id="req-123")
    body = map_error(exc, redactor=Redactor(), max_detail_chars=300)
    assert body.code is ErrorCode.INTERNAL_ERROR
    assert body.details == {"request_id": "req-123"}
    assert body.retryable is False


def test_conflict_state_null_is_preserved() -> None:
    exc = ConflictError(document_id="00000000-0000-4000-8000-000000000000", state=None)
    body = map_error(exc, redactor=Redactor(), max_detail_chars=300)
    assert "state" in body.details
    assert body.details["state"] is None


def test_empty_content_details_are_empty_object() -> None:
    exc = EmptyContentError()
    exc.details["unexpected"] = "value"
    body = map_error(exc, redactor=Redactor(), max_detail_chars=300)
    assert body.details == {}


def test_flat_detail_array_is_kept() -> None:
    exc = UnsupportedFileTypeError(extension=".pdf", allowed=[".md", ".txt"])
    body = map_error(exc, redactor=Redactor(), max_detail_chars=300)
    assert body.details["allowed"] == [".md", ".txt"]


def test_detail_array_over_limit_is_dropped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    exc = UnsupportedFileTypeError(
        extension=".pdf",
        allowed=[f".ext{index}" for index in range(1000)],
    )
    with caplog.at_level(logging.WARNING, logger="mcppaw_qdrant.tools.errors"):
        body = map_error(exc, redactor=Redactor(), max_detail_chars=300)
    assert "allowed" not in body.details
    assert "error detail dropped" in caplog.text


def test_nested_detail_array_is_dropped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    exc = UnsupportedFileTypeError(extension=".pdf", allowed=[".md"])
    exc.details["allowed"] = [["nested"]]
    with caplog.at_level(logging.WARNING, logger="mcppaw_qdrant.tools.errors"):
        body = map_error(exc, redactor=Redactor(), max_detail_chars=300)
    assert "allowed" not in body.details
    assert "error detail dropped" in caplog.text


def test_map_error_does_not_rewrite_message() -> None:
    exc = InvalidArgumentError(reason="长度不足", field="filename")
    body = map_error(exc, redactor=Redactor(), max_detail_chars=300)
    assert body.message == exc.message


def test_validation_to_error_maps_first_field() -> None:
    with pytest.raises(ValidationError) as caught:
        UploadDocumentInput.model_validate({"filename": "", "content": "x"})
    error = _validation_to_error(caught.value)
    assert error.code is ErrorCode.INVALID_ARGUMENT
    assert error.details == {"reason": "长度不足", "field": "filename"}
    assert error.message == "参数无效：长度不足。请修正后重试。"


def test_validation_to_error_maps_extra_forbidden() -> None:
    with pytest.raises(ValidationError) as caught:
        UploadDocumentInput.model_validate(
            {"filename": "a.md", "content": "x", "extra": 1}
        )
    error = _validation_to_error(caught.value)
    assert error.details["reason"] == "不支持的字段"
    assert error.details["field"] == "extra"
