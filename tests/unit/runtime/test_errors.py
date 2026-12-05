"""Unit tests for the public error vocabulary and constructors."""

from __future__ import annotations

import inspect
import string

import pytest

from mcppaw_qdrant.runtime.errors import (
    ALLOWED_DETAIL_KEYS,
    ERROR_SPECS,
    MCP_PROTOCOL_ERROR,
    RETRYABLE_BY_CODE,
    ChannelError,
    ChunkingError,
    CompatibilityError,
    ConcurrencyError,
    ConfigError,
    ConflictError,
    DataInconsistentError,
    DimensionMismatchError,
    DuplicateError,
    EmptyContentError,
    ErrorCode,
    FileTooLargeError,
    InternalError,
    InvalidArgumentError,
    InvalidCursorError,
    LogInitError,
    McpawError,
    ModelMismatchError,
    RequestTimeoutError,
    StdoutGuardViolation,
    StorageError,
    TransportError,
    UnsupportedEncodingError,
    UnsupportedFileTypeError,
    render_message,
)

PUBLIC_CODE_VALUES: frozenset[str] = frozenset(
    {
        "CONFIG_INVALID",
        "ORIGIN_REJECTED",
        "REQUEST_TOO_LARGE",
        "QDRANT_REQUEST_TOO_LARGE",
        "REQUEST_TIMEOUT",
        "BUSY",
        "INTERNAL_ERROR",
        "INVALID_ARGUMENT",
        "INVALID_CURSOR",
        "UNSUPPORTED_FILE_TYPE",
        "UNSUPPORTED_ENCODING",
        "EMPTY_CONTENT",
        "FILE_TOO_LARGE",
        "CHUNKING_FAILED",
        "CONFLICT",
        "DUPLICATE",
        "QDRANT_UNAVAILABLE",
        "QDRANT_AUTH_FAILED",
        "QDRANT_TLS_ERROR",
        "QDRANT_TIMEOUT",
        "QDRANT_ERROR",
        "COLLECTION_NOT_FOUND",
        "COLLECTION_INCOMPATIBLE",
        "MANIFEST_MISSING",
        "SCHEMA_MISMATCH",
        "DIMENSION_MISMATCH",
        "CHUNKER_MISMATCH",
        "DATA_INCONSISTENT",
        "MODEL_MISMATCH",
        "EMBEDDING_UNAVAILABLE",
        "EMBEDDING_TIMEOUT",
        "EMBEDDING_BAD_RESPONSE",
        "RERANK_UNAVAILABLE",
        "RERANK_TIMEOUT",
        "RERANK_BAD_RESPONSE",
        "CHANNEL_CIRCUIT_OPEN",
    }
)

# Frozen from: retryable plus the allowed details keys per code.
EXPECTED_SPECS: dict[ErrorCode, tuple[bool | None, frozenset[str]]] = {
    ErrorCode.CONFIG_INVALID: (False, frozenset({"field", "reason"})),
    ErrorCode.ORIGIN_REJECTED: (False, frozenset({"reason"})),
    ErrorCode.REQUEST_TOO_LARGE: (False, frozenset({"actual_bytes", "max_bytes"})),
    ErrorCode.QDRANT_REQUEST_TOO_LARGE: (False, frozenset({"actual_bytes", "max_bytes"})),
    ErrorCode.REQUEST_TIMEOUT: (True, frozenset({"stage", "timeout_ms"})),
    ErrorCode.BUSY: (True, frozenset({"scope", "retry_after_ms"})),
    ErrorCode.INTERNAL_ERROR: (False, frozenset({"request_id"})),
    ErrorCode.INVALID_ARGUMENT: (False, frozenset({"field", "reason"})),
    ErrorCode.INVALID_CURSOR: (False, frozenset({"reason", "expected_op"})),
    ErrorCode.UNSUPPORTED_FILE_TYPE: (False, frozenset({"extension", "allowed"})),
    ErrorCode.UNSUPPORTED_ENCODING: (False, frozenset({"byte_offset"})),
    ErrorCode.EMPTY_CONTENT: (False, frozenset()),
    ErrorCode.FILE_TOO_LARGE: (
        False,
        frozenset({"actual_bytes", "max_bytes", "limit_kind"}),
    ),
    ErrorCode.CHUNKING_FAILED: (False, frozenset({"reason"})),
    ErrorCode.CONFLICT: (True, frozenset({"document_id", "state"})),
    ErrorCode.DUPLICATE: (True, frozenset({"document_id"})),
    ErrorCode.QDRANT_UNAVAILABLE: (True, frozenset({"service", "http_status"})),
    ErrorCode.QDRANT_AUTH_FAILED: (False, frozenset({"http_status"})),
    ErrorCode.QDRANT_TLS_ERROR: (False, frozenset({"reason"})),
    ErrorCode.QDRANT_TIMEOUT: (True, frozenset({"stage", "timeout_ms"})),
    ErrorCode.QDRANT_ERROR: (
        None,
        frozenset({"stage", "http_status", "qdrant_status"}),
    ),
    ErrorCode.COLLECTION_NOT_FOUND: (False, frozenset({"collection"})),
    ErrorCode.COLLECTION_INCOMPATIBLE: (
        False,
        frozenset({"field", "expected", "actual"}),
    ),
    ErrorCode.MANIFEST_MISSING: (False, frozenset({"collection"})),
    ErrorCode.SCHEMA_MISMATCH: (False, frozenset({"field", "expected", "actual"})),
    ErrorCode.DIMENSION_MISMATCH: (False, frozenset({"expected", "actual", "source"})),
    ErrorCode.CHUNKER_MISMATCH: (False, frozenset({"expected_short", "actual_short"})),
    ErrorCode.DATA_INCONSISTENT: (False, frozenset({"document_id", "field"})),
    ErrorCode.MODEL_MISMATCH: (False, frozenset({"role", "expected", "actual"})),
    ErrorCode.EMBEDDING_UNAVAILABLE: (True, frozenset({"reason", "http_status"})),
    ErrorCode.EMBEDDING_TIMEOUT: (True, frozenset({"timeout_ms", "batch_index"})),
    ErrorCode.EMBEDDING_BAD_RESPONSE: (False, frozenset({"reason", "source"})),
    ErrorCode.RERANK_UNAVAILABLE: (True, frozenset({"reason", "http_status"})),
    ErrorCode.RERANK_TIMEOUT: (True, frozenset({"timeout_ms"})),
    ErrorCode.RERANK_BAD_RESPONSE: (False, frozenset({"reason"})),
    ErrorCode.CHANNEL_CIRCUIT_OPEN: (True, frozenset({"role", "retry_after_ms"})),
}

_LEAF_CLASSES: tuple[type[McpawError], ...] = (
    ConfigError,
    TransportError,
    InvalidArgumentError,
    InvalidCursorError,
    UnsupportedFileTypeError,
    UnsupportedEncodingError,
    EmptyContentError,
    FileTooLargeError,
    ChunkingError,
    ConflictError,
    DuplicateError,
    DataInconsistentError,
    StorageError,
    CompatibilityError,
    ChannelError,
    ModelMismatchError,
    DimensionMismatchError,
    ConcurrencyError,
    RequestTimeoutError,
    InternalError,
)

_POSITIONAL_PARAMS: dict[type[McpawError], int] = {
    ConfigError: 1,
    TransportError: 1,
    StorageError: 2,
    CompatibilityError: 2,
    ChannelError: 2,
}


def _leaf_instances() -> list[McpawError]:
    return [
        ConfigError("配置无效：instance.id。请修正配置后重启。", field="instance.id"),
        TransportError(
            "服务繁忙（并发上限），请稍后重试。",
            code=ErrorCode.BUSY,
            details={"scope": "session"},
        ),
        InvalidArgumentError(reason="长度不足", field="limit"),
        InvalidCursorError(reason="malformed", expected_op="read"),
        UnsupportedFileTypeError(extension=".pdf", allowed=[".md", ".markdown", ".txt"]),
        UnsupportedEncodingError(byte_offset=3),
        EmptyContentError(),
        FileTooLargeError(actual_bytes=10, max_bytes=5, limit_kind="configured"),
        ChunkingError(reason="no_chunks"),
        ConflictError(document_id="doc-1", state=None),
        DuplicateError(document_id="doc-1"),
        DataInconsistentError(document_id="doc-1", field="content_hash"),
        StorageError(
            ErrorCode.QDRANT_TIMEOUT,
            "Qdrant 响应超时（5000 ms）。可重试。",
            details={"stage": "search", "timeout_ms": 5000},
        ),
        CompatibilityError(
            ErrorCode.COLLECTION_NOT_FOUND,
            "collection 不存在：kb。",
            details={"collection": "kb"},
        ),
        ChannelError(
            ErrorCode.EMBEDDING_UNAVAILABLE,
            "Embedding 渠道不可用。",
            details={"reason": "unreachable"},
        ),
        ModelMismatchError(role="embedding", expected="a", actual="b"),
        DimensionMismatchError(expected=1024, actual=768, source="embedding_response"),
        ConcurrencyError(scope="tool", retry_after_ms=5),
        RequestTimeoutError(stage="total", timeout_ms=600_000),
        InternalError(request_id="req-1"),
    ]


def test_public_error_codes_exist() -> None:
    assert len(ErrorCode) == 36
    assert {code.value for code in ErrorCode} == set(PUBLIC_CODE_VALUES)


def test_error_specs_match_whitelist() -> None:
    assert set(ERROR_SPECS) == set(ErrorCode)
    assert set(ALLOWED_DETAIL_KEYS) == set(ErrorCode)
    assert set(RETRYABLE_BY_CODE) == set(ErrorCode)
    assert len(ERROR_SPECS) == len(ALLOWED_DETAIL_KEYS) == len(RETRYABLE_BY_CODE) == 36
    assert set(EXPECTED_SPECS) == set(ErrorCode)

    for code, (retryable, detail_keys) in EXPECTED_SPECS.items():
        spec = ERROR_SPECS[code]
        assert spec.code is code
        assert spec.retryable is retryable
        assert spec.detail_keys == detail_keys
        assert ALLOWED_DETAIL_KEYS[code] == spec.detail_keys
        assert RETRYABLE_BY_CODE[code] is retryable

        assert spec.template
        template_fields = {
            field_name
            for _, field_name, _, _ in string.Formatter().parse(spec.template)
            if field_name is not None
        }
        assert template_fields <= spec.detail_keys


def test_constructor_contract() -> None:
    for cls in _LEAF_CLASSES:
        parameters = list(inspect.signature(cls).parameters.values())
        allowed_positional = _POSITIONAL_PARAMS.get(cls, 0)
        positional = [
            parameter
            for parameter in parameters
            if parameter.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        assert len(positional) == allowed_positional
        for parameter in parameters[allowed_positional:]:
            assert parameter.kind is inspect.Parameter.KEYWORD_ONLY

    with pytest.raises(TypeError):
        InvalidArgumentError("bad")  # type: ignore[call-arg]

    for exc in _leaf_instances():
        assert set(exc.details) <= set(ALLOWED_DETAIL_KEYS[exc.code])
        if exc.code is not ErrorCode.QDRANT_ERROR:
            assert exc.retryable is RETRYABLE_BY_CODE[exc.code]

    assert EmptyContentError().details == {}
    conflict = ConflictError(document_id="doc-1")
    assert conflict.details == {"document_id": "doc-1", "state": None}

    with pytest.raises(ValueError):
        StorageError(ErrorCode.QDRANT_ERROR, "Qdrant 操作失败（阶段：search，HTTP 状态：None）。")
    assert StorageError(ErrorCode.QDRANT_ERROR, "x", retryable=False).retryable is False
    assert StorageError(ErrorCode.QDRANT_ERROR, "x", retryable=True).retryable is True


def test_message_is_final() -> None:
    argument = InvalidArgumentError(reason="长度不足", field="limit")
    final = "参数无效：长度不足。请修正后重试。"
    assert argument.message == final
    assert str(argument) == f"INVALID_ARGUMENT: {final}"

    config = ConfigError("自定义配置错误终稿。", field="instance.id", cause=ValueError("boom"))
    assert config.message == "自定义配置错误终稿。"
    assert str(config) == "CONFIG_INVALID: 自定义配置错误终稿。"
    assert config.details == {"field": "instance.id"}
    assert "cause" not in config.details
    assert "boom" not in config.message

    internal = InternalError(request_id="req-1")
    assert internal.message == "内部错误（请求 ID：req-1）。请查看日志或联系维护者。"
    assert "boom" not in internal.message

    with pytest.raises(TypeError):
        InvalidArgumentError(reason="bad", cause=ValueError("boom"))  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        InternalError(request_id="req-1", message=str(ValueError("boom")))  # type: ignore[call-arg]


def test_mcp_protocol_error_not_public() -> None:
    assert MCP_PROTOCOL_ERROR == "MCP_PROTOCOL_ERROR"
    assert MCP_PROTOCOL_ERROR not in {code.value for code in ErrorCode}
    assert MCP_PROTOCOL_ERROR not in {spec.code.value for spec in ERROR_SPECS.values()}
    assert all(code.value != MCP_PROTOCOL_ERROR for code in ALLOWED_DETAIL_KEYS)
    with pytest.raises(ValueError):
        ErrorCode(MCP_PROTOCOL_ERROR)

    assert issubclass(LogInitError, RuntimeError)
    assert issubclass(StdoutGuardViolation, RuntimeError)
    assert LogInitError.code == "LOG_INIT_FAILED"
    assert StdoutGuardViolation.code == "STDOUT_GUARD_VIOLATION"
    assert LogInitError.code not in {code.value for code in ErrorCode}
    assert StdoutGuardViolation.code not in {code.value for code in ErrorCode}


def test_exception_constructors_render_message() -> None:
    assert InvalidArgumentError(reason="bad").message == "参数无效：bad。请修正后重试。"
    assert (
        InvalidCursorError(reason="malformed").message
        == "分页游标无效（malformed）。请从第一页重新调用。"
    )
    assert (
        UnsupportedFileTypeError(extension=".pdf", allowed=[".md"]).message
        == "不支持的文件类型：.pdf。仅支持 .md、.markdown、.txt。"
    )
    assert (
        UnsupportedEncodingError(byte_offset=2).message
        == "文件不是有效的 UTF-8 文本。请另存为 UTF-8 后重试。"
    )
    assert EmptyContentError().message == "内容为空或仅包含空白字符，未写入。"
    assert (
        FileTooLargeError(actual_bytes=10, max_bytes=5, limit_kind="hard").message
        == "文档过大：10 B，超过hard上限 5 B。"
    )
    assert ChunkingError(reason="no_chunks").message == "切片失败：no_chunks。文档未写入。"
    assert (
        ConflictError(document_id="doc-1", state="processing").message
        == "文档 doc-1 正在处理中（processing），请稍后重试。"
    )
    assert (
        DuplicateError(document_id="doc-1").message
        == "检测到相同内容，但暂时无法读取既有文档（doc-1）。请稍后重试。"
    )
    assert (
        DataInconsistentError(document_id="doc-1", field="content").message
        == "文档数据不完整（content 缺失），无法完成读取。请删除后重新上传。"
    )
    assert (
        ModelMismatchError(role="embedding", expected="a", actual="b").message
        == "模型不一致：配置 a，渠道返回 b。已拒绝本次操作。"
    )
    assert (
        DimensionMismatchError(expected=1024, actual=768, source="embedding_response").message
        == "向量维度不匹配（期望 1024，实际 768）。请检查 embedding.dim 与 collection。"
    )
    assert ConcurrencyError().message == "服务繁忙（并发上限），请稍后重试。"
    assert (
        RequestTimeoutError(stage="tool", timeout_ms=1000).message
        == "请求超时（1000 ms）。可重试；大文档请减小页大小或分批操作。"
    )
    assert (
        InternalError(request_id="r1").message
        == "内部错误（请求 ID：r1）。请查看日志或联系维护者。"
    )

    transport = TransportError(
        render_message(ErrorCode.ORIGIN_REJECTED),
        code=ErrorCode.ORIGIN_REJECTED,
        details={"reason": "origin_null"},
    )
    assert transport.code is ErrorCode.ORIGIN_REJECTED
    assert transport.message == "请求来源被拒绝：仅允许本机回环地址访问。"

    storage = StorageError(
        ErrorCode.QDRANT_UNAVAILABLE,
        render_message(ErrorCode.QDRANT_UNAVAILABLE),
        details={"service": "qdrant"},
    )
    assert storage.code is ErrorCode.QDRANT_UNAVAILABLE
    assert storage.details == {"service": "qdrant"}

    compatibility = CompatibilityError(
        ErrorCode.MANIFEST_MISSING,
        render_message(ErrorCode.MANIFEST_MISSING),
        details={"collection": "kb"},
    )
    assert compatibility.code is ErrorCode.MANIFEST_MISSING
    assert compatibility.retryable is False

    channel = ChannelError(
        ErrorCode.EMBEDDING_TIMEOUT,
        render_message(ErrorCode.EMBEDDING_TIMEOUT, timeout_ms=5000),
        details={"timeout_ms": 5000, "batch_index": 0},
    )
    assert channel.code is ErrorCode.EMBEDDING_TIMEOUT
    assert channel.retryable is True


def test_request_timeout_stage_and_budget() -> None:
    tool = RequestTimeoutError(stage="tool", timeout_ms=600_000)
    assert tool.code is ErrorCode.REQUEST_TIMEOUT
    assert tool.retryable is True
    assert tool.details == {"stage": "tool", "timeout_ms": 600_000}

    total = RequestTimeoutError(stage="total", timeout_ms=600_000)
    assert total.details == {"stage": "total", "timeout_ms": 600_000}
    assert total.message == "请求超时（600000 ms）。可重试；大文档请减小页大小或分批操作。"

    storage = StorageError(
        ErrorCode.QDRANT_TIMEOUT,
        render_message(ErrorCode.QDRANT_TIMEOUT, timeout_ms=5000),
        details={"stage": "upsert", "timeout_ms": 5000},
    )
    assert storage.details == {"stage": "upsert", "timeout_ms": 5000}
    assert storage.message == "Qdrant 响应超时（5000 ms）。可重试。"
