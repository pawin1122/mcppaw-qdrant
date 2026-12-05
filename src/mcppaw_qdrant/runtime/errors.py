"""Public error codes and the exception hierarchy.

The 36 public codes, their Chinese message templates, retryability, and allowed
``details`` keys are frozen by the public error contract. This module is the
single definition point for that contract; other layers import from here
instead of declaring codes or templates.

``MCP_PROTOCOL_ERROR`` is an internal diagnostic value only: it is not an
``ErrorCode`` member, not an ``ERROR_SPECS`` key, and never enters an envelope.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum
from types import MappingProxyType
from typing import ClassVar, Final, Literal

from pydantic import BaseModel, ConfigDict

from mcppaw_qdrant.domain.fingerprints import JSONValue


class ErrorCode(StrEnum):
    CONFIG_INVALID = "CONFIG_INVALID"
    ORIGIN_REJECTED = "ORIGIN_REJECTED"
    REQUEST_TOO_LARGE = "REQUEST_TOO_LARGE"
    QDRANT_REQUEST_TOO_LARGE = "QDRANT_REQUEST_TOO_LARGE"
    REQUEST_TIMEOUT = "REQUEST_TIMEOUT"
    BUSY = "BUSY"
    INTERNAL_ERROR = "INTERNAL_ERROR"
    INVALID_ARGUMENT = "INVALID_ARGUMENT"
    INVALID_CURSOR = "INVALID_CURSOR"
    UNSUPPORTED_FILE_TYPE = "UNSUPPORTED_FILE_TYPE"
    UNSUPPORTED_ENCODING = "UNSUPPORTED_ENCODING"
    EMPTY_CONTENT = "EMPTY_CONTENT"
    FILE_TOO_LARGE = "FILE_TOO_LARGE"
    CHUNKING_FAILED = "CHUNKING_FAILED"
    CONFLICT = "CONFLICT"
    DUPLICATE = "DUPLICATE"
    QDRANT_UNAVAILABLE = "QDRANT_UNAVAILABLE"
    QDRANT_AUTH_FAILED = "QDRANT_AUTH_FAILED"
    QDRANT_TLS_ERROR = "QDRANT_TLS_ERROR"
    QDRANT_TIMEOUT = "QDRANT_TIMEOUT"
    QDRANT_ERROR = "QDRANT_ERROR"
    COLLECTION_NOT_FOUND = "COLLECTION_NOT_FOUND"
    COLLECTION_INCOMPATIBLE = "COLLECTION_INCOMPATIBLE"
    MANIFEST_MISSING = "MANIFEST_MISSING"
    SCHEMA_MISMATCH = "SCHEMA_MISMATCH"
    DIMENSION_MISMATCH = "DIMENSION_MISMATCH"
    CHUNKER_MISMATCH = "CHUNKER_MISMATCH"
    DATA_INCONSISTENT = "DATA_INCONSISTENT"
    MODEL_MISMATCH = "MODEL_MISMATCH"
    EMBEDDING_UNAVAILABLE = "EMBEDDING_UNAVAILABLE"
    EMBEDDING_TIMEOUT = "EMBEDDING_TIMEOUT"
    EMBEDDING_BAD_RESPONSE = "EMBEDDING_BAD_RESPONSE"
    RERANK_UNAVAILABLE = "RERANK_UNAVAILABLE"
    RERANK_TIMEOUT = "RERANK_TIMEOUT"
    RERANK_BAD_RESPONSE = "RERANK_BAD_RESPONSE"
    CHANNEL_CIRCUIT_OPEN = "CHANNEL_CIRCUIT_OPEN"


class ErrorSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    code: ErrorCode
    template: str
    retryable: bool | None
    detail_keys: frozenset[str]


ERROR_SPECS: Mapping[ErrorCode, ErrorSpec] = MappingProxyType(
    {
        ErrorCode.CONFIG_INVALID: ErrorSpec(
            code=ErrorCode.CONFIG_INVALID,
            template="配置无效：{field}。请修正配置后重启。",
            retryable=False,
            detail_keys=frozenset({"field", "reason"}),
        ),
        ErrorCode.ORIGIN_REJECTED: ErrorSpec(
            code=ErrorCode.ORIGIN_REJECTED,
            template="请求来源被拒绝：仅允许本机回环地址访问。",
            retryable=False,
            detail_keys=frozenset({"reason"}),
        ),
        ErrorCode.REQUEST_TOO_LARGE: ErrorSpec(
            code=ErrorCode.REQUEST_TOO_LARGE,
            template="请求体过大（{actual_bytes} B，上限 {max_bytes} B）。",
            retryable=False,
            detail_keys=frozenset({"actual_bytes", "max_bytes"}),
        ),
        ErrorCode.QDRANT_REQUEST_TOO_LARGE: ErrorSpec(
            code=ErrorCode.QDRANT_REQUEST_TOO_LARGE,
            template=("请求体超过 Qdrant 允许的大小。请减小文档或联系管理员调高 Qdrant 限制。"),
            retryable=False,
            detail_keys=frozenset({"actual_bytes", "max_bytes"}),
        ),
        ErrorCode.REQUEST_TIMEOUT: ErrorSpec(
            code=ErrorCode.REQUEST_TIMEOUT,
            template=("请求超时（{timeout_ms} ms）。可重试；大文档请减小页大小或分批操作。"),
            retryable=True,
            detail_keys=frozenset({"stage", "timeout_ms"}),
        ),
        ErrorCode.BUSY: ErrorSpec(
            code=ErrorCode.BUSY,
            template="服务繁忙（并发上限），请稍后重试。",
            retryable=True,
            detail_keys=frozenset({"scope", "retry_after_ms"}),
        ),
        ErrorCode.INTERNAL_ERROR: ErrorSpec(
            code=ErrorCode.INTERNAL_ERROR,
            template="内部错误（请求 ID：{request_id}）。请查看日志或联系维护者。",
            retryable=False,
            detail_keys=frozenset({"request_id"}),
        ),
        ErrorCode.INVALID_ARGUMENT: ErrorSpec(
            code=ErrorCode.INVALID_ARGUMENT,
            template="参数无效：{reason}。请修正后重试。",
            retryable=False,
            detail_keys=frozenset({"field", "reason"}),
        ),
        ErrorCode.INVALID_CURSOR: ErrorSpec(
            code=ErrorCode.INVALID_CURSOR,
            template="分页游标无效（{reason}）。请从第一页重新调用。",
            retryable=False,
            detail_keys=frozenset({"reason", "expected_op"}),
        ),
        ErrorCode.UNSUPPORTED_FILE_TYPE: ErrorSpec(
            code=ErrorCode.UNSUPPORTED_FILE_TYPE,
            template="不支持的文件类型：{extension}。仅支持 .md、.markdown、.txt。",
            retryable=False,
            detail_keys=frozenset({"extension", "allowed"}),
        ),
        ErrorCode.UNSUPPORTED_ENCODING: ErrorSpec(
            code=ErrorCode.UNSUPPORTED_ENCODING,
            template="文件不是有效的 UTF-8 文本。请另存为 UTF-8 后重试。",
            retryable=False,
            detail_keys=frozenset({"byte_offset"}),
        ),
        ErrorCode.EMPTY_CONTENT: ErrorSpec(
            code=ErrorCode.EMPTY_CONTENT,
            template="内容为空或仅包含空白字符，未写入。",
            retryable=False,
            detail_keys=frozenset(),
        ),
        ErrorCode.FILE_TOO_LARGE: ErrorSpec(
            code=ErrorCode.FILE_TOO_LARGE,
            template="文档过大：{actual_bytes} B，超过{limit_kind}上限 {max_bytes} B。",
            retryable=False,
            detail_keys=frozenset({"actual_bytes", "max_bytes", "limit_kind"}),
        ),
        ErrorCode.CHUNKING_FAILED: ErrorSpec(
            code=ErrorCode.CHUNKING_FAILED,
            template="切片失败：{reason}。文档未写入。",
            retryable=False,
            detail_keys=frozenset({"reason"}),
        ),
        ErrorCode.CONFLICT: ErrorSpec(
            code=ErrorCode.CONFLICT,
            template="文档 {document_id} 正在处理中（{state}），请稍后重试。",
            retryable=True,
            detail_keys=frozenset({"document_id", "state"}),
        ),
        ErrorCode.DUPLICATE: ErrorSpec(
            code=ErrorCode.DUPLICATE,
            template="检测到相同内容，但暂时无法读取既有文档（{document_id}）。请稍后重试。",
            retryable=True,
            detail_keys=frozenset({"document_id"}),
        ),
        ErrorCode.QDRANT_UNAVAILABLE: ErrorSpec(
            code=ErrorCode.QDRANT_UNAVAILABLE,
            template="无法连接 Qdrant。请检查 qdrant.url、网络或 Qdrant 服务状态。",
            retryable=True,
            detail_keys=frozenset({"service", "http_status"}),
        ),
        ErrorCode.QDRANT_AUTH_FAILED: ErrorSpec(
            code=ErrorCode.QDRANT_AUTH_FAILED,
            template="Qdrant 认证失败。请检查 qdrant.api_key 配置。",
            retryable=False,
            detail_keys=frozenset({"http_status"}),
        ),
        ErrorCode.QDRANT_TLS_ERROR: ErrorSpec(
            code=ErrorCode.QDRANT_TLS_ERROR,
            template="Qdrant TLS 校验失败，请检查 qdrant.url/证书配置。",
            retryable=False,
            detail_keys=frozenset({"reason"}),
        ),
        ErrorCode.QDRANT_TIMEOUT: ErrorSpec(
            code=ErrorCode.QDRANT_TIMEOUT,
            template="Qdrant 响应超时（{timeout_ms} ms）。可重试。",
            retryable=True,
            detail_keys=frozenset({"stage", "timeout_ms"}),
        ),
        ErrorCode.QDRANT_ERROR: ErrorSpec(
            code=ErrorCode.QDRANT_ERROR,
            template="Qdrant 操作失败（阶段：{stage}，HTTP 状态：{http_status}）。",
            retryable=None,
            detail_keys=frozenset({"stage", "http_status", "qdrant_status"}),
        ),
        ErrorCode.COLLECTION_NOT_FOUND: ErrorSpec(
            code=ErrorCode.COLLECTION_NOT_FOUND,
            template=(
                "collection 不存在：{collection}。"
                "请检查 knowledge_base.name/qdrant.collection 或开启 qdrant.auto_create。"
            ),
            retryable=False,
            detail_keys=frozenset({"collection"}),
        ),
        ErrorCode.COLLECTION_INCOMPATIBLE: ErrorSpec(
            code=ErrorCode.COLLECTION_INCOMPATIBLE,
            template=(
                "collection 与当前配置不兼容（{field}）。请使用兼容配置或迁移到新 collection。"
            ),
            retryable=False,
            detail_keys=frozenset({"field", "expected", "actual"}),
        ),
        ErrorCode.MANIFEST_MISSING: ErrorSpec(
            code=ErrorCode.MANIFEST_MISSING,
            template="collection 缺少 manifest，可能由其他工具创建。请改用新知识库或显式迁移。",
            retryable=False,
            detail_keys=frozenset({"collection"}),
        ),
        ErrorCode.SCHEMA_MISMATCH: ErrorSpec(
            code=ErrorCode.SCHEMA_MISMATCH,
            template=(
                "数据 schema 版本不兼容（{field}：期望 {expected}，实际 {actual}）。"
                "请升级程序或迁移。"
            ),
            retryable=False,
            detail_keys=frozenset({"field", "expected", "actual"}),
        ),
        ErrorCode.DIMENSION_MISMATCH: ErrorSpec(
            code=ErrorCode.DIMENSION_MISMATCH,
            template=(
                "向量维度不匹配（期望 {expected}，实际 {actual}）。"
                "请检查 embedding.dim 与 collection。"
            ),
            retryable=False,
            detail_keys=frozenset({"expected", "actual", "source"}),
        ),
        ErrorCode.CHUNKER_MISMATCH: ErrorSpec(
            code=ErrorCode.CHUNKER_MISMATCH,
            template=(
                "切片配置与 collection 不一致（chunker 指纹不同）。"
                "写入被拒绝；请对齐 chunk.* 配置。"
            ),
            retryable=False,
            detail_keys=frozenset({"expected_short", "actual_short"}),
        ),
        ErrorCode.DATA_INCONSISTENT: ErrorSpec(
            code=ErrorCode.DATA_INCONSISTENT,
            template="文档数据不完整（{field} 缺失），无法完成读取。请删除后重新上传。",
            retryable=False,
            detail_keys=frozenset({"document_id", "field"}),
        ),
        ErrorCode.MODEL_MISMATCH: ErrorSpec(
            code=ErrorCode.MODEL_MISMATCH,
            template="模型不一致：配置 {expected}，渠道返回 {actual}。已拒绝本次操作。",
            retryable=False,
            detail_keys=frozenset({"role", "expected", "actual"}),
        ),
        ErrorCode.EMBEDDING_UNAVAILABLE: ErrorSpec(
            code=ErrorCode.EMBEDDING_UNAVAILABLE,
            template="Embedding 渠道不可用。请检查 embedding 渠道配置与网络。",
            retryable=True,
            detail_keys=frozenset({"reason", "http_status"}),
        ),
        ErrorCode.EMBEDDING_TIMEOUT: ErrorSpec(
            code=ErrorCode.EMBEDDING_TIMEOUT,
            template="Embedding 渠道超时（{timeout_ms} ms）。可重试。",
            retryable=True,
            detail_keys=frozenset({"timeout_ms", "batch_index"}),
        ),
        ErrorCode.EMBEDDING_BAD_RESPONSE: ErrorSpec(
            code=ErrorCode.EMBEDDING_BAD_RESPONSE,
            template="Embedding 渠道返回格式错误：{reason}。",
            retryable=False,
            detail_keys=frozenset({"reason", "source"}),
        ),
        ErrorCode.RERANK_UNAVAILABLE: ErrorSpec(
            code=ErrorCode.RERANK_UNAVAILABLE,
            template="Rerank 渠道不可用。请检查 rerank 渠道配置与网络。",
            retryable=True,
            detail_keys=frozenset({"reason", "http_status"}),
        ),
        ErrorCode.RERANK_TIMEOUT: ErrorSpec(
            code=ErrorCode.RERANK_TIMEOUT,
            template="Rerank 渠道超时（{timeout_ms} ms）。可重试。",
            retryable=True,
            detail_keys=frozenset({"timeout_ms"}),
        ),
        ErrorCode.RERANK_BAD_RESPONSE: ErrorSpec(
            code=ErrorCode.RERANK_BAD_RESPONSE,
            template="Rerank 渠道返回格式错误：{reason}。",
            retryable=False,
            detail_keys=frozenset({"reason"}),
        ),
        ErrorCode.CHANNEL_CIRCUIT_OPEN: ErrorSpec(
            code=ErrorCode.CHANNEL_CIRCUIT_OPEN,
            template=("渠道 {role} 熔断中，约 {retry_after_ms} ms 后可重试；本次未发送请求。"),
            retryable=True,
            detail_keys=frozenset({"role", "retry_after_ms"}),
        ),
    }
)

ALLOWED_DETAIL_KEYS: Mapping[ErrorCode, frozenset[str]] = MappingProxyType(
    {code: spec.detail_keys for code, spec in ERROR_SPECS.items()}
)

RETRYABLE_BY_CODE: Mapping[ErrorCode, bool | None] = MappingProxyType(
    {code: spec.retryable for code, spec in ERROR_SPECS.items()}
)

MCP_PROTOCOL_ERROR: Final[str] = "MCP_PROTOCOL_ERROR"


def render_message(code: ErrorCode, **params: object) -> str:
    """Render the final Chinese message for *code* with *params*."""

    return ERROR_SPECS[code].template.format(**params)


def _omit_none(**values: JSONValue) -> dict[str, JSONValue]:
    """Build a details mapping, dropping optional ``None`` entries."""

    return {key: value for key, value in values.items() if value is not None}


class McpawError(Exception):
    """Base class for every public error raised across module boundaries."""

    default_code: ClassVar[ErrorCode | None] = None

    code: ErrorCode
    message: str
    retryable: bool
    details: dict[str, JSONValue]
    cause: Exception | None

    def __init__(
        self,
        message: str,
        *,
        code: ErrorCode | None = None,
        retryable: bool | None = None,
        details: Mapping[str, JSONValue] | None = None,
        cause: Exception | None = None,
    ) -> None:
        resolved_code = self.default_code if code is None else code
        if resolved_code is None:
            raise ValueError("McpawError requires a code or a default_code")
        if retryable is None:
            looked_up = RETRYABLE_BY_CODE[resolved_code]
            if looked_up is None:
                raise ValueError(f"retryable default is not defined for {resolved_code}")
            retryable = looked_up
        self.code = resolved_code
        self.message = message
        self.retryable = retryable
        self.details = dict(details) if details is not None else {}
        self.cause = cause
        super().__init__(message)

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"


class ConfigError(McpawError):
    """Configuration loading, validation, or command failure (exit 2)."""

    default_code = ErrorCode.CONFIG_INVALID

    def __init__(
        self,
        message: str,
        *,
        field: str | None = None,
        reason: str | None = None,
        cause: Exception | None = None,
    ) -> None:
        details: dict[str, JSONValue] = {}
        if field is not None:
            details["field"] = field
        if reason is not None:
            details["reason"] = reason
        super().__init__(
            message,
            retryable=False,
            details=details,
            cause=cause,
        )


class TransportError(McpawError):
    """Transport-layer response error (403/413/429; never an envelope)."""

    def __init__(
        self,
        message: str,
        *,
        code: ErrorCode,
        details: Mapping[str, JSONValue] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


class InvalidArgumentError(McpawError):
    """Invalid argument type, range, cross-field, or semantic value."""

    default_code = ErrorCode.INVALID_ARGUMENT

    def __init__(self, *, reason: str, field: str | None = None) -> None:
        super().__init__(
            render_message(ErrorCode.INVALID_ARGUMENT, reason=reason),
            details=_omit_none(reason=reason, field=field),
        )


class InvalidCursorError(McpawError):
    """Pagination cursor is malformed or no longer applicable."""

    default_code = ErrorCode.INVALID_CURSOR

    def __init__(self, *, reason: str, expected_op: str | None = None) -> None:
        super().__init__(
            render_message(ErrorCode.INVALID_CURSOR, reason=reason),
            details=_omit_none(reason=reason, expected_op=expected_op),
        )


class UnsupportedFileTypeError(McpawError):
    """File extension or content type is not supported."""

    default_code = ErrorCode.UNSUPPORTED_FILE_TYPE

    def __init__(self, *, extension: str, allowed: Sequence[str]) -> None:
        allowed_values: list[JSONValue] = [item for item in allowed]
        super().__init__(
            render_message(ErrorCode.UNSUPPORTED_FILE_TYPE, extension=extension),
            details={"extension": extension, "allowed": allowed_values},
        )


class UnsupportedEncodingError(McpawError):
    """Content is not valid UTF-8 text."""

    default_code = ErrorCode.UNSUPPORTED_ENCODING

    def __init__(self, *, byte_offset: int | None = None) -> None:
        super().__init__(
            render_message(ErrorCode.UNSUPPORTED_ENCODING),
            details=_omit_none(byte_offset=byte_offset),
        )


class EmptyContentError(McpawError):
    """Content is empty or whitespace only."""

    default_code = ErrorCode.EMPTY_CONTENT

    def __init__(self) -> None:
        super().__init__(
            render_message(ErrorCode.EMPTY_CONTENT),
            details={},
        )


class FileTooLargeError(McpawError):
    """Submitted content exceeds a configured, hard, or serialized limit."""

    default_code = ErrorCode.FILE_TOO_LARGE

    def __init__(
        self,
        *,
        actual_bytes: int,
        max_bytes: int,
        limit_kind: Literal["configured", "hard", "serialized"],
    ) -> None:
        super().__init__(
            render_message(
                ErrorCode.FILE_TOO_LARGE,
                actual_bytes=actual_bytes,
                max_bytes=max_bytes,
                limit_kind=limit_kind,
            ),
            details={
                "actual_bytes": actual_bytes,
                "max_bytes": max_bytes,
                "limit_kind": limit_kind,
            },
        )


class ChunkingError(McpawError):
    """Chunking algorithm or configuration cannot produce chunks."""

    default_code = ErrorCode.CHUNKING_FAILED

    def __init__(self, *, reason: str) -> None:
        super().__init__(
            render_message(ErrorCode.CHUNKING_FAILED, reason=reason),
            details={"reason": reason},
        )


class ConflictError(McpawError):
    """A deduplicated document is processing/deleting (or its parent is gone)."""

    default_code = ErrorCode.CONFLICT

    def __init__(
        self,
        *,
        document_id: str,
        state: Literal["processing", "deleting"] | None = None,
    ) -> None:
        super().__init__(
            render_message(ErrorCode.CONFLICT, document_id=document_id, state=state),
            details={"document_id": document_id, "state": state},
        )


class DuplicateError(McpawError):
    """Deduplication hit but the existing document cannot be returned."""

    default_code = ErrorCode.DUPLICATE

    def __init__(self, *, document_id: str) -> None:
        super().__init__(
            render_message(ErrorCode.DUPLICATE, document_id=document_id),
            details={"document_id": document_id},
        )


class DataInconsistentError(McpawError):
    """A ready document is missing data required for reading."""

    default_code = ErrorCode.DATA_INCONSISTENT

    def __init__(self, *, document_id: str, field: str) -> None:
        super().__init__(
            render_message(ErrorCode.DATA_INCONSISTENT, field=field),
            details={"document_id": document_id, "field": field},
        )


class StorageError(McpawError):
    """Qdrant storage failure (code-first; 6 public codes)."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        retryable: bool | None = None,
        details: Mapping[str, JSONValue] | None = None,
        cause: Exception | None = None,
    ) -> None:
        super().__init__(
            message,
            code=code,
            retryable=retryable,
            details=details,
            cause=cause,
        )


class CompatibilityError(McpawError):
    """Collection, manifest, schema, chunker, or dimension incompatibility."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        details: Mapping[str, JSONValue] | None = None,
        cause: Exception | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details, cause=cause)


class ChannelError(McpawError):
    """Embedding or rerank channel failure (code-first; 7 public codes)."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        retryable: bool | None = None,
        details: Mapping[str, JSONValue] | None = None,
        cause: Exception | None = None,
    ) -> None:
        super().__init__(
            message,
            code=code,
            retryable=retryable,
            details=details,
            cause=cause,
        )


class ModelMismatchError(McpawError):
    """The channel-reported model does not match the configured model."""

    default_code = ErrorCode.MODEL_MISMATCH

    def __init__(
        self,
        *,
        role: Literal["embedding", "rerank"],
        expected: str,
        actual: str,
    ) -> None:
        super().__init__(
            render_message(
                ErrorCode.MODEL_MISMATCH,
                expected=expected,
                actual=actual,
            ),
            details={"role": role, "expected": expected, "actual": actual},
        )


class DimensionMismatchError(McpawError):
    """Embedding response or collection dimension differs from configuration."""

    default_code = ErrorCode.DIMENSION_MISMATCH

    def __init__(
        self,
        *,
        expected: int,
        actual: int,
        source: Literal["embedding_response", "collection"],
    ) -> None:
        super().__init__(
            render_message(
                ErrorCode.DIMENSION_MISMATCH,
                expected=expected,
                actual=actual,
            ),
            details={"expected": expected, "actual": actual, "source": source},
        )


class ConcurrencyError(McpawError):
    """Tool or session concurrency gate timed out (public code BUSY)."""

    default_code = ErrorCode.BUSY

    def __init__(
        self,
        *,
        scope: Literal["tool", "session"] = "tool",
        retry_after_ms: int | None = None,
    ) -> None:
        super().__init__(
            render_message(ErrorCode.BUSY),
            details=_omit_none(scope=scope, retry_after_ms=retry_after_ms),
        )


class RequestTimeoutError(McpawError):
    """A tool call or total request exceeded its budget."""

    default_code = ErrorCode.REQUEST_TIMEOUT

    def __init__(self, *, stage: Literal["tool", "total"], timeout_ms: int) -> None:
        super().__init__(
            render_message(ErrorCode.REQUEST_TIMEOUT, timeout_ms=timeout_ms),
            details={"stage": stage, "timeout_ms": timeout_ms},
        )


class InternalError(McpawError):
    """Unexpected exception converted to a client-safe final message."""

    default_code = ErrorCode.INTERNAL_ERROR

    def __init__(self, *, request_id: str) -> None:
        super().__init__(
            render_message(ErrorCode.INTERNAL_ERROR, request_id=request_id),
            details={"request_id": request_id},
        )


class LogInitError(RuntimeError):
    """Logging initialization failed (internal code; process exit 4)."""

    code: ClassVar[str] = "LOG_INIT_FAILED"


class StdoutGuardViolation(RuntimeError):
    """A write to stdout was detected in stdio mode (internal code; exit 5)."""

    code: ClassVar[str] = "STDOUT_GUARD_VIOLATION"
