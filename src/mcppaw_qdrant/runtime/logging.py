"""Structured logging, request context, and log initialization.

``configure_logging`` is the only place that installs handlers; every business
logger must propagate through it so that redaction and JSONL formatting apply
uniformly. The stdio+stdout rejection happens before any file is created.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import os
import sys
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from io import TextIOWrapper
from pathlib import Path
from typing import Final, cast

from mcppaw_qdrant.config.models import (
    AppConfig,
    LogDestination,
    TransportMode,
    default_log_path,
)
from mcppaw_qdrant.runtime.clock import Clock, SystemClock
from mcppaw_qdrant.runtime.errors import ConfigError, LogInitError
from mcppaw_qdrant.runtime.redact import Redactor

_LOGGER_NAMESPACE: Final[str] = "mcppaw_qdrant."
_THIRD_PARTY_LOGGERS: Final[tuple[str, ...]] = ("urllib3", "httpx", "qdrant_client")
_MAX_LINE_BYTES: Final[int] = 16 * 1024
_TRUNCATION_MARKER: Final[str] = "…[truncated]"
_MCP_PROTOCOL_ERROR: Final[str] = "MCP_PROTOCOL_ERROR"

_JSONL_BASE_FIELDS: Final[tuple[str, ...]] = (
    "ts",
    "level",
    "request_id",
    "instance_id",
    "tool",
    "stage",
    "duration_ms",
    "code",
    "msg",
    "channel",
    "attempt",
)
_JSONL_OPTIONAL_FIELDS: Final[tuple[str, ...]] = ("slow", "event")
_JSONL_FIXED_NAMES: Final[frozenset[str]] = frozenset(_JSONL_BASE_FIELDS + _JSONL_OPTIONAL_FIELDS)
_JSONL_EXTRA_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "document_id",
        "filename",
        "endpoint_id",
        "capability",
        "retry_count",
        "backoff_ms",
        "http_status",
        "batch_index",
        "batch_count",
        "fallback_used",
        "expected_dim",
        "actual_dim",
        "configured_model",
        "actual_model",
        "circuit_state",
        "retry_after_ms",
        "budget_ms",
        "query_len",
        "query_sha256",
        "ok",
        "content_bytes",
        "chunk_count",
        "page_size",
        "page_index",
        "document_count",
        "deleted_count",
        "result_count",
        "collection",
        "vector_name",
        "dim",
        "manifest_hash",
        "mcp_error",
        "call_id",
        "cancelled",
        "discarded_blank_segments",
        "keyword_prefix_supported",
        "collection_action",
    }
)
_JSONL_EVENTS: Final[frozenset[str]] = frozenset(
    {
        "startup",
        "shutdown",
        "health",
        "metrics",
        "selfcheck",
        "circuit",
        "tool_call",
        "stdout_guard_violation",
        "collection",
        "compat",
        "recovery",
        "recovery_detail",
    }
)
# ``LogRecord`` sets these itself; only an explicit caller override (the
# document ``filename`` case) may be emitted from the extension whitelist.
_STANDARD_RECORD_ATTRIBUTES: Final[frozenset[str]] = frozenset(
    {
        "name",
        "msg",
        "args",
        "levelname",
        "levelno",
        "pathname",
        "filename",
        "module",
        "exc_info",
        "exc_text",
        "stack_info",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "processName",
        "process",
        "taskName",
    }
)

_REQUEST_ID: ContextVar[str | None] = ContextVar("mcppaw_qdrant_request_id", default=None)


def current_request_id() -> str | None:
    """Return the request id bound to the current context, if any."""
    return _REQUEST_ID.get()


@contextmanager
def request_context(request_id: str) -> Iterator[None]:
    """Bind *request_id* for the duration of the ``with`` block."""
    token = _REQUEST_ID.set(request_id)
    try:
        yield
    finally:
        _REQUEST_ID.reset(token)


def get_logger(name: str) -> logging.Logger:
    """Return the business logger ``mcppaw_qdrant.<name>``."""
    return logging.getLogger(_LOGGER_NAMESPACE + name)


def _format_timestamp(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _record_request_id(record: logging.LogRecord) -> str | None:
    explicit = record.__dict__.get("request_id")
    if isinstance(explicit, str):
        return explicit
    return current_request_id()


class RedactionFilter(logging.Filter):
    """Redact message and exception text before any handler formats it."""

    def __init__(self, redactor: Redactor) -> None:
        super().__init__()
        self._redactor = redactor

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = self._redactor.redact_text(record.getMessage())
        record.args = ()
        exc_info = record.exc_info
        if exc_info is not None:
            exc_type, exc_value, exc_tb = exc_info
            if exc_type is not None and exc_value is not None:
                text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
                record.exc_text = self._redactor.redact_text(text)
        elif record.exc_text is not None:
            record.exc_text = self._redactor.redact_text(record.exc_text)
        if record.stack_info is not None:
            record.stack_info = self._redactor.redact_text(record.stack_info)
        return True


class HumanFormatter(logging.Formatter):
    """Human-readable line format for stderr and (HTTP-only) stdout."""

    def format(self, record: logging.LogRecord) -> str:
        timestamp = _format_timestamp(datetime.fromtimestamp(record.created, UTC))
        request_id = getattr(record, "request_id", None) or current_request_id()
        tool = getattr(record, "tool", None) or "-"
        stage = getattr(record, "stage", None) or "-"
        duration_ms = getattr(record, "duration_ms", None)
        duration_text = "-" if duration_ms is None else str(duration_ms)
        code = getattr(record, "code", None) or "-"
        line = (
            f"{timestamp} {record.levelname} req={request_id or '-'} "
            f"tool={tool} stage={stage} duration={duration_text}ms "
            f"code={code} {record.name}: {record.getMessage()}"
        )
        if record.exc_text:
            line = f"{line}\n{record.exc_text}"
        return line


class JsonLinesFormatter(logging.Formatter):
    """One JSON object per line with the frozen field whitelist."""

    def __init__(self, clock: Clock | None = None, *, instance_id: str = "") -> None:
        super().__init__()
        self._clock: Clock = SystemClock() if clock is None else clock
        self._instance_id = instance_id

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "ts": _format_timestamp(self._clock.now_utc()),
            "level": record.levelname,
            "request_id": _record_request_id(record),
            "instance_id": getattr(record, "instance_id", self._instance_id),
            "tool": getattr(record, "tool", None),
            "stage": getattr(record, "stage", None),
            "duration_ms": getattr(record, "duration_ms", None),
            "code": getattr(record, "code", None),
            "msg": record.getMessage(),
            "channel": getattr(record, "channel", None),
            "attempt": getattr(record, "attempt", None),
        }
        for name in _JSONL_OPTIONAL_FIELDS:
            value = record.__dict__.get(name)
            if name == "slow":
                if isinstance(value, bool):
                    payload[name] = value
            elif isinstance(value, str) and value in _JSONL_EVENTS:
                payload[name] = value
        for name in sorted(_JSONL_EXTRA_FIELDS):
            if name in _STANDARD_RECORD_ATTRIBUTES:
                if name != "filename" or record.filename == os.path.basename(record.pathname):
                    continue
            if name not in record.__dict__:
                continue
            value = record.__dict__[name]
            if name == "mcp_error" and value != _MCP_PROTOCOL_ERROR:
                continue
            payload[name] = value
        line = _dump(payload)
        if len(line.encode("utf-8")) > _MAX_LINE_BYTES:
            line = _truncate_line(payload)
        return line


def _dump(payload: dict[str, object]) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)


def _truncate_line(payload: dict[str, object]) -> str:
    trimmed: dict[str, object] = dict(payload)
    extra_names = [name for name in trimmed if name not in _JSONL_FIXED_NAMES]
    index = 0
    while len(
        _dump({**trimmed, "msg": _TRUNCATION_MARKER}).encode("utf-8")
    ) > _MAX_LINE_BYTES and index < len(extra_names):
        trimmed.pop(extra_names[index], None)
        index += 1
    message = str(trimmed.get("msg", ""))
    low, high = 0, len(message)
    best = _TRUNCATION_MARKER
    while low <= high:
        middle = (low + high) // 2
        candidate = {**trimmed, "msg": message[:middle] + _TRUNCATION_MARKER}
        if len(_dump(candidate).encode("utf-8")) <= _MAX_LINE_BYTES:
            best = message[:middle] + _TRUNCATION_MARKER
            low = middle + 1
        else:
            high = middle - 1
    return _dump({**trimmed, "msg": best})


class _ProtectedRotatingFileHandler(logging.handlers.RotatingFileHandler):
    """Rotating handler whose files stay at mode 0600 after every rollover."""

    def _open(self) -> TextIOWrapper:
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
        file_descriptor = os.open(self.baseFilename, flags, 0o600)
        try:
            stream = os.fdopen(
                file_descriptor,
                self.mode,
                encoding=self.encoding,
                errors=self.errors,
            )
        except Exception:
            os.close(file_descriptor)
            raise
        try:
            os.chmod(self.baseFilename, 0o600)
        except OSError:
            stream.close()
            raise
        return cast(TextIOWrapper, stream)


@dataclass(frozen=True)
class LoggingHandle:
    """Owns the handlers installed by ``configure_logging``."""

    handlers: tuple[logging.Handler, ...] = ()

    def flush(self) -> None:
        for handler in self.handlers:
            handler.flush()

    def shutdown(self) -> None:
        root = logging.getLogger()
        for handler in self.handlers:
            handler.flush()
            root.removeHandler(handler)
            handler.close()


def configure_logging(
    *, config: AppConfig, transport_mode: TransportMode, redactor: Redactor
) -> LoggingHandle:
    """Install root handlers; raise ``ConfigError``/``LogInitError`` on failure."""
    destination = tuple(config.log.destination)
    if transport_mode is TransportMode.STDIO and LogDestination.STDOUT in destination:
        raise ConfigError(
            "stdio 模式的日志目标不能包含 stdout；请改为 stderr 或 file。",
            field="log.destination",
            reason="stdio 模式下 stdout 仅用于 MCP 协议帧",
        )

    root = logging.getLogger()
    for existing in list(root.handlers):
        root.removeHandler(existing)
    logging.captureWarnings(True)
    logging.raiseExceptions = False
    root.setLevel(config.log.level)
    for name in _THIRD_PARTY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    access_logger = logging.getLogger("uvicorn.access")
    access_logger.setLevel(logging.WARNING)
    access_logger.disabled = True
    access_logger.propagate = False
    business_logger = logging.getLogger("mcppaw_qdrant")
    business_logger.setLevel(logging.NOTSET)
    business_logger.propagate = True
    for existing in list(business_logger.handlers):
        business_logger.removeHandler(existing)

    handlers: list[logging.Handler] = []
    try:
        if LogDestination.STDERR in destination:
            stderr_handler = logging.StreamHandler(sys.stderr)
            stderr_handler.setFormatter(HumanFormatter())
            handlers.append(stderr_handler)
        if LogDestination.STDOUT in destination:
            stdout_handler = logging.StreamHandler(sys.stdout)
            stdout_handler.setFormatter(HumanFormatter())
            handlers.append(stdout_handler)
        if LogDestination.FILE in destination:
            handlers.append(_build_file_handler(config=config, redactor=redactor))
    except Exception:
        for handler in handlers:
            handler.close()
        raise

    redaction_filter = RedactionFilter(redactor)
    for handler in handlers:
        handler.addFilter(redaction_filter)
        root.addHandler(handler)
    return LoggingHandle(tuple(handlers))


def _build_file_handler(*, config: AppConfig, redactor: Redactor) -> logging.Handler:
    path = config.log.file or default_log_path()
    try:
        prepared = _prepare_log_file(path)
        handler = _ProtectedRotatingFileHandler(
            str(prepared),
            maxBytes=config.log.max_bytes,
            backupCount=config.log.backup_count,
            encoding="utf-8",
        )
    except OSError as exc:
        message = redactor.redact_text(f"日志文件无法打开：{path}")
        raise LogInitError(message) from exc
    handler.setFormatter(JsonLinesFormatter(instance_id=config.instance_id))
    return handler


def _prepare_log_file(path: Path) -> Path:
    resolved = path.expanduser()
    if not resolved.is_absolute():
        resolved = Path.cwd() / resolved
    directory = resolved.parent
    directory_existed = directory.exists()
    directory.mkdir(parents=True, exist_ok=True)
    if os.name == "posix" and (
        not directory_existed
        or directory.expanduser().resolve()
        == default_log_path().parent.expanduser().resolve()
    ):
        os.chmod(directory, 0o700)
    file_descriptor = os.open(resolved, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    os.close(file_descriptor)
    if os.name == "posix":
        os.chmod(resolved, 0o600)
    return resolved
