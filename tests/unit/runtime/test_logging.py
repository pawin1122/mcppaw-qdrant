"""Unit tests for JSONL logging and request context."""

from __future__ import annotations

import json
import logging
import os
import stat
from datetime import UTC, datetime
from pathlib import Path

import pytest

from mcppaw_qdrant.config.models import (
    AppConfig,
    LogConfig,
    LogDestination,
    TransportMode,
)
from mcppaw_qdrant.runtime.errors import ConfigError, LogInitError
from mcppaw_qdrant.runtime.logging import (
    JsonLinesFormatter,
    RedactionFilter,
    configure_logging,
    current_request_id,
    request_context,
)
from mcppaw_qdrant.runtime.redact import Redactor

_FIXED_NOW = datetime(2026, 12, 1, 8, 30, 0, 123456, tzinfo=UTC)
_INSTANCE_ID = "00000000-0000-4000-8000-000000000001"


class FakeClock:
    """Deterministic clock for formatter assertions."""

    def __init__(self, value: datetime) -> None:
        self._value = value

    def now_utc(self) -> datetime:
        return self._value

    def monotonic_ms(self) -> int:
        return 12_345


def _make_config(
    *, log: LogConfig | None = None, mode: TransportMode = TransportMode.HTTP
) -> AppConfig:
    payload: dict[str, object] = {
        "instance": {},
        "knowledge_base": {"name": "test-kb"},
        "qdrant": {"url": "http://127.0.0.1:6333"},
        "transport": {"mode": mode},
        "http": {},
        "channels": [
            {
                "name": "embed",
                "base_url": "http://127.0.0.1:8080",
                "protocol": "openai_embeddings",
                "capabilities": ["embedding"],
                "embedding_model": "test-embedding-model",
            }
        ],
        "embedding": {"channel": "embed", "model": "test-embedding-model"},
        "rerank": {},
        "upload": {},
        "chunk": {},
        "retrieval": {},
        "find": {},
        "dedup": {},
        "processing": {},
        "consistency": {},
        "compat": {},
        "recovery": {},
        "request": {},
        "timeouts": {},
        "retry": {},
        "circuit_breaker": {},
        "concurrency": {},
        "log": {} if log is None else log,
        "health": {},
        "security": {},
        "config_path": "/tmp/mcppaw-test/config.toml",
        "config_sources": [],
        "instance_id": _INSTANCE_ID,
        "program_version": "0.1.3",
    }
    return AppConfig.model_validate(payload)


def test_jsonl_file_redacts_authorization_and_link_local(tmp_path: Path) -> None:
    log_path = tmp_path / "app.log"
    config = _make_config(
        log=LogConfig(
            file=log_path,
            destination=(LogDestination.FILE,),
        )
    )
    handle = configure_logging(
        config=config,
        transport_mode=TransportMode.HTTP,
        redactor=Redactor(),
    )
    try:
        logging.getLogger("mcppaw_qdrant.tools.upload").info(
            'payload={"Authorization":"Basic dXNlcjpwYXNz",'
            '"url":"http://169.254.1.1:6333","ok":"keep"}'
        )
    finally:
        handle.flush()
        handle.shutdown()
    line = log_path.read_text(encoding="utf-8").strip().splitlines()[-1]
    payload = json.loads(line)
    assert "dXNlcjpwYXNz" not in line
    assert "169.254.1.1" not in line
    assert '"ok":"keep"' in str(payload["msg"])


def test_custom_existing_log_dir_is_not_chmodded(tmp_path: Path) -> None:
    custom = tmp_path / "custom-logs"
    custom.mkdir()
    os.chmod(custom, 0o755)
    log = LogConfig(
        file=custom / "app.log",
        destination=(LogDestination.FILE,),
    )
    config = _make_config(log=log)
    handle = configure_logging(
        config=config,
        transport_mode=TransportMode.HTTP,
        redactor=Redactor(),
    )
    try:
        assert stat.S_IMODE(custom.stat().st_mode) == 0o755
        assert stat.S_IMODE((custom / "app.log").stat().st_mode) == 0o600
    finally:
        handle.shutdown()


def _record(msg: str, **extra: object) -> logging.LogRecord:
    logger = logging.getLogger("mcppaw_qdrant.tools.upload")
    return logger.makeRecord(
        "mcppaw_qdrant.tools.upload",
        logging.INFO,
        __file__,
        42,
        msg,
        (),
        None,
        extra=extra,
    )


def test_jsonl_fields() -> None:
    formatter = JsonLinesFormatter(FakeClock(_FIXED_NOW), instance_id=_INSTANCE_ID)
    record = _record(
        "上传完成",
        request_id="req-123",
        tool="upload_file",
        stage="embedding",
        duration_ms=42,
        code="OK",
        channel="embedding-primary",
        attempt=2,
        slow=True,
        event="tool_call",
    )

    payload: dict[str, object] = json.loads(formatter.format(record))

    assert payload["ts"] == "2026-12-01T08:30:00.123Z"
    assert payload["level"] == "INFO"
    assert payload["request_id"] == "req-123"
    assert payload["instance_id"] == _INSTANCE_ID
    assert payload["tool"] == "upload_file"
    assert payload["stage"] == "embedding"
    assert payload["duration_ms"] == 42
    assert payload["code"] == "OK"
    assert payload["msg"] == "上传完成"
    assert payload["channel"] == "embedding-primary"
    assert payload["attempt"] == 2
    assert payload["slow"] is True
    assert payload["event"] == "tool_call"
    assert set(payload) == {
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
        "slow",
        "event",
    }


def test_request_context_set_reset() -> None:
    assert current_request_id() is None
    with request_context("req-a"):
        assert current_request_id() == "req-a"
        with pytest.raises(RuntimeError):
            with request_context("req-b"):
                assert current_request_id() == "req-b"
                raise RuntimeError("boom")
        assert current_request_id() == "req-a"
    assert current_request_id() is None

    formatter = JsonLinesFormatter(FakeClock(_FIXED_NOW), instance_id=_INSTANCE_ID)
    with request_context("ctx-1"):
        payload: dict[str, object] = json.loads(formatter.format(_record("背景")))
    assert payload["request_id"] == "ctx-1"

    explicit = _record("显式", request_id="explicit-1")
    with request_context("ctx-2"):
        overridden: dict[str, object] = json.loads(formatter.format(explicit))
    assert overridden["request_id"] == "explicit-1"


def test_no_content_or_query() -> None:
    redactor = Redactor()
    redactor.register_secret("sk-live-super-secret-123456")
    formatter = JsonLinesFormatter(FakeClock(_FIXED_NOW), instance_id=_INSTANCE_ID)
    record = _record(
        "检索 query sk-live-super-secret-123456",
        content="正文正文",
        query="秘密查询",
        query_len=12,
    )

    RedactionFilter(redactor).filter(record)
    line = formatter.format(record)
    payload: dict[str, object] = json.loads(line)

    assert "sk-live-super-secret-123456" not in line
    assert "正文正文" not in line
    assert "content" not in payload
    assert "query" not in payload
    assert payload["query_len"] == 12
    message = payload["msg"]
    assert isinstance(message, str)
    assert "<redacted>" in message


def test_stdio_rejects_stdout() -> None:
    config = _make_config(log=LogConfig(destination=(LogDestination.STDOUT,)))
    with pytest.raises(ConfigError):
        configure_logging(
            config=config,
            transport_mode=TransportMode.STDIO,
            redactor=Redactor(),
        )


def test_stdio_rejects_stdout_before_file_open(tmp_path: Path) -> None:
    log_file = tmp_path / "should-not-exist.log"
    config = _make_config(
        log=LogConfig(
            destination=(LogDestination.STDOUT, LogDestination.FILE),
            file=log_file,
        )
    )
    with pytest.raises(ConfigError):
        configure_logging(
            config=config,
            transport_mode=TransportMode.STDIO,
            redactor=Redactor(),
        )
    assert not log_file.exists()


def test_extra_fields_whitelist_and_line_truncation() -> None:
    formatter = JsonLinesFormatter(FakeClock(_FIXED_NOW), instance_id=_INSTANCE_ID)
    record = _record(
        "中" * 30_000,
        document_id="doc-1",
        mcp_error="MCP_PROTOCOL_ERROR",
        bogus_secret="must-not-leak",
        event="not-an-event",
    )
    record.filename = "报告.pdf"

    line = formatter.format(record)
    encoded = line.encode("utf-8")
    payload: dict[str, object] = json.loads(line)

    assert len(encoded) <= 16 * 1024
    assert payload["document_id"] == "doc-1"
    assert payload["filename"] == "报告.pdf"
    assert payload["mcp_error"] == "MCP_PROTOCOL_ERROR"
    assert "bogus_secret" not in payload
    assert "event" not in payload
    message = payload["msg"]
    assert isinstance(message, str)
    assert message.endswith("…[truncated]")
    assert "中" in message


def test_file_failure_raises_log_init_error(tmp_path: Path) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    config = _make_config(
        log=LogConfig(
            destination=(LogDestination.FILE,),
            file=blocker / "app.log",
        )
    )
    with pytest.raises(LogInitError):
        configure_logging(
            config=config,
            transport_mode=TransportMode.HTTP,
            redactor=Redactor(),
        )
