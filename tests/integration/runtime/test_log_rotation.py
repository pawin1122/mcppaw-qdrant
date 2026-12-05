"""Integration test for protected JSONL log rotation."""

from __future__ import annotations

import json
import stat
from pathlib import Path

from mcppaw_qdrant.config.models import (
    AppConfig,
    LogConfig,
    LogDestination,
    TransportMode,
)
from mcppaw_qdrant.runtime.logging import configure_logging, get_logger
from mcppaw_qdrant.runtime.redact import Redactor


def _make_config(*, log: LogConfig) -> AppConfig:
    payload: dict[str, object] = {
        "instance": {},
        "knowledge_base": {"name": "test-kb"},
        "qdrant": {"url": "http://127.0.0.1:6333"},
        "transport": {"mode": TransportMode.HTTP},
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
        "log": log,
        "health": {},
        "security": {},
        "config_path": "/tmp/mcppaw-test/config.toml",
        "config_sources": [],
        "instance_id": "00000000-0000-4000-8000-000000000001",
        "program_version": "0.1.3",
    }
    return AppConfig.model_validate(payload)


def test_rotation_and_backup_count(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    log_file = log_dir / "app.log"
    base_config = _make_config(log=LogConfig(destination=(LogDestination.FILE,), file=log_file))
    small_log = base_config.log.model_copy(update={"max_bytes": 4096, "backup_count": 2})
    config = base_config.model_copy(update={"log": small_log})

    handle = configure_logging(
        config=config,
        transport_mode=TransportMode.HTTP,
        redactor=Redactor(),
    )
    try:
        logger = get_logger("rotation")
        for index in range(200):
            logger.info("轮转测试 %s %s", index, "x" * 200)
        handle.flush()
    finally:
        handle.shutdown()

    assert log_file.exists()
    backup_one = log_dir / "app.log.1"
    backup_two = log_dir / "app.log.2"
    assert backup_one.exists()
    assert backup_two.exists()
    assert not (log_dir / "app.log.3").exists()
    assert stat.S_IMODE(log_dir.stat().st_mode) == 0o700
    for path in (log_file, backup_one, backup_two):
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        for line in path.read_text(encoding="utf-8").splitlines():
            payload: dict[str, object] = json.loads(line)
            assert payload["level"] == "INFO"
            message = payload["msg"]
            assert isinstance(message, str)
            assert message.startswith("轮转测试")
