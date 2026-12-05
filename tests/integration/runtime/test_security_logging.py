"""JSONL logging security integration test."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from mcppaw_qdrant.config.models import LogConfig, LogDestination, TransportMode
from mcppaw_qdrant.runtime.logging import configure_logging, request_context
from mcppaw_qdrant.runtime.redact import Redactor
from tests.unit.runtime.test_logging import _make_config


def test_jsonl_redacts_sensitive_text_and_drops_unlisted_fields(tmp_path: Path) -> None:
    secret = "test-secret-value"
    redactor = Redactor(extra_patterns=("CUSTOM-[0-9]+",))
    redactor.register_secret(secret)
    log_path = tmp_path / "security.log"
    config = _make_config(
        log=LogConfig(file=log_path, destination=(LogDestination.FILE,))
    )
    handle = configure_logging(
        config=config,
        transport_mode=TransportMode.HTTP,
        redactor=redactor,
    )
    logger = logging.getLogger("mcppaw_qdrant.security.integration")
    try:
        with request_context("req-sec-1"):
            logger.info(
                "Authorization: Bearer %s extra=CUSTOM-42",
                secret,
                extra={
                    "query_len": 5,
                    "query": "SECRET-QUERY",
                    "content": "SECRET-CONTENT",
                    "body": "SECRET-BODY",
                    "authorization": f"Bearer {secret}",
                },
            )
        logger.info("endpoint=https://user:pw@example.com/mcp")
    finally:
        handle.shutdown()

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    text = "\n".join(lines)
    for value in (
        secret,
        "CUSTOM-42",
        "SECRET-QUERY",
        "SECRET-CONTENT",
        "SECRET-BODY",
        "user:pw",
    ):
        assert value not in text
    payload = json.loads(lines[0])
    assert payload["request_id"] == "req-sec-1"
    assert payload["query_len"] == 5
    for dropped in ("query", "content", "body", "authorization"):
        assert dropped not in payload
