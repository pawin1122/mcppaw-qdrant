"""Call context and cancellation registry tests (10.7)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from mcppaw_qdrant.config.loader import CliOverrides, load_config
from mcppaw_qdrant.config.models import AppConfig
from mcppaw_qdrant.transport.context import (
    CallCancellationRegistry,
    CallContextFactory,
)

_MINIMAL = Path(__file__).resolve().parents[2] / "fixtures" / "configs" / "minimal.toml"


@dataclass
class FakeClock:
    now: datetime = datetime(2026, 12, 1, 9, 30, tzinfo=UTC)
    ms: int = 1000

    def now_utc(self) -> datetime:
        return self.now

    def monotonic_ms(self) -> int:
        return self.ms


class FakeIds:
    def uuid4(self) -> uuid.UUID:
        return uuid.UUID(int=1)

    def request_id(self) -> str:
        return "req-fixed"

    def writer_token(self) -> str:
        return "token-fixed"


def _config() -> AppConfig:
    return load_config(
        cli=CliOverrides(config_path=_MINIMAL),
        env={},
        cwd=_MINIMAL.parent,
    )


def test_call_context_uses_select_tool_budget() -> None:
    config = _config()
    factory = CallContextFactory(
        config=config,
        ids=FakeIds(),
        clock=FakeClock(),
    )
    upload = factory.create("upload_document")
    search = factory.create("search")
    assert upload.budget_ms == 600_000
    assert upload.deadline_source == "tool"
    assert upload.deadline_ms == 601_000
    assert search.budget_ms == 60_000
    assert search.budget_ms == factory.budget_ms("search")


def test_cancellation_registry_new_cancel_discard() -> None:
    registry = CallCancellationRegistry()
    event = registry.new("req-1")
    registry.cancel("req-1")
    assert event.is_set()
    registry.cancel("unknown")
    registry.discard("req-1")


def test_registry_unavailable_has_no_events() -> None:
    registry = CallCancellationRegistry(available=False)
    assert registry.available is False
    registry.cancel("unknown")
