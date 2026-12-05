"""Unit tests for clock, identifiers, and metrics."""

from __future__ import annotations

import threading
import time
import uuid
from datetime import timedelta

from mcppaw_qdrant.runtime.clock import SystemClock
from mcppaw_qdrant.runtime.ids import Uuid4Generator
from mcppaw_qdrant.runtime.metrics import Metrics


def test_system_clock_utc() -> None:
    clock = SystemClock()
    before = clock.now_utc()
    time.sleep(0.002)
    value = clock.now_utc()
    after = clock.now_utc()

    assert value.tzinfo is not None
    assert value.utcoffset() == timedelta(0)
    assert before <= value <= after

    first = clock.monotonic_ms()
    time.sleep(0.002)
    second = clock.monotonic_ms()
    assert isinstance(first, int)
    assert isinstance(second, int)
    assert second > first


def test_uuid4_generator() -> None:
    generator = Uuid4Generator()

    value = generator.uuid4()
    assert isinstance(value, uuid.UUID)
    assert value.version == 4

    request_id = generator.request_id()
    writer_token = generator.writer_token()
    for identifier in (request_id, writer_token):
        parsed = uuid.UUID(identifier)
        assert parsed.version == 4
        assert identifier == str(parsed)
        assert identifier == identifier.lower()
        assert len(identifier) == 36
    assert request_id != writer_token
    assert generator.request_id() != request_id


def test_metrics_thread_safe_snapshot() -> None:
    metrics = Metrics()

    def worker() -> None:
        for _ in range(500):
            metrics.incr("tool_call_started", tool="upload")
            metrics.incr("tool_call_finished", tool="upload")

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    snapshot = metrics.snapshot()
    counters = snapshot["counters"]
    assert isinstance(counters, dict)
    assert counters["tool_call_started|tool=upload"] == 2000
    assert counters["tool_call_finished|tool=upload"] == 2000
    assert snapshot["inflight"] == 0
    assert isinstance(snapshot["since"], str)
    assert snapshot["since"].endswith("Z")
