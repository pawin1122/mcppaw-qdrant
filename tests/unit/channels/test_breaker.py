"""Unit tests for the in-process circuit breaker."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from mcppaw_qdrant.channels.breaker import CircuitBreaker
from mcppaw_qdrant.config.models import CircuitBreakerConfig
from mcppaw_qdrant.runtime.errors import ChannelError, ErrorCode

_ROLE = "embedding"
_NOW = datetime(2026, 1, 1, tzinfo=UTC)


class FakeClock:
    """Controllable clock used to drive open/half-open transitions."""

    def __init__(self) -> None:
        self._now = _NOW

    def now_utc(self) -> datetime:
        return self._now

    def monotonic_ms(self) -> int:
        return int(self._now.timestamp() * 1000)

    def advance_ms(self, milliseconds: int) -> None:
        self._now += timedelta(milliseconds=milliseconds)


def test_closed_open_half_open_close() -> None:
    clock = FakeClock()
    breaker = CircuitBreaker(
        config=CircuitBreakerConfig(
            failure_threshold=5,
            open_duration_ms=30_000,
            half_open_max_calls=1,
            success_threshold=2,
        ),
        clock=clock,
    )

    # Closed: success resets the counter; non-retryable failures neither
    # count nor reset; five consecutive retryable failures open the circuit.
    breaker.before_request(_ROLE)
    for _ in range(3):
        breaker.record_failure(_ROLE, retryable=True)
    breaker.record_success(_ROLE)
    for _ in range(4):
        breaker.record_failure(_ROLE, retryable=True)
    breaker.record_failure(_ROLE, retryable=False)
    breaker.before_request(_ROLE)
    breaker.record_failure(_ROLE, retryable=True)

    with pytest.raises(ChannelError) as opened:
        breaker.before_request(_ROLE)
    assert opened.value.code is ErrorCode.CHANNEL_CIRCUIT_OPEN
    assert opened.value.details == {"role": _ROLE, "retry_after_ms": 30_000}

    # Open: remaining time shrinks; exactly at expiry the first probe starts.
    clock.advance_ms(29_999)
    with pytest.raises(ChannelError) as almost:
        breaker.before_request(_ROLE)
    assert almost.value.details["retry_after_ms"] == 1

    clock.advance_ms(1)
    breaker.before_request(_ROLE)
    with pytest.raises(ChannelError) as busy:
        breaker.before_request(_ROLE)
    assert busy.value.details["retry_after_ms"] == 0

    # Half-open: two consecutive successes close the circuit.
    breaker.record_success(_ROLE)
    breaker.before_request(_ROLE)
    breaker.record_success(_ROLE)
    breaker.before_request(_ROLE)

    # Half-open: any failure, even non-retryable, re-opens and resets opened_at.
    for _ in range(5):
        breaker.record_failure(_ROLE, retryable=True)
    with pytest.raises(ChannelError) as reopened:
        breaker.before_request(_ROLE)
    assert reopened.value.details["retry_after_ms"] == 30_000

    clock.advance_ms(30_000)
    breaker.before_request(_ROLE)
    breaker.record_failure(_ROLE, retryable=False)
    with pytest.raises(ChannelError) as failed_probe:
        breaker.before_request(_ROLE)
    assert failed_probe.value.details["retry_after_ms"] == 30_000


def test_disabled_breaker_never_blocks() -> None:
    clock = FakeClock()
    breaker = CircuitBreaker(
        config=CircuitBreakerConfig(enabled=False, failure_threshold=1),
        clock=clock,
    )

    for _ in range(10):
        breaker.record_failure(_ROLE, retryable=True)
        breaker.before_request(_ROLE)
    breaker.record_success(_ROLE)
    breaker.before_request(_ROLE)
