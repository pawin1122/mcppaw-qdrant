"""In-process circuit breaker shared by channel adapters.

One instance guards one ``(channel, capability)`` pair. State is process-local
and never persisted; ``enabled=False`` turns every method into a no-op.

``record_failure`` cannot observe task cancellation: a cancelled ``await``
surfaces as ``asyncio.CancelledError`` (a ``BaseException``) and never reaches
this class. The executor therefore reports cancellation via
``record_failure(role, retryable=False)`` so that a half-open probe interrupted
by cancellation re-opens the circuit while the closed state does not count it
(see:meth:`mcppaw_qdrant.channels.executor.RequestExecutor.post_json`).
"""

from __future__ import annotations

from enum import StrEnum

from mcppaw_qdrant.channels.errors import circuit_open_error
from mcppaw_qdrant.config.models import CircuitBreakerConfig
from mcppaw_qdrant.runtime.clock import Clock
from mcppaw_qdrant.runtime.logging import get_logger

_LOGGER = get_logger("channels.breaker")


class _CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """Three-state breaker: closed, open, half-open."""

    def __init__(self, *, config: CircuitBreakerConfig, clock: Clock) -> None:
        self._config = config
        self._clock = clock
        self._state = _CircuitState.CLOSED
        self._consecutive_failures = 0
        self._half_open_successes = 0
        self._half_open_in_flight = 0
        self._opened_at_ms = 0

    def before_request(self, role: str) -> None:
        """Allow one call or raise ``CHANNEL_CIRCUIT_OPEN`` without any HTTP."""
        if not self._config.enabled:
            return
        if self._state is _CircuitState.OPEN:
            elapsed_ms = self._clock.monotonic_ms() - self._opened_at_ms
            remaining_ms = self._config.open_duration_ms - elapsed_ms
            if remaining_ms > 0:
                raise circuit_open_error(role, remaining_ms)
            self._transition_to_half_open(role)
        if self._state is _CircuitState.HALF_OPEN:
            if self._half_open_in_flight >= self._config.half_open_max_calls:
                raise circuit_open_error(role, 0)
            self._half_open_in_flight += 1

    def record_success(self, role: str) -> None:
        """Record a fully validated call; consecutive successes close the circuit."""
        if not self._config.enabled:
            return
        if self._state is _CircuitState.HALF_OPEN:
            self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
            self._half_open_successes += 1
            if self._half_open_successes >= self._config.success_threshold:
                self._state = _CircuitState.CLOSED
                self._consecutive_failures = 0
                self._half_open_successes = 0
                self._half_open_in_flight = 0
                _LOGGER.info(
                    "circuit breaker closed role=%s",
                    role,
                    extra={"event": "circuit", "circuit_state": "closed"},
                )
        elif self._state is _CircuitState.CLOSED:
            self._consecutive_failures = 0

    def record_failure(self, role: str, *, retryable: bool) -> None:
        """Record a failure; only retryable ones count while closed."""
        if not self._config.enabled:
            return
        if self._state is _CircuitState.CLOSED:
            if retryable:
                self._consecutive_failures += 1
                if self._consecutive_failures >= self._config.failure_threshold:
                    self._open(role)
            return
        if self._state is _CircuitState.HALF_OPEN:
            self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
            self._open(role)

    def _open(self, role: str) -> None:
        self._state = _CircuitState.OPEN
        self._opened_at_ms = self._clock.monotonic_ms()
        self._consecutive_failures = 0
        self._half_open_successes = 0
        self._half_open_in_flight = 0
        _LOGGER.warning(
            "circuit breaker opened role=%s",
            role,
            extra={
                "event": "circuit",
                "circuit_state": "open",
                "retry_after_ms": self._config.open_duration_ms,
            },
        )

    def _transition_to_half_open(self, role: str) -> None:
        self._state = _CircuitState.HALF_OPEN
        self._half_open_successes = 0
        self._half_open_in_flight = 0
        _LOGGER.info(
            "circuit breaker half_open role=%s",
            role,
            extra={"event": "circuit", "circuit_state": "half_open"},
        )
