"""Unit tests for the retrying HTTP executor."""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import httpx
import pytest
import respx

from mcppaw_qdrant.channels.breaker import CircuitBreaker
from mcppaw_qdrant.channels.executor import RequestExecutor
from mcppaw_qdrant.config.models import CircuitBreakerConfig, RetryConfig
from mcppaw_qdrant.runtime.clock import Clock
from mcppaw_qdrant.runtime.errors import ChannelError, ConcurrencyError, ErrorCode

_URL = "https://channels.test/v1/embeddings"
_HEADERS: dict[str, str] = {"Content-Type": "application/json"}
_PAYLOAD: dict[str, object] = {"model": "test-model", "input": ["hello"]}
_NOW = datetime(2026, 1, 1, tzinfo=UTC)
_ROLE = "embedding"

_LOGGER = logging.getLogger("tests.channels.executor")
_LOGGER.addHandler(logging.NullHandler())
_LOGGER.propagate = False


class FakeClock:
    def __init__(self) -> None:
        self._now = _NOW

    def now_utc(self) -> datetime:
        return self._now

    def monotonic_ms(self) -> int:
        return int(self._now.timestamp() * 1000)


class SpyBreaker(CircuitBreaker):
    """Circuit breaker that records the calls made by the executor."""

    def __init__(self, clock: Clock) -> None:
        super().__init__(config=CircuitBreakerConfig(), clock=clock)
        self.failure_calls: list[bool] = []
        self.success_calls = 0

    def record_success(self, role: str) -> None:
        self.success_calls += 1
        super().record_success(role)

    def record_failure(self, role: str, *, retryable: bool) -> None:
        self.failure_calls.append(retryable)
        super().record_failure(role, retryable=retryable)


def _retry_config() -> RetryConfig:
    return RetryConfig(
        max_attempts=3,
        initial_backoff_ms=50,
        max_backoff_ms=100,
        multiplier=2.0,
        jitter_ratio=0.0,
        retry_on_status=(429, 500, 502, 503, 504),
        respect_retry_after=True,
    )


def _executor(
    *,
    clock: Clock,
    breaker: CircuitBreaker,
    semaphore: asyncio.Semaphore,
    acquire_timeout_ms: int | None = 1000,
) -> RequestExecutor:
    return RequestExecutor(
        retry=_retry_config(),
        breaker=breaker,
        semaphore=semaphore,
        clock=clock,
        logger=_LOGGER,
        acquire_timeout_ms=acquire_timeout_ms,
        max_connections=4,
    )


async def test_semaphore_acquire_timeout_busy() -> None:
    clock = FakeClock()
    breaker = SpyBreaker(clock)
    semaphore = asyncio.Semaphore(0)

    with respx.mock(assert_all_called=False) as router:
        route = router.post(_URL).mock(return_value=httpx.Response(200, json={}))
        executor = _executor(
            clock=clock,
            breaker=breaker,
            semaphore=semaphore,
            acquire_timeout_ms=50,
        )
        try:
            with pytest.raises(ConcurrencyError) as exc_info:
                await executor.post_json(
                    role=_ROLE,
                    url=_URL,
                    headers=_HEADERS,
                    payload=_PAYLOAD,
                    timeout_ms=1000,
                )
        finally:
            await executor.aclose()

        assert exc_info.value.code is ErrorCode.BUSY
        assert exc_info.value.details == {"scope": "tool"}
        assert route.call_count == 0
        assert breaker.failure_calls == []
        assert breaker.success_calls == 0


async def test_non_429_4xx_reports_nonretryable_failure() -> None:
    clock = FakeClock()
    breaker = SpyBreaker(clock)

    with respx.mock(assert_all_called=False) as router:
        route = router.post(_URL).mock(
            return_value=httpx.Response(422, json={"detail": "invalid"})
        )
        executor = _executor(
            clock=clock,
            breaker=breaker,
            semaphore=asyncio.Semaphore(1),
        )
        try:
            with pytest.raises(ChannelError) as exc_info:
                await executor.post_json(
                    role=_ROLE,
                    url=_URL,
                    headers=_HEADERS,
                    payload=_PAYLOAD,
                    timeout_ms=1000,
                )
        finally:
            await executor.aclose()

        assert route.call_count == 1
        assert breaker.failure_calls == [False]
        assert exc_info.value.code is ErrorCode.EMBEDDING_UNAVAILABLE
        assert getattr(exc_info.value, "failure_class", None) == "N"


async def test_200_returns_response_without_recording_success() -> None:
    clock = FakeClock()
    breaker = SpyBreaker(clock)

    with respx.mock(assert_all_called=False) as router:
        route = router.post(_URL).mock(return_value=httpx.Response(200, json={"data": []}))
        executor = _executor(
            clock=clock,
            breaker=breaker,
            semaphore=asyncio.Semaphore(1),
        )
        try:
            response = await executor.post_json(
                role=_ROLE,
                url=_URL,
                headers=_HEADERS,
                payload=_PAYLOAD,
                timeout_ms=1000,
            )
        finally:
            await executor.aclose()

        assert response.status_code == 200
        assert route.call_count == 1
        assert breaker.success_calls == 0
        assert breaker.failure_calls == []


async def test_5xx_retries_until_max_attempts() -> None:
    clock = FakeClock()
    breaker = SpyBreaker(clock)

    with respx.mock(assert_all_called=False) as router:
        route = router.post(_URL).mock(
            return_value=httpx.Response(503, json={"error": "busy"})
        )
        executor = _executor(
            clock=clock,
            breaker=breaker,
            semaphore=asyncio.Semaphore(1),
        )
        try:
            with pytest.raises(ChannelError) as exc_info:
                await executor.post_json(
                    role=_ROLE,
                    url=_URL,
                    headers=_HEADERS,
                    payload=_PAYLOAD,
                    timeout_ms=1000,
                )
        finally:
            await executor.aclose()

        assert route.call_count == 3
        assert breaker.failure_calls == [True, True, True]
        assert exc_info.value.code is ErrorCode.EMBEDDING_UNAVAILABLE


async def test_429_retry_after_capped() -> None:
    clock = FakeClock()
    breaker = SpyBreaker(clock)

    with respx.mock(assert_all_called=False) as router:
        route = router.post(_URL).mock(
            return_value=httpx.Response(
                429,
                headers={"Retry-After": "5"},
                json={"error": "rate limited"},
            )
        )
        executor = _executor(
            clock=clock,
            breaker=breaker,
            semaphore=asyncio.Semaphore(1),
        )
        started = time.monotonic()
        try:
            with pytest.raises(ChannelError) as exc_info:
                await executor.post_json(
                    role=_ROLE,
                    url=_URL,
                    headers=_HEADERS,
                    payload=_PAYLOAD,
                    timeout_ms=1000,
                )
        finally:
            await executor.aclose()
        elapsed = time.monotonic() - started

        assert route.call_count == 3
        assert breaker.failure_calls == [True, True, True]
        assert exc_info.value.code is ErrorCode.EMBEDDING_UNAVAILABLE
        # 2 x max_backoff_ms (100 ms) instead of 2 x 5000 ms.
        assert 0.15 <= elapsed < 1.5


async def test_429_retry_after_http_date_capped() -> None:
    clock = FakeClock()
    breaker = SpyBreaker(clock)
    retry_at = format_datetime(_NOW + timedelta(hours=1), usegmt=True)

    with respx.mock(assert_all_called=False) as router:
        route = router.post(_URL).mock(
            return_value=httpx.Response(
                429,
                headers={"Retry-After": retry_at},
                json={"error": "rate limited"},
            )
        )
        executor = _executor(
            clock=clock,
            breaker=breaker,
            semaphore=asyncio.Semaphore(1),
        )
        started = time.monotonic()
        try:
            with pytest.raises(ChannelError):
                await executor.post_json(
                    role=_ROLE,
                    url=_URL,
                    headers=_HEADERS,
                    payload=_PAYLOAD,
                    timeout_ms=1000,
                )
        finally:
            await executor.aclose()
        elapsed = time.monotonic() - started

        assert route.call_count == 3
        assert 0.15 <= elapsed < 1.5


async def test_cancelled_error_records_failure_and_releases_slot() -> None:
    clock = FakeClock()
    breaker = SpyBreaker(clock)
    semaphore = asyncio.Semaphore(1)
    started = asyncio.Event()

    async def slow_response(_request: httpx.Request) -> httpx.Response:
        started.set()
        await asyncio.sleep(30)
        return httpx.Response(200, json={})

    with respx.mock(assert_all_called=False) as router:
        router.post(_URL).mock(side_effect=slow_response)
        executor = _executor(clock=clock, breaker=breaker, semaphore=semaphore)
        task = asyncio.create_task(
            executor.post_json(
                role=_ROLE,
                url=_URL,
                headers=_HEADERS,
                payload=_PAYLOAD,
                timeout_ms=1000,
            )
        )
        try:
            await asyncio.wait_for(started.wait(), timeout=1.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert breaker.failure_calls == [False]
            await asyncio.wait_for(semaphore.acquire(), timeout=1.0)
        finally:
            await executor.aclose()


async def test_aclose_is_idempotent() -> None:
    clock = FakeClock()
    breaker = SpyBreaker(clock)
    executor = _executor(
        clock=clock,
        breaker=breaker,
        semaphore=asyncio.Semaphore(1),
    )
    await executor.aclose()
    await executor.aclose()
