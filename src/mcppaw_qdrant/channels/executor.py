"""Bounded, retrying HTTP executor shared by channel adapters.

The executor owns one ``httpx.AsyncClient`` per configured channel, serialises
calls through an injected semaphore, consults the circuit breaker before every
attempt, and reports failures back to it. ``200`` is returned untouched: the
provider validates the body and then calls:meth:`record_success`.
"""

from __future__ import annotations

import asyncio
import logging
import math
import random
from collections.abc import Mapping
from datetime import UTC
from email.utils import parsedate_to_datetime

import httpx

from mcppaw_qdrant.channels.breaker import CircuitBreaker
from mcppaw_qdrant.channels.errors import translate_http_error
from mcppaw_qdrant.config.models import RetryConfig
from mcppaw_qdrant.runtime.clock import Clock
from mcppaw_qdrant.runtime.errors import ConcurrencyError, McpawError

_FALLBACK_ACQUIRE_TIMEOUT_MS = 5000
_CONNECT_TIMEOUT_MS = 2000


class RequestExecutor:
    """HTTP POST executor with semaphore gating, retries, and circuit breaking."""

    def __init__(
        self,
        *,
        retry: RetryConfig,
        breaker: CircuitBreaker,
        semaphore: asyncio.Semaphore,
        clock: Clock,
        logger: logging.Logger,
        acquire_timeout_ms: int | None = None,
        max_connections: int | None = None,
    ) -> None:
        self._retry = retry
        self._breaker = breaker
        self._semaphore = semaphore
        self._clock = clock
        self._logger = logger
        self._acquire_timeout_ms = acquire_timeout_ms
        self._closed = False
        self._client = httpx.AsyncClient(
            follow_redirects=False,
            trust_env=False,
            limits=httpx.Limits(max_connections=max_connections),
            timeout=None,
        )

    async def post_json(
        self,
        *,
        role: str,
        url: str,
        headers: Mapping[str, str],
        payload: Mapping[str, object],
        timeout_ms: int,
    ) -> httpx.Response:
        """POST JSON once per attempt; return the raw ``200`` response."""
        last: McpawError | None = None
        for attempt in range(1, self._retry.max_attempts + 1):
            await self._acquire_slot()
            try:
                self._breaker.before_request(role)
                timeout = httpx.Timeout(
                    connect=min(_CONNECT_TIMEOUT_MS, timeout_ms),
                    read=timeout_ms,
                    write=timeout_ms,
                    pool=_CONNECT_TIMEOUT_MS,
                )
                try:
                    response = await self._client.post(
                        url,
                        headers=headers,
                        json=payload,
                        timeout=timeout,
                    )
                except asyncio.CancelledError:
                    #: a cancelled half-open probe must not stay in flight.
                    self._breaker.record_failure(role, retryable=False)
                    raise
                except httpx.HTTPError as exc:
                    self._breaker.record_failure(role, retryable=True)
                    last = translate_http_error(
                        exc,
                        role=role,
                        stage="request",
                        timeout_ms=timeout_ms,
                    )
                    self._log_attempt_failure(role, attempt, None, last)
                    if attempt < self._retry.max_attempts:
                        await self._backoff(
                            role=role,
                            attempt=attempt,
                            retry_after_ms=None,
                        )
                        continue
                    raise last from exc
                status = response.status_code
                if status == 200:
                    return response
                if status == 429 or status in self._retry.retry_on_status:
                    self._breaker.record_failure(role, retryable=True)
                    last = translate_http_error(
                        response,
                        role=role,
                        stage="request",
                        timeout_ms=timeout_ms,
                    )
                    retry_after_ms = (
                        self._parse_retry_after(response.headers.get("retry-after"))
                        if status == 429 and self._retry.respect_retry_after
                        else None
                    )
                    self._log_attempt_failure(role, attempt, status, last)
                    if attempt < self._retry.max_attempts:
                        await self._backoff(
                            role=role,
                            attempt=attempt,
                            retry_after_ms=retry_after_ms,
                        )
                        continue
                    raise last
                # Non-429 4xx (and any other non-retryable status): no retry,
                # but half-open must still see the failure and re-open.
                self._breaker.record_failure(role, retryable=False)
                error = translate_http_error(response, role=role, stage="request")
                self._log_attempt_failure(role, attempt, status, error)
                raise error
            finally:
                self._semaphore.release()
        if last is not None:
            raise last
        raise RuntimeError("retry loop exited without an attempt")

    def record_success(self, role: str) -> None:
        """Report a fully validated response to the breaker."""
        self._breaker.record_success(role)

    def record_failure(self, role: str, *, retryable: bool) -> None:
        """Report a provider-level failure to the breaker."""
        self._breaker.record_failure(role, retryable=retryable)

    async def aclose(self) -> None:
        """Close the underlying client; safe to call more than once."""
        if self._closed:
            return
        self._closed = True
        await self._client.aclose()

    async def _acquire_slot(self) -> None:
        timeout_ms = self._acquire_timeout_ms
        if timeout_ms is None:
            timeout_ms = _FALLBACK_ACQUIRE_TIMEOUT_MS
        try:
            await asyncio.wait_for(
                self._semaphore.acquire(),
                timeout=timeout_ms / 1000.0,
            )
        except TimeoutError as exc:
            raise ConcurrencyError(scope="tool") from exc

    async def _backoff(
        self,
        *,
        role: str,
        attempt: int,
        retry_after_ms: int | None,
    ) -> None:
        if retry_after_ms is not None:
            delay_ms = min(float(retry_after_ms), float(self._retry.max_backoff_ms))
        else:
            base_ms = min(
                self._retry.initial_backoff_ms
                * self._retry.multiplier ** (attempt - 1),
                float(self._retry.max_backoff_ms),
            )
            jitter = self._retry.jitter_ratio
            delay_ms = base_ms * random.uniform(1.0 - jitter, 1.0 + jitter)
        self._logger.info(
            "channel retry scheduled role=%s",
            role,
            extra={
                "attempt": attempt,
                "retry_count": attempt,
                "backoff_ms": int(round(delay_ms)),
                "retry_after_ms": retry_after_ms,
            },
        )
        await asyncio.sleep(delay_ms / 1000.0)

    def _parse_retry_after(self, value: str | None) -> int | None:
        if value is None:
            return None
        text = value.strip()
        if not text:
            return None
        try:
            seconds = float(text)
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(text)
            except (TypeError, ValueError, OverflowError):
                return None
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=UTC)
            delta_ms = int(
                (retry_at - self._clock.now_utc()).total_seconds() * 1000
            )
            return max(0, delta_ms)
        if not math.isfinite(seconds):
            return None
        if seconds <= 0:
            return 0
        return int(seconds * 1000)

    def _log_attempt_failure(
        self,
        role: str,
        attempt: int,
        http_status: int | None,
        error: McpawError,
    ) -> None:
        self._logger.warning(
            "channel attempt failed role=%s code=%s",
            role,
            error.code,
            extra={
                "stage": role,
                "attempt": attempt,
                "retry_count": attempt - 1,
                "http_status": http_status,
                "code": error.code,
            },
        )
