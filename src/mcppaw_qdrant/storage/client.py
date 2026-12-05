"""The single AsyncQdrantClient assembly point and shared REST executor."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Literal, TypeVar

from qdrant_client import AsyncQdrantClient

from mcppaw_qdrant.config.dataspace import normalize_qdrant_url
from mcppaw_qdrant.config.models import AppConfig
from mcppaw_qdrant.domain.fingerprints import sha256_hex
from mcppaw_qdrant.domain.models import QdrantProbe
from mcppaw_qdrant.runtime.clock import Clock
from mcppaw_qdrant.runtime.errors import (
    ErrorCode,
    McpawError,
    StorageError,
    render_message,
)
from mcppaw_qdrant.storage.errors import translate_qdrant_error

T = TypeVar("T")


class _IncompleteUpdate(Exception):
    """Internal signal: ``wait=true`` returned a non-completed status."""


class QdrantClientHandle:
    """Owns exactly one AsyncQdrantClient, its semaphore, retries, and probe."""

    def __init__(
        self,
        *,
        config: AppConfig,
        clock: Clock,
        logger: logging.Logger,
    ) -> None:
        self._config = config
        self._clock = clock
        self._logger = logger
        self._closed = False
        self._version: str | None = None
        self._collection: str | None = None
        self._url = normalize_qdrant_url(config.qdrant.url)
        self._endpoint_id = sha256_hex(self._url.encode("utf-8"))[:8]
        api_key = (
            config.qdrant.api_key.get_secret_value() if config.qdrant.api_key is not None else None
        )
        if config.qdrant.tls_verify:
            verify: bool | str = (
                str(config.qdrant.tls_ca_file) if config.qdrant.tls_ca_file is not None else True
            )
        else:
            verify = False
        self._client = AsyncQdrantClient(
            url=self._url,
            api_key=api_key or None,
            timeout=int(config.qdrant.timeout_ms / 1000),
            prefer_grpc=False,
            https=self._url.startswith("https://"),
            verify=verify,
            check_compatibility=False,
        )
        self._semaphore = asyncio.Semaphore(config.concurrency.max_qdrant_calls)

    @property
    def client(self) -> AsyncQdrantClient:
        return self._client

    def set_collection(self, collection: str) -> None:
        """Attach the repository's collection for 404 diagnostics."""

        self._collection = collection

    def semaphore(self) -> asyncio.Semaphore:
        return self._semaphore

    def _raise_closed(self) -> None:
        raise StorageError(
            ErrorCode.QDRANT_UNAVAILABLE,
            render_message(ErrorCode.QDRANT_UNAVAILABLE),
            retryable=True,
            details={"service": "qdrant"},
        )

    async def probe_ready(self) -> QdrantProbe:
        if self._closed:
            self._raise_closed()
        try:
            await self._client.get_collections()
            reachable = True
            error_code: str | None = None
        except Exception as exc:
            err = translate_qdrant_error(
                exc,
                stage="ensure_collection",
                timeout_ms=self._config.qdrant.timeout_ms,
                collection=self._collection,
            )
            reachable = False
            error_code = err.code.value
        return QdrantProbe(
            reachable=reachable,
            endpoint_id=self._endpoint_id,
            checked_at=self._clock.now_utc(),
            error_code=error_code,
        )

    async def info_version(self) -> str | None:
        if self._closed:
            self._raise_closed()
        if self._version is not None:
            return self._version
        try:
            info = await self._client.info()
        except Exception:
            return None
        version = getattr(info, "version", None)
        if isinstance(version, str):
            self._version = version
            return version
        return None

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            await self._client.close()
        except Exception:
            # Closing is best effort; callers must not receive a business error.
            pass

    async def _execute(
        self,
        operation: str,
        fn: Callable[[], Awaitable[T]],
        *,
        stage: str,
        retry: Literal["none", "read", "write"],
        passthrough_409: bool = False,
    ) -> T:
        if self._closed:
            self._raise_closed()
        delays = (0.2, 0.5)
        attempts = 1 + (2 if retry != "none" else 0)
        self._logger.debug("qdrant %s", operation)
        for attempt in range(attempts):
            async with self._semaphore:
                try:
                    return await fn()
                except asyncio.CancelledError:
                    raise
                except _IncompleteUpdate as exc:
                    if attempt == attempts - 1:
                        raise StorageError(
                            ErrorCode.QDRANT_TIMEOUT,
                            render_message(
                                ErrorCode.QDRANT_TIMEOUT,
                                timeout_ms=self._config.qdrant.timeout_ms,
                            ),
                            retryable=True,
                            details={
                                "stage": stage,
                                "timeout_ms": self._config.qdrant.timeout_ms,
                            },
                            cause=exc,
                        ) from exc
                    await asyncio.sleep(delays[attempt])
                except Exception as exc:
                    if passthrough_409 and getattr(exc, "status_code", None) == 409:
                        raise
                    if isinstance(exc, (McpawError, AssertionError)):
                        raise
                    err = translate_qdrant_error(
                        exc,
                        stage=stage,
                        timeout_ms=self._config.qdrant.timeout_ms,
                        collection=self._collection,
                    )
                    if not err.retryable or attempt == attempts - 1:
                        raise err from exc
                    await asyncio.sleep(delays[attempt])
        raise AssertionError("unreachable")
