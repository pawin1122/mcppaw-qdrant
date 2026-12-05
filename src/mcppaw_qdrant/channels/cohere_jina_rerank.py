"""Cohere/Jina-compatible rerank channel adapter."""

from __future__ import annotations

import logging
import math
import uuid
from collections.abc import Sequence
from typing import TypeGuard

import httpx

from mcppaw_qdrant import __version__
from mcppaw_qdrant.channels.errors import (
    bad_rerank_response,
    translate_http_error,
)
from mcppaw_qdrant.channels.executor import RequestExecutor
from mcppaw_qdrant.channels.ports import RerankHit
from mcppaw_qdrant.config.models import ChannelConfig, RerankConfig
from mcppaw_qdrant.runtime.errors import ChannelError, ModelMismatchError

_ROLE = "rerank"
_USER_AGENT = f"mcppaw-qdrant/{__version__}"


def _is_json_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _response_json(response: httpx.Response) -> dict[str, object]:
    try:
        parsed: object = response.json()
    except ValueError:
        raise bad_rerank_response("bad_json") from None
    if not isinstance(parsed, dict):
        raise bad_rerank_response("bad_json")
    return {str(key): value for key, value in parsed.items()}


def _parse_rerank_response(
    payload: dict[str, object],
    *,
    expected_n: int,
    channel: str,
    expected_model: str,
) -> list[RerankHit]:
    results = payload.get("results")
    if not isinstance(results, list) or len(results) != expected_n:
        raise bad_rerank_response("count_mismatch")

    hits: list[RerankHit] = []
    seen: set[int] = set()
    for item in results:
        if not isinstance(item, dict):
            raise bad_rerank_response("index_mismatch")
        index: object = item.get("index")
        if (
            not _is_json_int(index)
            or index < 0
            or index >= expected_n
            or index in seen
        ):
            raise bad_rerank_response("index_mismatch")
        # Cohere v2 / Jina use relevance_score; older payloads use score.
        # When both exist relevance_score is authoritative by design.
        score_value = item.get("relevance_score", item.get("score"))
        score = _finite_number(score_value)
        if score is None:
            raise bad_rerank_response("non_numeric")
        seen.add(index)
        hits.append(
            RerankHit(
                index=index,
                score=score,
                channel=channel,
                model=expected_model,
                fallback_used=False,
            )
        )
    if len(seen) != expected_n:
        raise bad_rerank_response("index_mismatch")

    if "model" in payload:
        reported_model = payload["model"]
        if not isinstance(reported_model, str) or reported_model != expected_model:
            raise ModelMismatchError(
                role="rerank",
                expected=expected_model,
                actual=(
                    reported_model
                    if isinstance(reported_model, str)
                    else str(reported_model)
                ),
            )
    return hits


class CohereJinaRerankProvider:
    """Adapter over ``POST /v1/rerank`` (Cohere/Jina wire format)."""

    def __init__(
        self,
        *,
        channel: ChannelConfig,
        rerank: RerankConfig,
        executor: RequestExecutor,
        logger: logging.Logger,
    ) -> None:
        self._channel = channel
        self._rerank = rerank
        self._executor = executor
        self._logger = logger
        secret = (
            channel.api_key.get_secret_value()
            if channel.api_key is not None
            else ""
        )
        self._api_key = secret
        self._url = f"{channel.base_url}/v1/rerank"

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        top_n: int,
    ) -> list[RerankHit]:
        docs = list(documents)
        if not docs:
            return []
        response = await self._executor.post_json(
            role=_ROLE,
            url=self._url,
            headers=self._request_headers(),
            payload=self._payload(query, docs),
            timeout_ms=self._rerank.timeout_ms,
        )
        if response.status_code != 200:
            raise translate_http_error(response, role=_ROLE, stage="rerank")
        try:
            hits = _parse_rerank_response(
                _response_json(response),
                expected_n=len(docs),
                channel=self._channel.name,
                expected_model=self._channel.rerank_model,
            )
        except ChannelError:
            self._executor.record_failure(_ROLE, retryable=True)
            raise
        except ModelMismatchError:
            self._executor.record_failure(_ROLE, retryable=False)
            raise
        self._executor.record_success(_ROLE)
        self._logger.debug(
            "rerank 完成",
            extra={
                "channel": self._channel.name,
                "capability": _ROLE,
                "result_count": len(hits),
            },
        )
        hits.sort(key=lambda hit: (-hit.score, hit.index))
        return hits[: max(0, top_n)]

    async def aclose(self) -> None:
        await self._executor.aclose()

    def _request_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": _USER_AGENT,
            "X-Request-Id": str(uuid.uuid4()),
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _payload(self, query: str, documents: list[str]) -> dict[str, object]:
        payload: dict[str, object] = {
            "model": self._channel.rerank_model,
            "query": query,
            "documents": documents,
            "top_n": len(documents),
            "return_documents": self._rerank.return_documents,
        }
        if self._rerank.max_length > 0:
            payload["max_length"] = self._rerank.max_length
        return payload
