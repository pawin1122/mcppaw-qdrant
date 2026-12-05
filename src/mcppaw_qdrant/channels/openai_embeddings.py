"""OpenAI-compatible embedding channel adapter."""

from __future__ import annotations

import base64
import binascii
import logging
import math
import struct
import uuid
from collections.abc import Sequence
from typing import TypeGuard

import httpx

from mcppaw_qdrant import __version__
from mcppaw_qdrant.channels.errors import (
    bad_embedding_response,
    translate_http_error,
)
from mcppaw_qdrant.channels.executor import RequestExecutor
from mcppaw_qdrant.config.models import ChannelConfig, EmbeddingConfig
from mcppaw_qdrant.domain.fingerprints import build_embedding_fingerprint
from mcppaw_qdrant.domain.models import EmbeddingFingerprint
from mcppaw_qdrant.runtime.errors import (
    ChannelError,
    DimensionMismatchError,
    ErrorCode,
    InvalidArgumentError,
    ModelMismatchError,
)

_ROLE = "embedding"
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


def _decode_float_vector(value: object) -> list[float]:
    if not isinstance(value, list):
        raise bad_embedding_response("missing_vectors")
    vector: list[float] = []
    for element in value:
        number = _finite_number(element)
        if number is None:
            raise bad_embedding_response("non_numeric")
        vector.append(number)
    return vector


def _decode_base64_vector(value: object) -> list[float]:
    if not isinstance(value, str):
        raise bad_embedding_response("missing_vectors")
    if len(value) % 4 != 0:
        raise bad_embedding_response("non_numeric")
    try:
        decoded = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        raise bad_embedding_response("non_numeric") from None
    if len(decoded) % 4 != 0:
        raise bad_embedding_response("non_numeric")
    count = len(decoded) // 4
    try:
        numbers = struct.unpack(f"<{count}f", decoded)
    except struct.error:
        raise bad_embedding_response("non_numeric") from None
    vector = [float(number) for number in numbers]
    if not all(math.isfinite(number) for number in vector):
        raise bad_embedding_response("non_numeric")
    return vector


def _decode_embedding_vector(item: object, encoding_format: str) -> list[float]:
    if not isinstance(item, dict) or "embedding" not in item:
        raise bad_embedding_response("missing_vectors")
    value: object = item["embedding"]
    if encoding_format == "base64":
        return _decode_base64_vector(value)
    return _decode_float_vector(value)


def _response_json(response: httpx.Response) -> dict[str, object]:
    try:
        parsed: object = response.json()
    except ValueError:
        raise bad_embedding_response("bad_json") from None
    if not isinstance(parsed, dict):
        raise bad_embedding_response("bad_json")
    return {str(key): value for key, value in parsed.items()}


def _parse_embedding_response(
    payload: dict[str, object],
    *,
    expected_n: int,
    encoding_format: str,
    expected_dim: int,
    expected_model: str,
) -> list[list[float]]:
    data = payload.get("data")
    if not isinstance(data, list):
        raise bad_embedding_response("missing_vectors")
    if len(data) != expected_n:
        raise bad_embedding_response("count_mismatch")

    entries: list[tuple[int, object]] = []
    seen: set[int] = set()
    for item in data:
        if not isinstance(item, dict):
            raise bad_embedding_response("index_mismatch")
        index: object = item.get("index")
        if (
            not _is_json_int(index)
            or index < 0
            or index >= expected_n
            or index in seen
        ):
            raise bad_embedding_response("index_mismatch")
        seen.add(index)
        entries.append((index, item))
    if len(seen) != expected_n:
        raise bad_embedding_response("index_mismatch")

    vectors: list[list[float] | None] = [None] * expected_n
    for index, item in entries:
        vector = _decode_embedding_vector(item, encoding_format)
        if expected_dim > 0 and len(vector) != expected_dim:
            raise DimensionMismatchError(
                expected=expected_dim,
                actual=len(vector),
                source="embedding_response",
            )
        if not vector:
            raise bad_embedding_response("missing_vectors")
        vectors[index] = vector

    if "model" in payload:
        reported_model = payload["model"]
        if not isinstance(reported_model, str) or reported_model != expected_model:
            raise ModelMismatchError(
                role="embedding",
                expected=expected_model,
                actual=(
                    reported_model
                    if isinstance(reported_model, str)
                    else str(reported_model)
                ),
            )

    ordered: list[list[float]] = []
    for resolved in vectors:
        assert resolved is not None
        ordered.append(resolved)
    return ordered


class OpenAIEmbeddingsProvider:
    """Adapter over ``POST /v1/embeddings`` (OpenAI wire format)."""

    def __init__(
        self,
        *,
        channel: ChannelConfig,
        embedding: EmbeddingConfig,
        executor: RequestExecutor,
        logger: logging.Logger,
        embedding_dim_override: int | None = None,
    ) -> None:
        self._channel = channel
        self._embedding = embedding
        self._executor = executor
        self._logger = logger
        self._effective_dim = (
            embedding_dim_override
            if embedding_dim_override is not None
            else embedding.dim
        )
        secret = (
            channel.api_key.get_secret_value()
            if channel.api_key is not None
            else ""
        )
        self._api_key = secret
        self._url = f"{channel.base_url}/v1/embeddings"

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        prefixed = [self._embedding.document_prefix + text for text in texts]
        for text in prefixed:
            self._reject_overlong(text, field="content")
        headers = self._request_headers()
        batch_size = self._embedding.batch_size
        batch_count = (len(prefixed) + batch_size - 1) // batch_size
        results: list[list[float]] = []
        for batch_index, start in enumerate(
            range(0, len(prefixed), batch_size)
        ):
            batch = prefixed[start : start + batch_size]
            vectors = await self._embed_batch(
                batch,
                headers=headers,
                timeout_ms=self._embedding.batch_timeout_ms,
                batch_index=batch_index,
            )
            self._logger.debug(
                "embedding 批次完成",
                extra={
                    "channel": self._channel.name,
                    "capability": _ROLE,
                    "batch_index": batch_index,
                    "batch_count": batch_count,
                },
            )
            results.extend(vectors)
        return results

    async def embed_query(self, text: str) -> list[float]:
        prefixed = self._embedding.query_prefix + text
        self._reject_overlong(prefixed, field="query")
        vectors = await self._embed_batch(
            prefixed,
            headers=self._request_headers(),
            timeout_ms=self._embedding.query_timeout_ms,
        )
        return vectors[0]

    async def aclose(self) -> None:
        await self._executor.aclose()

    def fingerprint(self) -> EmbeddingFingerprint:
        return build_embedding_fingerprint(
            provider="openai_embeddings",
            model=self._embedding.model,
            revision=self._embedding.revision,
            quantization=self._embedding.quantization,
            dim=self._effective_dim,
            normalize=self._embedding.normalize,
            query_prefix=self._embedding.query_prefix,
            document_prefix=self._embedding.document_prefix,
            max_length=self._embedding.max_length,
        )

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

    def _payload(self, inputs: str | list[str]) -> dict[str, object]:
        payload: dict[str, object] = {
            "model": self._embedding.model,
            "input": inputs,
            "encoding_format": self._embedding.encoding_format,
        }
        if self._embedding.send_dimensions and self._effective_dim > 0:
            payload["dimensions"] = self._effective_dim
        if self._embedding.max_length > 0:
            payload["max_length"] = self._embedding.max_length
            payload["truncation"] = self._embedding.truncation
        return payload

    def _reject_overlong(self, text: str, *, field: str) -> None:
        max_input = self._embedding.max_input
        if max_input > 0 and len(text) > max_input:
            self._executor.record_failure(_ROLE, retryable=False)
            raise InvalidArgumentError(
                reason="embedding_input_too_long",
                field=field,
            )

    async def _embed_batch(
        self,
        inputs: str | list[str],
        *,
        headers: dict[str, str],
        timeout_ms: int,
        batch_index: int | None = None,
    ) -> list[list[float]]:
        expected_n = 1 if isinstance(inputs, str) else len(inputs)
        try:
            response = await self._executor.post_json(
                role=_ROLE,
                url=self._url,
                headers=headers,
                payload=self._payload(inputs),
                timeout_ms=timeout_ms,
            )
        except ChannelError as error:
            if (
                batch_index is not None
                and error.code is ErrorCode.EMBEDDING_TIMEOUT
            ):
                error.details["batch_index"] = batch_index
            raise
        if response.status_code != 200:
            raise translate_http_error(response, role=_ROLE, stage="embed")
        try:
            vectors = _parse_embedding_response(
                _response_json(response),
                expected_n=expected_n,
                encoding_format=self._embedding.encoding_format,
                expected_dim=self._effective_dim,
                expected_model=self._embedding.model,
            )
        except ChannelError:
            self._executor.record_failure(_ROLE, retryable=True)
            raise
        except (DimensionMismatchError, ModelMismatchError):
            self._executor.record_failure(_ROLE, retryable=False)
            raise
        self._executor.record_success(_ROLE)
        return vectors
