"""Canonical JSON, SHA-256, and embedding fingerprint helpers."""

from __future__ import annotations

import hashlib
import json
import typing
from typing import TYPE_CHECKING

from mcppaw_qdrant.domain.constants import TEXT_NORMALIZATION_ID

if TYPE_CHECKING:
    from mcppaw_qdrant.domain.models import EmbeddingFingerprint

type JSONValue = str | int | float | bool | None | list[JSONValue] | dict[str, JSONValue]


def canonical_json(obj: typing.Mapping[str, JSONValue]) -> bytes:
    """Serialize *obj* with the frozen canonical JSON rules."""

    return json.dumps(
        obj,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of *data*."""

    return hashlib.sha256(data).hexdigest()


def hash_canonical(obj: typing.Mapping[str, JSONValue]) -> str:
    """Return ``sha256_hex(canonical_json(obj))``."""

    return sha256_hex(canonical_json(obj))


def build_embedding_fingerprint(
    *,
    provider: str,
    model: str,
    revision: str,
    quantization: str,
    dim: int,
    normalize: bool,
    query_prefix: str,
    document_prefix: str,
    max_length: int,
) -> EmbeddingFingerprint:
    """Build the exact 10-field embedding fingerprint.

    No defaults are inferred; ``text_normalization`` is always the frozen ID.
    """

    # Imported lazily: models.py needs embedding_fingerprint_hash, so a top-level
    # import here would create a cycle.
    from mcppaw_qdrant.domain.models import EmbeddingFingerprint

    return EmbeddingFingerprint(
        provider=provider,
        model=model,
        revision=revision,
        quantization=quantization,
        dim=dim,
        normalize=normalize,
        query_prefix=query_prefix,
        document_prefix=document_prefix,
        max_length=max_length,
        text_normalization=TEXT_NORMALIZATION_ID,
    )


def embedding_fingerprint_hash(fp: EmbeddingFingerprint) -> str:
    """Hash exactly ``fp.model_dump(mode="json")``; never a hand-picked subset."""

    return hash_canonical(fp.model_dump(mode="json"))
