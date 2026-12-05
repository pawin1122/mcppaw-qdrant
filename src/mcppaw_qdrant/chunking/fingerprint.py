"""Chunker fingerprint object and hash."""

from __future__ import annotations

from mcppaw_qdrant.domain.constants import (
    CHUNKER_ALGORITHM,
    CHUNKER_VERSION,
    TEXT_NORMALIZATION_ID,
)
from mcppaw_qdrant.domain.fingerprints import JSONValue, hash_canonical
from mcppaw_qdrant.domain.models import ChunkParams


def chunker_fingerprint_object(params: ChunkParams) -> dict[str, JSONValue]:
    """Return the frozen 9-key chunker fingerprint object."""

    return {
        "algorithm": CHUNKER_ALGORITHM,
        "algorithm_version": CHUNKER_VERSION,
        "strategy": params.strategy.value,
        "size": params.size,
        "overlap": params.overlap,
        "min": params.min_size,
        "max": params.max_size,
        "separators": list(params.separators),
        "text_normalization": TEXT_NORMALIZATION_ID,
    }


def chunker_fingerprint(params: ChunkParams) -> str:
    """Return ``hash_canonical(chunker_fingerprint_object(params))``."""

    return hash_canonical(chunker_fingerprint_object(params))
