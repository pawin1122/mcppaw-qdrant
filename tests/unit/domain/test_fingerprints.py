"""Tests for canonical JSON and fingerprint hashing."""

from __future__ import annotations

import pytest

from mcppaw_qdrant.chunking.fingerprint import chunker_fingerprint
from mcppaw_qdrant.domain.enums import ChunkStrategy
from mcppaw_qdrant.domain.fingerprints import (
    JSONValue,
    build_embedding_fingerprint,
    canonical_json,
    embedding_fingerprint_hash,
    hash_canonical,
    sha256_hex,
)
from mcppaw_qdrant.domain.models import ChunkParams

EMBEDDING_FINGERPRINT_HASH = (
    "27d38a5a3541dbc9c7965044108687d475c3428877ad9a3e0c57762939bff7c9"
)
CHUNKER_FINGERPRINT_DEFAULT_HASH = (
    "0a845ef523972b1f2fd248302afc16a75a447242a321722a339c0491bd057fd7"
)


def test_embedding_fingerprint_example() -> None:
    fp = build_embedding_fingerprint(
        provider="openai_embeddings",
        model="Qwen3-Embedding-0.6B-mxfp8",
        revision="",
        quantization="",
        dim=1024,
        normalize=False,
        query_prefix="",
        document_prefix="",
        max_length=0,
    )
    assert fp.model_dump(mode="json") == {
        "dim": 1024,
        "document_prefix": "",
        "max_length": 0,
        "model": "Qwen3-Embedding-0.6B-mxfp8",
        "normalize": False,
        "provider": "openai_embeddings",
        "quantization": "",
        "query_prefix": "",
        "revision": "",
        "text_normalization": "utf8-nobom-crlf2lf",
    }
    assert embedding_fingerprint_hash(fp) == EMBEDDING_FINGERPRINT_HASH


def test_chunker_fingerprint_default() -> None:
    # The frozen object is now produced by the real implementation, not by a
    # test-local copy.
    params = ChunkParams(
        strategy=ChunkStrategy.AUTO,
        size=800,
        overlap=120,
        min_size=100,
        max_size=2000,
        separators=("\n\n", "\n", "。", "！", "？", "；", ". ", "! ", "? ", "; "),
    )
    assert chunker_fingerprint(params) == CHUNKER_FINGERPRINT_DEFAULT_HASH


def test_canonical_json_stability() -> None:
    left: dict[str, JSONValue] = {
        "b": [1, True, None],
        "a": "中文",
        "c": {"z": 1, "y": 2},
    }
    right: dict[str, JSONValue] = {
        "c": {"y": 2, "z": 1},
        "a": "中文",
        "b": [1, True, None],
    }
    # Key order does not matter, repeated calls are byte-identical.
    assert canonical_json(left) == canonical_json(right)
    assert canonical_json(left) == canonical_json(left)
    # UTF-8 output with no \uXXXX escaping.
    assert b"\\u" not in canonical_json(left)
    assert "中文".encode() in canonical_json(left)
    # Compact separators, JSON booleans and integers.
    assert canonical_json({"a": 1, "b": [1, 2]}) == b'{"a":1,"b":[1,2]}'
    assert canonical_json({"x": True}) == b'{"x":true}'
    assert canonical_json({"x": 1.5}) == b'{"x":1.5}'
    # hash_canonical is exactly sha256_hex(canonical_json(...)).
    assert hash_canonical(left) == sha256_hex(canonical_json(left))
    # NaN and infinities are rejected, never silently emitted.
    with pytest.raises(ValueError):
        canonical_json({"x": float("nan")})
    with pytest.raises(ValueError):
        canonical_json({"x": float("inf")})
