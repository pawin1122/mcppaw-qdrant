"""Chunker fingerprint tests."""

from __future__ import annotations

from collections.abc import Callable

from mcppaw_qdrant.chunking.fingerprint import (
    chunker_fingerprint,
    chunker_fingerprint_object,
)
from mcppaw_qdrant.domain.enums import ChunkStrategy
from mcppaw_qdrant.domain.models import ChunkParams

DEFAULT_HASH = "0a845ef523972b1f2fd248302afc16a75a447242a321722a339c0491bd057fd7"


def test_default_fingerprint(
    make_params_fixture: Callable[..., ChunkParams],
) -> None:
    params = make_params_fixture(ChunkStrategy.AUTO)
    obj = chunker_fingerprint_object(params)
    assert set(obj) == {
        "algorithm",
        "algorithm_version",
        "strategy",
        "size",
        "overlap",
        "min",
        "max",
        "separators",
        "text_normalization",
    }
    assert obj["algorithm"] == "mcppaw-chunker"
    assert obj["algorithm_version"] == 1
    assert obj["strategy"] == "auto"
    assert obj["min"] == params.min_size
    assert obj["max"] == params.max_size
    assert obj["text_normalization"] == "utf8-nobom-crlf2lf"
    assert chunker_fingerprint(params) == DEFAULT_HASH


def test_separator_order_matters(
    make_params_fixture: Callable[..., ChunkParams],
) -> None:
    first = make_params_fixture(ChunkStrategy.AUTO)
    reordered = make_params_fixture(
        ChunkStrategy.AUTO,
        separators=tuple(reversed(first.separators)),
    )
    assert chunker_fingerprint_object(reordered)["separators"] == list(
        reversed(first.separators)
    )
    assert chunker_fingerprint(first) != chunker_fingerprint(reordered)
