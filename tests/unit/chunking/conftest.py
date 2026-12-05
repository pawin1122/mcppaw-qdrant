"""Shared defaults for chunking tests."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from mcppaw_qdrant.domain.enums import ChunkStrategy
from mcppaw_qdrant.domain.models import ChunkParams

DEFAULT_SEPARATORS: tuple[str, ...] = (
    "\n\n",
    "\n",
    "。",
    "！",
    "？",
    "；",
    ". ",
    "! ",
    "? ",
    "; ",
)


def make_params(
    strategy: ChunkStrategy = ChunkStrategy.AUTO,
    *,
    size: int = 800,
    overlap: int = 120,
    min_size: int = 100,
    max_size: int = 2000,
    separators: tuple[str, ...] = DEFAULT_SEPARATORS,
) -> ChunkParams:
    return ChunkParams(
        strategy=strategy,
        size=size,
        overlap=overlap,
        min_size=min_size,
        max_size=max_size,
        separators=separators,
    )


@pytest.fixture
def make_params_fixture() -> Callable[..., ChunkParams]:
    return make_params


@pytest.fixture
def params() -> ChunkParams:
    return make_params()
