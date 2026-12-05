"""Chunk limit and non-empty tests."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from mcppaw_qdrant.chunking import chunk
from mcppaw_qdrant.domain.constants import MAX_CHUNKS_PER_DOCUMENT
from mcppaw_qdrant.domain.enums import ChunkStrategy
from mcppaw_qdrant.domain.models import ChunkParams
from mcppaw_qdrant.runtime.errors import ChunkingError, ErrorCode


def test_chunk_limit_exceeded(
    make_params_fixture: Callable[..., ChunkParams],
) -> None:
    text = "a" * (MAX_CHUNKS_PER_DOCUMENT * 100 + 1)
    with pytest.raises(ChunkingError) as exc:
        chunk(
            text,
            make_params_fixture(
                ChunkStrategy.FIXED,
                size=100,
                overlap=0,
                min_size=1,
                max_size=200,
            ),
        )
    assert exc.value.code is ErrorCode.CHUNKING_FAILED
    assert exc.value.details["reason"] == "chunk_limit_exceeded"


def test_no_empty_chunks(
    make_params_fixture: Callable[..., ChunkParams],
) -> None:
    text = "para one\n\n\npara two\n\n```\ncode\n```\n\n\n"
    drafts = chunk(text, make_params_fixture(ChunkStrategy.AUTO, overlap=0))
    assert drafts
    assert all(draft.content.strip() for draft in drafts)
    assert all(draft.char_count == draft.end_offset - draft.start_offset for draft in drafts)


def test_skipped_blank_not_reabsorbed(
    make_params_fixture: Callable[..., ChunkParams],
) -> None:
    text = "# H\n" + "\n" * 100 + "a\n"
    drafts = chunk(
        text,
        make_params_fixture(
            ChunkStrategy.MARKDOWN,
            size=10,
            overlap=0,
            min_size=1,
            max_size=20,
        ),
    )
    assert all(len(draft.content) <= 20 for draft in drafts)
    assert [draft.heading_path for draft in drafts] == ["H", "H"]


def test_separator_cut_respects_max_size(
    make_params_fixture: Callable[..., ChunkParams],
) -> None:
    text = "a" * 1999 + "\n\n" + "b" * 10
    drafts = chunk(
        text,
        make_params_fixture(
            ChunkStrategy.PARAGRAPH,
            size=2000,
            overlap=0,
            min_size=100,
            max_size=2000,
        ),
    )
    assert all(len(draft.content) <= 2000 for draft in drafts)
    assert drafts[0].end_offset <= 2000
