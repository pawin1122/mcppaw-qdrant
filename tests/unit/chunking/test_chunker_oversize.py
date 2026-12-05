"""Oversize block splitting tests."""

from __future__ import annotations

from collections.abc import Callable

from mcppaw_qdrant.chunking import chunk
from mcppaw_qdrant.domain.enums import ChunkStrategy
from mcppaw_qdrant.domain.models import ChunkParams


def test_long_line_hard_cut(
    make_params_fixture: Callable[..., ChunkParams],
) -> None:
    text = "a" * 2500
    drafts = chunk(
        text,
        make_params_fixture(
            ChunkStrategy.PARAGRAPH,
            size=1000,
            overlap=0,
            min_size=100,
            max_size=1000,
        ),
    )
    assert all(len(draft.content) <= 1000 for draft in drafts)
    assert "".join(draft.content for draft in drafts) == text
    assert all(draft.synthetic_prefix is False for draft in drafts)


def test_long_fence_line_split(
    make_params_fixture: Callable[..., ChunkParams],
) -> None:
    text = "```\n" + "x" * 2500 + "\n```\n"
    drafts = chunk(
        text,
        make_params_fixture(
            ChunkStrategy.MARKDOWN,
            size=100,
            overlap=0,
            min_size=10,
            max_size=1000,
        ),
    )
    assert len(drafts) >= 3
    assert "".join(draft.content for draft in drafts) == text
    assert all(draft.synthetic_prefix is False for draft in drafts)


def test_table_continuation_synthetic(
    make_params_fixture: Callable[..., ChunkParams],
) -> None:
    rows = "\n".join(f"| 行{i} | 值{i} | 说明{i} |" for i in range(100))
    text = "| 名称 | 值 | 备注 |\n| --- | --- | --- |\n" + rows + "\n"
    drafts = chunk(
        text,
        make_params_fixture(
            ChunkStrategy.MARKDOWN,
            size=200,
            overlap=0,
            min_size=20,
            max_size=200,
        ),
    )
    synthetic = [draft for draft in drafts if draft.synthetic_prefix]
    assert synthetic
    assert synthetic[0].content.startswith("| 名称 | 值 | 备注 |")
    for draft in synthetic:
        assert draft.char_count == draft.end_offset - draft.start_offset
        assert draft.content_hash


def test_table_header_too_long_fallback(
    make_params_fixture: Callable[..., ChunkParams],
) -> None:
    header = "| " + "x" * 1200 + " |"
    text = header + "\n| --- |\n| 1 |\n| 2 |\n"
    drafts = chunk(
        text,
        make_params_fixture(
            ChunkStrategy.MARKDOWN,
            size=200,
            overlap=0,
            min_size=20,
            max_size=500,
        ),
    )
    assert drafts
    assert all(draft.synthetic_prefix is False for draft in drafts)
    assert "".join(draft.content for draft in drafts) == text
