"""Overlap and merge tests."""

from __future__ import annotations

from collections.abc import Callable

from mcppaw_qdrant.chunking import chunk
from mcppaw_qdrant.domain.enums import ChunkStrategy
from mcppaw_qdrant.domain.models import ChunkParams


def test_tail_snap_atomic(
    make_params_fixture: Callable[..., ChunkParams],
) -> None:
    fence = "```\n" + "B" * 20 + "\n```\n"
    text = "aaaa\n\n" + fence + "\nCCCC\n"
    fence_start = text.index(fence)
    drafts = chunk(
        text,
        make_params_fixture(
            ChunkStrategy.MARKDOWN,
            size=30,
            overlap=10,
            min_size=5,
            max_size=200,
        ),
    )
    assert len(drafts) >= 2
    assert any(draft.start_offset == fence_start for draft in drafts[1:])


def test_overlap_respects_max(
    make_params_fixture: Callable[..., ChunkParams],
) -> None:
    text = "x" * 400
    params = make_params_fixture(
        ChunkStrategy.PARAGRAPH,
        size=100,
        overlap=50,
        min_size=10,
        max_size=120,
    )
    drafts = chunk(text, params)
    assert all(len(draft.content) <= params.max_size for draft in drafts)


def test_no_overlap_across_sections(
    make_params_fixture: Callable[..., ChunkParams],
) -> None:
    text = "# A\n\n" + "a" * 150 + "\n\n# B\n\n" + "b" * 150 + "\n"
    drafts = chunk(
        text,
        make_params_fixture(
            ChunkStrategy.MARKDOWN,
            size=80,
            overlap=30,
            min_size=10,
            max_size=200,
        ),
    )
    section_b = [draft for draft in drafts if draft.heading_path == "B"]
    assert section_b
    assert all("a" not in draft.content for draft in section_b)


def test_min_tail_merge(
    make_params_fixture: Callable[..., ChunkParams],
) -> None:
    text = "A" * 300 + "\n\nsmall"
    drafts = chunk(
        text,
        make_params_fixture(
            ChunkStrategy.PARAGRAPH,
            size=100,
            overlap=0,
            min_size=20,
            max_size=1000,
        ),
    )
    assert drafts[-1].content.endswith("small")
    assert len(drafts[-1].content) >= 20


def test_overlap_skips_gap_and_keeps_offsets(
    make_params_fixture: Callable[..., ChunkParams],
) -> None:
    text = "```\n" + "a" * 30 + "\n```\n\n" + "b" * 30 + "\n"
    drafts = chunk(
        text,
        make_params_fixture(
            ChunkStrategy.MARKDOWN,
            size=30,
            overlap=10,
            min_size=5,
            max_size=100,
        ),
    )
    for draft in drafts:
        if not draft.synthetic_prefix:
            assert text[draft.start_offset : draft.end_offset] == draft.content
