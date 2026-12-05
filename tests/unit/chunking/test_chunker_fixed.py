"""Fixed-window chunking tests."""

from __future__ import annotations

from collections.abc import Callable

from mcppaw_qdrant.chunking import chunk
from mcppaw_qdrant.domain.enums import ChunkStrategy
from mcppaw_qdrant.domain.models import ChunkParams


def test_window_separator_backoff(
    make_params_fixture: Callable[..., ChunkParams],
) -> None:
    text = "a" * 80 + "。" + "b" * 80
    drafts = chunk(
        text,
        make_params_fixture(
            ChunkStrategy.FIXED,
            size=100,
            overlap=0,
            min_size=10,
            max_size=200,
        ),
    )
    assert drafts[0].content.endswith("。")
    assert drafts[0].end_offset == 81


def test_fixed_short_text_single_chunk(
    make_params_fixture: Callable[..., ChunkParams],
) -> None:
    drafts = chunk(
        "hello",
        make_params_fixture(
            ChunkStrategy.FIXED,
            size=100,
            overlap=0,
            min_size=10,
            max_size=200,
        ),
    )
    assert len(drafts) == 1
    assert (drafts[0].start_offset, drafts[0].end_offset) == (0, 5)


def test_overlap_progress(
    make_params_fixture: Callable[..., ChunkParams],
) -> None:
    text = "x" * 320
    drafts = chunk(
        text,
        make_params_fixture(
            ChunkStrategy.FIXED,
            size=100,
            overlap=20,
            min_size=10,
            max_size=200,
        ),
    )
    assert [(draft.start_offset, draft.end_offset) for draft in drafts] == [
        (0, 100),
        (80, 180),
        (160, 260),
        (240, 320),
    ]
    assert drafts[-1].end_offset == len(text)
    for current in drafts:
        assert current.content == text[current.start_offset : current.end_offset]
