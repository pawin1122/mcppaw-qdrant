"""Paragraph chunking tests."""

from __future__ import annotations

from collections.abc import Callable

from mcppaw_qdrant.chunking import chunk
from mcppaw_qdrant.domain.enums import ChunkStrategy
from mcppaw_qdrant.domain.models import ChunkParams


def test_blank_separated(
    make_params_fixture: Callable[..., ChunkParams],
) -> None:
    text = "第一段。\n\n第二段。\n\n第三段。\n"
    drafts = chunk(
        text,
        make_params_fixture(
            ChunkStrategy.PARAGRAPH,
            size=10,
            overlap=0,
            min_size=2,
            max_size=100,
        ),
    )
    assert len(drafts) >= 2
    assert all(draft.heading_path == "" for draft in drafts)
    assert all(draft.content.strip() for draft in drafts)


def test_heading_treated_as_text(
    make_params_fixture: Callable[..., ChunkParams],
) -> None:
    text = "# 不是标题\n\n正文。\n"
    drafts = chunk(text, make_params_fixture(ChunkStrategy.PARAGRAPH, overlap=0))
    assert all(draft.heading_path == "" for draft in drafts)
    assert "".join(draft.content for draft in drafts).find("# 不是标题") >= 0
