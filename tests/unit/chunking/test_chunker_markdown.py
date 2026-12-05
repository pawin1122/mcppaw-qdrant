"""Markdown/auto chunking tests."""

from __future__ import annotations

from collections.abc import Callable

from mcppaw_qdrant.chunking import chunk
from mcppaw_qdrant.domain.enums import ChunkStrategy
from mcppaw_qdrant.domain.models import ChunkParams


def test_heading_sections(
    make_params_fixture: Callable[..., ChunkParams],
) -> None:
    text = "# A\n\npara a\n\n## B\n\npara b\n"
    drafts = chunk(text, make_params_fixture(ChunkStrategy.MARKDOWN, overlap=0))
    assert [draft.heading_path for draft in drafts] == ["A", "A > B"]
    assert drafts[0].content.startswith("# A")
    assert drafts[1].content.startswith("## B")


def test_fence_atomic(
    make_params_fixture: Callable[..., ChunkParams],
) -> None:
    fence = "```python\n" + "\n".join(f"line {i}" for i in range(10)) + "\n```\n"
    text = f"before\n\n{fence}\nafter\n"
    drafts = chunk(
        text,
        make_params_fixture(
            ChunkStrategy.MARKDOWN,
            size=50,
            overlap=0,
            min_size=20,
            max_size=500,
        ),
    )
    assert any(fence.strip() in draft.content for draft in drafts)
    assert all("#" not in draft.heading_path for draft in drafts)


def test_table_atomic(
    make_params_fixture: Callable[..., ChunkParams],
) -> None:
    table = "| a | b |\n| --- | --- |\n| 1 | 2 |\n| 3 | 4 |\n"
    text = f"before\n\n{table}\nafter after after after after\n"
    drafts = chunk(
        text,
        make_params_fixture(
            ChunkStrategy.MARKDOWN,
            size=50,
            overlap=0,
            min_size=20,
            max_size=500,
        ),
    )
    table_chunks = [draft for draft in drafts if table.strip() in draft.content]
    assert len(table_chunks) == 1
    assert table_chunks[0].content.strip() == table.strip()


def test_heading_path_stack(
    make_params_fixture: Callable[..., ChunkParams],
) -> None:
    text = "# A\n\n## B\n\nbody one\n\n# C\n\nbody two\n"
    drafts = chunk(text, make_params_fixture(ChunkStrategy.MARKDOWN, overlap=0))
    assert [draft.heading_path for draft in drafts] == ["A", "A > B", "C"]


def test_preamble_path_empty(
    make_params_fixture: Callable[..., ChunkParams],
) -> None:
    text = "preamble text\n\n# A\n\nbody\n"
    drafts = chunk(text, make_params_fixture(ChunkStrategy.AUTO, overlap=0))
    assert drafts[0].heading_path == ""
    assert drafts[-1].heading_path == "A"
