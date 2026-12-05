"""Golden-file chunking tests for //."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mcppaw_qdrant.chunking import chunk, chunker_fingerprint
from mcppaw_qdrant.chunking.validate import validate_and_normalize
from mcppaw_qdrant.domain.constants import UPLOAD_DEFAULT_LIMIT_BYTES
from mcppaw_qdrant.domain.enums import ChunkStrategy
from mcppaw_qdrant.domain.models import ChunkParams

DOCS = Path(__file__).resolve().parents[2] / "fixtures" / "docs"
GOLDEN = sorted(DOCS.glob("*.v1.json"))
STRATEGY_VALUES = {
    "auto": ChunkStrategy.AUTO,
    "markdown": ChunkStrategy.MARKDOWN,
    "paragraph": ChunkStrategy.PARAGRAPH,
    "fixed": ChunkStrategy.FIXED,
}


@pytest.mark.parametrize("golden_path", GOLDEN, ids=lambda path: path.name)
def test_golden_chunks(golden_path: Path) -> None:
    data = json.loads(golden_path.read_text(encoding="utf-8"))
    fixture = data["fixture"]
    strategy = STRATEGY_VALUES[data["strategy"]]
    params_data = data["params"]
    params = ChunkParams(
        strategy=strategy,
        size=params_data["size"],
        overlap=params_data["overlap"],
        min_size=params_data["min"],
        max_size=params_data["max"],
        separators=tuple(params_data["separators"]),
    )
    assert chunker_fingerprint(params) == params_data["chunker_fingerprint"]

    document = validate_and_normalize(
        filename=fixture,
        content=(DOCS / fixture).read_bytes(),
        max_bytes=UPLOAD_DEFAULT_LIMIT_BYTES,
    )
    text = document.normalized.text
    drafts = chunk(text, params)
    expected = data["chunks"]
    assert len(drafts) == len(expected)
    for draft, record in zip(drafts, expected, strict=True):
        assert draft.chunk_index == record["chunk_index"]
        assert draft.content_hash == record["content_hash"]
        assert draft.start_offset == record["start_offset"]
        assert draft.end_offset == record["end_offset"]
        assert draft.heading_path == record["heading_path"]
        assert draft.synthetic_prefix == record["synthetic_prefix"]
        assert draft.char_count == draft.end_offset - draft.start_offset
        assert len(draft.content) <= params.max_size
        if not draft.synthetic_prefix:
            assert text[draft.start_offset : draft.end_offset] == draft.content
