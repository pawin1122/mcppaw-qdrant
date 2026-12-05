"""Generate deterministic chunking golden files for //.

Run manually when fixtures/parameters change:
    uv run python tests/fixtures/generators/gen_chunk_golden.py

Outputs are UTF-8, LF, sort_keys=True; tests only read them.
"""

from __future__ import annotations

import json
from pathlib import Path

from mcppaw_qdrant.chunking import chunk, chunker_fingerprint
from mcppaw_qdrant.chunking.validate import validate_and_normalize
from mcppaw_qdrant.domain.constants import UPLOAD_DEFAULT_LIMIT_BYTES
from mcppaw_qdrant.domain.enums import ChunkStrategy
from mcppaw_qdrant.domain.models import ChunkParams

ROOT = Path(__file__).resolve().parents[3]
DOCS = ROOT / "tests" / "fixtures" / "docs"
SEPARATORS = ("\n\n", "\n", "。", "！", "？", "；", ". ", "! ", "? ", "; ")
FIXTURES = ("meeting-notes.md", "notes.txt", "long-document.md")
STRATEGIES = (
    ChunkStrategy.AUTO,
    ChunkStrategy.MARKDOWN,
    ChunkStrategy.PARAGRAPH,
    ChunkStrategy.FIXED,
)


def _params(strategy: ChunkStrategy) -> ChunkParams:
    return ChunkParams(
        strategy=strategy,
        size=800,
        overlap=120,
        min_size=100,
        max_size=2000,
        separators=SEPARATORS,
    )


def _golden(filename: str, strategy: ChunkStrategy) -> dict[str, object]:
    path = DOCS / filename
    document = validate_and_normalize(
        filename=filename,
        content=path.read_bytes(),
        max_bytes=UPLOAD_DEFAULT_LIMIT_BYTES,
    )
    params = _params(strategy)
    drafts = chunk(document.normalized.text, params)
    again = chunk(document.normalized.text, params)
    assert [item.model_dump() for item in drafts] == [
        item.model_dump() for item in again
    ]
    return {
        "fixture": filename,
        "strategy": strategy.value,
        "params": {
            "size": params.size,
            "overlap": params.overlap,
            "min": params.min_size,
            "max": params.max_size,
            "separators": list(params.separators),
            "chunker_fingerprint": chunker_fingerprint(params),
        },
        "chunks": [
            {
                "chunk_index": draft.chunk_index,
                "content_hash": draft.content_hash,
                "start_offset": draft.start_offset,
                "end_offset": draft.end_offset,
                "heading_path": draft.heading_path,
                "synthetic_prefix": draft.synthetic_prefix,
            }
            for draft in drafts
        ],
    }


def main() -> None:
    for filename in FIXTURES:
        stem = filename.rsplit(".", 1)[0]
        for strategy in STRATEGIES:
            output = DOCS / f"{stem}.{strategy.value}.v1.json"
            payload = json.dumps(
                _golden(filename, strategy),
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
            )
            output.write_text(payload + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
