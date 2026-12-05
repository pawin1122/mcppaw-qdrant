"""Architecture test: the tool surface is exactly the nine frozen tools."""

from __future__ import annotations

from mcppaw_qdrant.tools.registry import TOOL_SPECS

_EXPECTED_TOOLS = (
    "upload_document",
    "add_text",
    "search",
    "read_document",
    "download_document",
    "delete_document",
    "find_documents",
    "list_documents",
    "get_stats",
)
_COMPOUND_MARKERS = (
    "_and_",
    "batch",
    "combined",
    "composite",
    "copy",
    "move",
    "rename",
    "replace",
    "update",
    "upsert",
)


def test_no_compound_tools() -> None:
    names = tuple(spec.name for spec in TOOL_SPECS)
    assert names == _EXPECTED_TOOLS
    assert len(set(names)) == len(_EXPECTED_TOOLS)

    for spec in TOOL_SPECS:
        assert spec.handler_name == spec.name, (
            f"tool must map to exactly one handler: {spec.name}"
        )
        lowered = spec.name.lower()
        assert not any(marker in lowered for marker in _COMPOUND_MARKERS), (
            f"compound tool name not allowed: {spec.name}"
        )
