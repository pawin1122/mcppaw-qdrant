"""MCP tool schemas, envelopes, registry, and descriptions."""

from __future__ import annotations

from mcppaw_qdrant.tools.context import ToolCallContext
from mcppaw_qdrant.tools.envelope import ToolOutcome, compact_json, failure, success
from mcppaw_qdrant.tools.errors import map_error
from mcppaw_qdrant.tools.handlers import ToolHandlers
from mcppaw_qdrant.tools.registry import (
    TOOL_SPECS,
    ToolAnnotationsSpec,
    ToolSpec,
    get_spec,
)

__all__ = [
    "TOOL_SPECS",
    "ToolAnnotationsSpec",
    "ToolCallContext",
    "ToolHandlers",
    "ToolOutcome",
    "ToolSpec",
    "compact_json",
    "failure",
    "get_spec",
    "map_error",
    "success",
]
