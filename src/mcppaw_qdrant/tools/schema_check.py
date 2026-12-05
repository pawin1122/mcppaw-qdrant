"""Structural self-checks for the frozen MCP tool schemas (0.1.8 fix).

The checker is a pure function over ``TOOL_SPECS``: it does not touch the
network, the filesystem or any runtime state, so doctor can use it offline.
"""

from __future__ import annotations

from typing import Any

from mcppaw_qdrant.tools.registry import TOOL_SPECS
from mcppaw_qdrant.tools.schemas import tool_input_schema, tool_output_schema

_EXPECTED_OUTPUT_BRANCHES = 2


def _violations_for_spec(
    name: str,
    input_schema: dict[str, Any],
    output_schema: dict[str, Any],
) -> list[str]:
    violations: list[str] = []
    if input_schema.get("type") != "object":
        violations.append(f"{name}: inputSchema 根 type 不是 object")
    if output_schema.get("type") != "object":
        violations.append(f"{name}: outputSchema 根 type 不是 object")
    if not isinstance(output_schema.get("$defs"), dict):
        violations.append(f"{name}: outputSchema 缺少 $defs")
    branches = output_schema.get("anyOf")
    if not isinstance(branches, list) or len(branches) != _EXPECTED_OUTPUT_BRANCHES:
        violations.append(f"{name}: outputSchema 的 anyOf 不是 2 个分支")
    return violations


def tool_schema_violations() -> list[str]:
    """Return readable problems across all tool schemas (empty list = healthy)."""

    violations: list[str] = []
    for spec in TOOL_SPECS:
        violations.extend(
            _violations_for_spec(
                spec.name,
                tool_input_schema(spec.input_model),
                tool_output_schema(spec),
            )
        )
    return violations


__all__ = ["tool_schema_violations"]
