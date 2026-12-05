"""Schema self-check tests: regression guard for the 0.1.8 outputSchema fix."""

from __future__ import annotations

from typing import Any

import pytest

from mcppaw_qdrant.tools import schema_check
from mcppaw_qdrant.tools.schema_check import tool_schema_violations


def test_all_tool_schemas_are_healthy() -> None:
    assert tool_schema_violations() == []


def test_missing_output_root_type_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake(spec: object) -> dict[str, Any]:
        return {
            "$defs": {},
            "anyOf": [{"$ref": "#/$defs/A"}, {"$ref": "#/$defs/B"}],
        }

    monkeypatch.setattr(schema_check, "tool_output_schema", fake)
    violations = tool_schema_violations()
    assert violations
    assert any("outputSchema 根 type 不是 object" in item for item in violations)


def test_missing_anyof_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake(spec: object) -> dict[str, Any]:
        return {"type": "object", "$defs": {}}

    monkeypatch.setattr(schema_check, "tool_output_schema", fake)
    violations = tool_schema_violations()
    assert violations
    assert any("anyOf 不是 2 个分支" in item for item in violations)


def test_missing_defs_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake(spec: object) -> dict[str, Any]:
        return {
            "type": "object",
            "anyOf": [{"$ref": "#/$defs/A"}, {"$ref": "#/$defs/B"}],
        }

    monkeypatch.setattr(schema_check, "tool_output_schema", fake)
    violations = tool_schema_violations()
    assert violations
    assert any("outputSchema 缺少 $defs" in item for item in violations)
