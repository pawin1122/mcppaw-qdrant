""": frozen input/output schema snapshots for the nine tools."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import jsonschema  # type: ignore[import-untyped]

from mcppaw_qdrant.tools.registry import TOOL_SPECS
from mcppaw_qdrant.tools.schemas import tool_input_schema, tool_output_schema

_SNAPSHOT_DIR = Path(__file__).resolve().parent / "schemas"


def _load(name: str) -> dict[str, Any]:
    path = _SNAPSHOT_DIR / name
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def test_tool_input_schema_snapshots() -> None:
    for spec in TOOL_SPECS:
        assert tool_input_schema(spec.input_model) == _load(
            f"{spec.name}.input.json"
        )


def test_tool_output_schema_snapshots() -> None:
    for spec in TOOL_SPECS:
        schema = tool_output_schema(spec)
        assert schema["type"] == "object"
        assert isinstance(schema["$defs"], dict)
        assert isinstance(schema["anyOf"], list)
        assert len(schema["anyOf"]) == 2
        assert schema == _load(f"{spec.name}.output.json")


def test_tool_output_schemas_are_valid_json_schema() -> None:
    for spec in TOOL_SPECS:
        jsonschema.Draft202012Validator.check_schema(tool_output_schema(spec))


_MCP_TOOL_OUTPUT_SHAPE: dict[str, Any] = {
    "type": "object",
    "required": ["type"],
    "properties": {"type": {"const": "object"}},
}


def test_tool_output_schemas_match_mcp_tool_shape() -> None:
    for spec in TOOL_SPECS:
        jsonschema.validate(tool_output_schema(spec), _MCP_TOOL_OUTPUT_SHAPE)


def _success_data_model(schema: dict[str, Any]) -> dict[str, Any]:
    defs = schema["$defs"]
    assert isinstance(defs, dict)
    for branch in schema["anyOf"]:
        name = branch["$ref"].rsplit("/", 1)[-1]
        if not name.startswith("SuccessEnvelope_"):
            continue
        envelope = cast(dict[str, Any], defs[name])
        data_ref = envelope["properties"]["data"]["$ref"]
        return cast(dict[str, Any], defs[data_ref.rsplit("/", 1)[-1]])
    raise AssertionError("SuccessEnvelope branch not found")


def test_output_data_schemas_are_non_empty_objects() -> None:
    for spec in TOOL_SPECS:
        data = _success_data_model(tool_output_schema(spec))
        if data.get("type") == "object":
            assert data["additionalProperties"] is False
            assert data.get("properties")
            assert data.get("required")
        else:
            # ReadDocumentData/DownloadDocumentData are RootModel unions.
            assert data.get("anyOf") or data.get("oneOf")


def test_upload_and_add_text_output_shape() -> None:
    required = {
        "knowledge_base",
        "collection",
        "document_id",
        "filename",
        "title",
        "source",
        "tags",
        "chunk_count",
        "status",
        "size_bytes",
        "normalized_bytes",
        "content_hash",
        "created_at",
        "updated_at",
    }
    for tool_name, model_name in (
        ("upload_document", "UploadDocumentData"),
        ("add_text", "AddTextData"),
    ):
        schema = tool_output_schema(next(s for s in TOOL_SPECS if s.name == tool_name))
        data = _success_data_model(schema)
        assert data["title"] == model_name
        properties = data["properties"]
        assert set(properties) == required | {"duplicate"}
        assert set(data["required"]) == required
        assert properties["status"]["const"] == "ready"
        assert properties["chunk_count"]["minimum"] == 1
        assert properties["size_bytes"]["minimum"] == 0
        assert properties["normalized_bytes"]["minimum"] == 0
        assert properties["duplicate"]["anyOf"][0]["type"] == "boolean"
        assert properties["duplicate"]["anyOf"][1]["type"] == "null"


def test_snapshot_files_are_complete() -> None:
    expected = {
        f"{spec.name}.{kind}.json"
        for spec in TOOL_SPECS
        for kind in ("input", "output")
    }
    actual = {path.name for path in _SNAPSHOT_DIR.glob("*.json")}
    assert actual == expected
