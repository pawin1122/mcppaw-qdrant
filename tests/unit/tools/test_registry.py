"""Tool registry tests (step 3)."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from mcppaw_qdrant.tools.descriptions import TOOL_DESCRIPTIONS
from mcppaw_qdrant.tools.registry import TOOL_SPECS, ToolAnnotationsSpec, get_spec
from mcppaw_qdrant.tools.schemas import (
    AddTextData,
    AddTextInput,
    DeleteDocumentData,
    DeleteDocumentInput,
    DownloadDocumentData,
    DownloadDocumentInput,
    FindDocumentsData,
    FindDocumentsInput,
    GetStatsData,
    GetStatsInput,
    ListDocumentsData,
    ListDocumentsInput,
    ReadDocumentData,
    ReadDocumentInput,
    SearchData,
    SearchInput,
    UploadDocumentData,
    UploadDocumentInput,
    tool_input_schema,
    tool_output_schema,
)

_EXPECTED: dict[str, tuple[type[BaseModel], type[BaseModel], ToolAnnotationsSpec]] = {
    "upload_document": (
        UploadDocumentInput,
        UploadDocumentData,
        ToolAnnotationsSpec(False, False, False, False),
    ),
    "add_text": (
        AddTextInput,
        AddTextData,
        ToolAnnotationsSpec(False, False, False, False),
    ),
    "search": (
        SearchInput,
        SearchData,
        ToolAnnotationsSpec(True, False, True, False),
    ),
    "read_document": (
        ReadDocumentInput,
        ReadDocumentData,
        ToolAnnotationsSpec(True, False, True, False),
    ),
    "download_document": (
        DownloadDocumentInput,
        DownloadDocumentData,
        ToolAnnotationsSpec(True, False, True, False),
    ),
    "delete_document": (
        DeleteDocumentInput,
        DeleteDocumentData,
        ToolAnnotationsSpec(False, True, True, False),
    ),
    "find_documents": (
        FindDocumentsInput,
        FindDocumentsData,
        ToolAnnotationsSpec(True, False, True, False),
    ),
    "list_documents": (
        ListDocumentsInput,
        ListDocumentsData,
        ToolAnnotationsSpec(True, False, True, False),
    ),
    "get_stats": (
        GetStatsInput,
        GetStatsData,
        ToolAnnotationsSpec(True, False, True, False),
    ),
}


def test_tool_specs_names_and_order() -> None:
    assert tuple(spec.name for spec in TOOL_SPECS) == tuple(_EXPECTED)


def test_tool_specs_models_and_annotations() -> None:
    for spec in TOOL_SPECS:
        input_model, output_model, annotations = _EXPECTED[spec.name]
        assert spec.input_model is input_model
        assert spec.output_model is output_model
        assert spec.handler_name == spec.name
        assert spec.annotations == annotations


def test_tool_descriptions_are_wired_from_the_frozen_map() -> None:
    for spec in TOOL_SPECS:
        assert spec.description == TOOL_DESCRIPTIONS[spec.name]


def test_get_spec_returns_same_frozen_instance() -> None:
    assert get_spec("search") is TOOL_SPECS[2]


def test_get_spec_unknown_raises_key_error() -> None:
    with pytest.raises(KeyError):
        get_spec("replace_document")


def test_no_compound_tools() -> None:
    names = {spec.name for spec in TOOL_SPECS}
    assert len(names) == 9
    for name in names:
        assert "replace" not in name
        assert "update" not in name
        assert "rename" not in name


def test_input_schema_is_object_and_forbids_extra() -> None:
    for spec in TOOL_SPECS:
        schema = tool_input_schema(spec.input_model)
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False


def test_output_schemas_have_object_root_type() -> None:
    for spec in TOOL_SPECS:
        schema = tool_output_schema(spec)
        assert schema["type"] == "object"
        assert isinstance(schema["$defs"], dict)
        assert isinstance(schema["anyOf"], list)
        assert len(schema["anyOf"]) == 2


def test_output_schema_has_two_ref_branches() -> None:
    schema = tool_output_schema(get_spec("get_stats"))
    branches = schema["anyOf"]
    assert isinstance(branches, list)
    assert len(branches) == 2
    defs = schema["$defs"]
    assert isinstance(defs, dict)
    for branch in branches:
        ref = branch["$ref"]
        target = defs[ref.rsplit("/", 1)[-1]]
        assert target["additionalProperties"] is False
