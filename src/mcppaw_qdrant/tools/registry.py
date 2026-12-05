"""Frozen tool declarations; no MCP imports."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from pydantic import BaseModel

from mcppaw_qdrant.tools.descriptions import TOOL_DESCRIPTIONS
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
)


@dataclass(frozen=True, slots=True)
class ToolAnnotationsSpec:
    read_only_hint: bool
    destructive_hint: bool
    idempotent_hint: bool
    open_world_hint: bool


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    handler_name: str
    annotations: ToolAnnotationsSpec
    description: str


TOOL_SPECS: Final[tuple[ToolSpec, ...]] = (
    ToolSpec(
        name="upload_document",
        input_model=UploadDocumentInput,
        output_model=UploadDocumentData,
        handler_name="upload_document",
        annotations=ToolAnnotationsSpec(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=False,
        ),
        description=TOOL_DESCRIPTIONS["upload_document"],
    ),
    ToolSpec(
        name="add_text",
        input_model=AddTextInput,
        output_model=AddTextData,
        handler_name="add_text",
        annotations=ToolAnnotationsSpec(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=False,
        ),
        description=TOOL_DESCRIPTIONS["add_text"],
    ),
    ToolSpec(
        name="search",
        input_model=SearchInput,
        output_model=SearchData,
        handler_name="search",
        annotations=ToolAnnotationsSpec(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
        description=TOOL_DESCRIPTIONS["search"],
    ),
    ToolSpec(
        name="read_document",
        input_model=ReadDocumentInput,
        output_model=ReadDocumentData,
        handler_name="read_document",
        annotations=ToolAnnotationsSpec(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
        description=TOOL_DESCRIPTIONS["read_document"],
    ),
    ToolSpec(
        name="download_document",
        input_model=DownloadDocumentInput,
        output_model=DownloadDocumentData,
        handler_name="download_document",
        annotations=ToolAnnotationsSpec(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
        description=TOOL_DESCRIPTIONS["download_document"],
    ),
    ToolSpec(
        name="delete_document",
        input_model=DeleteDocumentInput,
        output_model=DeleteDocumentData,
        handler_name="delete_document",
        annotations=ToolAnnotationsSpec(
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=True,
            open_world_hint=False,
        ),
        description=TOOL_DESCRIPTIONS["delete_document"],
    ),
    ToolSpec(
        name="find_documents",
        input_model=FindDocumentsInput,
        output_model=FindDocumentsData,
        handler_name="find_documents",
        annotations=ToolAnnotationsSpec(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
        description=TOOL_DESCRIPTIONS["find_documents"],
    ),
    ToolSpec(
        name="list_documents",
        input_model=ListDocumentsInput,
        output_model=ListDocumentsData,
        handler_name="list_documents",
        annotations=ToolAnnotationsSpec(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
        description=TOOL_DESCRIPTIONS["list_documents"],
    ),
    ToolSpec(
        name="get_stats",
        input_model=GetStatsInput,
        output_model=GetStatsData,
        handler_name="get_stats",
        annotations=ToolAnnotationsSpec(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
        description=TOOL_DESCRIPTIONS["get_stats"],
    ),
)


def get_spec(name: str) -> ToolSpec:
    """Return the frozen spec for *name*; unknown names raise ``KeyError``."""

    for spec in TOOL_SPECS:
        if spec.name == name:
            return spec
    raise KeyError(name)
