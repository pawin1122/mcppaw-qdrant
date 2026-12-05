"""Tool input/output schemas and schema helpers."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    RootModel,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    TypeAdapter,
)

from mcppaw_qdrant.domain.fingerprints import JSONValue
from mcppaw_qdrant.runtime.errors import ErrorCode

if TYPE_CHECKING:
    from mcppaw_qdrant.tools.registry import ToolSpec


def _rfc3339_us(value: datetime) -> str:
    """Serialize an aware datetime as RFC3339 UTC with fixed microseconds."""

    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


UtcDateTime = Annotated[
    datetime,
    PlainSerializer(_rfc3339_us, return_type=str, when_used="json"),
]
UuidStr = Annotated[
    str,
    Field(
        pattern=(
            r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
            r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
        )
    ),
]
HashHex = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
MetadataKey = Annotated[str, Field(min_length=1, max_length=64)]
MetadataString = Annotated[StrictStr, Field(max_length=1024)]
MetadataValue = StrictBool | StrictInt | StrictFloat | MetadataString | None
Tag = Annotated[str, Field(min_length=1, max_length=64)]


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _Output(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _ToolData(_Output):
    knowledge_base: str
    collection: str


FILENAME_PATTERN = r"^[^/\\\u0000-\u001F]{1,255}$"


class UploadDocumentInput(_Input):
    filename: Annotated[
        str,
        Field(min_length=1, max_length=255, pattern=FILENAME_PATTERN),
    ]
    content: Annotated[str, Field(max_length=8_388_608)]
    title: Annotated[str | None, Field(max_length=512)] = None
    source: Annotated[str | None, Field(max_length=512)] = None
    metadata: Annotated[
        dict[MetadataKey, MetadataValue],
        Field(max_length=32),
    ] = Field(default_factory=dict)
    tags: Annotated[
        list[Tag],
        Field(max_length=32, json_schema_extra={"uniqueItems": True}),
    ] = Field(default_factory=list)


class UploadDocumentData(_ToolData):
    document_id: UuidStr
    filename: str
    title: str
    source: str
    tags: list[str]
    chunk_count: Annotated[int, Field(ge=1)]
    status: Literal["ready"]
    size_bytes: Annotated[int, Field(ge=0)]
    normalized_bytes: Annotated[int, Field(ge=0)]
    content_hash: HashHex
    created_at: UtcDateTime
    updated_at: UtcDateTime
    duplicate: Annotated[
        bool | None,
        Field(exclude_if=lambda value: value is None),
    ] = None


class AddTextInput(_Input):
    text: Annotated[str, Field(max_length=8_388_608)]
    title: Annotated[str | None, Field(max_length=512)] = None
    source: Annotated[str | None, Field(max_length=512)] = None
    metadata: Annotated[
        dict[MetadataKey, MetadataValue],
        Field(max_length=32),
    ] = Field(default_factory=dict)
    tags: Annotated[
        list[Tag],
        Field(max_length=32, json_schema_extra={"uniqueItems": True}),
    ] = Field(default_factory=list)


class AddTextData(UploadDocumentData):
    pass


class SearchInput(_Input):
    query: Annotated[str, Field(min_length=1, max_length=4000)]
    top_k: Annotated[int | None, Field(ge=1, le=50)] = None
    candidate_limit: Annotated[int | None, Field(ge=1, le=200)] = None
    rerank_candidate_limit: Annotated[int | None, Field(ge=1, le=100)] = None


class SearchHit(_Output):
    document_id: UuidStr
    filename: str
    title: str
    source: str
    tags: list[str]
    chunk_index: Annotated[int, Field(ge=0)]
    content: str
    score: float
    vector_score: float
    rerank_score: float | None
    rerank_applied: bool
    rerank_model: str | None
    rerank_fallback_used: bool


class SearchData(_ToolData):
    results: list[SearchHit]
    count: Annotated[int, Field(ge=0)]
    top_k: int
    candidate_limit: int
    rerank_candidate_limit: int
    rerank_enabled: bool
    rerank_applied: bool
    rerank_model: str | None
    rerank_fallback_used: bool
    rerank_degraded: bool
    rerank_skip_reason: Literal["disabled", "no_candidates", "degraded"] | None
    rerank_failure_code: str | None


class ReadDocumentInput(_Input):
    document_id: UuidStr | None = None
    filename: Annotated[
        str | None,
        Field(
            min_length=1,
            max_length=255,
            pattern=r"^[^\u0000-\u001F]{1,255}$",
        ),
    ] = None
    page_size: Annotated[int | None, Field(ge=4096, le=262144)] = None
    cursor: Annotated[str | None, Field(max_length=4096)] = None


class ReadRef(_Output):
    document_id: UuidStr | None
    filename: str | None


class ReadDocumentBody(_Output):
    document_id: UuidStr
    filename: str
    title: str
    source: str
    tags: list[str]
    metadata: dict[str, MetadataValue]
    size_bytes: int
    normalized_bytes: int
    content_hash: HashHex
    hash_algorithm: Literal["sha256"]
    chunk_count: int
    created_at: UtcDateTime
    updated_at: UtcDateTime
    status: Literal["ready"]
    content: str
    encoding: Literal["utf-8"]
    mime_type: str
    page_index: Annotated[int, Field(ge=1)]
    page_bytes: int
    total_chars: int
    total_bytes: int
    has_more: bool
    next_cursor: str | None


class ReadDocumentState(_Output):
    state: Literal["document"]
    knowledge_base: str
    collection: str
    document: ReadDocumentBody


class ReadCandidatesState(_Output):
    state: Literal["candidates"]
    knowledge_base: str
    collection: str
    ref: ReadRef
    candidates: list[DocumentSummary]
    count: int
    has_more: bool
    message: str


class ReadNotFoundState(_Output):
    state: Literal["NOT_FOUND"]
    knowledge_base: str
    collection: str
    ref: ReadRef
    message: str


ReadUnion = Annotated[
    ReadDocumentState | ReadCandidatesState | ReadNotFoundState,
    Field(discriminator="state"),
]


class ReadDocumentData(RootModel[ReadUnion]):
    pass


class DownloadDocumentInput(_Input):
    document_id: UuidStr
    page_size: Annotated[int | None, Field(ge=4096, le=262144)] = None
    cursor: Annotated[str | None, Field(max_length=4096)] = None


class DownloadDocumentState(_Output):
    state: Literal["document"]
    knowledge_base: str
    collection: str
    document_id: UuidStr
    filename: str
    title: str
    content: str
    encoding: Literal["utf-8"]
    mime_type: str
    size_bytes: int
    normalized_bytes: int
    content_hash: HashHex
    hash_algorithm: Literal["sha256"]
    page_index: Annotated[int, Field(ge=1)]
    page_bytes: int
    total_chars: int
    total_bytes: int
    has_more: bool
    next_cursor: str | None


class DownloadNotFoundState(_Output):
    state: Literal["NOT_FOUND"]
    knowledge_base: str
    collection: str
    document_id: UuidStr
    message: str


DownloadUnion = Annotated[
    DownloadDocumentState | DownloadNotFoundState,
    Field(discriminator="state"),
]


class DownloadDocumentData(RootModel[DownloadUnion]):
    pass


class DeleteDocumentInput(_Input):
    document_id: UuidStr


class DeleteDocumentData(_ToolData):
    document_id: UuidStr
    deleted: bool
    existed_before: bool
    chunks_before: Annotated[int, Field(ge=0)] | None
    message: str


class DocumentSummary(_Output):
    document_id: UuidStr
    filename: str
    title: str
    source: str
    tags: list[str]
    size_bytes: Annotated[int, Field(ge=0)]
    normalized_bytes: Annotated[int, Field(ge=0)]
    chunk_count: Annotated[int, Field(ge=0)]
    created_at: UtcDateTime
    updated_at: UtcDateTime
    status: Literal["ready"]


class FindDocumentsInput(_Input):
    filename: Annotated[
        str | None,
        Field(
            min_length=1,
            max_length=255,
            pattern=r"^[^\u0000-\u001F]{1,255}$",
        ),
    ] = None
    title: Annotated[str | None, Field(min_length=1, max_length=512)] = None
    limit: Annotated[int | None, Field(ge=1, le=100)] = None


class FindDocumentsData(_ToolData):
    documents: list[DocumentSummary]
    count: Annotated[int, Field(ge=0)]
    limit: int
    has_more: bool
    truncated: bool


class ListDocumentsInput(_Input):
    limit: Annotated[int | None, Field(ge=1, le=100)] = None
    cursor: Annotated[str | None, Field(max_length=4096)] = None


class ListDocumentsData(_ToolData):
    documents: list[DocumentSummary]
    count: Annotated[int, Field(ge=0)]
    limit: int
    next_cursor: str | None
    has_more: bool
    truncated: bool
    truncated_reason: Literal["LIST_TIE_LIMIT"] | None


class GetStatsInput(_Input):
    pass


class DocumentsStats(_Output):
    ready: int
    processing: int
    failed: int
    deleting: int
    total: int


class ChunksStats(_Output):
    visible: int
    total: int


class EmbeddingStats(_Output):
    model: str
    dim: int
    fingerprint_short: str
    vector_name: str
    distance: Literal["Cosine", "Dot"]


class GetStatsData(_ToolData):
    schema_version: int
    payload_index_version: int
    program_version: str
    documents: DocumentsStats
    chunks: ChunksStats
    latest_ready_created_at: UtcDateTime | None
    latest_ready_updated_at: UtcDateTime | None
    embedding: EmbeddingStats
    chunker_fingerprint_short: str


class ErrorBody(_Output):
    code: ErrorCode
    message: str
    retryable: bool
    details: dict[str, JSONValue]


class SuccessEnvelope[T](BaseModel):
    model_config = ConfigDict(extra="forbid")

    ok: Literal[True]
    data: T


class ErrorEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ok: Literal[False]
    error: ErrorBody


def tool_input_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Return the frozen ``inputSchema`` for an input model."""

    schema = model.model_json_schema(mode="validation")
    properties = schema.get("properties")
    if isinstance(properties, dict):
        for field in properties.values():
            if isinstance(field, dict):
                field.pop("default", None)
    return schema


def tool_output_schema(spec: ToolSpec) -> dict[str, Any]:
    """Return the frozen ``outputSchema`` for a tool spec."""

    output_model = spec.output_model
    success_envelope = SuccessEnvelope[output_model]  # type: ignore[valid-type]
    envelope_type = success_envelope | ErrorEnvelope
    schema = TypeAdapter(envelope_type).json_schema(mode="serialization")
    # MCP requires ``outputSchema`` to be an object schema; pydantic emits only
    # ``$defs``/``anyOf`` for a union, so restore the root type explicitly.
    if schema.get("type") != "object":
        schema = {"type": "object", **schema}
    return schema
