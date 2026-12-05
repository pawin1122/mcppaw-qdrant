"""Upload/add_text workflow, writer fencing, and failure cleanup.

The workflow owns the processing -> ready transition.  It never talks to
channels directly: embedding work goes through the injected vectorization port,
and all storage work goes through ``VectorRepository``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal, Protocol, runtime_checkable

from mcppaw_qdrant.chunking import (
    chunk,
    chunker_fingerprint,
    validate_and_normalize,
    validate_text,
    virtual_filename,
)
from mcppaw_qdrant.config.collection import resolve_collection
from mcppaw_qdrant.config.dataspace import (
    build_fingerprint_from_config,
    resolve_dataspace,
)
from mcppaw_qdrant.config.models import AppConfig
from mcppaw_qdrant.domain.constants import (
    CHUNKER_VERSION,
    MCP_HTTP_MAX_BODY_BYTES,
    PAYLOAD_INDEX_VERSION,
    QDRANT_MAX_REQUEST_BYTES,
    UPLOAD_DEFAULT_LIMIT_BYTES,
)
from mcppaw_qdrant.domain.dto import CollectionContext
from mcppaw_qdrant.domain.enums import CollectionState, DocumentStatus, RecordType
from mcppaw_qdrant.domain.ids import (
    canonical_uuid,
    chunk_point_id,
    content_hash,
    document_id_for,
)
from mcppaw_qdrant.domain.models import (
    ChunkDraft,
    ChunkParams,
    ChunkRecord,
    DataSpaceIdentity,
    DocumentError,
    DocumentPatch,
    DocumentRecord,
    ManifestRecord,
    MetadataValue,
)
from mcppaw_qdrant.domain.text import ascii_lower, nfc_trim
from mcppaw_qdrant.lifecycle.dto import (
    AddTextRequest,
    UploadDocumentRequest,
    UploadResult,
)
from mcppaw_qdrant.runtime.clock import Clock
from mcppaw_qdrant.runtime.errors import (
    ChannelError,
    ChunkingError,
    CompatibilityError,
    ConflictError,
    DuplicateError,
    ErrorCode,
    FileTooLargeError,
    InvalidArgumentError,
    McpawError,
    StorageError,
    UnsupportedEncodingError,
    render_message,
)
from mcppaw_qdrant.runtime.ids import IdGenerator
from mcppaw_qdrant.storage.ports import ChunkFilter, ManifestFactory, VectorRepository

_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_HEADING_RE = re.compile(r"^ {0,3}#{1,6}[ \t]+(.*?)\s*$")
_TITLE_MAX = 512
_SOURCE_MAX = 512
_TAG_MAX = 64
_TAGS_MAX = 32
_METADATA_KEYS_MAX = 32
_METADATA_KEY_MAX = 64
_METADATA_STRING_MAX = 1024
_METADATA_JSON_MAX = 8192
_SERIALIZED_WARN_BYTES = MCP_HTTP_MAX_BODY_BYTES
_SERIALIZED_MAX_BYTES = QDRANT_MAX_REQUEST_BYTES
_COMMIT_ATTEMPTS = 8
_SCROLL_LIMIT = 256


class EmbeddedChunkPort(Protocol):
    """The subset of ``retrieval.vectorization.EmbeddedChunk`` used here."""

    draft: ChunkDraft
    vector: Sequence[float]


class VectorizationPort(Protocol):
    """Frozen structural interface to 's ``VectorizationService``."""

    async def embed_chunks(self, drafts: Sequence[ChunkDraft]) -> Sequence[EmbeddedChunkPort]: ...

    async def probe_dim(self) -> int: ...

    def refresh_provider(self, *, embedding_dim_override: int) -> None: ...


@runtime_checkable
class _ConditionalClaimRepository(Protocol):
    """Private CAS extension; absent from the public 25-method port."""

    async def claim_processing_document(
        self,
        doc: DocumentRecord,
        *,
        retry_from: DocumentRecord | None = None,
    ) -> DocumentRecord | None: ...


class _FenceLost(Exception):
    """The writer no longer owns the processing document."""


@dataclass(frozen=True)
class _DedupAction:
    kind: Literal["new", "duplicate", "retry"]
    existing: DocumentRecord | None = None


def _short_hex(value: str) -> str:
    return value[:12]


def _serialized_payload_size(doc: DocumentRecord) -> int:
    payload = json.dumps(
        doc.model_dump(mode="json"),
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return len(payload.encode("utf-8"))


def _truncate_title(value: str) -> str:
    return value[:_TITLE_MAX]


def _first_markdown_title(text: str) -> str | None:
    fence_char: str | None = None
    fence_len = 0
    for line in text.splitlines():
        fence = _FENCE_RE.match(line)
        if fence_char is not None:
            if (
                fence is not None
                and fence.group(1)[0] == fence_char
                and len(fence.group(1)) >= fence_len
            ):
                fence_char = None
                fence_len = 0
            continue
        if fence is not None:
            fence_char = fence.group(1)[0]
            fence_len = len(fence.group(1))
            continue
        heading = _HEADING_RE.match(line)
        if heading is not None:
            title = heading.group(1).strip().rstrip("#").strip()
            if title:
                return title
    return None


def _filename_stem(filename: str) -> str:
    dot = filename.rfind(".")
    stem = filename[:dot] if dot >= 0 else filename
    return stem


def _resolve_upload_title(text: str, filename: str) -> str:
    title = _first_markdown_title(text)
    if title is None:
        title = _filename_stem(filename)
    if not title:
        title = "未命名文档"
    return _truncate_title(title)


def _resolve_text_title(text: str) -> str:
    for line in text.splitlines():
        title = line.lstrip("#").strip()
        if title:
            return _truncate_title(title)
    return "未命名文本"


def _normalize_title(value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise InvalidArgumentError(reason="invalid_title", field="title")
    title = nfc_trim(value)
    if not title:
        return None
    if len(title) > _TITLE_MAX:
        raise InvalidArgumentError(reason="too_long", field="title")
    return title


def _normalize_source(value: str | None, default: str) -> str:
    if value is None:
        return default
    if not isinstance(value, str):
        raise InvalidArgumentError(reason="invalid_source", field="source")
    source = value.strip()
    if not source:
        return default
    if len(source) > _SOURCE_MAX:
        raise InvalidArgumentError(reason="too_long", field="source")
    return source


def _normalize_tags(values: Sequence[str]) -> list[str]:
    if len(values) > _TAGS_MAX:
        raise InvalidArgumentError(reason="too_many_tags", field="tags")
    normalized: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, str):
            raise InvalidArgumentError(reason="invalid_tag", field="tags")
        tag = value.strip()
        if not tag:
            continue
        if len(tag) > _TAG_MAX:
            raise InvalidArgumentError(reason="too_long", field="tags")
        if tag in seen:
            continue
        seen.add(tag)
        normalized.append(tag)
    if len(normalized) > _TAGS_MAX:
        raise InvalidArgumentError(reason="too_many_tags", field="tags")
    return normalized


def _normalize_metadata(
    values: Mapping[str, MetadataValue],
) -> dict[str, MetadataValue]:
    if len(values) > _METADATA_KEYS_MAX:
        raise InvalidArgumentError(reason="too_many_metadata_keys", field="metadata")
    normalized: dict[str, MetadataValue] = {}
    for key, value in values.items():
        if not isinstance(key, str) or not 1 <= len(key) <= _METADATA_KEY_MAX:
            raise InvalidArgumentError(reason="invalid_metadata_key", field="metadata")
        if isinstance(value, str):
            if len(value) > _METADATA_STRING_MAX:
                raise InvalidArgumentError(reason="metadata_string_too_long", field="metadata")
        elif isinstance(value, float):
            if not math.isfinite(value):
                raise InvalidArgumentError(reason="non_finite_metadata_number", field="metadata")
        elif value is not None and not isinstance(value, (bool, int)):
            raise InvalidArgumentError(reason="invalid_metadata_value", field="metadata")
        normalized[key] = value
    try:
        serialized = json.dumps(
            normalized,
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise InvalidArgumentError(reason="invalid_metadata_value", field="metadata") from exc
    if len(serialized.encode("utf-8")) > _METADATA_JSON_MAX:
        raise InvalidArgumentError(reason="metadata_too_large", field="metadata")
    return normalized


class UploadWorkflow:
    """Upload/add_text orchestration for one configured collection."""

    def __init__(
        self,
        *,
        config: AppConfig,
        repo: VectorRepository,
        vectorization: VectorizationPort,
        chunk_params: ChunkParams,
        manifest_factory: ManifestFactory,
        clock: Clock,
        ids: IdGenerator,
        logger: logging.Logger,
        context: CollectionContext | None = None,
    ) -> None:
        self._config = config
        self._context = context or CollectionContext(
            knowledge_base=config.knowledge_base.name,
            collection=resolve_collection(
                knowledge_base_name=config.knowledge_base.name,
                override=config.qdrant.collection,
            ),
        )
        self._repo = repo
        self._vectorization = vectorization
        self._chunk_params = chunk_params
        self._manifest_factory = manifest_factory
        self._clock = clock
        self._ids = ids
        self._logger = logger
        self._identity: DataSpaceIdentity | None = None
        self._collection_state: CollectionState | None = None

    async def upload_document(self, request: UploadDocumentRequest) -> UploadResult:
        return await self._submit(request, is_text=False)

    async def add_text(self, request: AddTextRequest) -> UploadResult:
        return await self._submit(request, is_text=True)

    async def _submit(
        self,
        request: UploadDocumentRequest | AddTextRequest,
        *,
        is_text: bool,
    ) -> UploadResult:
        max_bytes = (
            self._config.upload.max_bytes
            if self._config.upload.max_bytes is not None
            else UPLOAD_DEFAULT_LIMIT_BYTES
        )
        if is_text:
            text_request = request
            assert isinstance(text_request, AddTextRequest)
            validated = validate_text(text=text_request.text, max_bytes=max_bytes)
        else:
            upload_request = request
            assert isinstance(upload_request, UploadDocumentRequest)
            try:
                raw = upload_request.content.encode("utf-8", errors="strict")
            except UnicodeEncodeError as exc:
                byte_offset = len(upload_request.content[: exc.start].encode("utf-8"))
                raise UnsupportedEncodingError(byte_offset=byte_offset) from exc
            validated = validate_and_normalize(
                filename=upload_request.filename,
                content=raw,
                max_bytes=max_bytes,
            )

        explicit_title = _normalize_title(request.title)
        source = _normalize_source(request.source, "text" if is_text else "upload")
        tags = _normalize_tags(request.tags)
        metadata = _normalize_metadata(request.metadata)

        normalized = validated.normalized
        text = normalized.text
        hash_hex = content_hash(text)
        if self._config.dedup.enabled:
            document_id = document_id_for(hash_hex)
        else:
            document_id = canonical_uuid(self._ids.uuid4())
        filename = validated.filename if not is_text else virtual_filename(document_id)
        title = explicit_title
        if title is None:
            title = _resolve_text_title(text) if is_text else _resolve_upload_title(text, filename)

        manifest = await self._ensure_writable_collection()
        fingerprint = manifest.embedding_fingerprint
        chunker_fp = chunker_fingerprint(self._chunk_params)

        existing: DocumentRecord | None = None
        if self._config.dedup.enabled:
            action = await self._dedup(document_id, hash_hex, chunker_fp)
            if action.kind == "duplicate":
                assert action.existing is not None
                return self._result(action.existing, duplicate=True)
            existing = action.existing

        now = self._clock.now_utc()
        writer_token = self._ids.writer_token()
        lease_expires_at = now + timedelta(milliseconds=self._config.processing.stale_timeout)
        document = DocumentRecord(
            record_type=RecordType.DOCUMENT,
            schema_version=manifest.schema_version,
            document_id=document_id,
            knowledge_base=self._context.knowledge_base,
            filename=filename,
            filename_lower=ascii_lower(filename),
            title=title,
            title_lower=ascii_lower(nfc_trim(title)),
            source=source,
            metadata=metadata,
            tags=tags,
            content=text,
            content_hash=hash_hex,
            size_bytes=validated.size_bytes,
            normalized_bytes=normalized.normalized_bytes,
            status=DocumentStatus.PROCESSING,
            visible=False,
            chunk_count=0,
            embedding_model=fingerprint.model,
            embedding_dim=fingerprint.dim,
            embedding_fingerprint=fingerprint,
            embedding_fingerprint_hash=manifest.embedding_fingerprint_hash,
            chunker_version=CHUNKER_VERSION,
            chunker_fingerprint=chunker_fp,
            vector_name=manifest.vector_name,
            created_at=existing.created_at if existing is not None else now,
            updated_at=now,
            owner_instance_id=self._config.instance_id,
            writer_token=writer_token,
            lease_expires_at=lease_expires_at,
            heartbeat_at=now,
            deleting_at=None,
            error=None,
        )
        self._check_serialized_size(document)

        fence_lost = asyncio.Event()
        heartbeat: asyncio.Task[None] | None = None
        try:
            heartbeat = asyncio.create_task(
                self._heartbeat_loop(document_id, writer_token, fence_lost)
            )
            try:
                existing_ready = await self._write_processing(
                    document, writer_token, existing=existing
                )
                if existing_ready is not None:
                    return self._result(existing_ready, duplicate=True)
            except _FenceLost as exc:
                parent = await self._repo.get_document(document_id, include_content=False)
                if parent is not None and parent.status == DocumentStatus.READY:
                    if parent.chunker_fingerprint != chunker_fp:
                        raise self._chunker_mismatch(
                            chunker_fp, parent.chunker_fingerprint
                        ) from exc
                    drafts = chunk(text, self._chunk_params)
                    return await self._compensate_duplicate(parent, drafts, document_id)
                if parent is not None and parent.status == DocumentStatus.DELETING:
                    raise ConflictError(document_id=document_id, state="deleting") from exc
                if (
                    parent is not None
                    and parent.status == DocumentStatus.PROCESSING
                    and parent.writer_token != writer_token
                ):
                    raise ConflictError(document_id=document_id, state="processing") from exc
                raise
            self._check_fence(fence_lost)
            drafts = chunk(text, self._chunk_params)
            if not drafts:
                raise ChunkingError(reason="empty_output")
            await self._write_chunks(
                document=document,
                manifest=manifest,
                drafts=drafts,
                writer_token=writer_token,
                created_at=now,
                fence_lost=fence_lost,
            )
            self._check_fence(fence_lost)
            await self._cleanup_stale_chunks(document_id, len(drafts))
            await self._require_chunk_count(document_id, len(drafts))
            duplicate = await self._commit_ready(
                document_id=document_id,
                writer_token=writer_token,
                drafts=drafts,
                chunker_fp=chunker_fp,
                fence_lost=fence_lost,
            )
            if duplicate is not None:
                return duplicate
            await self._stop_heartbeat(heartbeat)
            heartbeat = None
            await self._make_visible(document_id, writer_token, len(drafts))
            await self._verify_commit(document_id, len(drafts))
            final = await self._repo.get_document(document_id, include_content=False)
            if final is None:
                raise self._qdrant_error("upsert")
            return self._result(final, duplicate=False)
        except _FenceLost as exc:
            conflict = ConflictError(document_id=document_id, state="processing")
            await self._fail_cleanup(document_id, writer_token, conflict)
            raise conflict from exc
        except McpawError as exc:
            await self._fail_cleanup(document_id, writer_token, exc)
            raise
        except Exception as exc:
            await self._fail_cleanup(document_id, writer_token, exc)
            raise
        finally:
            await self._stop_heartbeat(heartbeat)

    async def _ensure_writable_collection(self) -> ManifestRecord:
        collection = self._context.collection
        fingerprint = build_fingerprint_from_config(self._config, dim=self._config.embedding.dim)
        identity = resolve_dataspace(
            config=self._config,
            collection=collection,
            fingerprint=fingerprint,
        )
        if fingerprint.dim == 0:
            existing_dim = await self._repo.collection_dim()
            if existing_dim is not None:
                self._vectorization.refresh_provider(embedding_dim_override=existing_dim)
                fingerprint = build_fingerprint_from_config(self._config, dim=existing_dim)
                identity = resolve_dataspace(
                    config=self._config,
                    collection=collection,
                    fingerprint=fingerprint,
                )
                expected = self._manifest_factory(
                    identity=identity, embedding_fingerprint=fingerprint
                )
                state = await self._repo.ensure_collection(
                    identity,
                    auto_create=self._config.qdrant.auto_create,
                    expected_manifest=expected,
                )
            else:
                state = await self._repo.ensure_collection(
                    identity,
                    auto_create=self._config.qdrant.auto_create,
                    expected_manifest=None,
                )
                if state == CollectionState.PENDING_CREATE:
                    probed_dim = await self._vectorization.probe_dim()
                    self._vectorization.refresh_provider(embedding_dim_override=probed_dim)
                    fingerprint = build_fingerprint_from_config(self._config, dim=probed_dim)
                    identity = resolve_dataspace(
                        config=self._config,
                        collection=collection,
                        fingerprint=fingerprint,
                    )
                    expected = self._manifest_factory(
                        identity=identity, embedding_fingerprint=fingerprint
                    )
                    state = await self._repo.ensure_collection(
                        identity,
                        auto_create=True,
                        expected_manifest=expected,
                    )
        else:
            expected = self._manifest_factory(identity=identity, embedding_fingerprint=fingerprint)
            state = await self._repo.ensure_collection(
                identity,
                auto_create=self._config.qdrant.auto_create,
                expected_manifest=expected,
            )

        manifest = await self._repo.read_manifest()
        if state == CollectionState.READ_ONLY_INDEX_MISMATCH:
            actual = manifest.payload_index_version if manifest is not None else 0
            raise CompatibilityError(
                ErrorCode.SCHEMA_MISMATCH,
                render_message(
                    ErrorCode.SCHEMA_MISMATCH,
                    field="payload_index_version",
                    expected=PAYLOAD_INDEX_VERSION,
                    actual=actual,
                ),
                details={
                    "field": "payload_index_version",
                    "expected": PAYLOAD_INDEX_VERSION,
                    "actual": actual,
                },
            )
        if state == CollectionState.READ_ONLY_CHUNKER_MISMATCH:
            expected_chunker = chunker_fingerprint(self._chunk_params)
            actual_chunker = manifest.chunker_fingerprint if manifest is not None else "unknown"
            raise CompatibilityError(
                ErrorCode.CHUNKER_MISMATCH,
                render_message(
                    ErrorCode.CHUNKER_MISMATCH,
                    expected_short=_short_hex(expected_chunker),
                    actual_short=_short_hex(actual_chunker),
                ),
                details={
                    "expected_short": _short_hex(expected_chunker),
                    "actual_short": _short_hex(actual_chunker),
                },
            )
        if manifest is None:
            raise CompatibilityError(
                ErrorCode.MANIFEST_MISSING,
                render_message(ErrorCode.MANIFEST_MISSING, collection=collection),
                details={"collection": collection},
            )
        if state != CollectionState.READY:
            raise CompatibilityError(
                ErrorCode.COLLECTION_INCOMPATIBLE,
                render_message(
                    ErrorCode.COLLECTION_INCOMPATIBLE,
                    field="state",
                    expected=CollectionState.READY.value,
                    actual=state.value,
                ),
                details={
                    "field": "state",
                    "expected": CollectionState.READY.value,
                    "actual": state.value,
                },
            )
        self._identity = identity
        self._collection_state = state
        return manifest

    async def _dedup(
        self, document_id: str, content_hash_hex: str, chunker_fp: str
    ) -> _DedupAction:
        existing = await self._repo.get_document(document_id, include_content=False)
        if existing is None:
            return _DedupAction(kind="new")
        if existing.status == DocumentStatus.READY:
            if existing.chunker_fingerprint != chunker_fp:
                raise self._chunker_mismatch(chunker_fp, existing.chunker_fingerprint)
            if existing.chunk_count > 0 and existing.visible:
                return _DedupAction(kind="duplicate", existing=existing)
            raise DuplicateError(document_id=document_id)
        if existing.status == DocumentStatus.PROCESSING:
            now = self._clock.now_utc()
            lease = existing.lease_expires_at
            if lease is not None and now <= lease:
                raise ConflictError(document_id=document_id, state="processing")
            if existing.owner_instance_id == self._config.instance_id:
                return _DedupAction(kind="retry", existing=existing)
            self._logger.warning(
                "stale processing document owned by another instance: %s",
                document_id,
            )
            raise ConflictError(document_id=document_id, state="processing")
        if existing.status == DocumentStatus.FAILED:
            if existing.chunker_fingerprint != chunker_fp:
                raise self._chunker_mismatch(chunker_fp, existing.chunker_fingerprint)
            return _DedupAction(kind="retry", existing=existing)
        raise ConflictError(document_id=document_id, state="deleting")

    def _chunker_mismatch(self, expected: str, actual: str) -> CompatibilityError:
        return CompatibilityError(
            ErrorCode.CHUNKER_MISMATCH,
            render_message(
                ErrorCode.CHUNKER_MISMATCH,
                expected_short=_short_hex(expected),
                actual_short=_short_hex(actual),
            ),
            details={
                "expected_short": _short_hex(expected),
                "actual_short": _short_hex(actual),
            },
        )

    async def _write_processing(
        self,
        document: DocumentRecord,
        writer_token: str,
        *,
        existing: DocumentRecord | None = None,
    ) -> DocumentRecord | None:
        if isinstance(self._repo, _ConditionalClaimRepository):
            current = await self._repo.claim_processing_document(document, retry_from=existing)
            return self._classify_claim(current, document)
        # Compatibility path for test doubles that predate the private
        # CAS extension.  Production ``QdrantVectorRepository`` always takes the
        # conditional branch above; never use this path for a real deployment.
        return await self._write_processing_fallback(document, writer_token, existing=existing)

    def _classify_claim(
        self, current: DocumentRecord | None, document: DocumentRecord
    ) -> DocumentRecord | None:
        if current is None:
            return None
        if (
            current.status == DocumentStatus.PROCESSING
            and current.writer_token == document.writer_token
        ):
            return None
        if current.status == DocumentStatus.READY:
            if current.chunker_fingerprint != document.chunker_fingerprint:
                raise self._chunker_mismatch(
                    document.chunker_fingerprint, current.chunker_fingerprint
                )
            if current.chunk_count > 0 and current.visible:
                return current
            raise DuplicateError(document_id=document.document_id)
        if current.status == DocumentStatus.DELETING:
            raise ConflictError(document_id=document.document_id, state="deleting")
        if current.status == DocumentStatus.PROCESSING:
            raise ConflictError(document_id=document.document_id, state="processing")
        raise ConflictError(document_id=document.document_id, state=None)

    async def _write_processing_fallback(
        self,
        document: DocumentRecord,
        writer_token: str,
        *,
        existing: DocumentRecord | None = None,
    ) -> DocumentRecord | None:
        document_id = document.document_id
        pre = await self._repo.get_document(document_id, include_content=False)
        retry_base = False
        if pre is not None:
            if pre.status == DocumentStatus.READY:
                if pre.chunker_fingerprint != document.chunker_fingerprint:
                    raise self._chunker_mismatch(
                        document.chunker_fingerprint, pre.chunker_fingerprint
                    )
                if pre.chunk_count > 0 and pre.visible:
                    return pre
                raise DuplicateError(document_id=document_id)
            if pre.status == DocumentStatus.DELETING:
                raise ConflictError(document_id=document_id, state="deleting")
            retry_base = (
                existing is not None
                and pre.writer_token == existing.writer_token
                and pre.status in (DocumentStatus.FAILED, DocumentStatus.PROCESSING)
            )
            if pre.status == DocumentStatus.FAILED and not retry_base:
                raise ConflictError(document_id=document_id, state=None)
            if (
                pre.status == DocumentStatus.PROCESSING
                and pre.writer_token != writer_token
                and not retry_base
            ):
                raise ConflictError(document_id=document_id, state="processing")

        # A ready document may have become visible after the preflight read.
        # Never downgrade committed data: classify it and abandon this writer.
        # A legitimate failed/own-expired retry may still own visible rows from
        # its previous attempt; those are hidden/replaced by this attempt.
        if not retry_base:
            visible_chunks = await self._repo.count_chunks(document_id, True)
            if visible_chunks > 0:
                current = await self._repo.get_document(document_id, include_content=False)
                if current is not None and current.status == DocumentStatus.READY:
                    if current.chunker_fingerprint != document.chunker_fingerprint:
                        raise self._chunker_mismatch(
                            document.chunker_fingerprint, current.chunker_fingerprint
                        )
                    if current.chunk_count > 0 and current.visible:
                        return current
                    raise DuplicateError(document_id=document_id)
                if current is not None and current.status == DocumentStatus.DELETING:
                    raise ConflictError(document_id=document_id, state="deleting")
                raise ConflictError(document_id=document_id, state="processing")

        await self._repo.upsert_document(document)
        post = await self._repo.get_document(document_id, include_content=False)
        if (
            post is None
            or post.writer_token != writer_token
            or post.status != DocumentStatus.PROCESSING
        ):
            raise _FenceLost
        return None

    async def _write_chunks(
        self,
        *,
        document: DocumentRecord,
        manifest: ManifestRecord,
        drafts: Sequence[ChunkDraft],
        writer_token: str,
        created_at: datetime,
        fence_lost: asyncio.Event,
    ) -> None:
        batch_size = self._config.embedding.batch_size
        for start in range(0, len(drafts), batch_size):
            self._check_fence(fence_lost)
            batch = drafts[start : start + batch_size]
            embedded = await self._vectorization.embed_chunks(batch)
            if len(embedded) != len(batch):
                raise ChannelError(
                    ErrorCode.EMBEDDING_BAD_RESPONSE,
                    render_message(
                        ErrorCode.EMBEDDING_BAD_RESPONSE,
                        reason="count_mismatch",
                        source="embedding_response",
                    ),
                    details={
                        "reason": "count_mismatch",
                        "source": "embedding_response",
                    },
                )
            records = [
                ChunkRecord(
                    record_type=RecordType.CHUNK,
                    schema_version=manifest.schema_version,
                    document_id=document.document_id,
                    chunk_id=chunk_point_id(document.document_id, draft.chunk_index),
                    chunk_index=draft.chunk_index,
                    content=draft.content,
                    content_hash=draft.content_hash,
                    heading_path=draft.heading_path,
                    start_offset=draft.start_offset,
                    end_offset=draft.end_offset,
                    char_count=draft.char_count,
                    synthetic_prefix=draft.synthetic_prefix,
                    filename=document.filename,
                    title=document.title,
                    source=document.source,
                    tags=document.tags,
                    visible=False,
                    embedding_fingerprint_hash=manifest.embedding_fingerprint_hash,
                    chunker_version=manifest.chunker_version,
                    chunker_fingerprint=manifest.chunker_fingerprint,
                    vector_name=manifest.vector_name,
                    writer_token=writer_token,
                    created_at=created_at,
                    vector=[float(value) for value in item.vector],
                )
                for draft, item in zip(batch, embedded, strict=True)
            ]
            await self._repo.upsert_chunks(records)
            self._check_fence(fence_lost)

    async def _cleanup_stale_chunks(self, document_id: str, chunk_count: int) -> None:
        observed: list[ChunkRecord] = []
        offset: str | None = None
        try:
            while True:
                batch, offset = await self._repo.scroll_chunks(
                    ChunkFilter(document_id=document_id),
                    _SCROLL_LIMIT,
                    offset,
                )
                observed.extend(batch)
                if offset is None:
                    break
            keep = {chunk_point_id(document_id, index) for index in range(chunk_count)}
            stale = [record.chunk_id for record in observed if record.chunk_id not in keep]
            if stale:
                await self._repo.delete_chunk_points(stale)
        except McpawError as exc:
            raise self._qdrant_error("upsert") from exc

    async def _require_chunk_count(self, document_id: str, expected: int) -> None:
        try:
            actual = await self._repo.count_chunks(document_id, None)
        except McpawError as exc:
            raise self._qdrant_error("upsert") from exc
        if actual == expected:
            return
        try:
            actual = await self._repo.count_chunks(document_id, None)
        except McpawError as exc:
            raise self._qdrant_error("upsert") from exc
        if actual != expected:
            raise self._qdrant_error("upsert")

    async def _commit_ready(
        self,
        *,
        document_id: str,
        writer_token: str,
        drafts: Sequence[ChunkDraft],
        chunker_fp: str,
        fence_lost: asyncio.Event,
    ) -> UploadResult | None:
        for _ in range(_COMMIT_ATTEMPTS):
            self._check_fence(fence_lost)
            parent = await self._repo.get_document(document_id, include_content=False)
            if parent is None:
                await self._safe_delete_token_chunks(document_id, writer_token)
                raise ConflictError(document_id=document_id, state=None)
            if parent.status == DocumentStatus.READY:
                if parent.chunker_fingerprint != chunker_fp:
                    raise self._chunker_mismatch(chunker_fp, parent.chunker_fingerprint)
                return await self._compensate_duplicate(parent, drafts, document_id)
            if parent.status == DocumentStatus.PROCESSING:
                if parent.writer_token != writer_token:
                    await self._safe_delete_token_chunks(document_id, writer_token)
                    raise ConflictError(document_id=document_id, state="processing")
                patch = DocumentPatch(
                    status=DocumentStatus.READY,
                    visible=True,
                    chunk_count=len(drafts),
                    updated_at=self._clock.now_utc(),
                    lease_expires_at=None,
                    heartbeat_at=None,
                    error=None,
                )
                self._check_fence(fence_lost)
                if await self._repo.update_document(document_id, patch, writer_token=writer_token):
                    self._check_fence(fence_lost)
                    return None
                continue
            if parent.status == DocumentStatus.DELETING:
                await self._safe_delete_token_chunks(document_id, writer_token)
                raise ConflictError(document_id=document_id, state="deleting")
            await self._safe_delete_token_chunks(document_id, writer_token)
            raise ConflictError(document_id=document_id, state=None)
        raise self._qdrant_error("upsert")

    async def _compensate_duplicate(
        self,
        parent: DocumentRecord,
        drafts: Sequence[ChunkDraft],
        document_id: str,
    ) -> UploadResult:
        if parent.status != DocumentStatus.READY:
            raise ConflictError(document_id=document_id, state=None)
        current_chunker = chunker_fingerprint(self._chunk_params)
        if parent.chunker_fingerprint != current_chunker:
            raise self._chunker_mismatch(current_chunker, parent.chunker_fingerprint)
        point_ids = [chunk_point_id(document_id, draft.chunk_index) for draft in drafts]
        await self._repo.repair_chunk_commit(
            point_ids,
            writer_token=parent.writer_token,
            visible=True,
        )
        observed: list[ChunkRecord] = []
        offset: str | None = None
        while True:
            batch, offset = await self._repo.scroll_chunks(
                ChunkFilter(document_id=document_id),
                _SCROLL_LIMIT,
                offset,
            )
            observed.extend(batch)
            if offset is None:
                break
        groups = {
            record.writer_token for record in observed if record.writer_token != parent.writer_token
        }
        for token in groups:
            latest = await self._repo.get_document(document_id, include_content=False)
            if (
                latest is None
                or latest.status != DocumentStatus.READY
                or latest.writer_token != parent.writer_token
            ):
                break
            await self._repo.delete_chunks(document_id, writer_token=token)
        visible = await self._repo.count_chunks(document_id, True)
        if parent.chunk_count <= 0 or visible != parent.chunk_count:
            raise DuplicateError(document_id=document_id)
        return self._result(parent, duplicate=True)

    async def _make_visible(self, document_id: str, writer_token: str, expected: int) -> None:
        last_error: McpawError | None = None
        for _ in range(2):
            try:
                await self._repo.set_chunks_visibility(document_id, True, writer_token=writer_token)
                if await self._repo.count_chunks(document_id, True) == expected:
                    return
            except McpawError as exc:
                last_error = exc
        if isinstance(last_error, StorageError) and last_error.code == ErrorCode.QDRANT_TIMEOUT:
            raise StorageError(
                ErrorCode.QDRANT_TIMEOUT,
                render_message(
                    ErrorCode.QDRANT_TIMEOUT,
                    stage="upsert",
                    timeout_ms=self._config.qdrant.timeout_ms,
                ),
                retryable=True,
                details={
                    "stage": "upsert",
                    "timeout_ms": self._config.qdrant.timeout_ms,
                },
                cause=last_error,
            )
        raise StorageError(
            ErrorCode.QDRANT_ERROR,
            render_message(ErrorCode.QDRANT_ERROR, stage="upsert", http_status=None),
            retryable=True,
            details={"stage": "upsert"},
            cause=last_error,
        )

    async def _verify_commit(self, document_id: str, expected: int) -> None:
        document = await self._repo.get_document(document_id, include_content=False)
        if (
            document is None
            or document.status != DocumentStatus.READY
            or not document.visible
            or document.chunk_count != expected
        ):
            raise self._qdrant_error("upsert")
        try:
            visible = await self._repo.count_chunks(document_id, True)
            if visible == expected:
                return
            await self._repo.set_chunks_visibility(
                document_id, True, writer_token=document.writer_token
            )
            visible = await self._repo.count_chunks(document_id, True)
        except McpawError as exc:
            raise self._qdrant_error("upsert") from exc
        if visible != expected:
            raise self._qdrant_error("upsert")

    async def _heartbeat_loop(
        self,
        document_id: str,
        writer_token: str,
        fence_lost: asyncio.Event,
    ) -> None:
        interval_seconds = self._heartbeat_interval_ms() / 1000
        misses = 0
        while not fence_lost.is_set():
            await asyncio.sleep(interval_seconds)
            if fence_lost.is_set():
                return
            now = self._clock.now_utc()
            patch = DocumentPatch(
                heartbeat_at=now,
                lease_expires_at=now
                + timedelta(milliseconds=self._config.processing.stale_timeout),
            )
            try:
                ok = await self._repo.update_document(document_id, patch, writer_token=writer_token)
            except McpawError:
                self._logger.warning("heartbeat update failed for %s", document_id)
                ok = False
            if ok:
                misses = 0
            else:
                misses += 1
                if misses >= 2:
                    fence_lost.set()
                    return

    def _heartbeat_interval_ms(self) -> int:
        configured = self._config.processing.heartbeat_interval_ms
        if configured > 0:
            return configured
        return self._config.processing.stale_timeout // 3

    async def _fail_cleanup(
        self,
        document_id: str,
        writer_token: str,
        error: BaseException,
    ) -> None:
        try:
            current = await self._repo.get_document(document_id, include_content=False)
        except Exception:
            self._logger.warning("failure cleanup read failed for %s", document_id)
            return
        if (
            current is None
            or current.writer_token != writer_token
            or current.status != DocumentStatus.PROCESSING
        ):
            return
        now = self._clock.now_utc()
        if isinstance(error, McpawError):
            error_code = error.code.value
            error_message = error.message
            error_retryable = error.retryable
        else:
            error_code = ErrorCode.INTERNAL_ERROR.value
            error_message = "internal upload failure"
            error_retryable = False
        document_error = DocumentError(
            code=error_code,
            message=error_message,
            retryable=error_retryable,
            at=now,
        )
        patch = DocumentPatch(
            status=DocumentStatus.FAILED,
            visible=False,
            chunk_count=0,
            updated_at=now,
            lease_expires_at=None,
            heartbeat_at=None,
            error=document_error,
        )
        try:
            await self._repo.update_document(document_id, patch, writer_token=writer_token)
        except Exception:
            self._logger.warning("failure cleanup patch failed for %s", document_id)
        try:
            await self._repo.delete_chunks(document_id, writer_token=writer_token)
        except Exception:
            self._logger.warning("failure cleanup chunk delete failed for %s", document_id)

    async def _safe_delete_token_chunks(self, document_id: str, writer_token: str) -> None:
        try:
            await self._repo.delete_chunks(document_id, writer_token=writer_token)
        except Exception:
            self._logger.warning("competition cleanup chunk delete failed for %s", document_id)

    async def _stop_heartbeat(self, task: asyncio.Task[None] | None) -> None:
        if task is None:
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            return
        except Exception:
            self._logger.warning("heartbeat task terminated with an error")

    @staticmethod
    def _check_fence(fence_lost: asyncio.Event) -> None:
        if fence_lost.is_set():
            raise _FenceLost

    def _check_serialized_size(self, document: DocumentRecord) -> None:
        payload_bytes = _serialized_payload_size(document)
        if payload_bytes > _SERIALIZED_MAX_BYTES:
            raise StorageError(
                ErrorCode.QDRANT_REQUEST_TOO_LARGE,
                render_message(
                    ErrorCode.QDRANT_REQUEST_TOO_LARGE,
                    actual_bytes=payload_bytes,
                    max_bytes=_SERIALIZED_MAX_BYTES,
                ),
                retryable=False,
                details={
                    "actual_bytes": payload_bytes,
                    "max_bytes": _SERIALIZED_MAX_BYTES,
                },
            )
        if payload_bytes > _SERIALIZED_WARN_BYTES:
            raise FileTooLargeError(
                actual_bytes=payload_bytes,
                max_bytes=_SERIALIZED_WARN_BYTES,
                limit_kind="serialized",
            )

    def _qdrant_error(self, stage: str) -> StorageError:
        return StorageError(
            ErrorCode.QDRANT_ERROR,
            render_message(ErrorCode.QDRANT_ERROR, stage=stage, http_status=None),
            retryable=True,
            details={"stage": stage},
        )

    @staticmethod
    def _result(document: DocumentRecord, *, duplicate: bool) -> UploadResult:
        return UploadResult(
            document_id=document.document_id,
            filename=document.filename,
            title=document.title,
            source=document.source,
            tags=list(document.tags),
            chunk_count=document.chunk_count,
            status="ready",
            duplicate=duplicate,
            content_hash=document.content_hash,
            size_bytes=document.size_bytes,
            normalized_bytes=document.normalized_bytes,
            created_at=document.created_at,
            updated_at=document.updated_at,
        )


__all__ = [
    "EmbeddedChunkPort",
    "UploadWorkflow",
    "VectorizationPort",
    "_normalize_metadata",
    "_normalize_tags",
    "_resolve_text_title",
    "_resolve_upload_title",
    "_serialized_payload_size",
]
