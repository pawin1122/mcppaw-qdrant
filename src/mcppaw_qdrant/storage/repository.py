"""QdrantVectorRepository: composition, gates, and drift re-check."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import datetime

from mcppaw_qdrant.config.collection import resolve_collection
from mcppaw_qdrant.config.models import DEFAULT_LIST_TIE_BUFFER, AppConfig
from mcppaw_qdrant.domain.dto import FindPage, FindQuery, ListCursor, Page
from mcppaw_qdrant.domain.enums import (
    CollectionState,
    DocumentStatus,
)
from mcppaw_qdrant.domain.fingerprints import JSONValue
from mcppaw_qdrant.domain.models import (
    ChunkHit,
    ChunkRecord,
    DataSpaceIdentity,
    DocumentPatch,
    DocumentRecord,
    ManifestRecord,
    QdrantProbe,
)
from mcppaw_qdrant.runtime.clock import Clock
from mcppaw_qdrant.runtime.errors import (
    CompatibilityError,
    ErrorCode,
    StorageError,
    render_message,
)
from mcppaw_qdrant.storage import chunks as chunk_ops
from mcppaw_qdrant.storage import collection as collection_ops
from mcppaw_qdrant.storage import documents as document_ops
from mcppaw_qdrant.storage import manifest as manifest_ops
from mcppaw_qdrant.storage import queries as query_ops
from mcppaw_qdrant.storage.client import QdrantClientHandle
from mcppaw_qdrant.storage.ports import ChunkFilter, RecordFilter


def _supports_substring(version: str | None) -> bool:
    if version is None:
        return False
    parts = version.split(".")
    try:
        parsed = tuple(int(part) for part in parts[:3])
    except ValueError:
        return False
    if len(parsed) < 2:
        return False
    return parsed >= (1, 20, 0)


class QdrantVectorRepository:
    """The storage implementation of:class:`VectorRepository`."""

    def __init__(
        self,
        *,
        config: AppConfig,
        client: QdrantClientHandle,
        clock: Clock,
        logger: logging.Logger,
    ) -> None:
        self._config = config
        self._client = client
        self._clock = clock
        self._logger = logger
        self._collection = resolve_collection(
            knowledge_base_name=config.knowledge_base.name,
            override=config.qdrant.collection,
        )
        self._client.set_collection(self._collection)
        self._state: CollectionState | None = None
        self._identity: DataSpaceIdentity | None = None
        self._collection_dim: int | None = None
        self._last_compat_check_ms: int | None = None
        self._substring_supported: bool | None = None
        self._manifest_cache: ManifestRecord | None = None
        self._expected_manifest: ManifestRecord | None = None
        self._fatal: CompatibilityError | None = None

    @classmethod
    def from_config(
        cls,
        *,
        config: AppConfig,
        clock: Clock,
        logger: logging.Logger,
    ) -> QdrantVectorRepository:
        handle = QdrantClientHandle(config=config, clock=clock, logger=logger)
        return cls(config=config, client=handle, clock=clock, logger=logger)

    @property
    def collection(self) -> str:
        return self._collection

    async def close(self) -> None:
        await self._client.close()

    def _raise_not_ready(self) -> None:
        raise StorageError(
            ErrorCode.QDRANT_ERROR,
            render_message(
                ErrorCode.QDRANT_ERROR,
                stage="ensure_collection",
                http_status=None,
            ),
            retryable=False,
            details={"stage": "ensure_collection"},
        )

    def _gate(self, *, write: bool) -> None:
        if self._fatal is not None:
            raise self._fatal
        if self._state is None:
            self._raise_not_ready()
        assert self._state is not None
        if self._state is CollectionState.PENDING_CREATE:
            raise CompatibilityError(
                ErrorCode.COLLECTION_NOT_FOUND,
                render_message(
                    ErrorCode.COLLECTION_NOT_FOUND,
                    collection=self._collection,
                ),
                details={"collection": self._collection},
            )
        if not write:
            return
        if self._state is CollectionState.READ_ONLY_INDEX_MISMATCH:
            actual = (
                self._manifest_cache.payload_index_version
                if self._manifest_cache is not None
                else 0
            )
            raise CompatibilityError(
                ErrorCode.SCHEMA_MISMATCH,
                render_message(
                    ErrorCode.SCHEMA_MISMATCH,
                    field="payload_index_version",
                    expected=1,
                    actual=actual,
                ),
                details={
                    "field": "payload_index_version",
                    "expected": 1,
                    "actual": actual,
                },
            )
        if self._state is CollectionState.READ_ONLY_CHUNKER_MISMATCH:
            expected = (
                self._expected_manifest.chunker_fingerprint[:12]
                if self._expected_manifest is not None
                else "unknown"
            )
            actual_short = (
                self._manifest_cache.chunker_fingerprint[:12]
                if self._manifest_cache is not None
                else "unknown"
            )
            raise CompatibilityError(
                ErrorCode.CHUNKER_MISMATCH,
                render_message(
                    ErrorCode.CHUNKER_MISMATCH,
                    expected_short=expected,
                    actual_short=actual_short,
                ),
                details={"expected_short": expected, "actual_short": actual_short},
            )

    def _fatal_from_comparison(
        self, comparison: manifest_ops.ManifestComparison
    ) -> CompatibilityError:
        code = comparison.code
        assert code is not None
        field = comparison.field or "record_semantics"
        details: dict[str, JSONValue] = {}
        if comparison.expected is not None:
            details["expected"] = (
                comparison.expected
                if isinstance(comparison.expected, (str, int, float, bool))
                else str(comparison.expected)
            )
        if comparison.actual is not None:
            details["actual"] = (
                comparison.actual
                if isinstance(comparison.actual, (str, int, float, bool))
                else str(comparison.actual)
            )
        if code is ErrorCode.DIMENSION_MISMATCH:
            details.setdefault("source", "collection")
            message = render_message(
                code,
                expected=details.get("expected"),
                actual=details.get("actual"),
            )
        else:
            details["field"] = field
            message = render_message(
                code,
                field=field,
                expected=details.get("expected"),
                actual=details.get("actual"),
            )
        return CompatibilityError(code, message, details=details)

    async def _maybe_recheck(self) -> None:
        if self._state not in {
            CollectionState.READY,
            CollectionState.READ_ONLY_INDEX_MISMATCH,
            CollectionState.READ_ONLY_CHUNKER_MISMATCH,
        }:
            return
        if self._identity is None:
            return
        now = self._clock.monotonic_ms()
        if (
            self._last_compat_check_ms is not None
            and now - self._last_compat_check_ms < self._config.compat.recheck_interval_ms
        ):
            return
        self._last_compat_check_ms = now
        try:
            probe = await collection_ops.read_collection_probe(
                self._client, collection=self._collection
            )
            if probe is None:
                return
            collection_ops.validate_collection_vectors(probe, self._identity)
            raw = await manifest_ops.read_raw_manifest(
                handle=self._client, collection=self._collection
            )
            if raw is None:
                return
            if self._expected_manifest is not None:
                comparison = manifest_ops.compare_raw_manifest(
                    actual=raw,
                    expected=self._expected_manifest,
                )
            else:
                comparison = manifest_ops.compare_raw_manifest_identity(
                    actual=raw,
                    identity=self._identity,
                    actual_dim=probe.dim,
                )
            if comparison.code is not None:
                self._fatal = self._fatal_from_comparison(comparison)
                self._logger.warning(
                    "qdrant compatibility recheck found a fatal mismatch; blocking operations"
                )
                return
            new_state = comparison.state or CollectionState.READY
            if new_state is not self._state:
                self._logger.warning("qdrant compatibility state changed during recheck")
            self._fatal = None
            self._state = new_state
            self._manifest_cache = (
                await manifest_ops.read_manifest(handle=self._client, collection=self._collection)
                if new_state is CollectionState.READY
                else None
            )
        except CompatibilityError as exc:
            self._fatal = exc
            self._logger.warning("qdrant vector/config drift detected; blocking operations")
        except Exception:
            self._logger.warning("qdrant compatibility recheck failed; keeping state")

    async def probe(self) -> QdrantProbe:
        return await self._client.probe_ready()

    async def ensure_collection(
        self,
        identity: DataSpaceIdentity,
        auto_create: bool,
        *,
        expected_manifest: ManifestRecord | None = None,
    ) -> CollectionState:
        state = await collection_ops.ensure_collection(
            self._client,
            collection=self._collection,
            identity=identity,
            auto_create=auto_create,
            expected_manifest=expected_manifest,
        )
        self._state = state
        self._identity = identity
        self._expected_manifest = expected_manifest
        self._fatal = None
        self._last_compat_check_ms = self._clock.monotonic_ms()
        if state is not CollectionState.PENDING_CREATE:
            self._manifest_cache = await manifest_ops.read_manifest(
                handle=self._client, collection=self._collection
            )
        if state is CollectionState.READY:
            version = await self._client.info_version()
            self._substring_supported = _supports_substring(version)
            if expected_manifest is not None:
                self._manifest_cache = expected_manifest
            self._collection_dim = identity.embedding_fingerprint.dim or None
        else:
            self._collection_dim = None
        return state

    async def read_manifest(self) -> ManifestRecord | None:
        manifest = await manifest_ops.read_manifest(
            handle=self._client, collection=self._collection
        )
        if manifest is not None:
            self._manifest_cache = manifest
        return manifest

    async def write_manifest(self, manifest: ManifestRecord) -> None:
        await manifest_ops.write_manifest(
            handle=self._client,
            collection=self._collection,
            manifest=manifest,
        )
        self._manifest_cache = manifest

    async def collection_dim(self) -> int | None:
        dim = await collection_ops.collection_dim(self._client, collection=self._collection)
        self._collection_dim = dim
        return dim

    async def upsert_document(self, doc: DocumentRecord) -> None:
        await self._maybe_recheck()
        self._gate(write=True)
        max_bytes = min(
            self._config.qdrant.max_request_bytes,
            29_360_128,
        )
        await document_ops.upsert_document(
            self._client,
            self._collection,
            doc,
            max_request_bytes=max_bytes,
        )

    async def claim_processing_document(
        self, doc: DocumentRecord, *, retry_from: DocumentRecord | None = None
    ) -> DocumentRecord | None:
        """Private CAS extension used only by lifecycle upload.

        This method is deliberately not part of ``VectorRepository``'s public
        protocol; callers feature-detect it and fall back for test doubles.
        """
        await self._maybe_recheck()
        self._gate(write=True)
        max_bytes = min(
            self._config.qdrant.max_request_bytes,
            29_360_128,
        )
        return await document_ops.claim_processing_document(
            self._client,
            self._collection,
            doc,
            retry_from=retry_from,
            max_request_bytes=max_bytes,
        )

    async def get_document(self, document_id: str, include_content: bool) -> DocumentRecord | None:
        await self._maybe_recheck()
        self._gate(write=False)
        return await document_ops.get_document(
            self._client,
            self._collection,
            document_id,
            include_content,
        )

    async def get_documents(
        self, document_ids: Sequence[str], include_content: bool
    ) -> list[DocumentRecord]:
        await self._maybe_recheck()
        self._gate(write=False)
        return await document_ops.get_documents(
            self._client,
            self._collection,
            document_ids,
            include_content,
        )

    async def update_document(
        self,
        document_id: str,
        patch: DocumentPatch,
        writer_token: str | None = None,
    ) -> bool:
        await self._maybe_recheck()
        business = patch.status is DocumentStatus.READY
        self._gate(write=business)
        return await document_ops.update_document(
            self._client,
            self._collection,
            document_id,
            patch,
            writer_token,
        )

    async def find_documents(self, query: FindQuery, scan_limit: int) -> FindPage:
        await self._maybe_recheck()
        self._gate(write=False)
        buffer = self._config.retrieval.list_tie_buffer or DEFAULT_LIST_TIE_BUFFER
        supported = self._substring_supported is not False
        try:
            return await document_ops.find_documents(
                self._client,
                self._collection,
                query,
                scan_limit,
                backend=self._config.find.backend,
                substring_supported=supported,
                list_tie_buffer=buffer,
            )
        except document_ops.SubstringUnsupported:
            self._substring_supported = False
            self._logger.warning("qdrant substring match unsupported; using scroll")
            return await document_ops.find_documents(
                self._client,
                self._collection,
                query,
                scan_limit,
                backend=None,
                substring_supported=False,
                list_tie_buffer=buffer,
            )

    async def list_documents(self, cursor: ListCursor | None, limit: int) -> Page[DocumentRecord]:
        await self._maybe_recheck()
        self._gate(write=False)
        buffer = self._config.retrieval.list_tie_buffer or DEFAULT_LIST_TIE_BUFFER
        return await document_ops.list_documents(
            self._client,
            self._collection,
            cursor,
            limit,
            list_tie_buffer=buffer,
        )

    async def upsert_chunks(self, chunks: Sequence[ChunkRecord]) -> None:
        await self._maybe_recheck()
        self._gate(write=True)
        await chunk_ops.upsert_chunks(
            self._client,
            self._collection,
            chunks,
            batch_size=self._config.qdrant.batch_size,
        )

    async def set_chunks_visibility(
        self,
        document_id: str,
        visible: bool,
        *,
        writer_token: str | None = None,
    ) -> int:
        await self._maybe_recheck()
        self._gate(write=False)
        return await chunk_ops.set_chunks_visibility(
            self._client,
            self._collection,
            document_id,
            visible,
            writer_token=writer_token,
        )

    async def delete_chunks(self, document_id: str, writer_token: str | None = None) -> int:
        await self._maybe_recheck()
        self._gate(write=False)
        return await chunk_ops.delete_chunks(
            self._client,
            self._collection,
            document_id,
            writer_token,
        )

    async def delete_chunk_points(self, chunk_ids: Sequence[str]) -> int:
        await self._maybe_recheck()
        self._gate(write=False)
        return await chunk_ops.delete_chunk_points(
            self._client,
            self._collection,
            chunk_ids,
            batch_size=self._config.qdrant.batch_size,
        )

    async def delete_document(self, document_id: str) -> bool:
        await self._maybe_recheck()
        self._gate(write=False)
        return await document_ops.delete_document(
            self._client,
            self._collection,
            document_id,
        )

    async def search_chunks(
        self,
        vector: Sequence[float],
        limit: int,
        score_threshold: float | None,
    ) -> list[ChunkHit]:
        await self._maybe_recheck()
        self._gate(write=False)
        return await query_ops.search_chunks(
            self._client,
            self._collection,
            vector,
            limit,
            score_threshold,
        )

    async def scroll_chunks(
        self, filter: ChunkFilter, limit: int, offset: str | None
    ) -> tuple[list[ChunkRecord], str | None]:
        await self._maybe_recheck()
        self._gate(write=False)
        return await chunk_ops.scroll_chunks(
            self._client,
            self._collection,
            filter,
            limit,
            offset,
        )

    async def count(self, filter: RecordFilter) -> int:
        await self._maybe_recheck()
        self._gate(write=False)
        return await query_ops.count(self._client, self._collection, filter)

    async def count_chunks(self, document_id: str, visible: bool | None) -> int:
        await self._maybe_recheck()
        self._gate(write=False)
        return await chunk_ops.count_chunks(
            self._client,
            self._collection,
            document_id,
            visible,
        )

    async def list_documents_by_status(
        self, status: DocumentStatus, limit: int, offset: str | None
    ) -> tuple[list[DocumentRecord], str | None]:
        await self._maybe_recheck()
        self._gate(write=False)
        return await document_ops.list_documents_by_status(
            self._client,
            self._collection,
            status,
            limit,
            offset,
        )

    async def latest_ready_timestamps(
        self,
    ) -> tuple[datetime | None, datetime | None]:
        await self._maybe_recheck()
        self._gate(write=False)
        return await query_ops.latest_ready_timestamps(
            self._client,
            self._collection,
        )

    async def repair_chunk_commit(
        self, chunk_ids: Sequence[str], *, writer_token: str, visible: bool
    ) -> int:
        await self._maybe_recheck()
        self._gate(write=False)
        return await chunk_ops.repair_chunk_commit(
            self._client,
            self._collection,
            chunk_ids,
            writer_token=writer_token,
            visible=visible,
        )

    async def find_ready_by_filename_exact(
        self, filename_lower: str, limit: int
    ) -> list[DocumentRecord]:
        await self._maybe_recheck()
        self._gate(write=False)
        return await document_ops.find_ready_by_filename_exact(
            self._client,
            self._collection,
            filename_lower,
            limit,
        )
