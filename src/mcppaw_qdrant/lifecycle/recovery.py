"""Startup recovery and doctor repair algorithms (/8.9)."""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Literal, cast

from mcppaw_qdrant.config.models import AppConfig
from mcppaw_qdrant.domain.dto import RepairItem, RepairReport
from mcppaw_qdrant.domain.enums import DocumentStatus
from mcppaw_qdrant.domain.models import (
    ChunkRecord,
    DocumentError,
    DocumentPatch,
    DocumentRecord,
)
from mcppaw_qdrant.lifecycle.delete import finish_delete
from mcppaw_qdrant.lifecycle.dto import RecoveryReport
from mcppaw_qdrant.runtime.clock import Clock
from mcppaw_qdrant.runtime.errors import CompatibilityError, McpawError
from mcppaw_qdrant.storage.ports import ChunkFilter, VectorRepository

_DEFAULT_BATCH_SIZE = 100
_DEFAULT_FAILED_CLEANUP_MS = 300_000
_R3_BATCH = 256
_R3A_MAX_DOCS = 10_000


class RecoveryService:
    """Idempotent, bounded recovery; never preempts another instance."""

    def __init__(
        self,
        *,
        config: AppConfig,
        repo: VectorRepository,
        clock: Clock,
        logger: logging.Logger,
    ) -> None:
        self._config = config
        self._repo = repo
        self._clock = clock
        self._logger = logger
        self._batch = config.recovery.batch_size or _DEFAULT_BATCH_SIZE
        cleanup = config.recovery.failed_cleanup_after_ms
        self._failed_cleanup_ms = _DEFAULT_FAILED_CLEANUP_MS if cleanup is None else cleanup

    async def run(self, *, budget_ms: int) -> RecoveryReport:
        started = self._clock.monotonic_ms()
        deadline = started + budget_ms
        scanned = 0
        deleted_deleting = 0
        failed_cleaned = 0
        visibility_fixed = 0

        deleting_docs = await self._collect_deleting(deadline)
        scanned += len(deleting_docs)
        for document in deleting_docs:
            if self._expired(deadline):
                break
            try:
                await finish_delete(
                    self._repo,
                    document.document_id,
                    deleted_chunks=document.chunk_count,
                    clock=self._clock,
                    logger=self._logger,
                )
                deleted_deleting += 1
            except McpawError:
                self._logger.warning("recovery deleting resume failed: %s", document.document_id)

        processing_docs = await self._collect_processing(deadline)
        scanned += len(processing_docs)
        now = self._clock.now_utc()
        for document in processing_docs:
            if self._expired(deadline):
                break
            lease = document.lease_expires_at
            if lease is not None and now <= lease:
                continue
            if document.owner_instance_id != self._config.instance_id:
                self._logger.warning("recovery skips foreign processing: %s", document.document_id)
                continue
            patch = DocumentPatch(
                status=DocumentStatus.FAILED,
                visible=False,
                chunk_count=0,
                updated_at=now,
                lease_expires_at=None,
                heartbeat_at=None,
                error=_error("STALE_PROCESSING", "stale processing", now),
            )
            if await self._repo.update_document(
                document.document_id, patch, writer_token=document.writer_token
            ):
                try:
                    await self._repo.delete_chunks(
                        document.document_id, writer_token=document.writer_token
                    )
                except McpawError:
                    self._logger.warning(
                        "recovery stale chunk cleanup failed: %s",
                        document.document_id,
                    )
                failed_cleaned += 1

        affected, groups_fixed, scanned_groups = await self._recover_invisible_chunks(deadline)
        visibility_fixed += groups_fixed
        scanned += scanned_groups
        _chunks_fixed, zero_chunk_docs = await self._finish_visibility(affected, deadline)
        r3a_fixed, r3a_scanned = await self._recover_ready_zero_chunks(deadline)
        _ = r3a_fixed
        scanned += r3a_scanned

        r4_cleaned, r4_scanned = await self._recover_failed_residue(deadline)
        failed_cleaned += r4_cleaned
        scanned += r4_scanned

        finished = self._clock.monotonic_ms()
        return RecoveryReport(
            scanned=scanned,
            deleted_deleting=deleted_deleting,
            failed_cleaned=failed_cleaned,
            visibility_fixed=visibility_fixed,
            incomplete=finished >= deadline,
            duration_ms=max(0, finished - started),
        )

    async def _collect_deleting(self, deadline: int) -> list[DocumentRecord]:
        documents: list[DocumentRecord] = []
        offset: str | None = None
        while not self._expired(deadline):
            batch, offset = await self._repo.list_documents_by_status(
                DocumentStatus.DELETING, self._batch, offset
            )
            documents.extend(batch)
            if offset is None:
                break
        return documents

    async def _collect_processing(self, deadline: int) -> list[DocumentRecord]:
        documents: list[DocumentRecord] = []
        offset: str | None = None
        while not self._expired(deadline):
            batch, offset = await self._repo.list_documents_by_status(
                DocumentStatus.PROCESSING, self._batch, offset
            )
            documents.extend(batch)
            if offset is None:
                break
        return documents

    async def _recover_invisible_chunks(self, deadline: int) -> tuple[set[str], int, int]:
        grouped: dict[tuple[str, str], int] = defaultdict(int)
        offset: str | None = None
        while not self._expired(deadline):
            batch, offset = await self._repo.scroll_chunks(
                ChunkFilter(visible=False), _R3_BATCH, offset
            )
            for chunk in batch:
                grouped[(chunk.document_id, chunk.writer_token)] += 1
            if offset is None:
                break
        affected: set[str] = set()
        fixed = 0
        now = self._clock.now_utc()
        for (document_id, token), _count in grouped.items():
            if self._expired(deadline):
                break
            parent = await self._repo.get_document(document_id, include_content=False)
            if parent is None:
                await self._repo.delete_chunks(document_id, writer_token=token)
                affected.add(document_id)
                continue
            if parent.status == DocumentStatus.READY:
                if token == parent.writer_token:
                    await self._repo.set_chunks_visibility(document_id, True, writer_token=token)
                    affected.add(document_id)
                    fixed += 1
                else:
                    latest = await self._repo.get_document(document_id, include_content=False)
                    if (
                        latest is not None
                        and latest.status == DocumentStatus.READY
                        and latest.writer_token == parent.writer_token
                    ):
                        await self._repo.delete_chunks(document_id, writer_token=token)
                        affected.add(document_id)
            elif parent.status == DocumentStatus.DELETING:
                await self._repo.delete_chunks(document_id, writer_token=token)
                affected.add(document_id)
            elif parent.status == DocumentStatus.FAILED and parent.updated_at < now - timedelta(
                milliseconds=self._failed_cleanup_ms
            ):
                await self._repo.delete_chunks(document_id, writer_token=token)
                affected.add(document_id)
            # PROCESSING chunks are kept: the upload may still be in flight.
        return affected, fixed, len(grouped)

    async def _finish_visibility(self, affected: set[str], deadline: int) -> tuple[int, int]:
        current_token_chunks = 0
        zero_chunk_docs = 0
        for document_id in affected:
            if self._expired(deadline):
                break
            parent = await self._repo.get_document(document_id, include_content=False)
            if parent is None or parent.status != DocumentStatus.READY:
                continue
            chunks = await self._scroll_document(document_id)
            count = sum(1 for chunk in chunks if chunk.writer_token == parent.writer_token)
            now = self._clock.now_utc()
            if count > 0:
                latest = await self._repo.get_document(document_id, include_content=False)
                if (
                    latest is not None
                    and latest.status == DocumentStatus.READY
                    and latest.writer_token == parent.writer_token
                ):
                    await self._repo.update_document(
                        document_id,
                        DocumentPatch(chunk_count=count, updated_at=now),
                    )
                    current_token_chunks += 1
            else:
                latest = await self._repo.get_document(document_id, include_content=False)
                if latest is not None and latest.status == DocumentStatus.READY:
                    await self._repo.update_document(
                        document_id,
                        DocumentPatch(
                            status=DocumentStatus.FAILED,
                            visible=False,
                            chunk_count=0,
                            updated_at=now,
                            error=_error("NO_VISIBLE_CHUNKS", "no visible chunks", now),
                        ),
                    )
                    zero_chunk_docs += 1
        return current_token_chunks, zero_chunk_docs

    async def _recover_ready_zero_chunks(self, deadline: int) -> tuple[int, int]:
        fixed = 0
        scanned = 0
        offset: str | None = None
        while not self._expired(deadline) and scanned < _R3A_MAX_DOCS:
            batch, offset = await self._repo.list_documents_by_status(
                DocumentStatus.READY, self._batch, offset
            )
            for document in batch:
                if scanned >= _R3A_MAX_DOCS:
                    break
                scanned += 1
                if document.chunk_count != 0:
                    continue
                latest = await self._repo.get_document(document.document_id, include_content=False)
                if latest is None or latest.status != DocumentStatus.READY:
                    continue
                now = self._clock.now_utc()
                await self._repo.update_document(
                    document.document_id,
                    DocumentPatch(
                        status=DocumentStatus.FAILED,
                        visible=False,
                        chunk_count=0,
                        updated_at=now,
                        error=_error("NO_VISIBLE_CHUNKS", "no visible chunks", now),
                    ),
                )
                fixed += 1
            if offset is None:
                break
        return fixed, scanned

    async def _recover_failed_residue(self, deadline: int) -> tuple[int, int]:
        cleaned = 0
        scanned = 0
        offset: str | None = None
        now = self._clock.now_utc()
        cutoff = now - timedelta(milliseconds=self._failed_cleanup_ms)
        while not self._expired(deadline):
            batch, offset = await self._repo.list_documents_by_status(
                DocumentStatus.FAILED, self._batch, offset
            )
            for document in batch:
                scanned += 1
                if document.updated_at >= cutoff:
                    continue
                latest = await self._repo.get_document(document.document_id, include_content=False)
                if latest is None or latest.status != DocumentStatus.FAILED:
                    continue
                await self._repo.delete_chunks(
                    document.document_id, writer_token=document.writer_token
                )
                cleaned += 1
            if offset is None:
                break
        return cleaned, scanned

    async def _scroll_document(self, document_id: str) -> list[ChunkRecord]:
        chunks: list[ChunkRecord] = []
        offset: str | None = None
        while True:
            batch, offset = await self._repo.scroll_chunks(
                ChunkFilter(document_id=document_id), _R3_BATCH, offset
            )
            chunks.extend(batch)
            if offset is None:
                return chunks

    def _expired(self, deadline: int) -> bool:
        return self._clock.monotonic_ms() >= deadline


def _error(code: str, message: str, at: datetime) -> DocumentError:
    return DocumentError(
        code=code,
        message=message,
        retryable=False,
        at=at,
    )


@dataclass
class _DoctorScan:
    documents: list[DocumentRecord] = field(default_factory=list)
    chunk_groups: dict[str, list[ChunkRecord]] = field(default_factory=dict)
    deleting: list[DocumentRecord] = field(default_factory=list)
    stale_own: list[DocumentRecord] = field(default_factory=list)
    stale_foreign: list[DocumentRecord] = field(default_factory=list)
    invisible: dict[tuple[str, str], int] = field(default_factory=dict)
    gaps: list[str] = field(default_factory=list)
    count_mismatch: list[tuple[str, int, str]] = field(default_factory=list)
    ready_zero: list[tuple[str, str]] = field(default_factory=list)
    failed_old: list[DocumentRecord] = field(default_factory=list)
    skipped_non_ready: int = 0
    scanned_docs: int = 0
    scanned_chunks: int = 0
    chunk_scan_complete: bool = False
    truncated: bool = False
    started: int = 0


class DoctorService:
    """Data-side repair runner; platform owns exit-code mapping."""

    def __init__(
        self,
        *,
        config: AppConfig,
        repo: VectorRepository,
        clock: Clock,
        logger: logging.Logger,
    ) -> None:
        self._config = config
        self._repo = repo
        self._clock = clock
        self._logger = logger
        self._batch = config.recovery.batch_size or _DEFAULT_BATCH_SIZE
        cleanup = config.recovery.failed_cleanup_after_ms
        self._failed_cleanup_ms = _DEFAULT_FAILED_CLEANUP_MS if cleanup is None else cleanup

    async def run(
        self,
        *,
        dry_run: bool,
        max_docs: int,
        max_chunks: int,
        deadline_ms: int,
    ) -> RepairReport:
        started = self._clock.monotonic_ms()
        scan = await self._scan(max_docs=max_docs, max_chunks=max_chunks, deadline_ms=deadline_ms)
        findings = self._findings(scan)
        if findings == 0:
            return self._report(scan, status="ok", items=[], pending=0, started=started)
        if dry_run:
            return self._report(
                scan,
                status="dry_run",
                items=self._planned_items(scan),
                pending=findings,
                started=started,
            )
        try:
            items, pending = await self._execute(scan, deadline_ms=deadline_ms)
        except CompatibilityError:
            raise
        except Exception:
            self._logger.warning("doctor repair failed")
            return self._report(
                scan,
                status="failed",
                items=[],
                pending=self._findings(scan),
                started=started,
            )
        status = "repaired"
        if pending or scan.truncated:
            status = "partial"
        return self._report(scan, status=status, items=items, pending=pending, started=started)

    async def _scan(self, *, max_docs: int, max_chunks: int, deadline_ms: int) -> _DoctorScan:
        scan = _DoctorScan(started=self._clock.monotonic_ms())
        collected: list[DocumentRecord] = []
        remaining_docs = max_docs + 1
        for status in (
            DocumentStatus.DELETING,
            DocumentStatus.PROCESSING,
            DocumentStatus.READY,
            DocumentStatus.FAILED,
        ):
            offset: str | None = None
            while remaining_docs > 0 and not self._expired(deadline_ms):
                batch, offset = await self._repo.list_documents_by_status(
                    status, min(self._batch, remaining_docs), offset
                )
                collected.extend(batch)
                remaining_docs -= len(batch)
                if remaining_docs <= 0 or offset is None:
                    break
            if remaining_docs <= 0 or self._expired(deadline_ms):
                break
        if self._expired(deadline_ms):
            scan.truncated = True
        if len(collected) > max_docs:
            scan.truncated = True
        scan.documents = collected[:max_docs]
        scan.scanned_docs = len(scan.documents)
        for document in scan.documents:
            if document.status == DocumentStatus.DELETING:
                scan.deleting.append(document)
            elif document.status == DocumentStatus.PROCESSING:
                self._classify_stale(scan, document)
            elif document.status == DocumentStatus.READY and document.chunk_count == 0:
                # Deferred until the chunk scan proves there are truly no chunks.
                pass
            elif document.status == DocumentStatus.FAILED:
                if document.updated_at < self._clock.now_utc() - timedelta(
                    milliseconds=self._failed_cleanup_ms
                ):
                    scan.failed_old.append(document)

        collected_chunks: list[ChunkRecord] = []
        remaining_chunks = max_chunks + 1
        offset = None
        exhausted = False
        while remaining_chunks > 0 and not self._expired(deadline_ms):
            chunks_batch, offset = await self._repo.scroll_chunks(
                ChunkFilter(), min(_R3_BATCH, remaining_chunks), offset
            )
            if not chunks_batch:
                exhausted = offset is None
                break
            collected_chunks.extend(chunks_batch)
            remaining_chunks -= len(chunks_batch)
            if offset is None:
                exhausted = True
                break
        if self._expired(deadline_ms):
            scan.truncated = True
        if len(collected_chunks) > max_chunks:
            scan.truncated = True
        scan.chunk_scan_complete = (
            exhausted and not self._expired(deadline_ms) and len(collected_chunks) <= max_chunks
        )
        for chunk in collected_chunks[:max_chunks]:
            scan.chunk_groups.setdefault(chunk.document_id, []).append(chunk)
            if not chunk.visible:
                key = (chunk.document_id, chunk.writer_token)
                scan.invisible[key] = scan.invisible.get(key, 0) + 1
        scan.scanned_chunks = sum(len(chunks) for chunks in scan.chunk_groups.values())

        if scan.chunk_scan_complete:
            by_id = {document.document_id: document for document in scan.documents}
            for document_id, chunks in scan.chunk_groups.items():
                indexes = sorted(chunk.chunk_index for chunk in chunks)
                parent_doc = by_id.get(document_id)
                if indexes != list(range(len(indexes))):
                    if parent_doc is not None and parent_doc.status == DocumentStatus.READY:
                        scan.gaps.append(document_id)
                    elif parent_doc is not None and parent_doc.status in (
                        DocumentStatus.PROCESSING,
                        DocumentStatus.FAILED,
                    ):
                        scan.skipped_non_ready += 1
                if (
                    parent_doc is not None
                    and parent_doc.status == DocumentStatus.READY
                    and parent_doc.chunk_count != len(chunks)
                ):
                    scan.count_mismatch.append((document_id, len(chunks), parent_doc.writer_token))
                elif (
                    parent_doc is not None
                    and parent_doc.status in (DocumentStatus.PROCESSING, DocumentStatus.FAILED)
                    and parent_doc.chunk_count != len(chunks)
                ):
                    scan.skipped_non_ready += 1
            for document in scan.documents:
                if (
                    document.status == DocumentStatus.READY
                    and document.chunk_count == 0
                    and document.document_id not in scan.chunk_groups
                ):
                    scan.ready_zero.append((document.document_id, document.writer_token))
        return scan

    def _classify_stale(self, scan: _DoctorScan, document: DocumentRecord) -> None:
        lease = document.lease_expires_at
        if lease is not None and self._clock.now_utc() <= lease:
            return
        if document.owner_instance_id == self._config.instance_id:
            scan.stale_own.append(document)
        else:
            scan.stale_foreign.append(document)

    async def _execute(
        self, scan: _DoctorScan, *, deadline_ms: int
    ) -> tuple[list[RepairItem], int]:
        items: list[RepairItem] = []
        pending = 0

        deleting_fixed = 0
        for index, document in enumerate(scan.deleting):
            if self._expired(deadline_ms):
                pending += len(scan.deleting) - index
                break
            try:
                await finish_delete(
                    self._repo,
                    document.document_id,
                    deleted_chunks=document.chunk_count,
                    clock=self._clock,
                    logger=self._logger,
                )
                deleting_fixed += 1
            except McpawError:
                pending += 1
        if deleting_fixed:
            items.append(RepairItem(kind="deleting_resumed", count=deleting_fixed))

        stale_fixed = 0
        for index, document in enumerate(scan.stale_own):
            if self._expired(deadline_ms):
                pending += len(scan.stale_own) - index
                break
            latest = await self._repo.get_document(document.document_id, include_content=False)
            if (
                latest is None
                or latest.status != DocumentStatus.PROCESSING
                or latest.writer_token != document.writer_token
            ):
                continue
            now = self._clock.now_utc()
            ok = await self._repo.update_document(
                document.document_id,
                DocumentPatch(
                    status=DocumentStatus.FAILED,
                    visible=False,
                    chunk_count=0,
                    updated_at=now,
                    lease_expires_at=None,
                    heartbeat_at=None,
                    error=_error("STALE_PROCESSING", "stale processing", now),
                ),
                writer_token=document.writer_token,
            )
            if ok:
                try:
                    await self._repo.delete_chunks(
                        document.document_id, writer_token=document.writer_token
                    )
                except McpawError:
                    pass
                stale_fixed += 1
            else:
                pending += 1
        if stale_fixed:
            items.append(RepairItem(kind="stale_processing", count=stale_fixed))
        pending += len(scan.stale_foreign)

        visibility_fixed = 0
        orphan_deleted = 0
        invisible_items = list(scan.invisible.items())
        for index, ((document_id, token), _count) in enumerate(invisible_items):
            if self._expired(deadline_ms):
                pending += len(invisible_items) - index
                break
            parent = await self._repo.get_document(document_id, include_content=False)
            if parent is None:
                await self._repo.delete_chunks(document_id, writer_token=token)
                orphan_deleted += 1
            elif parent.status == DocumentStatus.READY and token == parent.writer_token:
                await self._repo.set_chunks_visibility(document_id, True, writer_token=token)
                visibility_fixed += 1
            elif parent.status in (
                DocumentStatus.DELETING,
                DocumentStatus.FAILED,
            ) or (parent.status == DocumentStatus.READY and token != parent.writer_token):
                await self._repo.delete_chunks(document_id, writer_token=token)
                orphan_deleted += 1
            else:
                pending += 1
        if visibility_fixed:
            items.append(RepairItem(kind="visibility_fixed", count=visibility_fixed))
        if orphan_deleted:
            items.append(RepairItem(kind="orphan_deleted", count=orphan_deleted))

        failed_cleaned = 0
        for index, document in enumerate(scan.failed_old):
            if self._expired(deadline_ms):
                pending += len(scan.failed_old) - index
                break
            latest = await self._repo.get_document(document.document_id, include_content=False)
            if latest is None or latest.status != DocumentStatus.FAILED:
                continue
            await self._repo.delete_chunks(document.document_id, writer_token=document.writer_token)
            failed_cleaned += 1
        if failed_cleaned:
            items.append(RepairItem(kind="failed_cleanup", count=failed_cleaned))

        count_fixed = 0
        for index, (document_id, actual, expected_token) in enumerate(scan.count_mismatch):
            if self._expired(deadline_ms):
                pending += len(scan.count_mismatch) - index
                break
            latest = await self._repo.get_document(document_id, include_content=False)
            if (
                latest is None
                or latest.status != DocumentStatus.READY
                or latest.writer_token != expected_token
            ):
                pending += 1
                continue
            now = self._clock.now_utc()
            if actual == 0 and latest.status == DocumentStatus.READY:
                await self._repo.update_document(
                    document_id,
                    DocumentPatch(
                        status=DocumentStatus.FAILED,
                        visible=False,
                        chunk_count=0,
                        updated_at=now,
                        error=_error("NO_VISIBLE_CHUNKS", "no visible chunks", now),
                    ),
                )
            else:
                await self._repo.update_document(
                    document_id,
                    DocumentPatch(chunk_count=actual, updated_at=now),
                )
            count_fixed += 1
        if count_fixed:
            items.append(RepairItem(kind="chunk_count_fixed", count=count_fixed))

        for index, (document_id, expected_token) in enumerate(scan.ready_zero):
            if self._expired(deadline_ms):
                pending += len(scan.ready_zero) - index
                break
            latest = await self._repo.get_document(document_id, include_content=False)
            if (
                latest is None
                or latest.status != DocumentStatus.READY
                or latest.writer_token != expected_token
            ):
                pending += 1
                continue
            now = self._clock.now_utc()
            await self._repo.update_document(
                document_id,
                DocumentPatch(
                    status=DocumentStatus.FAILED,
                    visible=False,
                    chunk_count=0,
                    updated_at=now,
                    error=_error("NO_VISIBLE_CHUNKS", "no visible chunks", now),
                ),
            )
            items.append(RepairItem(kind="failed_cleanup", count=1, document_id=document_id))

        pending += len(scan.gaps)
        pending += scan.skipped_non_ready
        if scan.gaps:
            items.append(RepairItem(kind="chunk_index_gap", count=len(scan.gaps)))
        if scan.truncated:
            pending += 1
        return items, pending

    def _report(
        self,
        scan: _DoctorScan,
        *,
        status: str,
        items: list[RepairItem],
        pending: int,
        started: int,
    ) -> RepairReport:
        return RepairReport(
            status=cast(
                'Literal["ok", "dry_run", "repaired", "partial", "failed"]',
                status,
            ),
            items=items,
            pending=pending,
            scanned=scan.scanned_docs + scan.scanned_chunks,
            truncated=scan.truncated,
            duration_ms=max(0, self._clock.monotonic_ms() - started),
        )

    def _invisible_plan(self, scan: _DoctorScan) -> tuple[int, int]:
        by_id = {document.document_id: document for document in scan.documents}
        visibility = 0
        orphan = 0
        for (document_id, token), count in scan.invisible.items():
            parent = by_id.get(document_id)
            if parent is None:
                orphan += count
            elif parent.status == DocumentStatus.PROCESSING:
                continue
            elif parent.status == DocumentStatus.READY and token == parent.writer_token:
                visibility += count
            else:
                orphan += count
        return visibility, orphan

    def _findings(self, scan: _DoctorScan) -> int:
        visibility, orphan = self._invisible_plan(scan)
        return (
            len(scan.deleting)
            + len(scan.stale_own)
            + len(scan.stale_foreign)
            + visibility
            + orphan
            + len(scan.gaps)
            + len(scan.count_mismatch)
            + len(scan.ready_zero)
            + len(scan.failed_old)
            + scan.skipped_non_ready
            + (1 if scan.truncated else 0)
        )

    def _planned_items(self, scan: _DoctorScan) -> list[RepairItem]:
        items: list[RepairItem] = []
        visibility, orphan = self._invisible_plan(scan)
        for kind, count in (
            ("deleting_resumed", len(scan.deleting)),
            ("stale_processing", len(scan.stale_own)),
            ("visibility_fixed", visibility),
            ("failed_cleanup", len(scan.failed_old) + len(scan.ready_zero)),
            ("orphan_deleted", orphan),
            ("chunk_index_gap", len(scan.gaps)),
            ("chunk_count_fixed", len(scan.count_mismatch)),
        ):
            if count:
                items.append(
                    RepairItem(
                        kind=cast(
                            'Literal["deleting_resumed", "stale_processing", '
                            '"visibility_fixed", "failed_cleanup", "orphan_deleted", '
                            '"chunk_index_gap", "chunk_count_fixed"]',
                            kind,
                        ),
                        count=count,
                    )
                )
        return items

    def _expired(self, deadline_ms: int) -> bool:
        return self._clock.monotonic_ms() >= deadline_ms


__all__ = ["DoctorService", "RecoveryService"]
