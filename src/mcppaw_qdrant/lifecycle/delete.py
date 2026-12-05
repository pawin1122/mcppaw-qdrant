"""Delete workflow and the reusable deletion finisher."""

from __future__ import annotations

import logging
from datetime import datetime

from mcppaw_qdrant.config.models import AppConfig
from mcppaw_qdrant.domain.enums import DocumentStatus
from mcppaw_qdrant.domain.ids import canonical_uuid
from mcppaw_qdrant.domain.models import DocumentPatch
from mcppaw_qdrant.lifecycle.dto import DeleteResult
from mcppaw_qdrant.runtime.clock import Clock
from mcppaw_qdrant.runtime.errors import (
    ErrorCode,
    InvalidArgumentError,
    McpawError,
    StorageError,
    render_message,
)
from mcppaw_qdrant.runtime.ids import IdGenerator
from mcppaw_qdrant.storage.ports import VectorRepository


def _delete_error() -> StorageError:
    return StorageError(
        ErrorCode.QDRANT_ERROR,
        render_message(ErrorCode.QDRANT_ERROR, stage="delete", http_status=None),
        retryable=True,
        details={"stage": "delete"},
    )


async def finish_delete(
    repo: VectorRepository,
    document_id: str,
    *,
    deleted_chunks: int | None,
    clock: Clock,
    logger: logging.Logger,
) -> int | None:
    """Perform steps 4～7; used by delete and recovery."""

    await repo.set_chunks_visibility(document_id, False)
    if deleted_chunks is None:
        try:
            deleted_chunks = await repo.count_chunks(document_id, None)
        except McpawError:
            deleted_chunks = None
    await repo.delete_chunks(document_id)
    remaining = await repo.count_chunks(document_id, None)
    if remaining != 0:
        remaining = await repo.count_chunks(document_id, None)
    if remaining != 0:
        raise _delete_error()
    await repo.delete_document(document_id)
    exists = await repo.get_document(document_id, include_content=False)
    if exists is not None:
        await repo.delete_document(document_id)
        exists = await repo.get_document(document_id, include_content=False)
    if exists is not None:
        raise _delete_error()
    logger.debug("delete finished", extra={"document_id": document_id})
    return deleted_chunks


class DeleteWorkflow:
    """Idempotent hard-delete workflow."""

    def __init__(
        self,
        *,
        config: AppConfig,
        repo: VectorRepository,
        clock: Clock,
        ids: IdGenerator,
        logger: logging.Logger,
    ) -> None:
        self._config = config
        self._repo = repo
        self._clock = clock
        self._ids = ids
        self._logger = logger

    async def delete(self, document_id: str) -> DeleteResult:
        try:
            canonical = canonical_uuid(document_id)
        except ValueError as exc:
            raise InvalidArgumentError(reason="invalid_uuid", field="document_id") from exc
        document = await self._repo.get_document(canonical, include_content=False)
        if document is None:
            return DeleteResult(
                status="not_found",
                document_id=canonical,
                deleted_chunks=0,
                resumed=False,
            )
        resumed = document.status == DocumentStatus.DELETING
        if not resumed:
            now: datetime = self._clock.now_utc()
            patch = DocumentPatch(
                status=DocumentStatus.DELETING,
                visible=False,
                deleting_at=now,
                updated_at=now,
                lease_expires_at=None,
                heartbeat_at=None,
            )
            updated = await self._repo.update_document(canonical, patch, writer_token=None)
            if not updated:
                current = await self._repo.get_document(canonical, include_content=False)
                if current is None:
                    return DeleteResult(
                        status="not_found",
                        document_id=canonical,
                        deleted_chunks=0,
                        resumed=False,
                    )
                document = current

        deleted_chunks = await self._finish_delete(canonical, document.chunk_count)
        return DeleteResult(
            status="deleted",
            document_id=canonical,
            deleted_chunks=deleted_chunks,
            resumed=resumed,
        )

    async def _finish_delete(self, document_id: str, deleted_chunks: int | None) -> int | None:
        return await finish_delete(
            self._repo,
            document_id,
            deleted_chunks=deleted_chunks,
            clock=self._clock,
            logger=self._logger,
        )


__all__ = ["DeleteWorkflow", "finish_delete"]
