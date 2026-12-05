"""Document lifecycle and retrieval orchestration (09)."""

from __future__ import annotations

from mcppaw_qdrant.lifecycle.dto import (
    AddTextRequest,
    ChunksStats,
    DeleteResult,
    DocumentRef,
    DocumentsStats,
    DownloadOutcome,
    DownloadResult,
    EmbeddingStats,
    FindResult,
    PageRequest,
    PageResult,
    PageSlice,
    ReadOutcome,
    ReadResult,
    RecoveryReport,
    Stats,
    UploadDocumentRequest,
    UploadResult,
)
from mcppaw_qdrant.lifecycle.pagination import CursorCodec, ReadCursor, slice_page
from mcppaw_qdrant.lifecycle.read import ReadWorkflow
from mcppaw_qdrant.lifecycle.recovery import DoctorService, RecoveryService
from mcppaw_qdrant.lifecycle.service import DocumentLifecycleService

__all__ = [
    "AddTextRequest",
    "ChunksStats",
    "CursorCodec",
    "DeleteResult",
    "DoctorService",
    "DocumentLifecycleService",
    "DocumentRef",
    "DocumentsStats",
    "DownloadOutcome",
    "DownloadResult",
    "EmbeddingStats",
    "FindResult",
    "PageRequest",
    "PageResult",
    "PageSlice",
    "ReadCursor",
    "ReadOutcome",
    "ReadResult",
    "ReadWorkflow",
    "RecoveryReport",
    "RecoveryService",
    "Stats",
    "UploadDocumentRequest",
    "UploadResult",
    "slice_page",
]
