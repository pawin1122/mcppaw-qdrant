"""Handler validation, success, and error-envelope tests for all nine tools."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest

from mcppaw_qdrant.config.loader import CliOverrides, load_config
from mcppaw_qdrant.config.models import AppConfig
from mcppaw_qdrant.domain.dto import (
    CollectionContext,
    FindQuery,
)
from mcppaw_qdrant.domain.dto import (
    DocumentSummary as DomainDocumentSummary,
)
from mcppaw_qdrant.domain.enums import DistanceMetric, DocumentStatus
from mcppaw_qdrant.domain.models import ChunkHit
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
    ReadOutcome,
    ReadResult,
    Stats,
    UploadDocumentRequest,
    UploadResult,
)
from mcppaw_qdrant.lifecycle.service import DocumentLifecycleService
from mcppaw_qdrant.retrieval.result import ResolvedSearchParams, SearchResult
from mcppaw_qdrant.retrieval.search import SearchService
from mcppaw_qdrant.runtime.errors import (
    CompatibilityError,
    ErrorCode,
    InvalidArgumentError,
    StorageError,
)
from mcppaw_qdrant.runtime.redact import Redactor
from mcppaw_qdrant.tools.context import ToolCallContext
from mcppaw_qdrant.tools.handlers import ToolHandlers

_MINIMAL = Path(__file__).resolve().parents[2] / "fixtures" / "configs" / "minimal.toml"
_UUID = "00000000-0000-4000-8000-000000000000"
_OTHER_UUID = "11111111-1111-4111-8111-111111111111"
_HASH = "0" * 64
_NOW = datetime(2026, 12, 1, 9, 30, 0, 123456, tzinfo=UTC)


@dataclass
class FakeClock:
    now: datetime = _NOW
    current_ms: int = 0

    def now_utc(self) -> datetime:
        return self.now

    def monotonic_ms(self) -> int:
        return self.current_ms


@dataclass
class FakeLifecycle:
    upload_result: UploadResult | None = None
    add_text_result: UploadResult | None = None
    read_outcome: ReadOutcome | None = None
    download_outcome: DownloadOutcome | None = None
    delete_result: DeleteResult | None = None
    find_result: FindResult | None = None
    list_result: PageResult | None = None
    stats: Stats | None = None
    error: BaseException | None = None
    delay: float = 0.0
    upload_requests: list[UploadDocumentRequest] = field(default_factory=list)
    add_text_requests: list[AddTextRequest] = field(default_factory=list)
    read_calls: list[tuple[DocumentRef | None, PageRequest]] = field(default_factory=list)
    download_calls: list[tuple[str, PageRequest]] = field(default_factory=list)
    delete_calls: list[str] = field(default_factory=list)
    find_queries: list[FindQuery] = field(default_factory=list)
    list_calls: list[tuple[str | None, int]] = field(default_factory=list)
    stats_calls: int = 0

    async def upload_document(self, request: UploadDocumentRequest) -> UploadResult:
        self.upload_requests.append(request)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error is not None:
            raise self.error
        assert self.upload_result is not None
        return self.upload_result

    async def add_text(self, request: AddTextRequest) -> UploadResult:
        self.add_text_requests.append(request)
        if self.error is not None:
            raise self.error
        assert self.add_text_result is not None
        return self.add_text_result

    async def read_document(
        self,
        ref: DocumentRef | None,
        page: PageRequest,
    ) -> ReadOutcome:
        self.read_calls.append((ref, page))
        if self.error is not None:
            raise self.error
        assert self.read_outcome is not None
        return self.read_outcome

    async def download_document(
        self,
        document_id: str,
        page: PageRequest,
    ) -> DownloadOutcome:
        self.download_calls.append((document_id, page))
        if self.error is not None:
            raise self.error
        assert self.download_outcome is not None
        return self.download_outcome

    async def delete_document(self, document_id: str) -> DeleteResult:
        self.delete_calls.append(document_id)
        if self.error is not None:
            raise self.error
        assert self.delete_result is not None
        return self.delete_result

    async def find_documents(self, query: FindQuery) -> FindResult:
        self.find_queries.append(query)
        if self.error is not None:
            raise self.error
        assert self.find_result is not None
        return self.find_result

    async def list_documents(
        self,
        cursor: str | None,
        limit: int,
    ) -> PageResult:
        self.list_calls.append((cursor, limit))
        if self.error is not None:
            raise self.error
        assert self.list_result is not None
        return self.list_result

    async def get_stats(self) -> Stats:
        self.stats_calls += 1
        if self.error is not None:
            raise self.error
        assert self.stats is not None
        return self.stats


@dataclass
class FakeSearch:
    result: SearchResult | None = None
    error: BaseException | None = None
    resolve_calls: int = 0
    search_calls: list[dict[str, Any]] = field(default_factory=list)
    delay: float = 0.0

    def resolve_params(
        self,
        *,
        top_k: int | None = None,
        candidate_limit: int | None = None,
        rerank_candidate_limit: int | None = None,
    ) -> ResolvedSearchParams:
        self.resolve_calls += 1
        k = top_k or 8
        candidate = candidate_limit or 30
        rerank = rerank_candidate_limit or 20
        if not candidate >= rerank >= k:
            raise InvalidArgumentError(reason="invalid_params", field="candidate_limit")
        return ResolvedSearchParams(
            top_k=k,
            candidate_limit=candidate,
            rerank_candidate_limit=rerank,
            rerank_enabled=False,
        )

    async def search(
        self,
        query: str,
        top_k: int | None = None,
        candidate_limit: int | None = None,
        rerank_candidate_limit: int | None = None,
    ) -> SearchResult:
        self.search_calls.append(
            {
                "query": query,
                "top_k": top_k,
                "candidate_limit": candidate_limit,
                "rerank_candidate_limit": rerank_candidate_limit,
            }
        )
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error is not None:
            raise self.error
        assert self.result is not None
        return self.result


def _config(*, dedup: bool = True) -> AppConfig:
    config = load_config(
        cli=CliOverrides(config_path=_MINIMAL),
        env={},
        cwd=_MINIMAL.parent,
    )
    if not dedup:
        config = config.model_copy(
            update={"dedup": config.dedup.model_copy(update={"enabled": False})}
        )
    return config


def _handlers(
    *,
    lifecycle: FakeLifecycle,
    search: FakeSearch,
    dedup: bool = True,
) -> tuple[ToolHandlers, FakeClock]:
    clock = FakeClock()
    config = _config(dedup=dedup)
    handlers = ToolHandlers(
        config=config,
        context=CollectionContext(knowledge_base="kb", collection="c"),
        lifecycle=cast(DocumentLifecycleService, lifecycle),
        search=cast(SearchService, search),
        clock=clock,
        logger=logging.getLogger("test.tools.handlers"),
        redactor=Redactor(),
    )
    return handlers, clock


def _ctx(
    name: str,
    *,
    budget_ms: int = 10_000,
    deadline_ms: int = 10_000,
    cancel_event: asyncio.Event | None = None,
) -> ToolCallContext:
    return ToolCallContext(
        request_id="req-1",
        tool_name=name,
        received_at=_NOW,
        deadline_ms=deadline_ms,
        budget_ms=budget_ms,
        deadline_source="tool",
        cancel_event=cancel_event,
    )


def _data(outcome: Any) -> dict[str, Any]:
    value = outcome.envelope.get("data")
    assert isinstance(value, dict)
    return cast(dict[str, Any], value)


def _error(outcome: Any) -> dict[str, Any]:
    value = outcome.envelope.get("error")
    assert isinstance(value, dict)
    return cast(dict[str, Any], value)


def _details(error: dict[str, Any]) -> dict[str, Any]:
    value = error.get("details")
    assert isinstance(value, dict)
    return cast(dict[str, Any], value)


def _upload_result(**overrides: Any) -> UploadResult:
    values: dict[str, Any] = {
        "document_id": _UUID,
        "filename": "会议纪要.md",
        "title": "周会纪要",
        "source": "manual",
        "tags": ["会议"],
        "chunk_count": 2,
        "status": "ready",
        "duplicate": False,
        "content_hash": _HASH,
        "size_bytes": 12,
        "normalized_bytes": 10,
        "created_at": _NOW,
        "updated_at": _NOW,
    }
    values.update(overrides)
    return UploadResult(**values)


def _chunk_hit(**overrides: Any) -> ChunkHit:
    values: dict[str, Any] = {
        "document_id": _UUID,
        "filename": "会议纪要.md",
        "title": "周会纪要",
        "source": "manual",
        "tags": ["会议"],
        "chunk_index": 0,
        "content": "会议结论",
        "score": 0.9,
        "vector_score": 0.8,
        "rerank_score": None,
        "heading_path": "",
        "start_offset": 0,
        "end_offset": 4,
        "content_hash": _HASH,
    }
    values.update(overrides)
    return ChunkHit(**values)


def _search_result(hits: list[ChunkHit], **overrides: Any) -> SearchResult:
    values: dict[str, Any] = {
        "hits": hits,
        "top_k": 5,
        "candidate_limit": 30,
        "rerank_candidate_limit": 20,
        "rerank_enabled": False,
        "rerank_applied": False,
        "rerank_model": None,
        "rerank_fallback_used": False,
        "rerank_degraded": False,
        "rerank_skip_reason": "disabled",
        "rerank_failure_code": None,
        "degraded_reason": None,
        "candidate_count": len(hits),
    }
    values.update(overrides)
    return SearchResult(**values)


def _domain_summary(**overrides: Any) -> DomainDocumentSummary:
    values: dict[str, Any] = {
        "document_id": _UUID,
        "filename": "会议纪要.md",
        "title": "周会纪要",
        "source": "manual",
        "tags": ["会议"],
        "size_bytes": 12,
        "normalized_bytes": 10,
        "chunk_count": 2,
        "created_at": _NOW,
        "updated_at": _NOW,
        "status": DocumentStatus.READY,
    }
    values.update(overrides)
    return DomainDocumentSummary(**values)


def _read_result(**overrides: Any) -> ReadResult:
    values: dict[str, Any] = {
        "document": _domain_summary(),
        "metadata": {"team": "平台组"},
        "content": "会议结论",
        "offset": 0,
        "next_offset": None,
        "total_chars": 4,
        "total_bytes": 12,
        "page_bytes": 12,
        "content_hash": _HASH,
        "has_more": False,
        "page_index": 1,
        "next_cursor": None,
    }
    values.update(overrides)
    return ReadResult(**values)


def _download_result(**overrides: Any) -> DownloadResult:
    values: dict[str, Any] = {
        **_read_result().model_dump(),
        "filename": "会议纪要.md",
        "encoding": "utf-8",
    }
    values.update(overrides)
    return DownloadResult(**values)


def _stats() -> Stats:
    return Stats(
        collection="c",
        knowledge_base="kb",
        documents=DocumentsStats(
            ready=1,
            processing=0,
            failed=0,
            deleting=0,
            total=1,
        ),
        chunks=ChunksStats(visible=2, total=2),
        latest_ready_created_at=_NOW,
        latest_ready_updated_at=_NOW,
        embedding=EmbeddingStats(
            model="embedding-model",
            dim=4,
            fingerprint_short="0" * 16,
            vector_name="dense",
            distance=DistanceMetric.COSINE,
        ),
        chunker_fingerprint_short="1" * 16,
        schema_version=1,
        payload_index_version=1,
        program_version="test-version",
    )


def _delete_result(
    *,
    status: str = "deleted",
    deleted_chunks: int | None = 2,
) -> DeleteResult:
    return DeleteResult(
        status=cast(Any, status),
        document_id=_UUID,
        deleted_chunks=deleted_chunks,
        resumed=False,
    )


def _find_result(**overrides: Any) -> FindResult:
    values: dict[str, Any] = {
        "documents": [_domain_summary()],
        "count": 1,
        "limit": 20,
        "has_more": False,
        "truncated": False,
    }
    values.update(overrides)
    return FindResult(**values)


def _page_result(**overrides: Any) -> PageResult:
    values: dict[str, Any] = {
        "documents": [_domain_summary()],
        "count": 1,
        "limit": 20,
        "next_cursor": None,
        "has_more": False,
        "truncated": False,
        "truncated_reason": None,
    }
    values.update(overrides)
    return PageResult(**values)


async def test_upload_document_success_maps_result() -> None:
    lifecycle = FakeLifecycle(
        upload_result=_upload_result(duplicate=True),
    )
    handlers, _ = _handlers(lifecycle=lifecycle, search=FakeSearch())
    outcome = await handlers.invoke_tool(
        "upload_document",
        {
            "filename": "会议纪要.md",
            "content": "# 周会\n\n会议结论：……",
            "title": "周会纪要",
            "tags": ["会议"],
            "metadata": {"team": "平台组", "round": 3},
        },
        _ctx("upload_document"),
    )
    assert outcome.is_error is False
    data = _data(outcome)
    assert data["knowledge_base"] == "kb"
    assert data["collection"] == "c"
    assert data["document_id"] == _UUID
    assert data["duplicate"] is True
    request = lifecycle.upload_requests[0]
    assert request.filename == "会议纪要.md"
    assert request.metadata == {"team": "平台组", "round": 3}


async def test_upload_document_duplicate_omitted_when_dedup_disabled() -> None:
    lifecycle = FakeLifecycle(upload_result=_upload_result(duplicate=True))
    handlers, _ = _handlers(lifecycle=lifecycle, search=FakeSearch(), dedup=False)
    outcome = await handlers.invoke_tool(
        "upload_document",
        {"filename": "a.md", "content": "x"},
        _ctx("upload_document"),
    )
    data = _data(outcome)
    assert "duplicate" not in data


async def test_add_text_success_maps_result() -> None:
    lifecycle = FakeLifecycle(add_text_result=_upload_result(filename="text-x.md"))
    handlers, _ = _handlers(lifecycle=lifecycle, search=FakeSearch())
    outcome = await handlers.invoke_tool(
        "add_text",
        {"text": "会议结论：下周一上线。", "source": "chat"},
        _ctx("add_text"),
    )
    assert outcome.is_error is False
    data = _data(outcome)
    assert data["filename"] == "text-x.md"
    assert lifecycle.add_text_requests[0].text == "会议结论：下周一上线。"


async def test_search_success_maps_hits_and_rerank_flags() -> None:
    fake_search = FakeSearch(result=_search_result([_chunk_hit()]))
    handlers, _ = _handlers(lifecycle=FakeLifecycle(), search=fake_search)
    outcome = await handlers.invoke_tool(
        "search",
        {"query": "会议结论是什么", "top_k": 5},
        _ctx("search"),
    )
    assert outcome.is_error is False
    data = _data(outcome)
    assert data["count"] == 1
    results = cast(list[dict[str, Any]], data["results"])
    assert results[0]["filename"] == "会议纪要.md"
    assert results[0]["rerank_applied"] is False
    assert results[0]["rerank_model"] is None
    assert fake_search.search_calls[0]["query"] == "会议结论是什么"


async def test_search_empty_result_is_ok() -> None:
    fake_search = FakeSearch(result=_search_result([]))
    handlers, _ = _handlers(lifecycle=FakeLifecycle(), search=fake_search)
    outcome = await handlers.invoke_tool(
        "search",
        {"query": "没有命中"},
        _ctx("search"),
    )
    assert outcome.is_error is False
    data = _data(outcome)
    assert data["results"] == []
    assert data["count"] == 0


async def test_upload_schema_rejects_path_separator_before_service() -> None:
    lifecycle = FakeLifecycle(upload_result=_upload_result())
    handlers, _ = _handlers(lifecycle=lifecycle, search=FakeSearch())
    outcome = await handlers.invoke_tool(
        "upload_document",
        {"filename": "a/b.md", "content": "x"},
        _ctx("upload_document"),
    )
    assert outcome.is_error is True
    error = _error(outcome)
    assert error["code"] == "INVALID_ARGUMENT"
    assert _details(error)["field"] == "filename"
    assert lifecycle.upload_requests == []


async def test_upload_filename_utf8_limit_before_service() -> None:
    lifecycle = FakeLifecycle(upload_result=_upload_result())
    handlers, _ = _handlers(lifecycle=lifecycle, search=FakeSearch())
    outcome = await handlers.invoke_tool(
        "upload_document",
        {"filename": "会" * 100 + ".md", "content": "x"},
        _ctx("upload_document"),
    )
    assert outcome.is_error is True
    error = _error(outcome)
    assert _details(error)["field"] == "filename"
    assert lifecycle.upload_requests == []


async def test_upload_metadata_serialization_limit_before_service() -> None:
    lifecycle = FakeLifecycle(upload_result=_upload_result())
    handlers, _ = _handlers(lifecycle=lifecycle, search=FakeSearch())
    metadata = {f"k{index}": "会" * 300 for index in range(30)}
    arguments: dict[str, Any] = {
        "filename": "a.md",
        "content": "x",
        "metadata": metadata,
    }
    outcome = await handlers.invoke_tool(
        "upload_document",
        arguments,
        _ctx("upload_document"),
    )
    assert outcome.is_error is True
    error = _error(outcome)
    assert _details(error)["field"] == "metadata"
    assert lifecycle.upload_requests == []


async def test_search_blank_query_is_invalid_before_service() -> None:
    fake_search = FakeSearch(result=_search_result([]))
    handlers, _ = _handlers(lifecycle=FakeLifecycle(), search=fake_search)
    outcome = await handlers.invoke_tool(
        "search",
        {"query": "   "},
        _ctx("search"),
    )
    assert outcome.is_error is True
    error = _error(outcome)
    assert error["code"] == "INVALID_ARGUMENT"
    assert _details(error)["field"] == "query"
    assert fake_search.resolve_calls == 0


async def test_search_invalid_cnk_is_invalid_before_service() -> None:
    fake_search = FakeSearch(result=_search_result([]))
    handlers, _ = _handlers(lifecycle=FakeLifecycle(), search=fake_search)
    outcome = await handlers.invoke_tool(
        "search",
        {"query": "x", "top_k": 50, "candidate_limit": 10},
        _ctx("search"),
    )
    assert outcome.is_error is True
    error = _error(outcome)
    assert error["code"] == "INVALID_ARGUMENT"
    assert fake_search.search_calls == []


async def test_service_error_is_mapped_with_details_filter() -> None:
    lifecycle = FakeLifecycle(
        error=StorageError(
            ErrorCode.QDRANT_TIMEOUT,
            "Qdrant 响应超时（3000 ms）。可重试。",
            details={"stage": "upload", "timeout_ms": 3000, "content": "secret"},
        )
    )
    handlers, _ = _handlers(lifecycle=lifecycle, search=FakeSearch())
    outcome = await handlers.invoke_tool(
        "upload_document",
        {"filename": "a.md", "content": "x"},
        _ctx("upload_document"),
    )
    assert outcome.is_error is True
    error = _error(outcome)
    assert error["code"] == "QDRANT_TIMEOUT"
    assert _details(error) == {"stage": "upload", "timeout_ms": 3000}


async def test_request_timeout_uses_context_budget() -> None:
    lifecycle = FakeLifecycle(
        upload_result=_upload_result(),
        delay=0.05,
    )
    handlers, _ = _handlers(lifecycle=lifecycle, search=FakeSearch())
    outcome = await handlers.invoke_tool(
        "upload_document",
        {"filename": "a.md", "content": "x"},
        _ctx("upload_document", budget_ms=10, deadline_ms=10),
    )
    assert outcome.is_error is True
    error = _error(outcome)
    assert error["code"] == "REQUEST_TIMEOUT"
    assert _details(error) == {"stage": "tool", "timeout_ms": 10}


async def test_cancel_event_cancels_the_call() -> None:
    lifecycle = FakeLifecycle(
        upload_result=_upload_result(),
        delay=0.05,
    )
    handlers, _ = _handlers(lifecycle=lifecycle, search=FakeSearch())
    cancel_event = asyncio.Event()
    task = asyncio.create_task(
        handlers.invoke_tool(
            "upload_document",
            {"filename": "a.md", "content": "x"},
            _ctx("upload_document", cancel_event=cancel_event),
        )
    )
    await asyncio.sleep(0)
    cancel_event.set()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_unknown_tool_raises_key_error() -> None:
    handlers, _ = _handlers(lifecycle=FakeLifecycle(), search=FakeSearch())
    with pytest.raises(KeyError):
        await handlers.invoke_tool("not_a_tool", {}, _ctx("not_a_tool"))


async def test_read_document_document_state_mapping() -> None:
    lifecycle = FakeLifecycle(
        read_outcome=ReadOutcome(
            state="document",
            result=_read_result(),
            count=1,
        )
    )
    handlers, _ = _handlers(lifecycle=lifecycle, search=FakeSearch())
    outcome = await handlers.invoke_tool(
        "read_document",
        {"document_id": _UUID},
        _ctx("read_document"),
    )
    assert outcome.is_error is False
    data = _data(outcome)
    assert data["state"] == "document"
    document = cast(dict[str, Any], data["document"])
    assert document["document_id"] == _UUID
    assert document["mime_type"] == "text/markdown"
    assert document["content"] == "会议结论"
    assert document["metadata"] == {"team": "平台组"}
    ref, page = lifecycle.read_calls[0]
    assert ref is not None
    assert ref.document_id == _UUID
    assert page.page_bytes is None


async def test_read_document_candidates_state_mapping() -> None:
    lifecycle = FakeLifecycle(
        read_outcome=ReadOutcome(
            state="candidates",
            candidates=[
                _domain_summary(),
                _domain_summary(document_id=_OTHER_UUID),
            ],
            count=2,
        )
    )
    handlers, _ = _handlers(lifecycle=lifecycle, search=FakeSearch())
    outcome = await handlers.invoke_tool(
        "read_document",
        {"filename": "会议纪要.md"},
        _ctx("read_document"),
    )
    data = _data(outcome)
    assert data["state"] == "candidates"
    ref = cast(dict[str, Any], data["ref"])
    assert ref["document_id"] is None
    assert ref["filename"] == "会议纪要.md"
    assert data["count"] == 2
    assert data["has_more"] is False
    assert data["message"] == "同名文档有多篇，请使用 document_id 精确读取。"


async def test_read_document_not_found_state_mapping() -> None:
    lifecycle = FakeLifecycle(
        read_outcome=ReadOutcome(state="NOT_FOUND", count=0)
    )
    handlers, _ = _handlers(lifecycle=lifecycle, search=FakeSearch())
    outcome = await handlers.invoke_tool(
        "read_document",
        {"filename": "不存在.md"},
        _ctx("read_document"),
    )
    assert outcome.is_error is False
    data = _data(outcome)
    assert data["state"] == "NOT_FOUND"
    assert data["message"] == "文档不存在、已删除或尚未 ready。"


async def test_read_document_rejects_cursor_with_other_fields() -> None:
    lifecycle = FakeLifecycle()
    handlers, _ = _handlers(lifecycle=lifecycle, search=FakeSearch())
    outcome = await handlers.invoke_tool(
        "read_document",
        {"cursor": "opaque", "document_id": _UUID},
        _ctx("read_document"),
    )
    assert outcome.is_error is True
    assert _details(_error(outcome))["field"] == "cursor"
    assert lifecycle.read_calls == []


async def test_read_document_filename_utf8_limit() -> None:
    lifecycle = FakeLifecycle()
    handlers, _ = _handlers(lifecycle=lifecycle, search=FakeSearch())
    outcome = await handlers.invoke_tool(
        "read_document",
        {"filename": "会" * 100 + ".md"},
        _ctx("read_document"),
    )
    assert outcome.is_error is True
    assert _details(_error(outcome))["field"] == "filename"
    assert lifecycle.read_calls == []


async def test_download_document_document_state_mapping() -> None:
    lifecycle = FakeLifecycle(
        download_outcome=DownloadOutcome(
            state="document",
            result=_download_result(),
        )
    )
    handlers, _ = _handlers(lifecycle=lifecycle, search=FakeSearch())
    outcome = await handlers.invoke_tool(
        "download_document",
        {"document_id": _UUID},
        _ctx("download_document"),
    )
    assert outcome.is_error is False
    data = _data(outcome)
    assert data["state"] == "document"
    assert data["filename"] == "会议纪要.md"
    assert data["mime_type"] == "text/markdown"
    assert data["encoding"] == "utf-8"
    assert data["hash_algorithm"] == "sha256"
    document_id, page = lifecycle.download_calls[0]
    assert document_id == _UUID
    assert page.page_bytes is None


async def test_download_document_not_found_mapping() -> None:
    lifecycle = FakeLifecycle(
        download_outcome=DownloadOutcome(state="NOT_FOUND")
    )
    handlers, _ = _handlers(lifecycle=lifecycle, search=FakeSearch())
    outcome = await handlers.invoke_tool(
        "download_document",
        {"document_id": _UUID},
        _ctx("download_document"),
    )
    assert outcome.is_error is False
    data = _data(outcome)
    assert data["state"] == "NOT_FOUND"
    assert data["document_id"] == _UUID
    assert data["message"] == "文档不存在、已删除或尚未 ready。"


async def test_download_document_rejects_cursor_with_page_size() -> None:
    lifecycle = FakeLifecycle()
    handlers, _ = _handlers(lifecycle=lifecycle, search=FakeSearch())
    outcome = await handlers.invoke_tool(
        "download_document",
        {"document_id": _UUID, "cursor": "opaque", "page_size": 4096},
        _ctx("download_document"),
    )
    assert outcome.is_error is True
    assert _details(_error(outcome))["field"] == "page_size"
    assert lifecycle.download_calls == []


async def test_delete_document_deleted_and_not_found_mapping() -> None:
    deleted = FakeLifecycle(delete_result=_delete_result())
    handlers, _ = _handlers(lifecycle=deleted, search=FakeSearch())
    outcome = await handlers.invoke_tool(
        "delete_document",
        {"document_id": _UUID},
        _ctx("delete_document"),
    )
    data = _data(outcome)
    assert data["deleted"] is True
    assert data["existed_before"] is True
    assert data["chunks_before"] == 2
    assert data["message"] == "已删除。"

    missing = FakeLifecycle(
        delete_result=_delete_result(status="not_found", deleted_chunks=0)
    )
    handlers2, _ = _handlers(lifecycle=missing, search=FakeSearch())
    outcome2 = await handlers2.invoke_tool(
        "delete_document",
        {"document_id": _UUID},
        _ctx("delete_document"),
    )
    data2 = _data(outcome2)
    assert data2["deleted"] is False
    assert data2["existed_before"] is False
    assert data2["chunks_before"] == 0
    assert data2["message"] == "文档不存在（可能已被删除）。"


async def test_find_documents_maps_result_and_default_limit() -> None:
    lifecycle = FakeLifecycle(
        find_result=_find_result(has_more=True, truncated=True)
    )
    handlers, _ = _handlers(lifecycle=lifecycle, search=FakeSearch())
    outcome = await handlers.invoke_tool(
        "find_documents",
        {"filename": "周会"},
        _ctx("find_documents"),
    )
    data = _data(outcome)
    assert data["count"] == 1
    assert data["has_more"] is True
    assert data["truncated"] is True
    assert data["documents"][0]["filename"] == "会议纪要.md"
    query = lifecycle.find_queries[0]
    assert query.filename == "周会"
    assert query.limit == 20


async def test_find_documents_requires_query_and_nonblank() -> None:
    lifecycle = FakeLifecycle(find_result=_find_result())
    handlers, _ = _handlers(lifecycle=lifecycle, search=FakeSearch())
    missing = await handlers.invoke_tool(
        "find_documents",
        {},
        _ctx("find_documents"),
    )
    assert missing.is_error is True
    assert _details(_error(missing))["field"] == "query"
    blank = await handlers.invoke_tool(
        "find_documents",
        {"title": "   "},
        _ctx("find_documents"),
    )
    assert blank.is_error is True
    assert _details(_error(blank))["field"] == "title"
    assert lifecycle.find_queries == []


async def test_list_documents_maps_result_and_default_limit() -> None:
    lifecycle = FakeLifecycle(
        list_result=_page_result(
            next_cursor="next",
            has_more=True,
        )
    )
    handlers, _ = _handlers(lifecycle=lifecycle, search=FakeSearch())
    outcome = await handlers.invoke_tool(
        "list_documents",
        {},
        _ctx("list_documents"),
    )
    data = _data(outcome)
    assert data["next_cursor"] == "next"
    assert data["has_more"] is True
    assert data["documents"][0]["document_id"] == _UUID
    cursor, limit = lifecycle.list_calls[0]
    assert cursor is None
    assert limit == 20


async def test_get_stats_maps_nested_stats() -> None:
    lifecycle = FakeLifecycle(stats=_stats())
    handlers, _ = _handlers(lifecycle=lifecycle, search=FakeSearch())
    outcome = await handlers.invoke_tool(
        "get_stats",
        {},
        _ctx("get_stats"),
    )
    assert outcome.is_error is False
    data = _data(outcome)
    assert data["knowledge_base"] == "kb"
    assert data["collection"] == "c"
    documents = cast(dict[str, Any], data["documents"])
    embedding = cast(dict[str, Any], data["embedding"])
    assert documents["ready"] == 1
    assert embedding["distance"] == "Cosine"
    assert embedding["model"] == "embedding-model"
    assert data["program_version"] == "test-version"
    assert lifecycle.stats_calls == 1


async def test_get_stats_service_error_uses_envelope() -> None:
    lifecycle = FakeLifecycle(
        error=CompatibilityError(
            ErrorCode.MANIFEST_MISSING,
            "collection 缺少 manifest，可能由其他工具创建。请改用新知识库或显式迁移。",
            details={"collection": "c"},
        )
    )
    handlers, _ = _handlers(lifecycle=lifecycle, search=FakeSearch())
    outcome = await handlers.invoke_tool(
        "get_stats",
        {},
        _ctx("get_stats"),
    )
    assert outcome.is_error is True
    error = _error(outcome)
    assert error["code"] == "MANIFEST_MISSING"
    assert _details(error) == {"collection": "c"}
