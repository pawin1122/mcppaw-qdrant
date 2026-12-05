"""FastMCP memory-client E2E over real /05 services (10.10).

The only substitutes are ``FakeRepository``/``FakeProviders`` (plus an
in-memory transport); lifecycle and retrieval are the real services.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, cast

import pytest
from mcp.client.session import ClientSession
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import CallToolResult, TextContent

from mcppaw_qdrant import __version__
from mcppaw_qdrant.config.collection import resolve_collection
from mcppaw_qdrant.config.defaults import resolve_retrieval_params
from mcppaw_qdrant.domain.dto import CollectionContext
from mcppaw_qdrant.lifecycle.service import DocumentLifecycleService
from mcppaw_qdrant.lifecycle.upload import VectorizationPort
from mcppaw_qdrant.retrieval.search import SearchService
from mcppaw_qdrant.retrieval.vectorization import VectorizationService
from mcppaw_qdrant.runtime.ids import Uuid4Generator
from mcppaw_qdrant.runtime.redact import Redactor
from mcppaw_qdrant.tools.handlers import ToolHandlers
from mcppaw_qdrant.tools.registry import TOOL_SPECS, get_spec
from mcppaw_qdrant.tools.schemas import tool_input_schema, tool_output_schema
from mcppaw_qdrant.transport.context import (
    CallCancellationRegistry,
    CallContextFactory,
)
from mcppaw_qdrant.transport.server import ToolAdapter, build_server
from tests.unit.lifecycle.conftest import (
    FakeClock,
    FakeIds,
    LifecycleRepository,
    load_config_for,
    make_manifest,
    make_manifest_factory,
    make_params,
)
from tests.unit.retrieval.support import (
    FakeEmbeddingProvider,
    FakeEmbeddingProviderFactory,
)

_LOGGER = logging.getLogger("test.tools.e2e")
_UUID = "00000000-0000-4000-8000-000000000000"
_OTHER_UUID = "11111111-1111-4111-8111-111111111111"


def _build(
    tmp_path: Path,
    *,
    delay: float = 0.0,
) -> tuple[Any, ToolHandlers, CallCancellationRegistry, FakeClock, FakeEmbeddingProvider]:
    config = load_config_for(tmp_path, dim=4)
    params = make_params()
    clock = FakeClock()
    ids = FakeIds()
    manifest = make_manifest(config, params, dim=4)
    repo = LifecycleRepository(exists=True, manifest=manifest)
    provider = FakeEmbeddingProvider(dim=4, response_dim=4, document_delay=delay)
    factory = FakeEmbeddingProviderFactory(response_dim=4)
    vectorization = VectorizationService(
        provider=provider,
        provider_factory=factory,
        embedding=config.embedding,
        clock=clock,
        logger=_LOGGER,
    )
    manifest_factory = make_manifest_factory(config, params)
    context = CollectionContext(
        knowledge_base=config.knowledge_base.name,
        collection=resolve_collection(
            knowledge_base_name=config.knowledge_base.name,
            override=config.qdrant.collection,
        ),
    )
    lifecycle = DocumentLifecycleService(
        config=config,
        context=context,
        repo=repo,
        vectorization=cast(VectorizationPort, vectorization),
        chunk_params=params,
        manifest_factory=manifest_factory,
        clock=clock,
        ids=ids,
        logger=_LOGGER,
    )
    search = SearchService(
        config=config,
        repo=repo,
        vectorization=vectorization,
        rerank_provider=None,
        retrieval_params=resolve_retrieval_params(
            config.retrieval,
            config.rerank,
            distance=config.qdrant.distance,
        ),
        manifest_factory=manifest_factory,
        clock=clock,
        logger=_LOGGER,
    )
    handlers = ToolHandlers(
        config=config,
        context=context,
        lifecycle=lifecycle,
        search=search,
        clock=clock,
        logger=_LOGGER,
        redactor=Redactor(),
    )
    registry = CallCancellationRegistry()
    server = build_server(
        config=config,
        handlers=handlers,
        ctx_factory=CallContextFactory(
            config=config,
            ids=Uuid4Generator(),
            clock=clock,
        ),
        cancellation_registry=registry,
        logger=_LOGGER,
    )
    return server, handlers, registry, clock, provider


@asynccontextmanager
async def _connected(tmp_path: Path) -> AsyncIterator[ClientSession]:
    server, _, _, _, _ = _build(tmp_path)
    async with create_connected_server_and_client_session(server) as session:
        yield session


def _payload(result: CallToolResult) -> dict[str, Any]:
    assert result.isError is False
    assert result.structuredContent is not None
    envelope = result.structuredContent
    assert envelope["ok"] is True
    content = result.content[0]
    assert isinstance(content, TextContent)
    assert json.loads(content.text) == envelope
    return cast(dict[str, Any], envelope["data"])


@pytest.mark.asyncio
async def test_list_tools_publishes_frozen_schemas(tmp_path: Path) -> None:
    async with _connected(tmp_path) as session:
        await session.initialize()
        listed = await session.list_tools()
    assert [tool.name for tool in listed.tools] == [spec.name for spec in TOOL_SPECS]
    for tool, spec in zip(listed.tools, TOOL_SPECS, strict=True):
        assert tool.inputSchema == tool_input_schema(spec.input_model)
        assert tool.outputSchema is not None
        assert tool.outputSchema["type"] == "object"
        assert tool.outputSchema == tool_output_schema(spec)


@pytest.mark.asyncio
async def test_server_info_uses_single_version_source(tmp_path: Path) -> None:
    async with _connected(tmp_path) as session:
        result = await session.initialize()
    assert result.serverInfo.name == "mcppaw-qdrant"
    assert result.serverInfo.version == __version__


@pytest.mark.asyncio
async def test_nine_tools_against_real_services(tmp_path: Path) -> None:
    async with _connected(tmp_path) as session:
        await session.initialize()
        upload = await session.call_tool(
            "upload_document",
            {"filename": "会议纪要.md", "content": "会议结论：下周一上线。"},
        )
        upload_data = _payload(upload)
        document_id = upload_data["document_id"]
        add_text = await session.call_tool("add_text", {"text": "补充笔记。"})
        _payload(add_text)
        search = await session.call_tool("search", {"query": "会议结论"})
        search_data = _payload(search)
        assert search_data["count"] >= 1
        read = await session.call_tool("read_document", {"document_id": document_id})
        read_data = _payload(read)
        assert read_data["state"] == "document"
        assert read_data["document"]["mime_type"] == "text/markdown"
        download = await session.call_tool(
            "download_document",
            {"document_id": document_id},
        )
        download_data = _payload(download)
        assert download_data["state"] == "document"
        find = await session.call_tool("find_documents", {"filename": "会议"})
        find_data = _payload(find)
        assert find_data["documents"]
        list_result = await session.call_tool("list_documents", {})
        list_data = _payload(list_result)
        assert list_data["documents"]
        assert list_data["has_more"] == (list_data["next_cursor"] is not None)
        stats = await session.call_tool("get_stats", {})
        stats_data = _payload(stats)
        assert stats_data["documents"]["ready"] >= 1
        deleted = await session.call_tool(
            "delete_document",
            {"document_id": document_id},
        )
        deleted_data = _payload(deleted)
        assert deleted_data["deleted"] is True
        missing_read = await session.call_tool(
            "read_document",
            {"document_id": document_id},
        )
        assert _payload(missing_read)["state"] == "NOT_FOUND"
        missing_download = await session.call_tool(
            "download_document",
            {"document_id": document_id},
        )
        assert _payload(missing_download)["state"] == "NOT_FOUND"


@pytest.mark.asyncio
async def test_read_candidates_tri_state(tmp_path: Path) -> None:
    async with _connected(tmp_path) as session:
        await session.initialize()
        first = await session.call_tool(
            "upload_document",
            {"filename": "同名.md", "content": "第一份内容。"},
        )
        _payload(first)
        second = await session.call_tool(
            "upload_document",
            {"filename": "同名.md", "content": "第二份内容。"},
        )
        _payload(second)
        read = await session.call_tool("read_document", {"filename": "同名.md"})
    data = _payload(read)
    assert data["state"] == "candidates"
    assert data["count"] >= 2
    assert data["ref"] == {"document_id": None, "filename": "同名.md"}
    assert data["message"] == "同名文档有多篇，请使用 document_id 精确读取。"


@pytest.mark.asyncio
async def test_error_mapping_for_invalid_cursor(tmp_path: Path) -> None:
    async with _connected(tmp_path) as session:
        await session.initialize()
        result = await session.call_tool(
            "read_document",
            {"cursor": "not-a-valid-cursor"},
        )
    assert result.isError is True
    assert result.structuredContent is not None
    error = cast(dict[str, Any], result.structuredContent["error"])
    assert error["code"] == "INVALID_CURSOR"


@pytest.mark.asyncio
async def test_invalid_arguments_use_envelope(tmp_path: Path) -> None:
    async with _connected(tmp_path) as session:
        await session.initialize()
        result = await session.call_tool(
            "upload_document",
            {"filename": "目录/会议.md", "content": "正文"},
        )
    assert result.isError is True
    assert result.structuredContent is not None
    error = cast(dict[str, Any], result.structuredContent["error"])
    assert error["code"] == "INVALID_ARGUMENT"


@pytest.mark.asyncio
async def test_unknown_tool_is_protocol_error(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="test.tools.e2e"):
        async with _connected(tmp_path) as session:
            await session.initialize()
            result = await session.call_tool("not_a_tool", {})
    assert result.isError is True
    assert result.structuredContent is None
    content = result.content[0]
    assert isinstance(content, TextContent)
    assert content.text.startswith("Unknown tool")
    assert any(
        getattr(record, "mcp_error", None) == "MCP_PROTOCOL_ERROR"
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_escaped_exception_logs_protocol_error_and_keeps_internal_envelope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    server, handlers, _, _, _ = _build(tmp_path)

    async def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("secret-stack-detail")

    monkeypatch.setattr(handlers, "invoke_tool", boom)
    with caplog.at_level(logging.WARNING, logger="test.tools.e2e"):
        async with create_connected_server_and_client_session(server) as session:
            await session.initialize()
            result = await session.call_tool(
                "upload_document",
                {"filename": "a.md", "content": "x"},
            )
    assert result.isError is True
    assert result.structuredContent is not None
    error = cast(dict[str, Any], result.structuredContent["error"])
    assert error["code"] == "INTERNAL_ERROR"
    assert set(error["details"]) == {"request_id"}
    content = result.content[0]
    assert isinstance(content, TextContent)
    assert "secret-stack-detail" not in content.text
    assert any(
        getattr(record, "mcp_error", None) == "MCP_PROTOCOL_ERROR"
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_cancellation_through_adapter_with_real_services(
    tmp_path: Path,
) -> None:
    _, handlers, registry, clock, provider = _build(tmp_path, delay=0.5)
    adapter = ToolAdapter(
        spec=get_spec("upload_document"),
        handlers=handlers,
        ctx_factory=CallContextFactory(
            config=handlers._config,
            ids=Uuid4Generator(),
            clock=clock,
        ),
        cancellation_registry=registry,
    )
    task = asyncio.create_task(adapter(filename="a.md", content="x"))
    for _ in range(100):
        if provider.document_calls > 0 and registry._events:
            break
        await asyncio.sleep(0.01)
    request_id = next(iter(registry._events))
    registry.cancel(request_id)
    with pytest.raises(asyncio.CancelledError):
        await task
