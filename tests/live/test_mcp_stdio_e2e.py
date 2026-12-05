"""Real MCP stdio E2E: real serve process, real Qdrant, real channels.

Every test uses a unique ``mcppaw_e2e_*`` collection (fixture cleanup) and
never prints or persists endpoints/keys. The error-envelope and success
envelope checks assert text/structured consistency on every call.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any

import pytest

from mcppaw_qdrant import __version__
from tests.live.support import (
    LiveSettings,
    error_payload,
    knowledge_base_name,
    live_session,
    payload,
    protocol_error_text,
)

pytestmark = pytest.mark.live

_TOOL_NAMES = [
    "upload_document",
    "add_text",
    "search",
    "read_document",
    "download_document",
    "delete_document",
    "find_documents",
    "list_documents",
    "get_stats",
]


def _document(token: str) -> str:
    return (
        "# 会议纪要\n\n"
        f"会议结论：下周一上线，由小王负责发布（批次 {token}）。\n\n"
        "## 行动项\n\n"
        "- 完成回归测试并记录结果。\n"
        "- 更新使用手册中的安装章节。\n"
        "- 周五前完成安全评审。\n\n"
        "## 风险\n\n"
        "真实渠道延迟可能影响首次上传耗时，需要在发布说明中注明。\n"
    )


async def test_nine_tools_over_real_stdio(
    settings: LiveSettings,
    e2e_collection: str,
) -> None:
    knowledge_base = knowledge_base_name(e2e_collection)
    token = uuid.uuid4().hex[:10]
    content = _document(token)

    async with live_session(
        settings,
        collection=e2e_collection,
        knowledge_base=knowledge_base,
        rerank_enabled=False,
    ) as session:
        tools = await session.list_tools()
        assert [tool.name for tool in tools.tools] == _TOOL_NAMES

        uploaded = payload(
            await session.call_tool(
                "upload_document",
                {
                    "filename": "会议纪要.md",
                    "content": content,
                    "title": "周会纪要",
                    "source": "e2e",
                    "metadata": {"批次": token},
                    "tags": ["e2e", "会议"],
                },
            )
        )
        document_id = uploaded["document_id"]
        assert isinstance(document_id, str)
        assert uploaded["status"] == "ready"
        assert uploaded["chunk_count"] >= 1
        assert uploaded["filename"] == "会议纪要.md"
        assert uploaded["title"] == "周会纪要"
        assert uploaded["tags"] == ["e2e", "会议"]
        assert len(uploaded["content_hash"]) == 64
        assert uploaded["knowledge_base"] == knowledge_base
        assert uploaded["collection"] == e2e_collection
        assert uploaded.get("duplicate") is not True

        added = payload(
            await session.call_tool(
                "add_text",
                {
                    "text": f"补充笔记：会议结论不变，周五前完成评审（{token}）。",
                    "title": "补充笔记",
                },
            )
        )
        assert added["status"] == "ready"
        assert added["chunk_count"] >= 1
        assert added["document_id"] != document_id

        searched = payload(
            await session.call_tool(
                "search",
                {"query": "会议结论：下周一上线，由小王负责发布", "top_k": 5},
            )
        )
        assert searched["count"] >= 1
        assert searched["rerank_enabled"] is False
        assert searched["rerank_applied"] is False
        assert searched["rerank_skip_reason"] == "disabled"
        assert any(
            hit["document_id"] == document_id for hit in searched["results"]
        )
        assert all(
            isinstance(hit["score"], float) and isinstance(hit["vector_score"], float)
            for hit in searched["results"]
        )

        read_by_id = payload(
            await session.call_tool("read_document", {"document_id": document_id})
        )
        assert read_by_id["state"] == "document"
        read_body = read_by_id["document"]
        assert read_body["document_id"] == document_id
        assert read_body["content"] == content
        assert read_body["encoding"] == "utf-8"
        assert read_body["mime_type"] == "text/markdown"
        assert read_body["page_index"] == 1
        assert read_body["has_more"] is False
        assert read_body["next_cursor"] is None
        assert read_body["total_chars"] == len(content)

        read_by_name = payload(
            await session.call_tool("read_document", {"filename": "会议纪要.md"})
        )
        assert read_by_name["state"] == "document"
        assert read_by_name["document"]["document_id"] == document_id

        downloaded = payload(
            await session.call_tool("download_document", {"document_id": document_id})
        )
        assert downloaded["state"] == "document"
        assert downloaded["document_id"] == document_id
        assert downloaded["content"] == content
        assert downloaded["encoding"] == "utf-8"

        found = payload(
            await session.call_tool("find_documents", {"filename": "会议"})
        )
        assert any(item["document_id"] == document_id for item in found["documents"])
        found_by_title = payload(
            await session.call_tool("find_documents", {"title": "周会"})
        )
        assert any(
            item["document_id"] == document_id for item in found_by_title["documents"]
        )

        listed = payload(await session.call_tool("list_documents", {"limit": 10}))
        listed_ids = {item["document_id"] for item in listed["documents"]}
        assert {document_id, added["document_id"]} <= listed_ids
        assert listed["count"] == len(listed["documents"])
        assert listed["has_more"] == (listed["next_cursor"] is not None)

        stats = payload(await session.call_tool("get_stats", {}))
        assert stats["documents"]["ready"] >= 2
        assert stats["chunks"]["visible"] >= 2
        assert stats["chunks"]["total"] >= stats["chunks"]["visible"]
        assert stats["schema_version"] == 1
        assert stats["program_version"] == __version__
        assert stats["embedding"]["dim"] == settings.embedding_dim
        assert stats["embedding"]["model"] == settings.embedding_model
        assert stats["embedding"]["vector_name"] == "dense"
        assert stats["embedding"]["distance"] == "Cosine"
        ready_before_delete = stats["documents"]["ready"]

        deleted = payload(
            await session.call_tool("delete_document", {"document_id": document_id})
        )
        assert deleted["document_id"] == document_id
        assert deleted["deleted"] is True
        assert deleted["existed_before"] is True
        assert deleted["chunks_before"] is None or deleted["chunks_before"] >= 1

        missing_read = payload(
            await session.call_tool("read_document", {"document_id": document_id})
        )
        assert missing_read["state"] == "NOT_FOUND"
        missing_download = payload(
            await session.call_tool("download_document", {"document_id": document_id})
        )
        assert missing_download["state"] == "NOT_FOUND"

        after_delete = payload(
            await session.call_tool("search", {"query": token, "top_k": 5})
        )
        assert all(
            hit["document_id"] != document_id for hit in after_delete["results"]
        )

        stats_after = payload(await session.call_tool("get_stats", {}))
        assert stats_after["documents"]["ready"] == ready_before_delete - 1


async def test_error_envelope_over_real_stdio(
    settings: LiveSettings,
    e2e_collection: str,
) -> None:
    knowledge_base = knowledge_base_name(e2e_collection)
    async with live_session(
        settings,
        collection=e2e_collection,
        knowledge_base=knowledge_base,
    ) as session:
        invalid_filename = await session.call_tool(
            "upload_document",
            {"filename": "目录/会议.md", "content": "正文"},
        )
        error = error_payload(invalid_filename)
        assert error["code"] == "INVALID_ARGUMENT"
        assert isinstance(error["retryable"], bool)
        assert isinstance(error["details"], dict)

        invalid_cursor = await session.call_tool(
            "read_document",
            {"cursor": "not-a-valid-cursor"},
        )
        assert error_payload(invalid_cursor)["code"] == "INVALID_CURSOR"

        cursor_with_ref = await session.call_tool(
            "read_document",
            {"document_id": str(uuid.uuid4()), "cursor": "not-a-valid-cursor"},
        )
        assert error_payload(cursor_with_ref)["code"] == "INVALID_ARGUMENT"

        extra_argument = await session.call_tool("get_stats", {"unexpected": 1})
        assert error_payload(extra_argument)["code"] == "INVALID_ARGUMENT"

        unknown = await session.call_tool("not_a_tool", {})
        assert protocol_error_text(unknown).startswith("Unknown tool")

        missing = payload(
            await session.call_tool(
                "delete_document", {"document_id": str(uuid.uuid4())}
            )
        )
        assert missing["deleted"] is False
        assert missing["existed_before"] is False
        assert isinstance(missing["message"], str) and missing["message"]


async def test_search_applies_real_rerank(
    settings: LiveSettings,
    e2e_collection: str,
) -> None:
    knowledge_base = knowledge_base_name(e2e_collection)
    token = uuid.uuid4().hex[:10]
    async with live_session(
        settings,
        collection=e2e_collection,
        knowledge_base=knowledge_base,
        rerank_enabled=True,
    ) as session:
        await session.call_tool(
            "upload_document",
            {
                "filename": "重排样本.md",
                "content": (
                    f"# 重排样本\n\n会议结论：下周一上线（{token}）。\n\n"
                    "今天天气很好。\n\n补充说明：评审在周五完成。\n"
                ),
            },
        )
        searched = payload(
            await session.call_tool(
                "search",
                {"query": "会议结论 下周一上线", "top_k": 5},
            )
        )
    assert searched["rerank_enabled"] is True
    assert searched["rerank_applied"] is True
    assert searched["rerank_degraded"] is False
    assert searched["rerank_failure_code"] is None
    assert searched["rerank_model"] == settings.rerank_model
    assert any(
        hit["rerank_applied"] is True and hit["rerank_score"] is not None
        for hit in searched["results"]
    )


async def test_performance_and_concurrent_search(
    settings: LiveSettings,
    e2e_collection: str,
    record_property: Any,
) -> None:
    knowledge_base = knowledge_base_name(e2e_collection)
    token = uuid.uuid4().hex[:10]
    started = time.perf_counter()
    async with live_session(
        settings,
        collection=e2e_collection,
        knowledge_base=knowledge_base,
        rerank_enabled=False,
    ) as session:
        startup_ms = (time.perf_counter() - started) * 1000.0

        add_started = time.perf_counter()
        await session.call_tool(
            "add_text",
            {"text": f"性能样本：会议结论不变，发布批次 {token}。"},
        )
        add_ms = (time.perf_counter() - add_started) * 1000.0

        search_started = time.perf_counter()
        searched = payload(
            await session.call_tool("search", {"query": f"会议结论 {token}"})
        )
        search_ms = (time.perf_counter() - search_started) * 1000.0
        assert searched["count"] >= 1

        read_started = time.perf_counter()
        read = payload(
            await session.call_tool(
                "read_document",
                {"document_id": searched["results"][0]["document_id"]},
            )
        )
        read_ms = (time.perf_counter() - read_started) * 1000.0
        assert read["state"] == "document"

        concurrent_started = time.perf_counter()
        concurrent = await asyncio.gather(
            *[
                session.call_tool("search", {"query": f"会议结论 {index}"})
                for index in range(4)
            ]
        )
        concurrent_ms = (time.perf_counter() - concurrent_started) * 1000.0
        for result in concurrent:
            assert isinstance(payload(result)["count"], int)

    record_property("startup_ms", round(startup_ms, 1))
    record_property("add_text_ms", round(add_ms, 1))
    record_property("search_ms", round(search_ms, 1))
    record_property("read_ms", round(read_ms, 1))
    record_property("concurrent_search_ms", round(concurrent_ms, 1))

    assert startup_ms < 180_000
    assert add_ms < 180_000
    assert search_ms < 180_000
    assert read_ms < 120_000
    assert concurrent_ms < 180_000
