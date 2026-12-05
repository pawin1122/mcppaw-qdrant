"""Live dual-instance visibility and collection isolation over real stdio."""

from __future__ import annotations

import uuid

import pytest

from tests.live.support import (
    LiveSettings,
    knowledge_base_name,
    live_session,
    new_instance_id,
    payload,
)

pytestmark = pytest.mark.live


async def test_two_servers_share_collection_visibility(
    settings: LiveSettings,
    e2e_collections: list[str],
) -> None:
    collection, other_collection = e2e_collections
    knowledge_base = knowledge_base_name(collection)
    token = uuid.uuid4().hex[:10]
    content = f"# 共享知识库\n\n双实例可见性标记：{token}。\n"

    async with live_session(
        settings,
        collection=collection,
        knowledge_base=knowledge_base,
        instance_id=new_instance_id(),
        rerank_enabled=False,
    ) as first:
        async with live_session(
            settings,
            collection=collection,
            knowledge_base=knowledge_base,
            instance_id=new_instance_id(),
            rerank_enabled=False,
        ) as second:
            async with live_session(
                settings,
                collection=other_collection,
                knowledge_base=knowledge_base_name(other_collection),
                instance_id=new_instance_id(),
                rerank_enabled=False,
            ) as isolated:
                uploaded = payload(
                    await first.call_tool(
                        "upload_document",
                        {"filename": "共享.md", "content": content},
                    )
                )
                document_id = uploaded["document_id"]

                visible = payload(
                    await second.call_tool(
                        "search", {"query": token, "top_k": 5}
                    )
                )
                assert any(
                    hit["document_id"] == document_id
                    for hit in visible["results"]
                )
                read = payload(
                    await second.call_tool(
                        "read_document", {"document_id": document_id}
                    )
                )
                assert read["state"] == "document"
                assert read["document"]["content"] == content
                listed = payload(
                    await second.call_tool("list_documents", {"limit": 10})
                )
                assert any(
                    item["document_id"] == document_id
                    for item in listed["documents"]
                )

                hidden = payload(
                    await isolated.call_tool(
                        "search", {"query": token, "top_k": 5}
                    )
                )
                assert hidden["count"] == 0
                assert hidden["results"] == []
                isolated_list = payload(
                    await isolated.call_tool("list_documents", {"limit": 10})
                )
                assert isolated_list["documents"] == []
                missing = payload(
                    await isolated.call_tool(
                        "read_document", {"document_id": document_id}
                    )
                )
                assert missing["state"] == "NOT_FOUND"


async def test_third_instance_different_collection_isolated(
    settings: LiveSettings,
    e2e_collections: list[str],
) -> None:
    collection, other_collection = e2e_collections
    token = uuid.uuid4().hex[:10]

    async with live_session(
        settings,
        collection=collection,
        knowledge_base=knowledge_base_name(collection),
        instance_id=new_instance_id(),
        rerank_enabled=False,
    ) as first:
        uploaded = payload(
            await first.call_tool(
                "add_text", {"text": f"隔离样本：{token}。"}
            )
        )
        document_id = uploaded["document_id"]

        async with live_session(
            settings,
            collection=other_collection,
            knowledge_base=knowledge_base_name(other_collection),
            instance_id=new_instance_id(),
            rerank_enabled=False,
        ) as other:
            searched = payload(
                await other.call_tool("search", {"query": token, "top_k": 5})
            )
            assert searched["count"] == 0
            stats = payload(await other.call_tool("get_stats", {}))
            assert stats["documents"]["ready"] == 0
            assert stats["chunks"]["visible"] == 0
            missing = payload(
                await other.call_tool(
                    "read_document", {"document_id": document_id}
                )
            )
            assert missing["state"] == "NOT_FOUND"
