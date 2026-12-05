"""Dual-instance visibility and collection isolation.

Two composition roots share one repository double to model two independently
configured clients against the same Qdrant collection; a third instance uses a
different collection. Only fakes are involved, so this runs in the default
suite.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import cast

import pytest
import pytest_asyncio
from mcp.client.session import ClientSession
from mcp.shared.memory import create_connected_server_and_client_session

from mcppaw_qdrant.app import Application, build_application
from mcppaw_qdrant.channels.ports import Providers
from mcppaw_qdrant.config.loader import CliOverrides, load_config
from mcppaw_qdrant.config.models import AppConfig
from mcppaw_qdrant.runtime.logging import LoggingHandle
from mcppaw_qdrant.storage.ports import VectorRepository
from tests.live.support import payload
from tests.unit.lifecycle.conftest import (
    LifecycleRepository,
    make_manifest,
    make_params,
)
from tests.unit.retrieval.support import FakeEmbeddingProvider

_MINIMAL = Path(__file__).resolve().parents[1] / "fixtures" / "configs" / "minimal.toml"
_DIM = 4


def _config(
    tmp_path: Path,
    *,
    knowledge_base: str,
    collection: str,
    instance_id: str,
) -> AppConfig:
    text = _MINIMAL.read_text(encoding="utf-8")
    text = text.replace('name = "团队知识库"', f'name = "{knowledge_base}"', 1)
    text = text.replace("embedding_dim = 0", f"embedding_dim = {_DIM}")
    text = text.replace("dim = 0", f"dim = {_DIM}")
    text = text.replace(
        "[knowledge_base]",
        f'[instance]\nid = "{instance_id}"\n\n[knowledge_base]',
        1,
    )
    text = text.replace(
        "[qdrant]",
        f'[qdrant]\ncollection = "{collection}"',
        1,
    )
    text += '\n[log]\nlevel = "WARNING"\ndestination = "stderr"\n'
    path = tmp_path / f"config-{collection}.toml"
    path.write_text(text, encoding="utf-8")
    return load_config(cli=CliOverrides(config_path=path), env={}, cwd=tmp_path)


def _providers() -> Providers:
    return Providers(
        embedding=FakeEmbeddingProvider(dim=_DIM, response_dim=_DIM),
        rerank=None,
    )


def _repository(config: AppConfig) -> LifecycleRepository:
    return LifecycleRepository(
        exists=True,
        manifest=make_manifest(config, make_params(), dim=_DIM),
    )


def _build(
    monkeypatch: pytest.MonkeyPatch,
    config: AppConfig,
    *,
    repo: LifecycleRepository,
    providers: Providers,
) -> Application:
    def _configure(**kwargs: object) -> LoggingHandle:
        return LoggingHandle()

    monkeypatch.setattr("mcppaw_qdrant.app.configure_logging", _configure)
    return build_application(
        config=config,
        repo=cast(VectorRepository, repo),
        providers=providers,
    )


@asynccontextmanager
async def _session(app: Application) -> AsyncIterator[ClientSession]:
    server = app.transport._server
    async with create_connected_server_and_client_session(server) as session:
        await session.initialize()
        yield session


@pytest_asyncio.fixture
async def shared_instances(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[tuple[Application, Application, LifecycleRepository]]:
    config_a = _config(
        tmp_path,
        knowledge_base="共享知识库",
        collection="dual_shared",
        instance_id="11111111-1111-4111-8111-111111111111",
    )
    config_b = _config(
        tmp_path,
        knowledge_base="共享知识库",
        collection="dual_shared",
        instance_id="22222222-2222-4222-8222-222222222222",
    )
    repo = _repository(config_a)
    providers = _providers()
    app_a = _build(monkeypatch, config_a, repo=repo, providers=providers)
    app_b = _build(monkeypatch, config_b, repo=repo, providers=providers)
    try:
        assert (await app_a.startup()).exit_code == 0
        assert (await app_b.startup()).exit_code == 0
        yield app_a, app_b, repo
    finally:
        await app_a.shutdown(reason="dual-test")
        await app_b.shutdown(reason="dual-test")


async def test_same_collection_different_instance_sees_documents(
    shared_instances: tuple[Application, Application, LifecycleRepository],
) -> None:
    app_a, app_b, _ = shared_instances
    token = "双实例共享标记"

    async with _session(app_a) as first:
        uploaded = payload(
            await first.call_tool(
                "upload_document",
                {
                    "filename": "共享.md",
                    "content": f"# 共享知识库\n\n{token}：实例 A 上传。\n",
                },
            )
        )
        document_id = uploaded["document_id"]

    async with _session(app_b) as second:
        searched = payload(
            await second.call_tool("search", {"query": token, "top_k": 5})
        )
        assert searched["count"] >= 1
        assert any(hit["document_id"] == document_id for hit in searched["results"])
        read = payload(
            await second.call_tool("read_document", {"document_id": document_id})
        )
        assert read["state"] == "document"
        assert token in read["document"]["content"]
        listed = payload(await second.call_tool("list_documents", {"limit": 10}))
        assert any(item["document_id"] == document_id for item in listed["documents"])

    async with _session(app_b) as second:
        uploaded_b = payload(
            await second.call_tool(
                "add_text",
                {"text": f"实例 B 上传：{token} 的补充内容。"},
            )
        )
    async with _session(app_a) as first:
        searched = payload(
            await first.call_tool("search", {"query": token, "top_k": 5})
        )
        assert any(
            hit["document_id"] == uploaded_b["document_id"]
            for hit in searched["results"]
        )


async def test_different_collections_are_isolated(
    shared_instances: tuple[Application, Application, LifecycleRepository],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app_a, _, _ = shared_instances
    token = "隔离标记"
    async with _session(app_a) as session_a:
        uploaded = payload(
            await session_a.call_tool(
                "upload_document",
                {"filename": "隔离.md", "content": f"# 隔离\n\n{token}。\n"},
            )
        )
        document_id = uploaded["document_id"]

    other_config = _config(
        tmp_path,
        knowledge_base="另一个知识库",
        collection="dual_isolated",
        instance_id="33333333-3333-4333-8333-333333333333",
    )
    other_repo = _repository(other_config)
    other_app = _build(
        monkeypatch,
        other_config,
        repo=other_repo,
        providers=_providers(),
    )
    try:
        assert (await other_app.startup()).exit_code == 0
        async with _session(other_app) as session:
            searched = payload(
                await session.call_tool("search", {"query": token, "top_k": 5})
            )
            assert searched["count"] == 0
            listed = payload(await session.call_tool("list_documents", {"limit": 10}))
            assert listed["documents"] == []
            read = payload(
                await session.call_tool(
                    "read_document", {"document_id": document_id}
                )
            )
            assert read["state"] == "NOT_FOUND"
            stats = payload(await session.call_tool("get_stats", {}))
            assert stats["documents"]["ready"] == 0
    finally:
        await other_app.shutdown(reason="dual-test")
