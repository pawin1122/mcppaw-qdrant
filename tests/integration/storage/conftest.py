"""Shared fixtures for storage integration tests (local Qdrant mode)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
import pytest_asyncio
from qdrant_client import AsyncQdrantClient

from mcppaw_qdrant.config.collection import knowledge_base_name_hash, resolve_collection
from mcppaw_qdrant.config.dataspace import (
    build_fingerprint_from_config,
    resolve_dataspace,
)
from mcppaw_qdrant.config.loader import CliOverrides, load_config
from mcppaw_qdrant.config.models import AppConfig
from mcppaw_qdrant.domain.constants import CHUNKER_VERSION
from mcppaw_qdrant.domain.models import DataSpaceIdentity, ManifestRecord
from mcppaw_qdrant.runtime.clock import SystemClock
from mcppaw_qdrant.storage import manifest as manifest_ops
from mcppaw_qdrant.storage.repository import QdrantVectorRepository

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "configs"
MINIMAL = FIXTURES / "minimal.toml"
FIXED_NOW = datetime(2026, 12, 1, 9, 30, 0, 123456, tzinfo=UTC)
CHUNKER_FP = "a" * 64


def _write_config(tmp_path: Path, *, dim: int, find_backend: str | None = None) -> AppConfig:
    text = MINIMAL.read_text(encoding="utf-8")
    text = text.replace("embedding_dim = 0", f"embedding_dim = {dim}")
    text = text.replace("dim = 0", f"dim = {dim}")
    if find_backend is not None:
        text += f'\n[find]\nbackend = "{find_backend}"\n'
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return load_config(cli=CliOverrides(config_path=path), env={}, cwd=tmp_path)


@pytest.fixture
def config(tmp_path: Path) -> AppConfig:
    return _write_config(tmp_path, dim=4)


@pytest.fixture
def config_substring(tmp_path: Path) -> AppConfig:
    return _write_config(tmp_path, dim=4, find_backend="substring")


@pytest.fixture
def config_dim_zero(tmp_path: Path) -> AppConfig:
    return _write_config(tmp_path, dim=0)


@pytest.fixture
def identity(config: AppConfig) -> DataSpaceIdentity:
    collection = resolve_collection(
        knowledge_base_name=config.knowledge_base.name,
        override=config.qdrant.collection,
    )
    fingerprint = build_fingerprint_from_config(config)
    return resolve_dataspace(config=config, collection=collection, fingerprint=fingerprint)


@pytest.fixture
def identity_dim_zero(config_dim_zero: AppConfig) -> DataSpaceIdentity:
    collection = resolve_collection(
        knowledge_base_name=config_dim_zero.knowledge_base.name,
        override=config_dim_zero.qdrant.collection,
    )
    fingerprint = build_fingerprint_from_config(config_dim_zero)
    return resolve_dataspace(
        config=config_dim_zero,
        collection=collection,
        fingerprint=fingerprint,
    )


@pytest.fixture
def expected_manifest(config: AppConfig, identity: DataSpaceIdentity) -> ManifestRecord:
    return manifest_ops.build_manifest(
        identity=identity,
        embedding_fingerprint=identity.embedding_fingerprint,
        chunker_version=CHUNKER_VERSION,
        chunker_fingerprint=CHUNKER_FP,
        knowledge_base_name_hash=knowledge_base_name_hash(config.knowledge_base.name),
        app_version=config.program_version,
        writer_instance_id=config.instance_id,
        now=FIXED_NOW,
    )


@pytest_asyncio.fixture
async def local_qdrant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[AsyncQdrantClient]:
    local = AsyncQdrantClient(path=str(tmp_path / "qdrant-local"))
    monkeypatch.setattr(
        "mcppaw_qdrant.storage.client.AsyncQdrantClient",
        lambda **kwargs: local,
    )
    try:
        yield local
    finally:
        await local.close()


@pytest_asyncio.fixture
async def repo(
    config: AppConfig,
    local_qdrant: AsyncQdrantClient,
) -> AsyncIterator[QdrantVectorRepository]:
    repository = QdrantVectorRepository.from_config(
        config=config,
        clock=SystemClock(),
        logger=logging.getLogger("tests.storage"),
    )
    try:
        yield repository
    finally:
        await repository.close()
