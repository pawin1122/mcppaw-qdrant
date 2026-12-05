"""Composition-root helpers shared by fault tests (fakes only)."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest

from mcppaw_qdrant.app import Application, build_application
from mcppaw_qdrant.channels.ports import Providers
from mcppaw_qdrant.config.loader import CliOverrides, load_config
from mcppaw_qdrant.config.models import AppConfig
from mcppaw_qdrant.runtime.clock import Clock
from mcppaw_qdrant.runtime.logging import LoggingHandle
from mcppaw_qdrant.storage.ports import VectorRepository
from tests.unit.lifecycle.conftest import (
    LifecycleRepository,
    make_manifest,
    make_params,
)
from tests.unit.retrieval.support import FakeEmbeddingProvider

MINIMAL = Path(__file__).resolve().parents[1] / "fixtures" / "configs" / "minimal.toml"


def make_config(
    tmp_path: Path,
    *,
    knowledge_base: str = "故障测试库",
    collection: str = "fault_shared",
    instance_id: str | None = None,
    dim: int = 4,
) -> AppConfig:
    """Load a minimal config with a stable fake provider and temp log settings."""

    text = MINIMAL.read_text(encoding="utf-8")
    text = text.replace('name = "团队知识库"', f'name = "{knowledge_base}"', 1)
    text = text.replace("embedding_dim = 0", f"embedding_dim = {dim}")
    text = text.replace("dim = 0", f"dim = {dim}")
    if instance_id is not None:
        text = text.replace(
            "[knowledge_base]",
            f'[instance]\nid = "{instance_id}"\n\n[knowledge_base]',
            1,
        )
    text = text.replace("[qdrant]", f'[qdrant]\ncollection = "{collection}"', 1)
    text += '\n[log]\nlevel = "WARNING"\ndestination = "stderr"\n'
    path = tmp_path / f"config-{collection}-{instance_id or 'auto'}.toml"
    path.write_text(text, encoding="utf-8")
    return load_config(cli=CliOverrides(config_path=path), env={}, cwd=tmp_path)


def silence_app_logging(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep composition-root logging out of the real handlers/files."""

    def _configure(**kwargs: object) -> LoggingHandle:
        return LoggingHandle()

    monkeypatch.setattr("mcppaw_qdrant.app.configure_logging", _configure)


def make_providers(
    dim: int = 4,
    *,
    document_delay: float = 0.0,
) -> Providers:
    return Providers(
        embedding=FakeEmbeddingProvider(
            dim=dim,
            response_dim=dim,
            document_delay=document_delay,
        ),
        rerank=None,
    )


def make_repository(config: AppConfig) -> LifecycleRepository:
    return LifecycleRepository(
        exists=True,
        manifest=make_manifest(config, make_params(), dim=config.embedding.dim),
    )


def build_app(
    config: AppConfig,
    *,
    repo: LifecycleRepository,
    providers: Providers,
    clock: Clock | None = None,
) -> Application:
    return build_application(
        config=config,
        repo=cast(VectorRepository, repo),
        providers=providers,
        clock=clock,
    )
