"""Shared fakes and config fixtures for lifecycle tests."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from mcppaw_qdrant.chunking import chunker_fingerprint
from mcppaw_qdrant.config.collection import knowledge_base_name_hash, resolve_collection
from mcppaw_qdrant.config.dataspace import resolve_dataspace
from mcppaw_qdrant.config.loader import CliOverrides, load_config
from mcppaw_qdrant.config.models import AppConfig
from mcppaw_qdrant.domain.constants import CHUNKER_VERSION
from mcppaw_qdrant.domain.dto import CollectionContext
from mcppaw_qdrant.domain.enums import ChunkStrategy, DocumentStatus
from mcppaw_qdrant.domain.models import (
    ChunkDraft,
    ChunkParams,
    DocumentPatch,
    DocumentRecord,
    ManifestRecord,
)
from mcppaw_qdrant.lifecycle.read import ReadWorkflow
from mcppaw_qdrant.lifecycle.service import DocumentLifecycleService
from mcppaw_qdrant.lifecycle.upload import UploadWorkflow
from mcppaw_qdrant.storage.manifest import build_manifest
from tests.fakes.fake_repository import FakeRepository

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "configs"
MINIMAL = FIXTURES / "minimal.toml"
FIXED_NOW = datetime(2026, 12, 1, 9, 30, 0, 123456, tzinfo=UTC)
DEFAULT_SEPARATORS: tuple[str, ...] = (
    "\n\n",
    "\n",
    "。",
    "！",
    "？",
    "；",
    ". ",
    "! ",
    "? ",
    "; ",
)


def make_params(
    strategy: ChunkStrategy = ChunkStrategy.AUTO,
    *,
    size: int = 800,
    overlap: int = 120,
    min_size: int = 100,
    max_size: int = 2000,
) -> ChunkParams:
    return ChunkParams(
        strategy=strategy,
        size=size,
        overlap=overlap,
        min_size=min_size,
        max_size=max_size,
        separators=DEFAULT_SEPARATORS,
    )


def load_config_for(
    tmp_path: Path,
    *,
    dim: int = 4,
    batch_size: int | None = None,
    dedup_enabled: bool = True,
) -> AppConfig:
    text = MINIMAL.read_text(encoding="utf-8")
    if dim != 0:
        text = text.replace("embedding_dim = 0", f"embedding_dim = {dim}")
        text = text.replace("dim = 0", f"dim = {dim}")
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    config = load_config(cli=CliOverrides(config_path=path), env={}, cwd=tmp_path)
    if batch_size is not None:
        config = config.model_copy(
            update={"embedding": config.embedding.model_copy(update={"batch_size": batch_size})}
        )
    if not dedup_enabled:
        config = config.model_copy(
            update={"dedup": config.dedup.model_copy(update={"enabled": False})}
        )
    return config


@dataclass
class FakeClock:
    now: datetime = FIXED_NOW

    def now_utc(self) -> datetime:
        return self.now

    def monotonic_ms(self) -> int:
        return 0

    def advance(self, **kwargs: float) -> None:
        self.now += timedelta(**kwargs)


@dataclass
class FakeIds:
    counter: int = 0

    def uuid4(self) -> uuid.UUID:
        self.counter += 1
        return uuid.UUID(int=self.counter)

    def request_id(self) -> str:
        return str(self.uuid4())

    def writer_token(self) -> str:
        return str(self.uuid4())


@dataclass
class FakeVectorization:
    dim: int
    fail_with: Exception | None = None

    def __post_init__(self) -> None:
        self.batches: list[list[ChunkDraft]] = []
        self.probe_calls = 0
        self.refresh_calls: list[int] = []

    async def embed_chunks(self, drafts: Sequence[ChunkDraft]) -> list[Any]:
        self.batches.append(list(drafts))
        if self.fail_with is not None:
            raise self.fail_with
        return [
            type("Embedded", (), {"draft": draft, "vector": [0.1] * self.dim})() for draft in drafts
        ]

    async def probe_dim(self) -> int:
        self.probe_calls += 1
        return self.dim

    def refresh_provider(self, *, embedding_dim_override: int) -> None:
        self.dim = embedding_dim_override
        self.refresh_calls.append(embedding_dim_override)


class LifecycleRepository(FakeRepository):
    """Fake repository with validated patch application for lifecycle tests."""

    async def claim_processing_document(
        self,
        doc: DocumentRecord,
        *,
        retry_from: DocumentRecord | None = None,
    ) -> DocumentRecord | None:
        """Atomic in-memory mimic of the insert/update-only CAS."""
        self._maybe_fail("upsert_document")
        self._maybe_fail("claim_processing_document")
        current = self.documents.get(doc.document_id)
        if current is None:
            self.documents[doc.document_id] = doc
            return None
        if (
            retry_from is not None
            and current.writer_token == retry_from.writer_token
            and current.status in (DocumentStatus.FAILED, DocumentStatus.PROCESSING)
        ):
            if (
                current.status == DocumentStatus.PROCESSING
                and current.lease_expires_at != retry_from.lease_expires_at
            ):
                return current
            self.documents[doc.document_id] = doc
            return None
        return current

    async def update_document(
        self,
        document_id: str,
        patch: DocumentPatch,
        writer_token: str | None = None,
    ) -> bool:
        self._maybe_fail("update_document")
        record = self.documents.get(document_id)
        if record is None:
            return False
        if writer_token is not None and (
            record.writer_token != writer_token or record.status != DocumentStatus.PROCESSING
        ):
            return False
        updates = patch.model_dump(exclude_unset=True)
        if not updates:
            return True
        merged = record.model_dump()
        merged.update(updates)
        self.documents[document_id] = DocumentRecord.model_validate(merged)
        return True


class PendingCreateRepository(LifecycleRepository):
    """Fake repository with the PENDING_CREATE -> created transition."""

    def __init__(self) -> None:
        super().__init__(exists=False)

    async def ensure_collection(
        self,
        identity: Any,
        auto_create: bool,
        *,
        expected_manifest: ManifestRecord | None = None,
    ) -> Any:
        from mcppaw_qdrant.domain.enums import CollectionState

        self._maybe_fail("ensure_collection")
        if expected_manifest is None:
            if not auto_create:
                raise AssertionError("auto_create must be true for the pending test")
            self._state = CollectionState.PENDING_CREATE
            return self._state
        self._exists = True
        self._collection_dim = identity.embedding_fingerprint.dim
        self.manifest = expected_manifest
        self._state = CollectionState.READY
        return self._state


def make_manifest_factory(config: AppConfig, params: ChunkParams) -> Callable[..., ManifestRecord]:
    fingerprint = chunker_fingerprint(params)
    kb_hash = knowledge_base_name_hash(config.knowledge_base.name)

    def factory(*, identity: Any, embedding_fingerprint: Any) -> ManifestRecord:
        return build_manifest(
            identity=identity,
            embedding_fingerprint=embedding_fingerprint,
            chunker_version=CHUNKER_VERSION,
            chunker_fingerprint=fingerprint,
            knowledge_base_name_hash=kb_hash,
            app_version=config.program_version,
            writer_instance_id=config.instance_id,
            now=FIXED_NOW,
        )

    return factory


def make_manifest(config: AppConfig, params: ChunkParams, dim: int = 4) -> ManifestRecord:
    collection = resolve_collection(
        knowledge_base_name=config.knowledge_base.name,
        override=config.qdrant.collection,
    )
    from mcppaw_qdrant.config.dataspace import build_fingerprint_from_config

    fingerprint = build_fingerprint_from_config(config, dim=dim)
    identity = resolve_dataspace(config=config, collection=collection, fingerprint=fingerprint)
    return make_manifest_factory(config, params)(
        identity=identity, embedding_fingerprint=fingerprint
    )


@dataclass
class UploadHarness:
    workflow: UploadWorkflow
    repo: FakeRepository
    vectorization: FakeVectorization
    config: AppConfig
    clock: FakeClock
    params: ChunkParams


def build_harness(
    config: AppConfig,
    *,
    repo: FakeRepository | None = None,
    params: ChunkParams | None = None,
    vectorization: FakeVectorization | None = None,
    ids: FakeIds | None = None,
) -> UploadHarness:
    params = params or make_params()
    clock = FakeClock()
    vectorization = vectorization or FakeVectorization(dim=config.embedding.dim or 4)
    if repo is None:
        dim = config.embedding.dim or 4
        manifest = make_manifest(config, params, dim=dim)
        repo = LifecycleRepository(exists=True, manifest=manifest)
    context = CollectionContext(
        knowledge_base=config.knowledge_base.name,
        collection=resolve_collection(
            knowledge_base_name=config.knowledge_base.name,
            override=config.qdrant.collection,
        ),
    )
    workflow = UploadWorkflow(
        config=config,
        context=context,
        repo=repo,
        vectorization=vectorization,
        chunk_params=params,
        manifest_factory=make_manifest_factory(config, params),
        clock=clock,
        ids=ids or FakeIds(),
        logger=logging.getLogger("tests.lifecycle"),
    )
    return UploadHarness(
        workflow=workflow,
        repo=repo,
        vectorization=vectorization,
        config=config,
        clock=clock,
        params=params,
    )


@pytest.fixture
def config(tmp_path: Path) -> AppConfig:
    return load_config_for(tmp_path, dim=4)


@pytest.fixture
def harness(config: AppConfig) -> UploadHarness:
    return build_harness(config)


@pytest.fixture
def reader(harness: UploadHarness) -> ReadWorkflow:
    return ReadWorkflow(
        config=harness.config,
        repo=harness.repo,
        clock=harness.clock,
        logger=logging.getLogger("tests.lifecycle.read"),
    )


@pytest.fixture
def service(harness: UploadHarness) -> DocumentLifecycleService:
    context = CollectionContext(
        knowledge_base=harness.config.knowledge_base.name,
        collection=resolve_collection(
            knowledge_base_name=harness.config.knowledge_base.name,
            override=harness.config.qdrant.collection,
        ),
    )
    return DocumentLifecycleService(
        config=harness.config,
        context=context,
        repo=harness.repo,
        vectorization=harness.vectorization,
        chunk_params=harness.params,
        manifest_factory=make_manifest_factory(harness.config, harness.params),
        clock=harness.clock,
        ids=FakeIds(),
        logger=logging.getLogger("tests.lifecycle.service"),
    )
