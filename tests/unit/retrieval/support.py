"""Shared fakes/builders for retrieval tests.

Kept inside the retrieval test package so parallel WPs do not contend for
``tests/fakes``. The repository double extends the shared ``FakeRepository``
without changing it; provider doubles mirror the  ports structurally.
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from mcppaw_qdrant.config.collection import knowledge_base_name_hash
from mcppaw_qdrant.config.defaults import resolve_retrieval_params
from mcppaw_qdrant.config.loader import CliOverrides, load_config
from mcppaw_qdrant.config.models import AppConfig
from mcppaw_qdrant.domain.constants import CHUNKER_VERSION
from mcppaw_qdrant.domain.enums import CollectionState
from mcppaw_qdrant.domain.fingerprints import build_embedding_fingerprint
from mcppaw_qdrant.domain.ids import content_hash
from mcppaw_qdrant.domain.models import (
    ChunkDraft,
    ChunkHit,
    DataSpaceIdentity,
    EmbeddingFingerprint,
    ManifestRecord,
    RetrievalParams,
)
from mcppaw_qdrant.retrieval.search import RerankProvider, SearchService
from mcppaw_qdrant.retrieval.vectorization import VectorizationService
from mcppaw_qdrant.runtime.clock import SystemClock
from mcppaw_qdrant.storage import manifest as manifest_ops
from mcppaw_qdrant.storage.ports import ManifestFactory, VectorRepository
from tests.fakes.fake_repository import FakeRepository

_LOGGER = logging.getLogger("tests.retrieval.support")

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "configs"
MINIMAL = FIXTURES / "minimal.toml"
FIXED_NOW = datetime(2026, 12, 1, 9, 30, 0, 123456, tzinfo=UTC)
CHUNKER_FP = "a" * 64
RERANK_MODEL = "fake-rerank-model"


def make_config(
    tmp_path: Path,
    *,
    dim: int = 8,
    normalize: bool = False,
    query_prefix: str = "",
    document_prefix: str = "",
    candidate_limit: int | None = None,
    top_k: int | None = None,
    max_query_chars: int | None = None,
    score_threshold: float | None = None,
    rerank_enabled: bool | None = None,
    rerank_channel: bool = False,
    rerank_candidate_limit: int | None = None,
    rerank_max_documents: int | None = None,
    rerank_failure_policy: str | None = None,
) -> AppConfig:
    """Write a minimal config variant and load it exactly like production."""

    tmp_path.mkdir(parents=True, exist_ok=True)
    text = MINIMAL.read_text(encoding="utf-8")
    text = text.replace("embedding_dim = 0", f"embedding_dim = {dim}")
    text = text.replace("dim = 0", f"dim = {dim}")
    embedding_extra: list[str] = []
    if normalize:
        embedding_extra.append("normalize = true")
    if query_prefix:
        embedding_extra.append(f'query_prefix = "{query_prefix}"')
    if document_prefix:
        embedding_extra.append(f'document_prefix = "{document_prefix}"')
    if embedding_extra:
        text += "\n" + "\n".join(embedding_extra) + "\n"
    if (
        candidate_limit is not None
        or top_k is not None
        or max_query_chars is not None
        or score_threshold is not None
    ):
        text += "\n[retrieval]\n"
        if candidate_limit is not None:
            text += f"candidate_limit = {candidate_limit}\n"
        if top_k is not None:
            text += f"top_k = {top_k}\n"
        if max_query_chars is not None:
            text += f"max_query_chars = {max_query_chars}\n"
        if score_threshold is not None:
            text += f"score_threshold = {score_threshold}\n"
    if rerank_channel:
        text += (
            "\n[[channels]]\n"
            'name = "rerank-primary"\n'
            'base_url = "http://127.0.0.1:18081"\n'
            'protocol = "cohere_jina_rerank"\n'
            'capabilities = ["rerank"]\n'
            f'rerank_model = "{RERANK_MODEL}"\n'
        )
    if (
        rerank_enabled is not None
        or rerank_candidate_limit is not None
        or rerank_max_documents is not None
        or rerank_failure_policy is not None
    ):
        text += "\n[rerank]\n"
        if rerank_enabled is not None:
            text += f"enabled = {'true' if rerank_enabled else 'false'}\n"
        if rerank_channel:
            text += 'channel = "rerank-primary"\n'
            text += f'model = "{RERANK_MODEL}"\n'
        if rerank_candidate_limit is not None:
            text += f"candidate_limit = {rerank_candidate_limit}\n"
        if rerank_max_documents is not None:
            text += f"max_documents = {rerank_max_documents}\n"
        if rerank_failure_policy is not None:
            text += f'failure_policy = "{rerank_failure_policy}"\n'
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return load_config(cli=CliOverrides(config_path=path), env={}, cwd=tmp_path)


def make_retrieval_params(config: AppConfig) -> RetrievalParams:
    return resolve_retrieval_params(
        config.retrieval,
        config.rerank,
        distance=config.qdrant.distance,
    )


def make_fingerprint(*, dim: int) -> EmbeddingFingerprint:
    return build_embedding_fingerprint(
        provider="openai_embeddings",
        model="fake-model",
        revision="",
        quantization="",
        dim=dim,
        normalize=False,
        query_prefix="",
        document_prefix="",
        max_length=0,
    )


class FakeEmbeddingProvider:
    """Structural embedding provider with call recording and scripted failures."""

    def __init__(
        self,
        *,
        dim: int,
        response_dim: int | None = None,
        responses: Sequence[Sequence[float]] | None = None,
        query_response: Sequence[float] | None = None,
        document_failure: BaseException | None = None,
        query_failure: BaseException | None = None,
        document_delay: float = 0.0,
        allow_query: bool | None = None,
    ) -> None:
        self.dim = dim
        self.response_dim = dim if response_dim is None else response_dim
        self.responses = [list(item) for item in responses] if responses else None
        self.query_response = (
            list(query_response) if query_response is not None else None
        )
        self.document_failure = document_failure
        self.query_failure = query_failure
        self.document_delay = document_delay
        self.allow_query = (dim > 0) if allow_query is None else allow_query
        self.document_calls = 0
        self.query_calls = 0
        self.close_calls = 0
        self.received_documents: list[list[str]] = []
        self.received_queries: list[str] = []

    def fingerprint(self) -> EmbeddingFingerprint:
        return make_fingerprint(dim=self.dim)

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.document_calls += 1
        self.received_documents.append(list(texts))
        if self.document_delay:
            await asyncio.sleep(self.document_delay)
        if self.document_failure is not None:
            raise self.document_failure
        if self.responses is not None:
            return [list(vector) for vector in self.responses]
        return [self._vector() for _ in texts]

    async def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        self.received_queries.append(text)
        if not self.allow_query:
            raise AssertionError("dim=0 temporary provider must not serve queries")
        if self.query_failure is not None:
            raise self.query_failure
        if self.query_response is not None:
            return list(self.query_response)
        return self._vector()

    async def aclose(self) -> None:
        self.close_calls += 1

    def _vector(self) -> list[float]:
        return [float(index + 1) for index in range(self.response_dim)]


class FakeEmbeddingProviderFactory:
    """Structural factory that records every ``build`` override."""

    def __init__(
        self,
        *,
        response_dim: int,
        fingerprint_dim: int | None = None,
    ) -> None:
        self.response_dim = response_dim
        self.fingerprint_dim = fingerprint_dim
        self.overrides: list[int | None] = []
        self.providers: list[FakeEmbeddingProvider] = []

    def build(
        self,
        *,
        embedding_dim_override: int | None = None,
    ) -> FakeEmbeddingProvider:
        self.overrides.append(embedding_dim_override)
        dim = (
            self.fingerprint_dim
            if self.fingerprint_dim is not None
            else (embedding_dim_override or 0)
        )
        provider = FakeEmbeddingProvider(
            dim=dim,
            response_dim=self.response_dim,
        )
        self.providers.append(provider)
        return provider


@dataclass(frozen=True)
class FakeRerankHit:
    index: int
    score: float
    channel: str | None = "fake-rerank"
    model: str | None = RERANK_MODEL
    fallback_used: bool = False


@dataclass(frozen=True)
class RerankCall:
    query: str
    documents: list[str]
    top_n: int


class FakeRerankProvider:
    """Structural rerank provider with call recording and scripted failures."""

    def __init__(
        self,
        *,
        scores: Sequence[float] | None = None,
        model: str = RERANK_MODEL,
        fallback_used: bool = False,
        failure: BaseException | None = None,
        hits: Sequence[FakeRerankHit] | None = None,
    ) -> None:
        self.scores = list(scores) if scores is not None else None
        self.model = model
        self.fallback_used = fallback_used
        self.failure = failure
        self.hits = list(hits) if hits is not None else None
        self.calls: list[RerankCall] = []

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        top_n: int,
    ) -> list[FakeRerankHit]:
        self.calls.append(
            RerankCall(query=query, documents=list(documents), top_n=top_n)
        )
        if self.failure is not None:
            raise self.failure
        if self.hits is not None:
            return list(self.hits)
        count = len(documents)
        scores = (
            self.scores[:count]
            if self.scores is not None
            else [1.0 - index * 0.1 for index in range(count)]
        )
        return [
            FakeRerankHit(
                index=index,
                score=scores[index],
                model=self.model,
                fallback_used=self.fallback_used,
            )
            for index in range(count)
        ]


@dataclass(frozen=True)
class EnsureCall:
    identity: DataSpaceIdentity
    auto_create: bool
    expected_manifest: ManifestRecord | None


@dataclass(frozen=True)
class SearchCall:
    vector: list[float]
    limit: int
    score_threshold: float | None


class RecordingRepository(FakeRepository):
    """FakeRepository plus call recording and optional scripted search hits."""

    def __init__(
        self,
        *,
        hits: Sequence[ChunkHit] | None = None,
        exists: bool = True,
        state: CollectionState | None = None,
        collection_dim: int | None = None,
        manifest: ManifestRecord | None = None,
    ) -> None:
        super().__init__(
            exists=exists,
            state=state,
            collection_dim=collection_dim,
            manifest=manifest,
        )
        self.scripted_hits = list(hits) if hits is not None else None
        self.collection_dim_calls = 0
        self.ensure_calls: list[EnsureCall] = []
        self.search_calls: list[SearchCall] = []

    async def collection_dim(self) -> int | None:
        self.collection_dim_calls += 1
        return await super().collection_dim()

    async def ensure_collection(
        self,
        identity: DataSpaceIdentity,
        auto_create: bool,
        *,
        expected_manifest: ManifestRecord | None = None,
    ) -> CollectionState:
        self.ensure_calls.append(
            EnsureCall(
                identity=identity,
                auto_create=auto_create,
                expected_manifest=expected_manifest,
            )
        )
        return await super().ensure_collection(
            identity,
            auto_create,
            expected_manifest=expected_manifest,
        )

    async def search_chunks(
        self,
        vector: Sequence[float],
        limit: int,
        score_threshold: float | None,
    ) -> list[ChunkHit]:
        self.search_calls.append(
            SearchCall(
                vector=list(vector),
                limit=limit,
                score_threshold=score_threshold,
            )
        )
        if self.scripted_hits is not None:
            return list(self.scripted_hits[:limit])
        return await super().search_chunks(vector, limit, score_threshold)


class RecordingManifestFactory:
    """Injected manifest factory; records identity/fingerprint pairs."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self.calls: list[tuple[DataSpaceIdentity, EmbeddingFingerprint]] = []

    def __call__(
        self,
        *,
        identity: DataSpaceIdentity,
        embedding_fingerprint: EmbeddingFingerprint,
    ) -> ManifestRecord:
        self.calls.append((identity, embedding_fingerprint))
        return manifest_ops.build_manifest(
            identity=identity,
            embedding_fingerprint=embedding_fingerprint,
            chunker_version=CHUNKER_VERSION,
            chunker_fingerprint=CHUNKER_FP,
            knowledge_base_name_hash=knowledge_base_name_hash(
                self._config.knowledge_base.name
            ),
            app_version=self._config.program_version,
            writer_instance_id=self._config.instance_id,
            now=FIXED_NOW,
        )


def build_search_service(
    config: AppConfig,
    repo: VectorRepository,
    *,
    provider: FakeEmbeddingProvider | None = None,
    factory: FakeEmbeddingProviderFactory | None = None,
    rerank_provider: RerankProvider | None = None,
    manifest_factory: ManifestFactory | None = None,
) -> tuple[SearchService, FakeEmbeddingProvider, FakeEmbeddingProviderFactory]:
    """Assemble SearchService with retrieval fakes and a real manifest factory."""

    dim = config.embedding.dim
    response_dim = max(dim, 1)
    resolved_provider = (
        provider
        if provider is not None
        else FakeEmbeddingProvider(dim=dim, response_dim=response_dim)
    )
    resolved_factory = (
        factory
        if factory is not None
        else FakeEmbeddingProviderFactory(response_dim=response_dim)
    )
    vectorization = VectorizationService(
        provider=resolved_provider,
        provider_factory=resolved_factory,
        embedding=config.embedding,
        clock=SystemClock(),
        logger=_LOGGER,
    )
    service = SearchService(
        config=config,
        repo=repo,
        vectorization=vectorization,
        rerank_provider=rerank_provider,
        retrieval_params=make_retrieval_params(config),
        manifest_factory=manifest_factory or RecordingManifestFactory(config),
        clock=SystemClock(),
        logger=_LOGGER,
    )
    return service, resolved_provider, resolved_factory


def document_id(index: int) -> str:
    """Return a deterministic canonical UUID for tie-break tests."""

    return f"00000000-0000-4000-8000-{index:012d}"


def make_chunk_hit(
    *,
    document_index: int,
    content: str,
    vector_score: float,
    chunk_index: int = 0,
) -> ChunkHit:
    return ChunkHit(
        document_id=document_id(document_index),
        filename=f"doc-{document_index}.md",
        title=f"doc-{document_index}",
        source="upload",
        tags=[],
        chunk_index=chunk_index,
        content=content,
        score=vector_score,
        vector_score=vector_score,
        rerank_score=None,
        heading_path="",
        start_offset=0,
        end_offset=len(content),
        content_hash=content_hash(content),
    )


def make_draft(index: int, content: str) -> ChunkDraft:
    return ChunkDraft(
        chunk_index=index,
        content=content,
        content_hash=content_hash(content),
        heading_path="",
        start_offset=index,
        end_offset=index + len(content),
        char_count=len(content),
        synthetic_prefix=False,
    )


def is_finite_vector(vector: Sequence[float]) -> bool:
    return all(math.isfinite(component) for component in vector)
