"""Unit tests for startup self-check and health reports."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from mcppaw_qdrant.config.models import (
    AppConfig,
    ChannelConfig,
    EmbeddingConfig,
    QdrantConfig,
    RerankConfig,
    TimeoutsConfig,
)
from mcppaw_qdrant.domain.enums import CollectionState, DistanceMetric
from mcppaw_qdrant.domain.fingerprints import (
    build_embedding_fingerprint,
    embedding_fingerprint_hash,
)
from mcppaw_qdrant.domain.models import (
    ChannelProbe,
    DataSpaceIdentity,
    EmbeddingFingerprint,
    QdrantProbe,
)
from mcppaw_qdrant.runtime.selfcheck import (
    ChannelProbeResult,
    CheckStatus,
    SelfCheck,
    SelfCheckItem,
    SelfCheckReport,
    build_health_report,
)

_NOW = datetime(2026, 1, 1, tzinfo=UTC)


class FakeClock:
    def __init__(self) -> None:
        self._now = _NOW

    def now_utc(self) -> datetime:
        self._now += timedelta(milliseconds=1)
        return self._now

    def monotonic_ms(self) -> int:
        return int(self._now.timestamp() * 1000)


class FakeRepo:
    def __init__(
        self,
        *,
        reachable: bool = True,
        state: CollectionState = CollectionState.READY,
        manifest: object | None = object(),
    ) -> None:
        self.reachable = reachable
        self.state = state
        self.manifest = manifest
        self.auto_create_values: list[bool] = []

    async def probe(self) -> QdrantProbe:
        return QdrantProbe(
            reachable=self.reachable,
            endpoint_id="deadbeef",
            checked_at=_NOW,
            error_code=None if self.reachable else "QDRANT_UNAVAILABLE",
        )

    async def ensure_collection(
        self,
        identity: DataSpaceIdentity,
        auto_create: bool,
        *,
        expected_manifest: object | None = None,
    ) -> CollectionState:
        self.auto_create_values.append(auto_create)
        return self.state

    async def read_manifest(self) -> object | None:
        return self.manifest


class FakeChannels:
    def __init__(
        self,
        *,
        embedding_reachable: bool = True,
        rerank_reachable: bool = True,
    ) -> None:
        self.embedding_reachable = embedding_reachable
        self.rerank_reachable = rerank_reachable

    async def probe(self, *, role: str, timeout_ms: int) -> ChannelProbe:
        reachable = (
            self.embedding_reachable
            if role == "embedding"
            else self.rerank_reachable
        )
        code = (
            "EMBEDDING_UNAVAILABLE"
            if role == "embedding"
            else "RERANK_UNAVAILABLE"
        )
        return ChannelProbe(
            configured=True,
            reachable=reachable,
            checked_at=_NOW if reachable else None,
            error_code=None if reachable else code,
        )


def _fingerprint() -> EmbeddingFingerprint:
    return build_embedding_fingerprint(
        provider="openai_embeddings",
        model="fake-model",
        revision="",
        quantization="",
        dim=8,
        normalize=False,
        query_prefix="",
        document_prefix="",
        max_length=0,
    )


def _identity() -> DataSpaceIdentity:
    fingerprint = _fingerprint()
    return DataSpaceIdentity(
        endpoint="http://127.0.0.1:6333",
        collection="mcppaw_kb_test",
        embedding_fingerprint=fingerprint,
        embedding_fingerprint_hash=embedding_fingerprint_hash(fingerprint),
        distance=DistanceMetric.COSINE,
        vector_name="dense",
        schema_version=1,
        data_space_id="0123456789abcdef",
    )


def _config(*, rerank_channel: str = "") -> AppConfig:
    return AppConfig.model_construct(
        embedding=EmbeddingConfig.model_construct(channel="embedding-primary"),
        rerank=RerankConfig.model_construct(channel=rerank_channel),
        channels=(ChannelConfig.model_construct(enabled=True),),
        qdrant=QdrantConfig.model_construct(url="http://127.0.0.1:6333"),
        timeouts=TimeoutsConfig.model_construct(startup_check_ms=5000),
        config_path=Path("/tmp/config.toml"),
        instance_id="11111111-1111-4111-8111-111111111111",
        program_version="0.1.3",
    )


def _selfcheck(
    *,
    repo: FakeRepo | None = None,
    channels: FakeChannels | None = None,
    config: AppConfig | None = None,
) -> SelfCheck:
    return SelfCheck(
        config=config or _config(),
        identity=_identity(),
        repo=repo or FakeRepo(),
        providers=channels,
        clock=FakeClock(),
        logger=logging.getLogger("test.selfcheck"),
    )


@pytest.mark.asyncio
async def test_report_fields() -> None:
    report = await _selfcheck().run(online=False)
    assert report.status == "pass"
    assert report.version == "0.1.3"
    assert report.schema_version == 1
    assert report.instance_id == "11111111-1111-4111-8111-111111111111"
    assert report.collection == "mcppaw_kb_test"
    assert report.data_space_id == "0123456789abcdef"
    ids = [item.id for item in report.checks]
    assert ids == [
        "config",
        "qdrant",
        "collection",
        "manifest",
        "payload_index",
        "channels_config",
        "channel_probe",
        "recovery",
    ]
    assert report.checks[1].status == "skipped"
    assert report.checks[-1].status == "skipped"


@pytest.mark.asyncio
async def test_recovery_param() -> None:
    report = await _selfcheck().run(online=False, recovery=None)
    recovery = next(item for item in report.checks if item.id == "recovery")
    assert recovery.status == "skipped"

    class IncompleteRecovery:
        incomplete = True
        duration_ms = 1
        scanned = 2
        deleted_deleting = 0
        failed_cleaned = 0
        visibility_fixed = 0

    report = await _selfcheck().run(online=False, recovery=IncompleteRecovery())
    recovery = next(item for item in report.checks if item.id == "recovery")
    assert recovery.status == "warn"
    assert recovery.code == "RECOVERY_INCOMPLETE"


def _report(
    statuses: dict[str, tuple[CheckStatus, str | None]],
    *,
    channel_results: tuple[ChannelProbeResult, ...] = (),
) -> SelfCheckReport:
    checks = []
    for check_id in (
        "config",
        "qdrant",
        "collection",
        "manifest",
        "payload_index",
        "channels_config",
        "channel_probe",
        "recovery",
    ):
        status, code = statuses.get(check_id, ("pass", None))
        checks.append(
            SelfCheckItem(
                id=check_id,
                status=status,
                duration_ms=1,
                code=code,
                message="check",
            )
        )
    return SelfCheckReport(
        status="pass",
        started_at=_NOW,
        finished_at=_NOW,
        checks=tuple(checks),
        version="0.1.3",
        schema_version=1,
        payload_index_version=1,
        instance_id="11111111-1111-4111-8111-111111111111",
        collection="mcppaw_kb_test",
        data_space_id="0123456789abcdef",
        channel_results=channel_results,
    )


@pytest.mark.asyncio
async def test_online_check_matrix() -> None:
    ready = await _selfcheck(
        repo=FakeRepo(manifest=object()),
        channels=FakeChannels(),
    ).run(online=True)
    assert ready.status == "pass"
    ready_health = build_health_report(
        config=_config(),
        identity=_identity(),
        report=ready,
    )
    assert ready_health.status == "ready"
    assert ready_health.writes_enabled is True
    assert ready_health.embedding.reachable is True
    assert ready_health.embedding.checked_at is not None
    assert ready_health.rerank.configured is False
    assert ready_health.rerank.reachable is None
    assert ready_health.rerank.checked_at is None

    manifest_missing = await _selfcheck(
        repo=FakeRepo(manifest=None),
        channels=FakeChannels(),
    ).run(online=True)
    manifest_item = next(
        item for item in manifest_missing.checks if item.id == "manifest"
    )
    assert manifest_item.status == "fail"
    blocked = build_health_report(
        config=_config(),
        identity=_identity(),
        report=manifest_missing,
    )
    assert blocked.status == "write_blocked"
    assert blocked.writes_enabled is False
    assert blocked.qdrant.collection_compatible is True

    pending = await _selfcheck(
        repo=FakeRepo(state=CollectionState.PENDING_CREATE, manifest=None),
        channels=FakeChannels(),
    ).run(online=True)
    collection_item = next(item for item in pending.checks if item.id == "collection")
    assert collection_item.status == "warn"
    manifest_item = next(item for item in pending.checks if item.id == "manifest")
    assert manifest_item.status == "skipped"
    pending_health = build_health_report(
        config=_config(),
        identity=_identity(),
        report=pending,
    )
    assert pending_health.status == "write_blocked"
    assert pending_health.writes_enabled is False

    rerank_config = _config(rerank_channel="rerank-primary")
    rerank_failed = await _selfcheck(
        repo=FakeRepo(manifest=object()),
        channels=FakeChannels(embedding_reachable=True, rerank_reachable=False),
        config=rerank_config,
    ).run(online=True)
    health = build_health_report(
        config=rerank_config,
        identity=_identity(),
        report=rerank_failed,
    )
    assert health.status == "degraded"
    assert health.embedding.reachable is True
    assert health.embedding.checked_at is not None
    assert health.rerank.configured is True
    assert health.rerank.reachable is False
    assert health.rerank.checked_at is None


@pytest.mark.asyncio
async def test_online_health_wiring() -> None:
    report = await _selfcheck(
        repo=FakeRepo(reachable=False),
        channels=FakeChannels(),
    ).run(online=True)
    health = build_health_report(
        config=_config(),
        identity=_identity(),
        report=report,
    )
    assert health.status == "degraded"
    assert health.qdrant.reachable is False
    assert health.writes_enabled is False
    assert health.embedding.reachable is True
    assert health.embedding.checked_at is not None


@pytest.mark.asyncio
async def test_startup_recovery_param() -> None:
    class IncompleteRecovery:
        incomplete = True
        duration_ms = 3
        scanned = 2
        deleted_deleting = 0
        failed_cleaned = 0
        visibility_fixed = 0

    recovery = IncompleteRecovery()
    report = await _selfcheck(
        repo=FakeRepo(manifest=object()),
        channels=FakeChannels(),
    ).run(online=True, recovery=recovery)
    health = build_health_report(
        config=_config(),
        identity=_identity(),
        report=report,
        recovery=recovery,
    )
    item = next(item for item in report.checks if item.id == "recovery")
    assert item.status == "warn"
    assert health.status == "degraded"
    assert health.writes_enabled is True


@pytest.mark.asyncio
async def test_channel_skipped_has_null_health_fields() -> None:
    report = await _selfcheck().run(online=True)
    channel_item = next(item for item in report.checks if item.id == "channel_probe")
    assert channel_item.status == "skipped"
    health = build_health_report(
        config=_config(rerank_channel="rerank-primary"),
        identity=_identity(),
        report=report,
    )
    assert health.embedding.reachable is None
    assert health.embedding.checked_at is None
    assert health.rerank.reachable is None
    assert health.rerank.checked_at is None


def test_health_status_priority() -> None:
    ready = build_health_report(
        config=_config(),
        identity=_identity(),
        report=_report({}),
    )
    assert ready.status == "ready"
    assert ready.writes_enabled is True
    endpoint_id = ready.qdrant.endpoint_id
    assert len(endpoint_id) == 8
    assert all(char in "0123456789abcdef" for char in endpoint_id)

    degraded = build_health_report(
        config=_config(),
        identity=_identity(),
        report=_report(
            {
                "qdrant": ("fail", "QDRANT_UNAVAILABLE"),
                "collection": ("fail", "COLLECTION_NOT_FOUND"),
                "manifest": ("skipped", None),
            }
        ),
    )
    assert degraded.status == "degraded"
    assert degraded.writes_enabled is False
    assert "QDRANT_UNAVAILABLE" in degraded.reasons

    blocked = build_health_report(
        config=_config(),
        identity=_identity(),
        report=_report({"payload_index": ("warn", "PAYLOAD_INDEX_MISMATCH")}),
    )
    assert blocked.status == "write_blocked"
    assert blocked.writes_enabled is False


def test_writes_enabled_matrix() -> None:
    ready = _report({})
    assert build_health_report(
        config=_config(), identity=_identity(), report=ready
    ).writes_enabled

    no_embedding = _config()
    no_embedding = no_embedding.model_copy(
        update={"embedding": EmbeddingConfig.model_construct(channel="")}
    )
    assert not build_health_report(
        config=no_embedding, identity=_identity(), report=ready
    ).writes_enabled

    blocked = _report({"payload_index": ("warn", "PAYLOAD_INDEX_MISMATCH")})
    assert not build_health_report(
        config=_config(), identity=_identity(), report=blocked
    ).writes_enabled

    recovery_item = _report({"recovery": ("warn", "RECOVERY_INCOMPLETE")})
    assert build_health_report(
        config=_config(), identity=_identity(), report=recovery_item
    ).writes_enabled


@pytest.mark.asyncio
async def test_selfcheck_details_whitelist() -> None:
    from mcppaw_qdrant.runtime.errors import ALLOWED_DETAIL_KEYS

    allowed: set[str] = {"check", "hint"}
    for keys in ALLOWED_DETAIL_KEYS.values():
        allowed.update(keys)
    reports = [
        await _selfcheck().run(online=False),
        await _selfcheck(channels=FakeChannels()).run(online=True),
        await _selfcheck(
            repo=FakeRepo(reachable=False, state=CollectionState.PENDING_CREATE),
            channels=None,
        ).run(online=True),
    ]
    for report in reports:
        for item in report.checks:
            assert set(item.details) <= allowed, (item.id, item.details)
