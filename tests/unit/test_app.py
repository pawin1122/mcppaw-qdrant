"""Composition-root tests with fake repository/providers/transport."""

from __future__ import annotations

import socket
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import pytest

from mcppaw_qdrant.app import (
    Application,
    StartupResult,
    build_application,
    run_doctor,
)
from mcppaw_qdrant.channels.ports import (
    EmbeddingProvider,
    Providers,
    RerankHit,
    RerankProvider,
)
from mcppaw_qdrant.config.loader import CliOverrides, load_config_detailed
from mcppaw_qdrant.config.models import AppConfig, LogDestination, TransportMode
from mcppaw_qdrant.domain.dto import RepairReport
from mcppaw_qdrant.domain.enums import CollectionState
from mcppaw_qdrant.domain.models import ChannelProbe, EmbeddingFingerprint, QdrantProbe
from mcppaw_qdrant.runtime.errors import CompatibilityError, ErrorCode
from mcppaw_qdrant.runtime.logging import LoggingHandle
from mcppaw_qdrant.runtime.selfcheck import HealthReport, SelfCheckReport
from mcppaw_qdrant.storage.ports import VectorRepository
from mcppaw_qdrant.transport.server import McpTransport

ROOT = Path(__file__).resolve().parents[2]
MINIMAL = ROOT / "tests" / "fixtures" / "configs" / "minimal.toml"


def _config(tmp_path: Path) -> AppConfig:
    loaded = load_config_detailed(
        cli=CliOverrides(config_path=MINIMAL),
        env={},
        cwd=MINIMAL.parent,
        apply_permissions=False,
    )
    log = loaded.config.log.model_copy(
        update={
            "destination": (LogDestination.STDERR,),
            "file": tmp_path / "app.log",
        }
    )
    return loaded.config.model_copy(update={"log": log})


class FakeLoggingHandle:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def flush(self) -> None:
        self.events.append("flush")

    def shutdown(self) -> None:
        self.events.append("logging")


class FakeRepo:
    def __init__(
        self,
        *,
        events: list[str] | None = None,
        reachable: bool = True,
        ensure_error: Exception | None = None,
        manifest: object | None = object(),
    ) -> None:
        self.events = events if events is not None else []
        self.reachable = reachable
        self.ensure_error = ensure_error
        self.manifest = manifest
        self.ensure_calls = 0
        self.expected_manifests: list[object | None] = []

    async def probe(self) -> QdrantProbe:
        return QdrantProbe(
            reachable=self.reachable,
            endpoint_id="deadbeef",
            checked_at=datetime.now(UTC),
            error_code=None if self.reachable else "QDRANT_UNAVAILABLE",
        )

    async def ensure_collection(
        self,
        identity: object,
        auto_create: bool,
        *,
        expected_manifest: object | None = None,
    ) -> CollectionState:
        self.ensure_calls += 1
        self.expected_manifests.append(expected_manifest)
        if self.ensure_error is not None:
            raise self.ensure_error
        return CollectionState.READY

    async def read_manifest(self) -> object | None:
        return self.manifest

    async def close(self) -> None:
        self.events.append("repo")


class FakeEmbedding:
    def __init__(self, fingerprint: EmbeddingFingerprint, events: list[str]) -> None:
        self._fingerprint = fingerprint
        self.events = events

    def fingerprint(self) -> EmbeddingFingerprint:
        return self._fingerprint

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [[0.0] for _ in texts]

    async def embed_query(self, text: str) -> list[float]:
        return [0.0]

    async def aclose(self) -> None:
        self.events.append("embedding")


class FakeRerank:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        top_n: int | None = None,
    ) -> list[RerankHit]:
        return []

    async def aclose(self) -> None:
        self.events.append("rerank")


class FakeChannels:
    async def probe(self, *, role: str, timeout_ms: int) -> ChannelProbe:
        return ChannelProbe(
            configured=True,
            reachable=True,
            checked_at=datetime.now(UTC),
        )


class FakeDoctor:
    def __init__(self, *, report: RepairReport, **kwargs: object) -> None:
        self._report = report

    async def run(
        self,
        *,
        dry_run: bool,
        max_docs: int,
        max_chunks: int,
        deadline_ms: int,
    ) -> RepairReport:
        return self._report


class FakeTransport:
    def __init__(self, events: list[str], exit_code: int = 0) -> None:
        self.events = events
        self.exit_code = exit_code

    async def run_stdio(self) -> int:
        self.events.append("run_stdio")
        return self.exit_code

    async def run_http(self) -> int:
        self.events.append("run_http")
        return self.exit_code

    async def shutdown(self, *, timeout_ms: int) -> None:
        self.events.append("transport")


@pytest.fixture(autouse=True)
def fake_logging(monkeypatch: pytest.MonkeyPatch) -> FakeLoggingHandle:
    events: list[str] = []
    handle = FakeLoggingHandle(events)

    def _configure(**kwargs: object) -> LoggingHandle:
        return cast(LoggingHandle, handle)

    monkeypatch.setattr("mcppaw_qdrant.app.configure_logging", _configure)
    return handle


def _build(
    config: AppConfig,
    *,
    repo: FakeRepo | None = None,
    events: list[str] | None = None,
    transport: FakeTransport | None = None,
) -> Application:
    from mcppaw_qdrant.config.dataspace import build_fingerprint_from_config

    resolved_events = events if events is not None else []
    fingerprint = build_fingerprint_from_config(config)
    providers = Providers(
        embedding=cast(EmbeddingProvider, FakeEmbedding(fingerprint, resolved_events)),
        rerank=cast(RerankProvider, FakeRerank(resolved_events)),
    )
    return build_application(
        config=config,
        repo=cast(VectorRepository, repo or FakeRepo(events=resolved_events)),
        providers=providers,
        transport=cast(
            McpTransport,
            transport or FakeTransport(resolved_events),
        ),
    )


def test_build_application_constructs_without_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "socket.socket.connect",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("network")),
    )
    application = _build(_config(tmp_path))
    assert application.context.knowledge_base == "团队知识库"
    assert application.transport is not None
    assert application.cancellation_registry.available is False


async def test_selfcheck_receives_expected_manifest(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config = config.model_copy(
        update={"embedding": config.embedding.model_copy(update={"dim": 4})}
    )
    repo = FakeRepo()
    application = _build(config, repo=repo)
    await application.selfcheck.run(online=True)
    assert repo.expected_manifests
    assert all(item is not None for item in repo.expected_manifests)


async def test_startup_degraded_when_qdrant_unreachable(tmp_path: Path) -> None:
    application = _build(_config(tmp_path), repo=FakeRepo(reachable=False))
    result = await application.startup()
    assert result.exit_code == 0
    assert result.health.status == "degraded"
    assert result.health.qdrant.reachable is False
    assert result.health.writes_enabled is False
    await application.shutdown(reason="test")


async def test_startup_hard_fails_on_collection(tmp_path: Path) -> None:
    error = CompatibilityError(ErrorCode.SCHEMA_MISMATCH, "schema mismatch")
    repo = FakeRepo(ensure_error=error)
    application = _build(_config(tmp_path), repo=repo)
    result = await application.startup()
    assert result.exit_code == 3
    assert repo.ensure_calls >= 1
    statuses = {item.id: item.status for item in result.report.checks}
    assert statuses["collection"] == "fail"
    assert result.health.writes_enabled is False
    await application.shutdown(reason="test")


async def test_run_returns_transport_exit_code(tmp_path: Path) -> None:
    transport = FakeTransport([], exit_code=6)
    application = _build(_config(tmp_path), transport=transport)
    startup = StartupResult(
        health=cast(HealthReport, None),
        report=cast(SelfCheckReport, None),
        exit_code=0,
    )
    assert await application.run(startup) == 6
    assert transport.events == ["run_stdio"]


async def test_run_http_returns_two_when_port_occupied(tmp_path: Path) -> None:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    try:
        config = _config(tmp_path)
        config = config.model_copy(
            update={
                "transport": config.transport.model_copy(
                    update={"mode": TransportMode.HTTP}
                ),
                "http": config.http.model_copy(
                    update={"host": "127.0.0.1", "port": port}
                ),
            }
        )
        repo = FakeRepo()
        transport = FakeTransport([], exit_code=0)
        application = _build(config, repo=repo, transport=transport)
        assert application.preflight() == 2
        assert repo.ensure_calls == 0
        startup = StartupResult(
            health=cast(HealthReport, None),
            report=cast(SelfCheckReport, None),
            exit_code=0,
        )
        assert await application.run(startup) == 2
        assert repo.ensure_calls == 0
        assert transport.events == []
    finally:
        listener.close()


async def test_shutdown_order_and_idempotent(
    tmp_path: Path,
    fake_logging: FakeLoggingHandle,
) -> None:
    events = fake_logging.events
    application = _build(_config(tmp_path), events=events)
    await application.shutdown(reason="first")
    assert events == ["transport", "repo", "embedding", "rerank", "flush", "logging"]
    await application.shutdown(reason="second")
    assert events == ["transport", "repo", "embedding", "rerank", "flush", "logging"]


async def test_run_doctor_online_exit_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "mcppaw_qdrant.app._ChannelProbeAdapter",
        lambda **kwargs: FakeChannels(),
    )
    config = _config(tmp_path)

    ready = await run_doctor(
        config=config,
        repair=False,
        dry_run=False,
        max_docs=10,
        max_chunks=10,
        repo=cast(VectorRepository, FakeRepo()),
    )
    assert ready.exit_code == 0
    ready_checks = {item.id: item for item in ready.report.checks}
    assert ready_checks["mcp_schema"].status == "pass"
    assert "9/9" in ready_checks["mcp_schema"].message
    assert ready.health is not None
    assert ready.health.status == "ready"

    degraded = await run_doctor(
        config=config,
        repair=False,
        dry_run=False,
        max_docs=10,
        max_chunks=10,
        repo=cast(VectorRepository, FakeRepo(reachable=False)),
    )
    assert degraded.exit_code == 1
    assert degraded.health is not None
    assert degraded.health.status == "degraded"

    error = CompatibilityError(ErrorCode.SCHEMA_MISMATCH, "schema mismatch")
    hard = await run_doctor(
        config=config,
        repair=False,
        dry_run=False,
        max_docs=10,
        max_chunks=10,
        repo=cast(VectorRepository, FakeRepo(ensure_error=error)),
    )
    assert hard.exit_code == 2


async def test_run_doctor_schema_failure_exit2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "mcppaw_qdrant.app._ChannelProbeAdapter",
        lambda **kwargs: FakeChannels(),
    )
    violations = ["search: outputSchema 根 type 不是 object"]
    monkeypatch.setattr(
        "mcppaw_qdrant.app.tool_schema_violations",
        lambda: list(violations),
    )
    outcome = await run_doctor(
        config=_config(tmp_path),
        repair=False,
        dry_run=False,
        max_docs=10,
        max_chunks=10,
        repo=cast(VectorRepository, FakeRepo()),
    )
    assert outcome.exit_code == 2
    checks = {item.id: item for item in outcome.report.checks}
    assert checks["mcp_schema"].status == "fail"
    assert checks["mcp_schema"].code == "SCHEMA_MISMATCH"
    assert checks["mcp_schema"].details["violations"] == violations


def _blocked_log_config(tmp_path: Path) -> AppConfig:
    config = _config(tmp_path)
    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory", encoding="utf-8")
    log = config.log.model_copy(update={"file": blocked / "app.log"})
    return config.model_copy(update={"log": log})


async def test_run_doctor_log_dir_failure_exit4(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "mcppaw_qdrant.app._ChannelProbeAdapter",
        lambda **kwargs: FakeChannels(),
    )
    outcome = await run_doctor(
        config=_blocked_log_config(tmp_path),
        repair=False,
        dry_run=False,
        max_docs=10,
        max_chunks=10,
        repo=cast(VectorRepository, FakeRepo()),
    )
    assert outcome.exit_code == 4
    checks = {item.id: item for item in outcome.report.checks}
    assert checks["log_dir"].status == "fail"
    assert {"config", "log_dir", "dependencies", "permissions", "version"} <= (
        set(checks)
    )


async def test_run_doctor_log_dir_failure_repair_keeps_exit4(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = RepairReport(
        status="failed",
        items=[],
        pending=1,
        scanned=1,
        truncated=False,
        duration_ms=0,
    )
    monkeypatch.setattr(
        "mcppaw_qdrant.app.DoctorService",
        lambda **kwargs: FakeDoctor(report=report),
    )
    outcome = await run_doctor(
        config=_blocked_log_config(tmp_path),
        repair=True,
        dry_run=False,
        max_docs=10,
        max_chunks=10,
        repo=cast(VectorRepository, FakeRepo()),
        probe=FakeChannels(),
    )
    assert outcome.exit_code == 4
    assert outcome.repair is not None


async def test_run_doctor_log_dir_failure_dry_run_keeps_exit4(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = RepairReport(
        status="dry_run",
        items=[],
        pending=1,
        scanned=1,
        truncated=False,
        duration_ms=0,
    )
    monkeypatch.setattr(
        "mcppaw_qdrant.app.DoctorService",
        lambda **kwargs: FakeDoctor(report=report),
    )
    outcome = await run_doctor(
        config=_blocked_log_config(tmp_path),
        repair=True,
        dry_run=True,
        max_docs=10,
        max_chunks=10,
        repo=cast(VectorRepository, FakeRepo()),
        probe=FakeChannels(),
    )
    assert outcome.exit_code == 4
    assert outcome.repair is not None


async def test_run_doctor_repair_failure_exit3(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "mcppaw_qdrant.app._ChannelProbeAdapter",
        lambda **kwargs: FakeChannels(),
    )
    report = RepairReport(
        status="failed",
        items=[],
        pending=1,
        scanned=1,
        truncated=False,
        duration_ms=0,
    )
    monkeypatch.setattr(
        "mcppaw_qdrant.app.DoctorService",
        lambda **kwargs: FakeDoctor(report=report),
    )
    outcome = await run_doctor(
        config=_config(tmp_path),
        repair=True,
        dry_run=False,
        max_docs=10,
        max_chunks=10,
        repo=cast(VectorRepository, FakeRepo()),
    )
    assert outcome.exit_code == 3
    assert outcome.repair is not None
    assert outcome.repair.status == "failed"
