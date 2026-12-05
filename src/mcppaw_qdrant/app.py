"""Composition root: build, start, run, and shut down one MCP instance.

This is the only module that wires all layers together (DEP-10). Construction
never performs network I/O; startup performs the ordered checks from.
"""

from __future__ import annotations

import logging
import socket
from dataclasses import dataclass, field
from typing import cast

from mcppaw_qdrant.channels.factory import (
    ConfiguredEmbeddingProviderFactory,
    ProviderFactory,
    _ChannelProbeAdapter,
)
from mcppaw_qdrant.channels.ports import Providers
from mcppaw_qdrant.chunking.fingerprint import chunker_fingerprint
from mcppaw_qdrant.config.collection import (
    knowledge_base_name_hash,
    resolve_collection,
)
from mcppaw_qdrant.config.dataspace import build_fingerprint_from_config, resolve_dataspace
from mcppaw_qdrant.config.defaults import (
    resolve_chunk_params,
    resolve_retrieval_params,
)
from mcppaw_qdrant.config.models import AppConfig, TransportMode
from mcppaw_qdrant.config.secrets import iter_secret_values
from mcppaw_qdrant.domain.constants import CHUNKER_VERSION
from mcppaw_qdrant.domain.dto import CollectionContext, RepairReport
from mcppaw_qdrant.domain.enums import CollectionState
from mcppaw_qdrant.domain.fingerprints import JSONValue
from mcppaw_qdrant.domain.models import (
    DataSpaceIdentity,
    EmbeddingFingerprint,
    ManifestRecord,
    QdrantProbe,
)
from mcppaw_qdrant.lifecycle.recovery import DoctorService, RecoveryService
from mcppaw_qdrant.lifecycle.service import DocumentLifecycleService
from mcppaw_qdrant.lifecycle.upload import VectorizationPort
from mcppaw_qdrant.retrieval.search import SearchService
from mcppaw_qdrant.retrieval.vectorization import VectorizationService
from mcppaw_qdrant.runtime.clock import Clock, SystemClock
from mcppaw_qdrant.runtime.errors import CompatibilityError, McpawError
from mcppaw_qdrant.runtime.ids import IdGenerator, Uuid4Generator
from mcppaw_qdrant.runtime.logging import LoggingHandle, configure_logging
from mcppaw_qdrant.runtime.metrics import Metrics
from mcppaw_qdrant.runtime.redact import Redactor
from mcppaw_qdrant.runtime.selfcheck import (
    HealthReport,
    ReportStatus,
    SelfCheck,
    SelfCheckChannels,
    SelfCheckItem,
    SelfCheckReport,
    SelfCheckRepository,
    build_health_report,
    run_doctor_offline,
)
from mcppaw_qdrant.storage.manifest import build_manifest
from mcppaw_qdrant.storage.ports import ManifestFactory, VectorRepository
from mcppaw_qdrant.storage.repository import QdrantVectorRepository
from mcppaw_qdrant.tools.handlers import ToolHandlers
from mcppaw_qdrant.tools.registry import TOOL_SPECS
from mcppaw_qdrant.tools.schema_check import tool_schema_violations
from mcppaw_qdrant.transport.context import CallCancellationRegistry, CallContextFactory
from mcppaw_qdrant.transport.server import McpTransport, build_server

_STDIO_SHUTDOWN_MS = 5_000


def _http_port_available(host: str, port: int) -> bool:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


@dataclass(frozen=True)
class StartupResult:
    health: HealthReport
    report: SelfCheckReport
    exit_code: int


@dataclass(frozen=True)
class DoctorOutcome:
    mode: str
    report: SelfCheckReport
    health: HealthReport | None
    repair: RepairReport | None
    exit_code: int


@dataclass(frozen=True)
class Application:
    config: AppConfig
    context: CollectionContext
    identity: DataSpaceIdentity
    manifest_factory: ManifestFactory
    repo: VectorRepository
    providers: Providers
    lifecycle: DocumentLifecycleService
    search: SearchService
    handlers: ToolHandlers
    transport: McpTransport
    selfcheck: SelfCheck
    repair_runner: DoctorService
    doctor: DoctorService
    recovery: RecoveryService
    cancellation_registry: CallCancellationRegistry
    metrics: Metrics
    clock: Clock
    logger: logging.Logger
    logging_handle: LoggingHandle
    redactor: Redactor
    _shutdown_done: bool = field(default=False, init=False, compare=False, repr=False)

    async def startup(self) -> StartupResult:
        """Run the ordered startup checks; never starts the server."""

        hard_failure = False
        recovery_report = None
        probe = await self.repo.probe()
        if probe.reachable:
            try:
                expected_manifest = None
                if self.identity.dim > 0:
                    expected_manifest = self.manifest_factory(
                        identity=self.identity,
                        embedding_fingerprint=self.identity.embedding_fingerprint,
                    )
                await self.repo.ensure_collection(
                    self.identity,
                    auto_create=self.config.qdrant.auto_create,
                    expected_manifest=expected_manifest,
                )
            except McpawError as exc:
                hard_failure = True
                self.logger.error(
                    "collection 启动失败",
                    extra={"event": "startup", "stage": "ensure_collection", "code": exc.code},
                )
            if not hard_failure:
                try:
                    recovery_report = await self.recovery.run(
                        budget_ms=self.config.timeouts.recovery_ms
                    )
                except McpawError as exc:
                    self.logger.warning(
                        "启动恢复失败",
                        extra={"event": "startup", "stage": "recovery", "code": exc.code},
                    )

        report = await self.selfcheck.run(online=True, recovery=recovery_report)
        health = build_health_report(
            config=self.config,
            identity=self.identity,
            report=report,
            recovery=recovery_report,
        )
        qdrant_reachable = any(
            item.id == "qdrant" and item.status == "pass" for item in report.checks
        )
        exit_code = 0
        for item in report.checks:
            if item.id == "channels_config" and item.status == "fail":
                exit_code = 2
            elif (
                item.id in {"collection", "manifest"}
                and item.status == "fail"
                and qdrant_reachable
            ):
                exit_code = 3
        if hard_failure:
            exit_code = 3
        self.logger.info(
            "启动完成",
            extra={
                "event": "startup",
                "stage": "startup",
                "ok": exit_code == 0,
                "code": None if exit_code == 0 else "STARTUP_FAILED",
            },
        )
        return StartupResult(health=health, report=report, exit_code=exit_code)

    def preflight(self) -> int:
        """Check the HTTP bind before any startup side effect."""

        if self.config.transport.mode is TransportMode.STDIO:
            return 0
        if _http_port_available(self.config.http.host, self.config.http.port):
            return 0
        self.logger.error(
            "HTTP 端口不可用",
            extra={"event": "startup", "stage": "http_bind", "code": "PORT_UNAVAILABLE"},
        )
        return 2

    async def run(self, startup: StartupResult) -> int:
        if startup.exit_code != 0:
            return startup.exit_code
        if self.config.transport.mode is TransportMode.STDIO:
            return await self.transport.run_stdio()
        if self.preflight() != 0:
            return 2
        return await self.transport.run_http()

    async def shutdown(self, *, reason: str) -> None:
        if self._shutdown_done:
            return
        object.__setattr__(self, "_shutdown_done", True)
        timeout_ms = (
            _STDIO_SHUTDOWN_MS
            if self.config.transport.mode is TransportMode.STDIO
            else self.config.http.shutdown_grace_ms
        )
        self.logger.info(
            "关闭",
            extra={"event": "shutdown", "stage": "shutdown", "reason": reason},
        )
        await self.transport.shutdown(timeout_ms=timeout_ms)
        await self.repo.close()
        for provider in (self.providers.embedding, self.providers.rerank):
            if provider is None:
                continue
            close = getattr(provider, "aclose", None)
            if close is not None:
                await close()
        self.logging_handle.flush()
        self.logging_handle.shutdown()


def _manifest_factory(
    *,
    config: AppConfig,
    clock: Clock,
    chunk_fingerprint: str,
) -> ManifestFactory:
    name_hash = knowledge_base_name_hash(config.knowledge_base.name)

    def factory(
        *,
        identity: DataSpaceIdentity,
        embedding_fingerprint: EmbeddingFingerprint,
    ) -> ManifestRecord:
        return build_manifest(
            identity=identity,
            embedding_fingerprint=embedding_fingerprint,
            chunker_version=CHUNKER_VERSION,
            chunker_fingerprint=chunk_fingerprint,
            knowledge_base_name_hash=name_hash,
            app_version=config.program_version,
            writer_instance_id=config.instance_id,
            now=clock.now_utc(),
        )

    return factory


class _SelfCheckRepository:
    """Inject the expected manifest into read-only self-check probes."""

    def __init__(
        self,
        repo: VectorRepository,
        expected_manifest: ManifestRecord | None,
    ) -> None:
        self._repo = repo
        self._expected_manifest = expected_manifest

    async def probe(self) -> QdrantProbe:
        return await self._repo.probe()

    async def ensure_collection(
        self,
        identity: DataSpaceIdentity,
        auto_create: bool,
        *,
        expected_manifest: object | None = None,
    ) -> CollectionState:
        effective = (
            self._expected_manifest
            if expected_manifest is None
            else cast(ManifestRecord | None, expected_manifest)
        )
        return await self._repo.ensure_collection(
            identity,
            auto_create,
            expected_manifest=effective,
        )

    async def read_manifest(self) -> object | None:
        return await self._repo.read_manifest()


def build_application(
    *,
    config: AppConfig,
    clock: Clock | None = None,
    ids: IdGenerator | None = None,
    repo: VectorRepository | None = None,
    providers: Providers | None = None,
    transport: McpTransport | None = None,
) -> Application:
    """Construct the application graph without network I/O."""

    resolved_clock = SystemClock() if clock is None else clock
    resolved_ids = Uuid4Generator() if ids is None else ids
    redactor = Redactor(extra_patterns=config.security.extra_redact_patterns)
    for secret in iter_secret_values(config):
        redactor.register_secret(secret)
    logging_handle = configure_logging(
        config=config,
        transport_mode=config.transport.mode,
        redactor=redactor,
    )
    logger = logging.getLogger("mcppaw_qdrant.app")

    resolved_repo = (
        QdrantVectorRepository.from_config(
            config=config,
            clock=resolved_clock,
            logger=logger,
        )
        if repo is None
        else repo
    )
    resolved_providers = (
        ProviderFactory.build(
            config=config,
            clock=resolved_clock,
            logger=logger,
        )
        if providers is None
        else providers
    )
    configured_factory = ConfiguredEmbeddingProviderFactory(
        config=config,
        clock=resolved_clock,
        logger=logger,
    )
    chunk_params = resolve_chunk_params(config.chunk)
    retrieval_params = resolve_retrieval_params(
        config.retrieval,
        config.rerank,
        distance=config.qdrant.distance,
    )
    collection = resolve_collection(
        knowledge_base_name=config.knowledge_base.name,
        override=config.qdrant.collection or "",
    )
    context = CollectionContext(
        knowledge_base=config.knowledge_base.name,
        collection=collection,
    )
    identity = resolve_dataspace(
        config=config,
        collection=collection,
        fingerprint=build_fingerprint_from_config(config),
    )
    manifest_factory = _manifest_factory(
        config=config,
        clock=resolved_clock,
        chunk_fingerprint=chunker_fingerprint(chunk_params),
    )
    expected_manifest = (
        manifest_factory(
            identity=identity,
            embedding_fingerprint=identity.embedding_fingerprint,
        )
        if identity.dim > 0
        else None
    )
    vectorization = VectorizationService(
        provider=resolved_providers.embedding,
        provider_factory=configured_factory,
        embedding=config.embedding,
        clock=resolved_clock,
        logger=logger,
    )
    lifecycle = DocumentLifecycleService(
        config=config,
        context=context,
        repo=resolved_repo,
        vectorization=cast(VectorizationPort, vectorization),
        chunk_params=chunk_params,
        manifest_factory=manifest_factory,
        clock=resolved_clock,
        ids=resolved_ids,
        logger=logger,
    )
    search = SearchService(
        config=config,
        repo=resolved_repo,
        vectorization=vectorization,
        rerank_provider=resolved_providers.rerank,
        retrieval_params=retrieval_params,
        manifest_factory=manifest_factory,
        clock=resolved_clock,
        logger=logger,
    )
    handlers = ToolHandlers(
        config=config,
        context=context,
        lifecycle=lifecycle,
        search=search,
        clock=resolved_clock,
        logger=logger,
        redactor=redactor,
    )
    cancellation_registry = CallCancellationRegistry(
        available=config.transport.mode is TransportMode.HTTP
    )
    context_factory = CallContextFactory(
        config=config,
        ids=resolved_ids,
        clock=resolved_clock,
    )
    if transport is None:
        server = build_server(
            config=config,
            handlers=handlers,
            ctx_factory=context_factory,
            cancellation_registry=cancellation_registry,
            logger=logger,
        )
        resolved_transport = McpTransport(
            server=server,
            config=config,
            cancellation_registry=cancellation_registry,
            logger=logger,
        )
    else:
        resolved_transport = transport
    probe_adapter = (
        _ChannelProbeAdapter(
            config=config,
            clock=resolved_clock,
            logger=logger,
        )
        if config.embedding.probe_on_startup or config.rerank.probe_on_startup
        else None
    )
    selfcheck = SelfCheck(
        config=config,
        identity=identity,
        repo=cast(
            SelfCheckRepository,
            _SelfCheckRepository(resolved_repo, expected_manifest),
        ),
        providers=probe_adapter,
        clock=resolved_clock,
        logger=logger,
    )
    doctor = DoctorService(
        config=config,
        repo=resolved_repo,
        clock=resolved_clock,
        logger=logger,
    )
    recovery = RecoveryService(
        config=config,
        repo=resolved_repo,
        clock=resolved_clock,
        logger=logger,
    )
    return Application(
        config=config,
        context=context,
        identity=identity,
        manifest_factory=manifest_factory,
        repo=resolved_repo,
        providers=resolved_providers,
        lifecycle=lifecycle,
        search=search,
        handlers=handlers,
        transport=resolved_transport,
        selfcheck=selfcheck,
        repair_runner=doctor,
        doctor=doctor,
        recovery=recovery,
        cancellation_registry=cancellation_registry,
        metrics=Metrics(),
        clock=resolved_clock,
        logger=logger,
        logging_handle=logging_handle,
        redactor=redactor,
    )


async def run_application(*, config: AppConfig) -> int:
    """Build, start, run, and always shut down one instance."""

    application = build_application(config=config)
    try:
        preflight = application.preflight()
        if preflight != 0:
            return preflight
        startup = await application.startup()
        if startup.exit_code != 0:
            return startup.exit_code
        return await application.run(startup)
    finally:
        await application.shutdown(reason="exit")


_SCHEMA_CHECK_ID = "mcp_schema"


def _schema_check_item(clock: Clock) -> SelfCheckItem:
    started = clock.now_utc()
    violations = tool_schema_violations()
    duration_ms = max(0, int((clock.now_utc() - started).total_seconds() * 1000))
    total = len(TOOL_SPECS)
    if violations:
        details: list[JSONValue] = list(violations)
        return SelfCheckItem(
            id=_SCHEMA_CHECK_ID,
            status="fail",
            duration_ms=duration_ms,
            code="SCHEMA_MISMATCH",
            message=f"工具 schema 根类型异常（{total} 个工具，发现 {len(violations)} 处问题）",
            details={"violations": details},
        )
    return SelfCheckItem(
        id=_SCHEMA_CHECK_ID,
        status="pass",
        duration_ms=duration_ms,
        message=f"工具 schema 根类型正常（{total}/{total}）",
    )


def run_offline_doctor(
    *,
    config: AppConfig,
    collection: str,
    data_space_id: str | None,
    clock: Clock,
) -> SelfCheckReport:
    """Run the zero-network doctor and append the tool-schema check.

    ``runtime.selfcheck`` must not import the tools layer, so the check is
    assembled here in the composition root.
    """

    report = run_doctor_offline(
        config=config,
        collection=collection,
        data_space_id=data_space_id,
        clock=clock,
    )
    checks = list(report.checks)
    insert_at = next(
        (
            index + 1
            for index, item in enumerate(checks)
            if item.id == "dependencies"
        ),
        len(checks),
    )
    checks.insert(insert_at, _schema_check_item(clock))
    statuses = {item.status for item in checks}
    if "fail" in statuses:
        status: ReportStatus = "fail"
    elif "warn" in statuses:
        status = "warn"
    else:
        status = "pass"
    return report.model_copy(update={"checks": tuple(checks), "status": status})


async def run_doctor(
    *,
    config: AppConfig,
    repair: bool,
    dry_run: bool,
    max_docs: int,
    max_chunks: int,
    repo: VectorRepository | None = None,
    providers: Providers | None = None,
    probe: SelfCheckChannels | None = None,
) -> DoctorOutcome:
    """Run doctor online checks (and optionally the repair runner)."""

    clock = SystemClock()
    logger = logging.getLogger("mcppaw_qdrant.doctor")
    resolved_repo = (
        QdrantVectorRepository.from_config(config=config, clock=clock, logger=logger)
        if repo is None
        else repo
    )
    injected_probe = getattr(providers, "probe", None)
    resolved_providers = (
        providers
        if isinstance(providers, Providers)
        else ProviderFactory.build(config=config, clock=clock, logger=logger)
    )
    collection = resolve_collection(
        knowledge_base_name=config.knowledge_base.name,
        override=config.qdrant.collection or "",
    )
    identity = resolve_dataspace(
        config=config,
        collection=collection,
        fingerprint=build_fingerprint_from_config(config),
    )
    chunk_params = resolve_chunk_params(config.chunk)
    manifest_factory = _manifest_factory(
        config=config,
        clock=clock,
        chunk_fingerprint=chunker_fingerprint(chunk_params),
    )
    expected_manifest = (
        manifest_factory(
            identity=identity,
            embedding_fingerprint=identity.embedding_fingerprint,
        )
        if identity.dim > 0
        else None
    )
    if probe is not None:
        resolved_probe = probe
    elif callable(injected_probe):
        resolved_probe = cast(SelfCheckChannels, providers)
    else:
        resolved_probe = _ChannelProbeAdapter(
            config=config,
            clock=clock,
            logger=logger,
        )
    selfcheck = SelfCheck(
        config=config,
        identity=identity,
        repo=cast(
            SelfCheckRepository,
            _SelfCheckRepository(resolved_repo, expected_manifest),
        ),
        providers=resolved_probe,
        clock=clock,
        logger=logger,
    )
    try:
        online_report = await selfcheck.run(
            online=True,
            check_timeout_ms=config.timeouts.doctor_check_ms,
        )
        offline_report = run_offline_doctor(
            config=config,
            collection=collection,
            data_space_id=identity.data_space_id,
            clock=clock,
        )
        checks = offline_report.checks + tuple(
            item for item in online_report.checks if item.id != "config"
        )
        statuses = {item.status for item in checks}
        if "fail" in statuses:
            report_status = "fail"
        elif "warn" in statuses:
            report_status = "warn"
        else:
            report_status = "pass"
        report = online_report.model_copy(
            update={"checks": checks, "status": report_status}
        )
        health = build_health_report(
            config=config,
            identity=identity,
            report=report,
        )
        qdrant_reachable = any(
            item.id == "qdrant" and item.status == "pass" for item in report.checks
        )
        log_dir_failed = any(
            item.id == "log_dir" and item.status == "fail"
            for item in report.checks
        )
        exit_code = 0
        hard_failure = False
        for item in report.checks:
            if (
                item.id in {"collection", "manifest"}
                and item.status == "fail"
                and qdrant_reachable
            ):
                exit_code = 2
                hard_failure = True
            elif item.id == "channels_config" and item.status == "fail":
                exit_code = 2
                hard_failure = True
            elif item.id == "mcp_schema" and item.status == "fail":
                exit_code = 2
                hard_failure = True
            elif item.id == "log_dir" and item.status == "fail":
                exit_code = 4
        if not hard_failure and exit_code != 4:
            exit_code = 0 if health.status == "ready" else 1

        repair_report: RepairReport | None = None
        if repair and qdrant_reachable and not hard_failure:
            doctor = DoctorService(
                config=config,
                repo=resolved_repo,
                clock=clock,
                logger=logger,
            )
            try:
                repair_report = await doctor.run(
                    dry_run=dry_run,
                    max_docs=max_docs,
                    max_chunks=max_chunks,
                    deadline_ms=config.request.total_timeout_ms,
                )
            except CompatibilityError:
                return DoctorOutcome(
                    mode="online",
                    report=report,
                    health=health,
                    repair=None,
                    exit_code=4 if log_dir_failed else 2,
                )
            except McpawError:
                return DoctorOutcome(
                    mode="online",
                    report=report,
                    health=health,
                    repair=None,
                    exit_code=4,
                )
            if dry_run:
                exit_code = 0
            elif repair_report.status in {"ok", "repaired"}:
                exit_code = 0
            elif repair_report.status == "partial":
                exit_code = 1
            else:
                exit_code = 3
        if log_dir_failed:
            exit_code = 4
        return DoctorOutcome(
            mode="online",
            report=report,
            health=health,
            repair=repair_report,
            exit_code=exit_code,
        )
    finally:
        await resolved_repo.close()
        for provider in (resolved_providers.embedding, resolved_providers.rerank):
            if provider is None:
                continue
            close = getattr(provider, "aclose", None)
            if close is not None:
                await close()


__all__ = [
    "Application",
    "DoctorOutcome",
    "StartupResult",
    "build_application",
    "run_application",
    "run_doctor",
    "run_offline_doctor",
]
