"""Startup self-check, health report, and the offline doctor.

The checks are read-only: ``ensure_collection`` is always called with
``auto_create=False`` and the platform never writes a manifest. Online checks
receive structural ports; the app wires the concrete storage/channel adapters.
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.metadata
import logging
import os
import stat
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from mcppaw_qdrant.config.models import AppConfig, default_log_path
from mcppaw_qdrant.domain.constants import (
    PAYLOAD_INDEX_VERSION,
    SCHEMA_VERSION,
)
from mcppaw_qdrant.domain.dto import RepairReport
from mcppaw_qdrant.domain.enums import CollectionState
from mcppaw_qdrant.domain.fingerprints import JSONValue, sha256_hex
from mcppaw_qdrant.domain.models import ChannelProbe, DataSpaceIdentity, QdrantProbe
from mcppaw_qdrant.runtime.clock import Clock
from mcppaw_qdrant.runtime.errors import ErrorCode, McpawError

CheckStatus = Literal["pass", "warn", "fail", "skipped"]
ReportStatus = Literal["pass", "warn", "fail"]
HealthStatus = Literal["ready", "degraded", "write_blocked"]

_FROZEN = ConfigDict(frozen=True, extra="forbid")

_ALLOWED_REASONS = frozenset(
    {
        "QDRANT_UNAVAILABLE",
        "QDRANT_TIMEOUT",
        "QDRANT_AUTH_FAILED",
        "QDRANT_TLS_ERROR",
        "COLLECTION_INCOMPATIBLE",
        "MANIFEST_MISSING",
        "SCHEMA_MISMATCH",
        "DIMENSION_MISMATCH",
        "MODEL_MISMATCH",
        "PAYLOAD_INDEX_MISMATCH",
        "CHUNKER_MISMATCH",
        "EMBEDDING_UNAVAILABLE",
        "RERANK_UNAVAILABLE",
        "RECOVERY_INCOMPLETE",
        "CONFIG_PERMISSION_WARN",
    }
)

_CHECK_IDS: tuple[str, ...] = (
    "config",
    "qdrant",
    "collection",
    "manifest",
    "payload_index",
    "channels_config",
    "channel_probe",
    "recovery",
)


class SelfCheckRepository(Protocol):
    async def probe(self) -> QdrantProbe: ...

    async def ensure_collection(
        self,
        identity: DataSpaceIdentity,
        auto_create: bool,
        *,
        expected_manifest: object | None = None,
    ) -> CollectionState: ...

    async def read_manifest(self) -> object | None: ...


class SelfCheckChannels(Protocol):
    async def probe(self, *, role: str, timeout_ms: int) -> ChannelProbe: ...


class RecoveryStatus(Protocol):
    incomplete: bool
    duration_ms: int
    scanned: int
    deleted_deleting: int
    failed_cleaned: int
    visibility_fixed: int


class RepairRunner(Protocol):
    async def run(
        self,
        *,
        dry_run: bool,
        max_docs: int,
        max_chunks: int,
        deadline_ms: int,
    ) -> RepairReport: ...


class SelfCheckItem(BaseModel):
    model_config = _FROZEN

    id: str
    status: CheckStatus
    duration_ms: int
    code: str | None = None
    message: str
    details: dict[str, JSONValue] = Field(default_factory=dict)


class ChannelProbeResult(BaseModel):
    """Per-role channel probe result; internal diagnostic, not serialized."""

    model_config = _FROZEN

    role: Literal["embedding", "rerank"]
    configured: bool
    reachable: bool | None
    checked_at: datetime | None


class SelfCheckReport(BaseModel):
    model_config = _FROZEN

    status: ReportStatus
    started_at: datetime
    finished_at: datetime
    checks: tuple[SelfCheckItem, ...]
    version: str
    schema_version: int
    payload_index_version: int
    instance_id: str
    collection: str
    data_space_id: str | None
    channel_results: tuple[ChannelProbeResult, ...] = Field(
        default=(),
        exclude=True,
    )


class QdrantHealth(BaseModel):
    model_config = _FROZEN

    reachable: bool
    collection_compatible: bool | None
    endpoint_id: str
    checked_at: datetime | None


class ChannelHealth(BaseModel):
    model_config = _FROZEN

    configured: bool
    reachable: bool | None
    checked_at: datetime | None


class HealthReport(BaseModel):
    model_config = _FROZEN

    status: HealthStatus
    qdrant: QdrantHealth
    embedding: ChannelHealth
    rerank: ChannelHealth
    writes_enabled: bool
    reasons: tuple[str, ...]
    version: str
    schema_version: int
    payload_index_version: int
    instance_id: str
    collection: str
    data_space_id: str | None


def _items_by_id(report: SelfCheckReport) -> dict[str, SelfCheckItem]:
    return {item.id: item for item in report.checks}


class SelfCheck:
    """Run the read-only startup self-check against injected ports."""

    def __init__(
        self,
        *,
        config: AppConfig,
        identity: DataSpaceIdentity,
        repo: SelfCheckRepository,
        providers: SelfCheckChannels | None,
        clock: Clock,
        logger: logging.Logger,
    ) -> None:
        self._config = config
        self._identity = identity
        self._repo = repo
        self._providers = providers
        self._clock = clock
        self._logger = logger

    def _item(
        self,
        check_id: str,
        status: CheckStatus,
        started: datetime,
        message: str,
        *,
        code: str | None = None,
        details: dict[str, JSONValue] | None = None,
    ) -> SelfCheckItem:
        duration = max(
            0,
            int((self._clock.now_utc() - started).total_seconds() * 1000),
        )
        return SelfCheckItem(
            id=check_id,
            status=status,
            duration_ms=duration,
            code=code,
            message=message,
            details=details or {},
        )

    async def run(
        self,
        *,
        online: bool = True,
        recovery: RecoveryStatus | None = None,
        check_timeout_ms: int | None = None,
    ) -> SelfCheckReport:
        started_at = self._clock.now_utc()
        checks: list[SelfCheckItem] = []
        timeout_ms = (
            self._config.timeouts.startup_check_ms
            if check_timeout_ms is None
            else check_timeout_ms
        )
        budget = timeout_ms / 1000
        checks.append(self._item("config", "pass", started_at, "配置已加载"))

        state: CollectionState | None = None
        channel_results: tuple[ChannelProbeResult, ...] = ()
        if online:
            checks.append(await self._check_qdrant(budget, started_at))
            collection_item, state = await self._check_collection(budget, started_at)
            checks.append(collection_item)
            checks.append(await self._check_manifest(budget, started_at, state))
            checks.append(self._check_payload_index(state, started_at))
            checks.append(self._check_channels_config(started_at))
            channel_item, channel_results = await self._check_channel_probe(
                budget,
                started_at,
            )
            checks.append(channel_item)
        else:
            for check_id in ("qdrant", "collection", "manifest", "payload_index"):
                checks.append(
                    self._item(check_id, "skipped", started_at, "离线模式跳过")
                )
            checks.append(self._check_channels_config(started_at))
            checks.append(
                self._item("channel_probe", "skipped", started_at, "离线模式跳过")
            )
        checks.append(self._check_recovery(recovery, started_at))

        statuses = {item.status for item in checks}
        if "fail" in statuses:
            status: ReportStatus = "fail"
        elif "warn" in statuses:
            status = "warn"
        else:
            status = "pass"
        return SelfCheckReport(
            status=status,
            started_at=started_at,
            finished_at=self._clock.now_utc(),
            checks=tuple(checks),
            version=self._config.program_version,
            schema_version=SCHEMA_VERSION,
            payload_index_version=PAYLOAD_INDEX_VERSION,
            instance_id=self._config.instance_id,
            collection=self._identity.collection,
            data_space_id=self._identity.data_space_id,
            channel_results=channel_results,
        )

    async def _check_qdrant(self, budget: float, started: datetime) -> SelfCheckItem:
        try:
            async with asyncio.timeout(budget):
                probe = await self._repo.probe()
        except TimeoutError:
            return self._item(
                "qdrant",
                "fail",
                started,
                "Qdrant 探测超时",
                code=ErrorCode.REQUEST_TIMEOUT.value,
                details={"stage": "qdrant", "timeout_ms": int(budget * 1000)},
            )
        except McpawError as exc:
            return self._item(
                "qdrant",
                "fail",
                started,
                exc.message,
                code=exc.code.value,
                details=dict(exc.details),
            )
        except Exception:
            return self._item(
                "qdrant",
                "fail",
                started,
                "Qdrant 探测失败",
                code=ErrorCode.INTERNAL_ERROR.value,
                details={"check": "qdrant"},
            )
        if not probe.reachable:
            return self._item(
                "qdrant",
                "fail",
                started,
                "Qdrant 不可达",
                code=probe.error_code or ErrorCode.QDRANT_UNAVAILABLE.value,
            )
        return self._item("qdrant", "pass", started, "Qdrant 可达")

    async def _check_collection(
        self,
        budget: float,
        started: datetime,
    ) -> tuple[SelfCheckItem, CollectionState | None]:
        try:
            async with asyncio.timeout(budget):
                state = await self._repo.ensure_collection(
                    self._identity,
                    auto_create=False,
                    expected_manifest=None,
                )
        except TimeoutError:
            return (
                self._item(
                    "collection",
                    "fail",
                    started,
                    "collection 检查超时",
                    code=ErrorCode.REQUEST_TIMEOUT.value,
                    details={"stage": "collection"},
                ),
                None,
            )
        except McpawError as exc:
            return (
                self._item(
                    "collection",
                    "fail",
                    started,
                    exc.message,
                    code=exc.code.value,
                    details=dict(exc.details),
                ),
                None,
            )
        except Exception:
            return (
                self._item(
                    "collection",
                    "fail",
                    started,
                    "collection 检查失败",
                    code=ErrorCode.INTERNAL_ERROR.value,
                    details={"check": "collection"},
                ),
                None,
            )
        if state in (
            CollectionState.READ_ONLY_INDEX_MISMATCH,
            CollectionState.READ_ONLY_CHUNKER_MISMATCH,
        ):
            code = (
                ErrorCode.SCHEMA_MISMATCH.value
                if state is CollectionState.READ_ONLY_INDEX_MISMATCH
                else ErrorCode.CHUNKER_MISMATCH.value
            )
            return (
                self._item(
                    "collection",
                    "warn",
                    started,
                    "collection 只读（版本不匹配）",
                    code=code,
                ),
                state,
            )
        if state is CollectionState.PENDING_CREATE:
            return (
                self._item(
                    "collection",
                    "warn",
                    started,
                    "collection 待创建（PENDING_CREATE）",
                    code=ErrorCode.MANIFEST_MISSING.value,
                ),
                state,
            )
        return (
            self._item("collection", "pass", started, "collection 可用"),
            state,
        )

    async def _check_manifest(
        self,
        budget: float,
        started: datetime,
        state: CollectionState | None,
    ) -> SelfCheckItem:
        if state is None or state is CollectionState.PENDING_CREATE:
            return self._item(
                "manifest",
                "skipped",
                started,
                "collection 为空或未确定，跳过 manifest",
            )
        try:
            async with asyncio.timeout(budget):
                manifest = await self._repo.read_manifest()
        except TimeoutError:
            return self._item(
                "manifest",
                "fail",
                started,
                "manifest 读取超时",
                code=ErrorCode.REQUEST_TIMEOUT.value,
                details={"stage": "manifest"},
            )
        except McpawError as exc:
            return self._item(
                "manifest",
                "fail",
                started,
                exc.message,
                code=exc.code.value,
                details=dict(exc.details),
            )
        except Exception:
            return self._item(
                "manifest",
                "fail",
                started,
                "manifest 读取失败",
                code=ErrorCode.INTERNAL_ERROR.value,
                details={"check": "manifest"},
            )
        if manifest is None:
            return self._item(
                "manifest",
                "fail",
                started,
                "collection 缺少 manifest",
                code=ErrorCode.MANIFEST_MISSING.value,
            )
        return self._item("manifest", "pass", started, "manifest 可读")

    def _check_payload_index(
        self,
        state: CollectionState | None,
        started: datetime,
    ) -> SelfCheckItem:
        if state is CollectionState.READ_ONLY_INDEX_MISMATCH:
            return self._item(
                "payload_index",
                "warn",
                started,
                "payload 索引版本不匹配，写入被阻塞",
                code="PAYLOAD_INDEX_MISMATCH",
            )
        return self._item("payload_index", "pass", started, "payload 索引可用")

    def _check_channels_config(self, started: datetime) -> SelfCheckItem:
        if self._providers is None:
            return self._item(
                "channels_config",
                "skipped",
                started,
                "未装配渠道",
            )
        return self._item("channels_config", "pass", started, "渠道配置一致")

    async def _check_channel_probe(
        self,
        budget: float,
        started: datetime,
    ) -> tuple[SelfCheckItem, tuple[ChannelProbeResult, ...]]:
        if self._providers is None:
            return (
                self._item(
                    "channel_probe",
                    "skipped",
                    started,
                    "未装配渠道",
                ),
                (),
            )
        providers = self._providers
        timeout_ms = int(budget * 1000)
        embedding_configured = bool(self._config.embedding.channel)
        rerank_configured = bool(self._config.rerank.channel)
        results: list[ChannelProbeResult] = []
        codes: list[str] = []

        async def probe_role(role: Literal["embedding", "rerank"], configured: bool) -> None:
            if not configured:
                results.append(
                    ChannelProbeResult(
                        role=role,
                        configured=False,
                        reachable=None,
                        checked_at=None,
                    )
                )
                return
            probe = await providers.probe(
                role=role,
                timeout_ms=timeout_ms,
            )
            results.append(
                ChannelProbeResult(
                    role=role,
                    configured=True,
                    reachable=probe.reachable,
                    checked_at=probe.checked_at,
                )
            )
            if probe.reachable is False:
                fallback = (
                    ErrorCode.EMBEDDING_UNAVAILABLE.value
                    if role == "embedding"
                    else ErrorCode.RERANK_UNAVAILABLE.value
                )
                codes.append(probe.error_code or fallback)

        try:
            async with asyncio.timeout(budget):
                await probe_role("embedding", embedding_configured)
                await probe_role("rerank", rerank_configured)
        except TimeoutError:
            return (
                self._item(
                    "channel_probe",
                    "warn",
                    started,
                    "渠道探测超时，按降级处理",
                    code=ErrorCode.REQUEST_TIMEOUT.value,
                    details={"stage": "channel_probe", "timeout_ms": timeout_ms},
                ),
                tuple(results),
            )
        except McpawError as exc:
            return (
                self._item(
                    "channel_probe",
                    "warn",
                    started,
                    exc.message,
                    code=exc.code.value,
                    details=dict(exc.details),
                ),
                tuple(results),
            )
        except Exception:
            return (
                self._item(
                    "channel_probe",
                    "warn",
                    started,
                    "渠道探测失败，按降级处理",
                    code=ErrorCode.INTERNAL_ERROR.value,
                    details={"check": "channel_probe"},
                ),
                tuple(results),
            )
        if not embedding_configured and not rerank_configured:
            return (
                self._item("channel_probe", "skipped", started, "未配置渠道"),
                tuple(results),
            )
        if codes:
            return (
                self._item(
                    "channel_probe",
                    "warn",
                    started,
                    "渠道不可达，按降级处理",
                    code=codes[0],
                ),
                tuple(results),
            )
        return (
            self._item("channel_probe", "pass", started, "渠道探测通过"),
            tuple(results),
        )

    def _check_recovery(
        self,
        recovery: RecoveryStatus | None,
        started: datetime,
    ) -> SelfCheckItem:
        if recovery is None:
            return self._item("recovery", "skipped", started, "未执行恢复")
        if recovery.incomplete:
            return self._item(
                "recovery",
                "warn",
                started,
                "启动恢复未完成",
                code="RECOVERY_INCOMPLETE",
            )
        return self._item("recovery", "pass", started, "启动恢复完成")


def build_health_report(
    *,
    config: AppConfig,
    identity: DataSpaceIdentity,
    report: SelfCheckReport,
    recovery: RecoveryStatus | None = None,
) -> HealthReport:
    """Derive the health report from a self-check report."""

    items = _items_by_id(report)
    qdrant_item = items.get("qdrant")
    collection_item = items.get("collection")
    manifest_item = items.get("manifest")
    payload_item = items.get("payload_index")

    qdrant_reachable = qdrant_item is not None and qdrant_item.status == "pass"
    collection_compatible: bool | None
    if collection_item is None or collection_item.status == "skipped":
        collection_compatible = None
    elif collection_item.status in {"fail", "warn"}:
        collection_compatible = False
    else:
        collection_compatible = True
    write_blocked = (
        collection_item is not None
        and collection_item.status in {"warn", "fail"}
    ) or (
        payload_item is not None and payload_item.status == "warn"
    ) or (
        manifest_item is not None and manifest_item.status == "fail"
    )

    results = {result.role: result for result in report.channel_results}
    embedding_result = results.get("embedding")
    rerank_result = results.get("rerank")
    embedding_configured = bool(config.embedding.channel)
    rerank_configured = bool(config.rerank.channel)
    embedding_reachable = (
        embedding_result.reachable
        if embedding_result is not None and embedding_result.configured
        else None
    )
    embedding_checked_at = (
        embedding_result.checked_at
        if embedding_result is not None and embedding_result.configured
        else None
    )
    rerank_reachable = (
        rerank_result.reachable
        if rerank_result is not None and rerank_result.configured
        else None
    )
    rerank_checked_at = (
        rerank_result.checked_at
        if rerank_result is not None and rerank_result.configured
        else None
    )
    recovery_incomplete = recovery is not None and recovery.incomplete

    writes_enabled = (
        qdrant_reachable
        and collection_compatible is True
        and embedding_configured
        and not write_blocked
    )

    degraded = (
        not qdrant_reachable
        or recovery_incomplete
        or (embedding_configured and embedding_reachable is False)
        or (rerank_configured and rerank_reachable is False)
    )
    if degraded:
        status: HealthStatus = "degraded"
    elif write_blocked or not writes_enabled:
        status = "write_blocked"
    else:
        status = "ready"

    reasons: list[str] = []
    for item in report.checks:
        if item.code in _ALLOWED_REASONS and item.code not in reasons:
            reasons.append(str(item.code))
    if recovery_incomplete and "RECOVERY_INCOMPLETE" not in reasons:
        reasons.append("RECOVERY_INCOMPLETE")
    if not embedding_configured and "EMBEDDING_UNAVAILABLE" not in reasons:
        reasons.append("EMBEDDING_UNAVAILABLE")

    qdrant_checked_at = (
        report.finished_at
        if qdrant_item is not None and qdrant_item.status != "skipped"
        else None
    )
    return HealthReport(
        status=status,
        qdrant=QdrantHealth(
            reachable=qdrant_reachable,
            collection_compatible=collection_compatible,
            endpoint_id=sha256_hex(config.qdrant.url.encode("utf-8"))[:8],
            checked_at=qdrant_checked_at,
        ),
        embedding=ChannelHealth(
            configured=embedding_configured,
            reachable=embedding_reachable,
            checked_at=embedding_checked_at,
        ),
        rerank=ChannelHealth(
            configured=rerank_configured,
            reachable=rerank_reachable,
            checked_at=rerank_checked_at,
        ),
        writes_enabled=writes_enabled,
        reasons=tuple(reasons),
        version=config.program_version,
        schema_version=SCHEMA_VERSION,
        payload_index_version=PAYLOAD_INDEX_VERSION,
        instance_id=config.instance_id,
        collection=identity.collection,
        data_space_id=identity.data_space_id,
    )


_DEPENDENCIES: tuple[tuple[str, str], ...] = (
    ("mcp", "mcp"),
    ("qdrant_client", "qdrant-client"),
    ("httpx", "httpx"),
    ("uvicorn", "uvicorn"),
    ("platformdirs", "platformdirs"),
    ("pydantic", "pydantic"),
)


def _doctor_item(
    check_id: str,
    status: CheckStatus,
    started: datetime,
    clock: Clock,
    message: str,
    *,
    code: str | None = None,
    details: dict[str, JSONValue] | None = None,
) -> SelfCheckItem:
    duration = max(
        0,
        int((clock.now_utc() - started).total_seconds() * 1000),
    )
    return SelfCheckItem(
        id=check_id,
        status=status,
        duration_ms=duration,
        code=code,
        message=message,
        details=details or {},
    )


def _doctor_log_dir(
    config: AppConfig,
    started: datetime,
    clock: Clock,
) -> SelfCheckItem:
    log_path = config.log.file
    if log_path is None:
        log_path = default_log_path()
    else:
        log_path = log_path.expanduser()
        if not log_path.is_absolute():
            log_path = Path.cwd() / log_path
    parent = log_path.parent
    probe = parent / f".{log_path.name}.probe"
    parent_existed = parent.exists()
    permission_warn = False
    try:
        parent.mkdir(parents=True, exist_ok=True)
        if os.name == "posix":
            mode = stat.S_IMODE(parent.stat().st_mode)
            if not parent_existed or parent == default_log_path().parent:
                if mode & 0o077:
                    os.chmod(parent, 0o700)
            elif mode & 0o077:
                permission_warn = True
        probe.unlink(missing_ok=True)
        descriptor = os.open(
            probe,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(b"probe")
        probe.unlink(missing_ok=True)
    except OSError:
        try:
            probe.unlink(missing_ok=True)
        except OSError:
            pass
        return _doctor_item(
            "log_dir",
            "fail",
            started,
            clock,
            "日志目录不可写",
            code="LOG_INIT_FAILED",
        )
    if permission_warn:
        return _doctor_item(
            "log_dir",
            "warn",
            started,
            clock,
            "日志目录权限过宽（建议 0700）",
            code="CONFIG_PERMISSION_WARN",
        )
    return _doctor_item(
        "log_dir",
        "pass",
        started,
        clock,
        "日志目录可写",
    )


def _doctor_dependencies(started: datetime, clock: Clock) -> SelfCheckItem:
    missing: list[str] = []
    for module_name, distribution in _DEPENDENCIES:
        try:
            importlib.import_module(module_name)
            importlib.metadata.version(distribution)
        except Exception:
            missing.append(distribution)
    if missing:
        return _doctor_item(
            "dependencies",
            "fail",
            started,
            clock,
            f"依赖导入失败：{'、'.join(missing)}",
            code=ErrorCode.INTERNAL_ERROR.value,
        )
    return _doctor_item(
        "dependencies",
        "pass",
        started,
        clock,
        "依赖导入正常",
    )


def _doctor_permissions(
    config: AppConfig,
    started: datetime,
    clock: Clock,
) -> SelfCheckItem:
    if os.name != "posix":
        return _doctor_item(
            "permissions",
            "skipped",
            started,
            clock,
            "Windows 使用 ACL，跳过 mode 检查",
        )
    widened: list[str] = []
    for label, path in (
        ("config", config.config_path),
        ("config_dir", config.config_path.parent),
    ):
        try:
            mode = stat.S_IMODE(path.stat().st_mode)
        except OSError:
            continue
        if mode & 0o077:
            widened.append(f"{label}:{mode:04o}")
    if widened:
        return _doctor_item(
            "permissions",
            "warn",
            started,
            clock,
            "配置路径权限过宽（建议 0600/0700）",
            code="CONFIG_PERMISSION_WARN",
        )
    return _doctor_item(
        "permissions",
        "pass",
        started,
        clock,
        "配置路径权限正常",
    )


def _doctor_version(
    config: AppConfig,
    started: datetime,
    clock: Clock,
) -> SelfCheckItem:
    return _doctor_item(
        "version",
        "pass",
        started,
        clock,
        f"版本可读：{config.program_version}",
    )


def run_doctor_offline(
    *,
    config: AppConfig,
    collection: str,
    data_space_id: str | None,
    clock: Clock,
) -> SelfCheckReport:
    """Run the offline doctor checks (zero network)."""

    started_at = clock.now_utc()
    checks = [
        _doctor_item("config", "pass", started_at, clock, "配置已加载"),
        _doctor_log_dir(config, started_at, clock),
        _doctor_dependencies(started_at, clock),
        _doctor_permissions(config, started_at, clock),
        _doctor_version(config, started_at, clock),
    ]
    statuses = {item.status for item in checks}
    if "fail" in statuses:
        status: ReportStatus = "fail"
    elif "warn" in statuses:
        status = "warn"
    else:
        status = "pass"
    return SelfCheckReport(
        status=status,
        started_at=started_at,
        finished_at=clock.now_utc(),
        checks=tuple(checks),
        version=config.program_version,
        schema_version=SCHEMA_VERSION,
        payload_index_version=PAYLOAD_INDEX_VERSION,
        instance_id=config.instance_id,
        collection=collection,
        data_space_id=data_space_id,
    )


def check_ids() -> Sequence[str]:
    """Return the startup check ids in their frozen order (diagnostics/tests)."""

    return _CHECK_IDS
