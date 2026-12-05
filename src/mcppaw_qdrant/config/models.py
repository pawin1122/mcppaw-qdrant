"""Configuration models, enums, field validation, and cross-field rules.

Field names, defaults, ranges, and nullability follow the configuration
contract exactly (109 non-channel keys + 14 ``channels[]`` fields).
Cross-field rules are collected in one place so a
single load reports every determinable problem. It uses pydantic, platformdirs,
the standard library, and ``domain``; it never imports ``runtime`` or reads
TOML or the network.
"""

from __future__ import annotations

import os
import re
from enum import StrEnum
from pathlib import Path
from typing import Final, Self
from urllib.parse import urlsplit

import platformdirs
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)

from mcppaw_qdrant.domain.constants import TEXT_NORMALIZATION_ID
from mcppaw_qdrant.domain.enums import ChunkStrategy, DistanceMetric
from mcppaw_qdrant.domain.ids import canonical_uuid
from mcppaw_qdrant.domain.text import nfc_trim

# Effective-value defaults shared with ``config/defaults.py`` (single source).
DEFAULT_RETRIEVAL_CANDIDATE_LIMIT: Final[int] = 30
DEFAULT_RERANK_CANDIDATE_LIMIT: Final[int] = 20
DEFAULT_RETRIEVAL_TOP_K: Final[int] = 8
DEFAULT_MAX_QUERY_CHARS: Final[int] = 4000
DEFAULT_FIND_LIMIT: Final[int] = 20
DEFAULT_LIST_LIMIT: Final[int] = 20
DEFAULT_SCAN_LIMIT: Final[int] = 10_000
DEFAULT_LIST_TIE_BUFFER: Final[int] = 256
DEFAULT_UPLOAD_TIMEOUT_MS: Final[int] = 600_000

DEFAULT_APP_NAME: Final[str] = "mcppaw-qdrant"
DEFAULT_CONFIG_FILENAME: Final[str] = "config.toml"
DEFAULT_LOG_FILENAME: Final[str] = "mcppaw-qdrant.log"


def default_config_path() -> Path:
    """Return ``<platform user config dir>/mcppaw-qdrant/config.toml``."""

    return Path(platformdirs.user_config_dir(DEFAULT_APP_NAME)) / DEFAULT_CONFIG_FILENAME


def default_log_path() -> Path:
    """Return ``<platform user log dir>/mcppaw-qdrant/mcppaw-qdrant.log``."""

    return Path(platformdirs.user_log_dir(DEFAULT_APP_NAME)) / DEFAULT_LOG_FILENAME

_COLLECTION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,254}$")
_CHANNEL_NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$"
_ORIGIN_PATTERN = re.compile(r"^http://(127\.0\.0\.1|localhost):([0-9]{1,5})$")
_FORBIDDEN_BASE_URL_SUFFIXES = ("/v1", "/v1/embeddings", "/v1/rerank")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR"})
_ENCODING_FORMATS = frozenset({"float", "base64"})


class TransportMode(StrEnum):
    STDIO = "stdio"
    HTTP = "http"


class ChannelProtocol(StrEnum):
    OPENAI_EMBEDDINGS = "openai_embeddings"
    COHERE_JINA_RERANK = "cohere_jina_rerank"


class Capability(StrEnum):
    EMBEDDING = "embedding"
    RERANK = "rerank"


class RerankFailurePolicy(StrEnum):
    DEGRADE = "degrade"
    ERROR = "error"


class FindBackend(StrEnum):
    SCROLL = "scroll"
    SUBSTRING = "substring"


class LogDestination(StrEnum):
    STDERR = "stderr"
    FILE = "file"
    STDOUT = "stdout"


class ConfigSource(StrEnum):
    CLI = "cli"
    ENV = "env"
    TOML = "toml"
    DEFAULT = "default"


class _ConfigModel(BaseModel):
    """Frozen, strict base for every configuration model."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)


class ConfigSourceEntry(_ConfigModel):
    key: str
    source: ConfigSource


def _issue(key: str, reason: str, expected: str) -> str:
    """Format one layer-A problem line parsed by ``config.loader``."""

    return f"{key}：{reason}；期望：{expected}"


def _empty_secret_to_none(value: object) -> object:
    if value is None or value == "":
        return None
    if isinstance(value, SecretStr) and value.get_secret_value() == "":
        return None
    return value


def _empty_path_to_none(value: object) -> object:
    if value is None or value == "":
        return None
    return value


class InstanceConfig(_ConfigModel):
    id: str = ""

    @field_validator("id", mode="before")
    @classmethod
    def _normalize_instance_id(cls, value: object) -> object:
        if value == "":
            return ""
        if not isinstance(value, str):
            raise ValueError("instance.id 必须是 UUID 字符串或空串")
        try:
            return canonical_uuid(value)
        except ValueError as exc:
            raise ValueError("instance.id 必须是合法 UUID 或空串") from exc


class KnowledgeBaseConfig(_ConfigModel):
    name: str

    @field_validator("name", mode="before")
    @classmethod
    def _normalize_name(cls, value: object) -> object:
        if not isinstance(value, str):
            raise ValueError("knowledge_base.name 必须是字符串")
        normalized = nfc_trim(value)
        if not normalized:
            raise ValueError("knowledge_base.name 不能为空")
        if len(normalized) > 128:
            raise ValueError("knowledge_base.name 不能超过 128 码点")
        return normalized


class QdrantConfig(_ConfigModel):
    url: str
    api_key: SecretStr | None = None
    collection: str = ""
    vector_name: str = "dense"
    distance: DistanceMetric = DistanceMetric.COSINE
    schema_version: int = 1
    timeout_ms: int = Field(default=5000, ge=1000, le=120_000)
    batch_size: int = Field(default=64, ge=1, le=256)
    max_request_bytes: int = Field(default=29_360_128, ge=1_048_576, le=29_360_128)
    prefer_grpc: bool = False
    tls_verify: bool = True
    tls_ca_file: Path | None = None
    auto_create: bool = True

    @field_validator("url")
    @classmethod
    def _normalize_url(cls, value: str) -> str:
        # Imported lazily: dataspace imports AppConfig under TYPE_CHECKING.
        from mcppaw_qdrant.config.dataspace import normalize_qdrant_url

        try:
            return normalize_qdrant_url(value)
        except ValueError as exc:
            raise ValueError("qdrant.url 不是合法的 http/https 地址") from exc

    @field_validator("api_key", mode="before")
    @classmethod
    def _normalize_api_key(cls, value: object) -> object:
        return _empty_secret_to_none(value)

    @field_validator("collection")
    @classmethod
    def _validate_collection(cls, value: str) -> str:
        if value and _COLLECTION_PATTERN.fullmatch(value) is None:
            raise ValueError(
                "qdrant.collection 必须匹配 ^[A-Za-z0-9][A-Za-z0-9_-]{0,254}$"
            )
        return value

    @field_validator("vector_name")
    @classmethod
    def _validate_vector_name(cls, value: str) -> str:
        if value != "dense":
            raise ValueError('qdrant.vector_name 只允许 "dense"')
        return value

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: int) -> int:
        if value != 1:
            raise ValueError("qdrant.schema_version 只允许 1")
        return value

    @field_validator("prefer_grpc")
    @classmethod
    def _validate_prefer_grpc(cls, value: bool) -> bool:
        if value:
            raise ValueError("qdrant.prefer_grpc 必须为 false")
        return value

    @field_validator("tls_ca_file", mode="before")
    @classmethod
    def _normalize_tls_ca_file(cls, value: object) -> object:
        return _empty_path_to_none(value)


class TransportConfig(_ConfigModel):
    mode: TransportMode = TransportMode.STDIO


class HttpConfig(_ConfigModel):
    host: str = "127.0.0.1"
    port: int = Field(default=8787, ge=1, le=65_535)
    path: str = "/mcp"
    allowed_origins: tuple[str, ...] = ()
    max_body_bytes: int = Field(default=25_165_824, ge=1_048_576, le=25_165_824)
    shutdown_grace_ms: int = Field(default=10_000, ge=1000, le=60_000)

    @field_validator("host", mode="before")
    @classmethod
    def _normalize_host(cls, value: object) -> object:
        if not isinstance(value, str):
            raise ValueError("http.host 必须是字符串")
        if value == "localhost":
            return "127.0.0.1"
        if value in {"127.0.0.1", "::1"}:
            return value
        raise ValueError("http.host 仅允许 127.0.0.1、::1 或 localhost")

    @field_validator("path")
    @classmethod
    def _validate_path(cls, value: str) -> str:
        if not value.startswith("/"):
            raise ValueError("http.path 必须以 / 开头")
        if "//" in value or "?" in value or "#" in value:
            raise ValueError("http.path 不能包含 //、query 或 fragment")
        return value

    @field_validator("allowed_origins")
    @classmethod
    def _validate_allowed_origins(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for origin in value:
            match = _ORIGIN_PATTERN.fullmatch(origin)
            if match is None:
                raise ValueError(
                    "http.allowed_origins 每项必须是 http://127.0.0.1:<port> "
                    "或 http://localhost:<port>"
                )
            if not 1 <= int(match.group(2)) <= 65_535:
                raise ValueError("http.allowed_origins 端口必须在 1..65535")
        return value


class ChannelConfig(_ConfigModel):
    name: str = Field(pattern=_CHANNEL_NAME_PATTERN)
    base_url: str
    api_key: SecretStr | None = None
    protocol: ChannelProtocol
    capabilities: frozenset[Capability]
    embedding_model: str = ""
    embedding_dim: int = Field(default=0, ge=0, le=65_536)
    encoding_format: str = ""
    batch_size: int = Field(default=0, ge=0, le=64)
    rerank_model: str = ""
    top_n: int = Field(default=0, ge=0, le=100)
    return_documents: bool | None = None
    timeout_ms: int | None = Field(default=None, ge=1000, le=600_000)
    enabled: bool = True

    @field_validator("base_url")
    @classmethod
    def _normalize_base_url(cls, value: str) -> str:
        candidate = value.rstrip("/")
        try:
            parsed = urlsplit(candidate)
            port = parsed.port
        except ValueError as exc:
            raise ValueError("channels[].base_url 不是合法 URL") from exc
        if parsed.scheme.lower() not in {"http", "https"}:
            raise ValueError("channels[].base_url 仅允许 http/https")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("channels[].base_url 不允许 userinfo")
        if parsed.query or parsed.fragment:
            raise ValueError("channels[].base_url 不允许 query 或 fragment")
        if not parsed.hostname:
            raise ValueError("channels[].base_url 必须包含 host")
        if port is not None and not 1 <= port <= 65_535:
            raise ValueError("channels[].base_url 端口必须在 1..65535")
        if candidate.endswith(_FORBIDDEN_BASE_URL_SUFFIXES):
            raise ValueError(
                "channels[].base_url 去尾 / 后不得以 /v1、/v1/embeddings、"
                "/v1/rerank 结尾"
            )
        return candidate

    @field_validator("api_key", mode="before")
    @classmethod
    def _normalize_api_key(cls, value: object) -> object:
        return _empty_secret_to_none(value)

    @field_validator("capabilities")
    @classmethod
    def _validate_capabilities(cls, value: frozenset[Capability]) -> frozenset[Capability]:
        if not value:
            raise ValueError("channels[].capabilities 不能为空")
        return value

    @field_validator("encoding_format")
    @classmethod
    def _validate_encoding_format(cls, value: str) -> str:
        if value and value not in _ENCODING_FORMATS:
            raise ValueError('channels[].encoding_format 只能是 ""、"float" 或 "base64"')
        return value


class EmbeddingConfig(_ConfigModel):
    channel: str
    fallback_channels: tuple[str, ...] = ()
    model: str
    dim: int = Field(default=0, ge=0, le=65_536)
    batch_size: int = Field(default=16, ge=1, le=64)
    query_timeout_ms: int = Field(default=5000, ge=500, le=60_000)
    batch_timeout_ms: int = Field(default=30_000, ge=1000, le=300_000)
    max_input: int = Field(default=32_768, ge=0, le=1_048_576)
    encoding_format: str = "float"
    max_length: int = Field(default=0, ge=0, le=1_048_576)
    truncation: bool = True
    normalize: bool = False
    query_prefix: str = Field(default="", max_length=512)
    document_prefix: str = Field(default="", max_length=512)
    revision: str = Field(default="", max_length=128)
    quantization: str = Field(default="", max_length=64)
    send_dimensions: bool = False
    probe_on_startup: bool = False
    probe_timeout_ms: int | None = Field(default=None, ge=500, le=60_000)

    @field_validator("encoding_format")
    @classmethod
    def _validate_encoding_format(cls, value: str) -> str:
        if value not in _ENCODING_FORMATS:
            raise ValueError('embedding.encoding_format 只能是 "float" 或 "base64"')
        return value


class RerankConfig(_ConfigModel):
    enabled: bool | None = None
    channel: str = ""
    fallback_channels: tuple[str, ...] = ()
    model: str = ""
    return_documents: bool = False
    max_length: int = Field(default=0, ge=0, le=1_048_576)
    timeout_ms: int = Field(default=8000, ge=500, le=60_000)
    failure_policy: RerankFailurePolicy = RerankFailurePolicy.DEGRADE
    candidate_limit: int | None = Field(default=None, ge=1, le=100)
    max_documents: int = Field(default=100, ge=1, le=100)
    probe_on_startup: bool = False


class UploadConfig(_ConfigModel):
    max_bytes: int | None = Field(default=None, ge=1, le=8_388_608)


class ChunkConfig(_ConfigModel):
    strategy: ChunkStrategy | None = None
    size: int | None = Field(default=None, ge=100, le=2000)
    overlap: int | None = Field(default=None, ge=0, le=400)
    min_size: int | None = Field(default=None, alias="min", ge=20, le=2000)
    max_size: int | None = Field(default=None, alias="max", ge=100, le=4000)
    separators: tuple[str, ...] | None = None

    @field_validator("separators")
    @classmethod
    def _validate_separators(
        cls, value: tuple[str, ...] | None
    ) -> tuple[str, ...] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("chunk.separators 不能为空")
        if len(value) > 16:
            raise ValueError("chunk.separators 最多 16 项")
        if any(not separator for separator in value):
            raise ValueError("chunk.separators 每项必须非空")
        if sum(len(separator) for separator in value) > 64:
            raise ValueError("chunk.separators 总长不能超过 64 码点")
        return value


class RetrievalConfig(_ConfigModel):
    candidate_limit: int | None = Field(default=None, ge=1, le=200)
    top_k: int | None = Field(default=None, ge=1, le=50)
    score_threshold: float | None = Field(default=None, ge=-1.0, le=1.0)
    max_query_chars: int | None = Field(default=None, ge=1, le=4000)
    find_limit: int | None = Field(default=None, ge=1, le=100)
    list_limit: int | None = Field(default=None, ge=1, le=100)
    scan_limit: int | None = Field(default=None, ge=100, le=100_000)
    list_tie_buffer: int | None = Field(default=None, ge=16, le=10_000)


class FindConfig(_ConfigModel):
    backend: FindBackend | None = None


class DedupConfig(_ConfigModel):
    enabled: bool = True


class ProcessingConfig(_ConfigModel):
    stale_timeout: int = Field(default=900_000, ge=60_000, le=86_400_000)
    heartbeat_interval_ms: int = Field(default=0, ge=0, le=43_200_000)


class ConsistencyConfig(_ConfigModel):
    window_ms: int = Field(default=0, ge=0, le=60_000)


class CompatConfig(_ConfigModel):
    recheck_interval_ms: int = Field(default=60_000, ge=1000, le=3_600_000)


class RecoveryConfig(_ConfigModel):
    batch_size: int | None = Field(default=None, ge=1, le=1000)
    failed_cleanup_after_ms: int | None = Field(default=None, ge=0, le=86_400_000)


class RequestConfig(_ConfigModel):
    timeout_ms: int = Field(default=60_000, ge=1000, le=600_000)
    upload_timeout_ms: int | None = Field(default=None, ge=1000, le=3_600_000)
    total_timeout_ms: int = Field(default=900_000, ge=1000, le=7_200_000)


def effective_upload_timeout_ms(cfg: RequestConfig) -> int:
    """Return the upload budget: explicit value, else ``min(600000, total)``.

    Single implementation (N-15); ``config/defaults.py`` re-exports this name.
    """

    if cfg.upload_timeout_ms is not None:
        return cfg.upload_timeout_ms
    return min(DEFAULT_UPLOAD_TIMEOUT_MS, cfg.total_timeout_ms)


class TimeoutsConfig(_ConfigModel):
    startup_check_ms: int = Field(default=5000, ge=100, le=60_000)
    doctor_check_ms: int = Field(default=5000, ge=100, le=60_000)
    recovery_ms: int = Field(default=60_000, ge=1000, le=600_000)


class RetryConfig(_ConfigModel):
    max_attempts: int = Field(default=3, ge=1, le=5)
    initial_backoff_ms: int = Field(default=250, ge=50, le=10_000)
    max_backoff_ms: int = Field(default=4000, ge=100, le=60_000)
    multiplier: float = Field(default=2.0, ge=1.0, le=5.0)
    jitter_ratio: float = Field(default=0.2, ge=0.0, le=0.5)
    retry_on_status: tuple[int, ...] = (429, 500, 502, 503, 504)
    respect_retry_after: bool = True

    @field_validator("retry_on_status")
    @classmethod
    def _validate_retry_on_status(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if any(not 400 <= status <= 599 for status in value):
            raise ValueError("retry.retry_on_status 每项必须在 400..599")
        return value

    @model_validator(mode="after")
    def _validate_backoff(self) -> Self:
        if self.max_backoff_ms < self.initial_backoff_ms:
            raise ValueError(
                _issue(
                    "retry.max_backoff_ms",
                    "最大退避小于初始退避",
                    "≥ retry.initial_backoff_ms",
                )
            )
        return self


class CircuitBreakerConfig(_ConfigModel):
    enabled: bool = True
    failure_threshold: int = Field(default=5, ge=1, le=100)
    open_duration_ms: int = Field(default=30_000, ge=1000, le=600_000)
    half_open_max_calls: int = Field(default=1, ge=1, le=10)
    success_threshold: int = Field(default=2, ge=1, le=10)


class ConcurrencyConfig(_ConfigModel):
    max_sessions: int = Field(default=16, ge=1, le=256)
    max_tool_calls: int = Field(default=8, ge=1, le=64)
    max_provider_calls: int = Field(default=8, ge=1, le=64)
    max_qdrant_calls: int = Field(default=8, ge=1, le=64)
    acquire_timeout_ms: int = Field(default=5000, ge=100, le=60_000)


class LogConfig(_ConfigModel):
    level: str = "INFO"
    destination: tuple[LogDestination, ...] = (
        LogDestination.STDERR,
        LogDestination.FILE,
    )
    file: Path | None = None
    max_bytes: int = Field(default=10_485_760, ge=1_048_576, le=1_073_741_824)
    backup_count: int = Field(default=5, ge=0, le=50)
    slow_ms: int = Field(default=1000, ge=0, le=600_000)

    @field_validator("level")
    @classmethod
    def _validate_level(cls, value: str) -> str:
        if value not in _LOG_LEVELS:
            raise ValueError("log.level 只能是 DEBUG、INFO、WARNING 或 ERROR")
        return value

    @field_validator("destination", mode="before")
    @classmethod
    def _split_destination(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return ()
            return tuple(part.strip() for part in stripped.split(","))
        return value

    @field_validator("destination")
    @classmethod
    def _validate_destination(
        cls, value: tuple[LogDestination, ...]
    ) -> tuple[LogDestination, ...]:
        if not value:
            raise ValueError("log.destination 不能为空")
        if len(set(value)) != len(value):
            raise ValueError("log.destination 不能重复")
        return value

    @field_validator("file", mode="before")
    @classmethod
    def _normalize_file(cls, value: object) -> object:
        return _empty_path_to_none(value)


class HealthConfig(_ConfigModel):
    enabled: bool = False
    interval_ms: int = Field(default=60_000, ge=1000, le=3_600_000)


class SecurityConfig(_ConfigModel):
    extra_redact_patterns: tuple[str, ...] = ()
    require_https_channels: bool = False
    max_error_detail_chars: int = Field(default=300, ge=0, le=4096)

    @field_validator("extra_redact_patterns")
    @classmethod
    def _validate_patterns(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(value) > 32:
            raise ValueError("security.extra_redact_patterns 最多 32 项")
        for pattern in value:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(
                    "security.extra_redact_patterns 包含无法编译的正则"
                ) from exc
        return value


def _embedding_channel_fingerprint(
    embedding: EmbeddingConfig, channel: ChannelConfig
) -> tuple[object, ...]:
    """Return the 10-field fingerprint tuple a channel would use."""

    return (
        channel.protocol.value,
        channel.embedding_model,
        embedding.revision,
        embedding.quantization,
        channel.embedding_dim if channel.embedding_dim != 0 else embedding.dim,
        embedding.normalize,
        embedding.query_prefix,
        embedding.document_prefix,
        embedding.max_length,
        TEXT_NORMALIZATION_ID,
    )


class AppConfig(_ConfigModel):
    instance: InstanceConfig
    knowledge_base: KnowledgeBaseConfig
    qdrant: QdrantConfig
    transport: TransportConfig
    http: HttpConfig
    channels: tuple[ChannelConfig, ...]
    embedding: EmbeddingConfig
    rerank: RerankConfig
    upload: UploadConfig
    chunk: ChunkConfig
    retrieval: RetrievalConfig
    find: FindConfig
    dedup: DedupConfig
    processing: ProcessingConfig
    consistency: ConsistencyConfig
    compat: CompatConfig
    recovery: RecoveryConfig
    request: RequestConfig
    timeouts: TimeoutsConfig
    retry: RetryConfig
    circuit_breaker: CircuitBreakerConfig
    concurrency: ConcurrencyConfig
    log: LogConfig
    health: HealthConfig
    security: SecurityConfig
    config_path: Path
    config_sources: tuple[ConfigSourceEntry, ...]
    instance_id: str
    program_version: str

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> Self:
        errors: list[str] = []
        channels_by_name, duplicate_names = self._index_channels()
        if duplicate_names:
            names = "、".join(sorted(duplicate_names))
            errors.append(_issue("channels", f"渠道名重复：{names}", "全实例唯一"))

        effective_upload = effective_upload_timeout_ms(self.request)
        effective_candidate = (
            self.retrieval.candidate_limit
            if self.retrieval.candidate_limit is not None
            else DEFAULT_RETRIEVAL_CANDIDATE_LIMIT
        )
        effective_rerank = (
            self.rerank.candidate_limit
            if self.rerank.candidate_limit is not None
            else DEFAULT_RERANK_CANDIDATE_LIMIT
        )
        effective_top_k = (
            self.retrieval.top_k
            if self.retrieval.top_k is not None
            else DEFAULT_RETRIEVAL_TOP_K
        )

        self._check_required(errors)
        self._check_channel_declarations(errors)
        self._check_embedding_bindings(errors, channels_by_name)
        self._check_rerank_bindings(errors, channels_by_name, effective_rerank)
        self._check_timeouts(errors, effective_upload)
        self._check_limits(errors, effective_candidate, effective_rerank, effective_top_k)
        self._check_transport_and_logging(errors)
        self._check_security(errors)
        self._check_consistency(errors)
        self._check_fixed_values(errors)

        if errors:
            raise ValueError("\n".join(errors))
        return self

    def _index_channels(self) -> tuple[dict[str, ChannelConfig], set[str]]:
        channels_by_name: dict[str, ChannelConfig] = {}
        seen: set[str] = set()
        duplicates: set[str] = set()
        for channel in self.channels:
            if channel.name in seen:
                duplicates.add(channel.name)
            seen.add(channel.name)
            channels_by_name.setdefault(channel.name, channel)
        return channels_by_name, duplicates

    def _check_required(self, errors: list[str]) -> None:
        if not self.knowledge_base.name:
            errors.append(_issue("knowledge_base.name", "知识库名为空", "非空"))
        if not self.qdrant.url:
            errors.append(_issue("qdrant.url", "Qdrant URL 为空", "必填 http/https 地址"))
        if not self.embedding.channel:
            errors.append(
                _issue("embedding.channel", "未配置主 embedding 渠道", "引用合法渠道")
            )
        if not self.embedding.model:
            errors.append(
                _issue("embedding.model", "未配置 embedding 模型", "非空且等于渠道声明")
            )
        if self.rerank.enabled is True:
            if not self.rerank.channel:
                errors.append(
                    _issue("rerank.channel", "显式启用 rerank 但未配置主渠道", "引用合法渠道")
                )
            if not self.rerank.model:
                errors.append(
                    _issue("rerank.model", "显式启用 rerank 但未配置模型", "非空")
                )

    def _check_channel_declarations(self, errors: list[str]) -> None:
        for channel in self.channels:
            capabilities = channel.capabilities
            if not capabilities:
                errors.append(
                    _issue("channels", f"渠道 {channel.name} 未声明能力", "capabilities 非空")
                )
                continue
            if channel.protocol is ChannelProtocol.OPENAI_EMBEDDINGS:
                if capabilities != frozenset({Capability.EMBEDDING}):
                    errors.append(
                        _issue(
                            "channels",
                            f"渠道 {channel.name} 的协议 openai_embeddings 只能声明 embedding",
                            "capabilities={embedding}",
                        )
                    )
            elif capabilities != frozenset({Capability.RERANK}):
                errors.append(
                    _issue(
                        "channels",
                        f"渠道 {channel.name} 的协议 cohere_jina_rerank 只能声明 rerank",
                        "capabilities={rerank}",
                    )
                )
            if Capability.EMBEDDING in capabilities and not channel.embedding_model:
                errors.append(
                    _issue(
                        "channels",
                        f"渠道 {channel.name} 声明 embedding 能力但 embedding_model 为空",
                        "含 embedding 能力时必填",
                    )
                )
            if Capability.RERANK in capabilities and not channel.rerank_model:
                errors.append(
                    _issue(
                        "channels",
                        f"渠道 {channel.name} 声明 rerank 能力但 rerank_model 为空",
                        "含 rerank 能力时必填",
                    )
                )

    def _check_embedding_bindings(
        self, errors: list[str], channels_by_name: dict[str, ChannelConfig]
    ) -> None:
        main = channels_by_name.get(self.embedding.channel)
        if self.embedding.channel and main is None:
            errors.append(
                _issue("embedding.channel", "主 embedding 渠道不存在", "引用已配置渠道")
            )
        elif main is not None:
            if not main.enabled:
                errors.append(
                    _issue("embedding.channel", "主 embedding 渠道未启用", "enabled=true")
                )
            if Capability.EMBEDDING not in main.capabilities:
                errors.append(
                    _issue(
                        "embedding.channel",
                        "主 embedding 渠道未声明 embedding 能力",
                        "capability 含 embedding",
                    )
                )
            if main.protocol is not ChannelProtocol.OPENAI_EMBEDDINGS:
                errors.append(
                    _issue(
                        "embedding.channel",
                        "主 embedding 渠道协议不是 openai_embeddings",
                        "protocol=openai_embeddings",
                    )
                )

        for channel in self.channels:
            if Capability.EMBEDDING not in channel.capabilities:
                continue
            if (
                channel.embedding_model
                and self.embedding.model
                and channel.embedding_model != self.embedding.model
            ):
                errors.append(
                    _issue(
                        "channels",
                        f"渠道 {channel.name} 的 embedding_model 与 embedding.model 不一致",
                        "两者相等",
                    )
                )
            if channel.embedding_dim != 0 and channel.embedding_dim != self.embedding.dim:
                errors.append(
                    _issue(
                        "channels",
                        f"渠道 {channel.name} 的 embedding_dim 与 embedding.dim 不一致",
                        "0 或等于 embedding.dim",
                    )
                )
            if (
                channel.encoding_format
                and channel.encoding_format != self.embedding.encoding_format
            ):
                errors.append(
                    _issue(
                        "channels",
                        f"渠道 {channel.name} 的 encoding_format 与角色值不一致",
                        "空串或等于 embedding.encoding_format",
                    )
                )
            if channel.batch_size != 0 and channel.batch_size != self.embedding.batch_size:
                errors.append(
                    _issue(
                        "channels",
                        f"渠道 {channel.name} 的 batch_size 与 embedding.batch_size 不一致",
                        "0 或等于 embedding.batch_size",
                    )
                )

        fallback_names = self.embedding.fallback_channels
        if len(set(fallback_names)) != len(fallback_names):
            errors.append(
                _issue("embedding.fallback_channels", "备用渠道重复", "唯一")
            )
        if self.embedding.channel and self.embedding.channel in fallback_names:
            errors.append(
                _issue("embedding.fallback_channels", "备用渠道包含主渠道", "不含主渠道")
            )
        main_fingerprint = (
            _embedding_channel_fingerprint(self.embedding, main)
            if main is not None
            else None
        )
        for name in fallback_names:
            fallback = channels_by_name.get(name)
            if fallback is None:
                errors.append(
                    _issue(
                        "embedding.fallback_channels",
                        f"备用渠道 {name} 不存在",
                        "引用已配置渠道",
                    )
                )
                continue
            if not fallback.enabled:
                errors.append(
                    _issue(
                        "embedding.fallback_channels",
                        f"备用渠道 {name} 未启用",
                        "enabled=true",
                    )
                )
            if Capability.EMBEDDING not in fallback.capabilities:
                errors.append(
                    _issue(
                        "embedding.fallback_channels",
                        f"备用渠道 {name} 未声明 embedding 能力",
                        "capability 含 embedding",
                    )
                )
            if fallback.protocol is not ChannelProtocol.OPENAI_EMBEDDINGS:
                errors.append(
                    _issue(
                        "embedding.fallback_channels",
                        f"备用渠道 {name} 协议不是 openai_embeddings",
                        "protocol=openai_embeddings",
                    )
                )
            if (
                main_fingerprint is not None
                and _embedding_channel_fingerprint(self.embedding, fallback)
                != main_fingerprint
            ):
                errors.append(
                    _issue(
                        "embedding.fallback_channels",
                        f"备用渠道 {name} 指纹与主渠道不一致",
                        "10 字段逐字段相同",
                    )
                )

    def _check_rerank_bindings(
        self,
        errors: list[str],
        channels_by_name: dict[str, ChannelConfig],
        effective_rerank: int,
    ) -> None:
        if self.rerank.fallback_channels and not self.rerank.channel:
            errors.append(
                _issue(
                    "rerank.channel",
                    "配置了备用渠道但未配置主渠道",
                    "fallback_channels 必须配合 channel",
                )
            )
        rerank_active = self.rerank.enabled is not False and (
            bool(self.rerank.channel) or bool(self.rerank.fallback_channels)
        )
        if not rerank_active:
            return
        main = channels_by_name.get(self.rerank.channel)
        if self.rerank.channel and main is None:
            errors.append(
                _issue("rerank.channel", "主 rerank 渠道不存在", "引用已配置渠道")
            )
        elif main is not None:
            if not main.enabled:
                errors.append(
                    _issue("rerank.channel", "主 rerank 渠道未启用", "enabled=true")
                )
            if Capability.RERANK not in main.capabilities:
                errors.append(
                    _issue(
                        "rerank.channel",
                        "主 rerank 渠道未声明 rerank 能力",
                        "capability 含 rerank",
                    )
                )
            if main.protocol is not ChannelProtocol.COHERE_JINA_RERANK:
                errors.append(
                    _issue(
                        "rerank.channel",
                        "主 rerank 渠道协议不是 cohere_jina_rerank",
                        "protocol=cohere_jina_rerank",
                    )
                )
            if not self.rerank.model:
                errors.append(
                    _issue(
                        "rerank.model",
                        "配置了 rerank 主渠道但未配置模型",
                        "非空且等于主渠道 rerank_model",
                    )
                )
            elif main.rerank_model and main.rerank_model != self.rerank.model:
                errors.append(
                    _issue(
                        "rerank.model",
                        f"主渠道 {main.name} 的 rerank_model 与 rerank.model 不一致",
                        "两者相等",
                    )
                )

        fallback_names = self.rerank.fallback_channels
        if len(set(fallback_names)) != len(fallback_names):
            errors.append(_issue("rerank.fallback_channels", "备用渠道重复", "唯一"))
        if self.rerank.channel and self.rerank.channel in fallback_names:
            errors.append(
                _issue("rerank.fallback_channels", "备用渠道包含主渠道", "不含主渠道")
            )
        for name in fallback_names:
            fallback = channels_by_name.get(name)
            if fallback is None:
                errors.append(
                    _issue(
                        "rerank.fallback_channels",
                        f"备用渠道 {name} 不存在",
                        "引用已配置渠道",
                    )
                )
                continue
            if not fallback.enabled:
                errors.append(
                    _issue(
                        "rerank.fallback_channels",
                        f"备用渠道 {name} 未启用",
                        "enabled=true",
                    )
                )
            if Capability.RERANK not in fallback.capabilities:
                errors.append(
                    _issue(
                        "rerank.fallback_channels",
                        f"备用渠道 {name} 未声明 rerank 能力",
                        "capability 含 rerank",
                    )
                )
            if fallback.protocol is not ChannelProtocol.COHERE_JINA_RERANK:
                errors.append(
                    _issue(
                        "rerank.fallback_channels",
                        f"备用渠道 {name} 协议不是 cohere_jina_rerank",
                        "protocol=cohere_jina_rerank",
                    )
                )

    def _check_timeouts(self, errors: list[str], effective_upload: int) -> None:
        if self.embedding.query_timeout_ms > self.request.timeout_ms:
            errors.append(
                _issue(
                    "embedding.query_timeout_ms",
                    "查询 embedding 超时大于 request.timeout_ms",
                    "≤ request.timeout_ms",
                )
            )
        if self.embedding.batch_timeout_ms > effective_upload:
            errors.append(
                _issue(
                    "embedding.batch_timeout_ms",
                    "批 embedding 超时大于有效上传预算",
                    "≤ 有效上传预算",
                )
            )
        if self.rerank.timeout_ms > self.request.timeout_ms:
            errors.append(
                _issue(
                    "rerank.timeout_ms",
                    "rerank 超时大于 request.timeout_ms",
                    "≤ request.timeout_ms",
                )
            )
        if self.request.timeout_ms > effective_upload:
            errors.append(
                _issue(
                    "request.timeout_ms",
                    "工具超时大于有效上传预算",
                    "request.timeout_ms ≤ 有效上传预算",
                )
            )
        if effective_upload > self.request.total_timeout_ms:
            errors.append(
                _issue(
                    "request.upload_timeout_ms",
                    "有效上传预算大于 total_timeout_ms",
                    "有效上传预算 ≤ request.total_timeout_ms",
                )
            )
        maximum = max(
            effective_upload,
            self.embedding.batch_timeout_ms,
            self.rerank.timeout_ms,
            self.qdrant.timeout_ms,
        )
        if self.request.total_timeout_ms < maximum:
            errors.append(
                _issue(
                    "request.total_timeout_ms",
                    "总超时小于各阶段最大值",
                    "≥ max(有效上传预算, embedding.batch_timeout_ms, "
                    "rerank.timeout_ms, qdrant.timeout_ms)",
                )
            )
        for channel in self.channels:
            role_timeout = 0
            if Capability.EMBEDDING in channel.capabilities:
                role_timeout = max(
                    self.embedding.query_timeout_ms, self.embedding.batch_timeout_ms
                )
            if Capability.RERANK in channel.capabilities:
                role_timeout = max(role_timeout, self.rerank.timeout_ms)
            if (
                channel.timeout_ms is not None
                and role_timeout > 0
                and channel.timeout_ms < role_timeout
            ):
                errors.append(
                    _issue(
                        "channels",
                        f"渠道 {channel.name} 的 timeout_ms 小于所服务角色超时",
                        f"≥ {role_timeout}",
                    )
                )

    def _check_limits(
        self,
        errors: list[str],
        effective_candidate: int,
        effective_rerank: int,
        effective_top_k: int,
    ) -> None:
        if not 1 <= self.embedding.batch_size <= 64:
            errors.append(
                _issue("embedding.batch_size", "批大小越界", "1..64")
            )
        if not 1 <= self.qdrant.batch_size <= 256:
            errors.append(_issue("qdrant.batch_size", "批大小越界", "1..256"))
        if effective_candidate > 200:
            errors.append(
                _issue("retrieval.candidate_limit", "候选数 C 超出上限", "1..200")
            )
        if effective_rerank > 100:
            errors.append(
                _issue("rerank.candidate_limit", "rerank 候选数 N 超出上限", "1..100")
            )
        if effective_top_k > 50:
            errors.append(_issue("retrieval.top_k", "top_k 超出上限", "1..50"))
        if effective_candidate < effective_rerank:
            errors.append(
                _issue(
                    "retrieval.candidate_limit",
                    "候选数 C 小于 rerank 候选数 N",
                    "C≥N",
                )
            )
        if effective_rerank < effective_top_k:
            errors.append(
                _issue(
                    "retrieval.top_k",
                    "top_k 大于 rerank 候选数 N",
                    "N≥k 且 k≤50",
                )
            )
        if effective_rerank > self.rerank.max_documents:
            errors.append(
                _issue(
                    "rerank.candidate_limit",
                    "rerank 候选数 N 大于 max_documents",
                    "N≤rerank.max_documents",
                )
            )
        for channel in self.channels:
            if Capability.RERANK not in channel.capabilities:
                continue
            if channel.top_n != 0 and channel.top_n != effective_rerank:
                errors.append(
                    _issue(
                        "channels",
                        f"渠道 {channel.name} 的 top_n 与解析后的 N（{effective_rerank}）不一致",
                        f"0 或等于 {effective_rerank}",
                    )
                )
            if (
                channel.return_documents is not None
                and channel.return_documents != self.rerank.return_documents
            ):
                errors.append(
                    _issue(
                        "channels",
                        f"渠道 {channel.name} 的 return_documents 与角色值不一致",
                        "null 或等于 rerank.return_documents",
                    )
                )
        if (
            self.retrieval.score_threshold is not None
            and self.qdrant.distance is not DistanceMetric.COSINE
        ):
            errors.append(
                _issue(
                    "retrieval.score_threshold",
                    "score_threshold 仅在 Cosine 距离下允许非 null",
                    "qdrant.distance=Cosine 或 score_threshold=null",
                )
            )

    def _check_transport_and_logging(self, errors: list[str]) -> None:
        if self.transport.mode is TransportMode.HTTP and (
            self.http.host not in _LOOPBACK_HOSTS
        ):
            errors.append(
                _issue(
                    "http.host",
                    "HTTP 模式主机必须是回环地址",
                    "127.0.0.1、::1 或 localhost",
                )
            )
        if (
            not self.http.path.startswith("/")
            or "//" in self.http.path
            or "?" in self.http.path
            or "#" in self.http.path
        ):
            errors.append(
                _issue("http.path", "HTTP 路径不合法", "以 / 开头且无 //、query、fragment")
            )
        if not 1 <= self.http.port <= 65_535:
            errors.append(_issue("http.port", "端口越界", "1..65535"))
        if not self.log.destination:
            errors.append(_issue("log.destination", "日志目标为空", "非空集合"))
        if len(set(self.log.destination)) != len(self.log.destination):
            errors.append(_issue("log.destination", "日志目标重复", "无重复"))
        if (
            self.transport.mode is TransportMode.STDIO
            and LogDestination.STDOUT in self.log.destination
        ):
            errors.append(
                _issue(
                    "log.destination",
                    "stdio 模式的日志目标包含 stdout",
                    "不含 stdout",
                )
            )

    def _check_security(self, errors: list[str]) -> None:
        parsed_url = urlsplit(self.qdrant.url)
        host = (parsed_url.hostname or "").lower()
        if not self.qdrant.tls_verify and host not in _LOOPBACK_HOSTS:
            errors.append(
                _issue(
                    "qdrant.tls_verify",
                    "关闭 TLS 校验仅允许回环主机",
                    "host 为 127.0.0.1、::1 或 localhost",
                )
            )
        if self.qdrant.tls_ca_file is not None:
            if parsed_url.scheme.lower() != "https":
                errors.append(
                    _issue(
                        "qdrant.tls_ca_file",
                        "TLS CA 文件仅允许用于 https",
                        "qdrant.url 使用 https",
                    )
                )
            if not self.qdrant.tls_ca_file.is_file() or not os.access(
                self.qdrant.tls_ca_file, os.R_OK
            ):
                errors.append(
                    _issue(
                        "qdrant.tls_ca_file",
                        "TLS CA 文件不可读",
                        "可读的 PEM 文件",
                    )
                )
        if self.security.require_https_channels:
            for channel in self.channels:
                if urlsplit(channel.base_url).scheme.lower() != "https":
                    errors.append(
                        _issue(
                            "channels",
                            f"渠道 {channel.name} 的 base_url 不是 https",
                            "require_https_channels=true 时全部 https",
                        )
                    )
        for pattern in self.security.extra_redact_patterns:
            try:
                re.compile(pattern)
            except re.error:
                errors.append(
                    _issue(
                        "security.extra_redact_patterns",
                        "包含无法编译的正则",
                        "每项为合法正则",
                    )
                )

    def _check_consistency(self, errors: list[str]) -> None:
        if not 0 <= self.consistency.window_ms <= 60_000:
            errors.append(
                _issue("consistency.window_ms", "一致性窗口越界", "0..60000")
            )
        heartbeat = self.processing.heartbeat_interval_ms
        upper = self.processing.stale_timeout // 2
        if heartbeat != 0 and not 1000 <= heartbeat <= upper:
            errors.append(
                _issue(
                    "processing.heartbeat_interval_ms",
                    "心跳间隔必须为 0 或位于 1000..stale_timeout/2",
                    f"0 或 1000..{upper}",
                )
            )

    def _check_fixed_values(self, errors: list[str]) -> None:
        if self.qdrant.prefer_grpc:
            errors.append(_issue("qdrant.prefer_grpc", "v1 必须关闭 gRPC", "false"))
        if self.qdrant.schema_version != 1:
            errors.append(_issue("qdrant.schema_version", "v1 只支持 schema 1", "1"))
        if self.qdrant.vector_name != "dense":
            errors.append(_issue("qdrant.vector_name", "v1 固定向量名", '"dense"'))
