"""Unit tests for configuration models.

The literal key sets below are the frozen 109 non-channel keys and the 14
``channels[]`` fields from outline design  / detailed design. They
are deliberately written out instead of derived so a rename or omission fails
loudly.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from mcppaw_qdrant.config.models import (
    AppConfig,
    Capability,
    ChannelConfig,
    ChannelProtocol,
    ChunkConfig,
    CircuitBreakerConfig,
    CompatConfig,
    ConcurrencyConfig,
    ConsistencyConfig,
    DedupConfig,
    EmbeddingConfig,
    FindConfig,
    HealthConfig,
    HttpConfig,
    InstanceConfig,
    KnowledgeBaseConfig,
    LogConfig,
    LogDestination,
    ProcessingConfig,
    QdrantConfig,
    RecoveryConfig,
    RequestConfig,
    RerankConfig,
    RetrievalConfig,
    RetryConfig,
    SecurityConfig,
    TimeoutsConfig,
    TransportConfig,
    TransportMode,
    UploadConfig,
)
from mcppaw_qdrant.domain.enums import DistanceMetric

EXPECTED_NON_CHANNEL_KEYS: frozenset[str] = frozenset(
    {
        "chunk.max",
        "chunk.min",
        "chunk.overlap",
        "chunk.separators",
        "chunk.size",
        "chunk.strategy",
        "circuit_breaker.enabled",
        "circuit_breaker.failure_threshold",
        "circuit_breaker.half_open_max_calls",
        "circuit_breaker.open_duration_ms",
        "circuit_breaker.success_threshold",
        "compat.recheck_interval_ms",
        "concurrency.acquire_timeout_ms",
        "concurrency.max_provider_calls",
        "concurrency.max_qdrant_calls",
        "concurrency.max_sessions",
        "concurrency.max_tool_calls",
        "consistency.window_ms",
        "dedup.enabled",
        "embedding.batch_size",
        "embedding.batch_timeout_ms",
        "embedding.channel",
        "embedding.dim",
        "embedding.document_prefix",
        "embedding.encoding_format",
        "embedding.fallback_channels",
        "embedding.max_input",
        "embedding.max_length",
        "embedding.model",
        "embedding.normalize",
        "embedding.probe_on_startup",
        "embedding.probe_timeout_ms",
        "embedding.quantization",
        "embedding.query_prefix",
        "embedding.query_timeout_ms",
        "embedding.revision",
        "embedding.send_dimensions",
        "embedding.truncation",
        "find.backend",
        "health.enabled",
        "health.interval_ms",
        "http.allowed_origins",
        "http.host",
        "http.max_body_bytes",
        "http.path",
        "http.port",
        "http.shutdown_grace_ms",
        "instance.id",
        "knowledge_base.name",
        "log.backup_count",
        "log.destination",
        "log.file",
        "log.level",
        "log.max_bytes",
        "log.slow_ms",
        "processing.heartbeat_interval_ms",
        "processing.stale_timeout",
        "qdrant.api_key",
        "qdrant.auto_create",
        "qdrant.batch_size",
        "qdrant.collection",
        "qdrant.distance",
        "qdrant.max_request_bytes",
        "qdrant.prefer_grpc",
        "qdrant.schema_version",
        "qdrant.timeout_ms",
        "qdrant.tls_ca_file",
        "qdrant.tls_verify",
        "qdrant.url",
        "qdrant.vector_name",
        "recovery.batch_size",
        "recovery.failed_cleanup_after_ms",
        "request.timeout_ms",
        "request.total_timeout_ms",
        "request.upload_timeout_ms",
        "rerank.candidate_limit",
        "rerank.channel",
        "rerank.enabled",
        "rerank.failure_policy",
        "rerank.fallback_channels",
        "rerank.max_documents",
        "rerank.max_length",
        "rerank.model",
        "rerank.probe_on_startup",
        "rerank.return_documents",
        "rerank.timeout_ms",
        "retrieval.candidate_limit",
        "retrieval.find_limit",
        "retrieval.list_limit",
        "retrieval.list_tie_buffer",
        "retrieval.max_query_chars",
        "retrieval.scan_limit",
        "retrieval.score_threshold",
        "retrieval.top_k",
        "retry.initial_backoff_ms",
        "retry.jitter_ratio",
        "retry.max_attempts",
        "retry.max_backoff_ms",
        "retry.multiplier",
        "retry.respect_retry_after",
        "retry.retry_on_status",
        "security.extra_redact_patterns",
        "security.max_error_detail_chars",
        "security.require_https_channels",
        "timeouts.doctor_check_ms",
        "timeouts.recovery_ms",
        "timeouts.startup_check_ms",
        "transport.mode",
        "upload.max_bytes",
    }
)

EXPECTED_CHANNEL_KEYS: frozenset[str] = frozenset(
    {
        "channels[].name",
        "channels[].base_url",
        "channels[].api_key",
        "channels[].protocol",
        "channels[].capabilities",
        "channels[].embedding_model",
        "channels[].embedding_dim",
        "channels[].encoding_format",
        "channels[].batch_size",
        "channels[].rerank_model",
        "channels[].top_n",
        "channels[].return_documents",
        "channels[].timeout_ms",
        "channels[].enabled",
    }
)

_EXPECTED_SUBMODEL_NAMES: frozenset[str] = frozenset(
    {
        "instance",
        "knowledge_base",
        "qdrant",
        "transport",
        "http",
        "embedding",
        "rerank",
        "upload",
        "chunk",
        "retrieval",
        "find",
        "dedup",
        "processing",
        "consistency",
        "compat",
        "recovery",
        "request",
        "timeouts",
        "retry",
        "circuit_breaker",
        "concurrency",
        "log",
        "health",
        "security",
    }
)

_EXPECTED_DIAGNOSTIC_FIELDS: frozenset[str] = frozenset(
    {"config_path", "config_sources", "instance_id", "program_version"}
)

_EXPECTED_APP_FIELDS: frozenset[str] = (
    _EXPECTED_SUBMODEL_NAMES | {"channels"} | _EXPECTED_DIAGNOSTIC_FIELDS
)

_SECTION_MODELS: tuple[tuple[str, type[BaseModel]], ...] = (
    ("instance", InstanceConfig),
    ("knowledge_base", KnowledgeBaseConfig),
    ("qdrant", QdrantConfig),
    ("transport", TransportConfig),
    ("http", HttpConfig),
    ("embedding", EmbeddingConfig),
    ("rerank", RerankConfig),
    ("upload", UploadConfig),
    ("chunk", ChunkConfig),
    ("retrieval", RetrievalConfig),
    ("find", FindConfig),
    ("dedup", DedupConfig),
    ("processing", ProcessingConfig),
    ("consistency", ConsistencyConfig),
    ("compat", CompatConfig),
    ("recovery", RecoveryConfig),
    ("request", RequestConfig),
    ("timeouts", TimeoutsConfig),
    ("retry", RetryConfig),
    ("circuit_breaker", CircuitBreakerConfig),
    ("concurrency", ConcurrencyConfig),
    ("log", LogConfig),
    ("health", HealthConfig),
    ("security", SecurityConfig),
)

_LINE_PATTERN = re.compile(r"^[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*：.+；期望：.+$")
_MODEL = "test-embedding-model"


def _non_channel_keys() -> set[str]:
    keys: set[str] = set()
    for prefix, model in _SECTION_MODELS:
        for name, field in model.model_fields.items():
            keys.add(f"{prefix}.{field.alias or name}")
    return keys


def _channel_keys() -> set[str]:
    return {
        f"channels[].{field.alias or name}"
        for name, field in ChannelConfig.model_fields.items()
    }


def _make_channel(name: str = "embed", **overrides: object) -> ChannelConfig:
    values: dict[str, object] = {
        "name": name,
        "base_url": "http://127.0.0.1:8080",
        "protocol": ChannelProtocol.OPENAI_EMBEDDINGS,
        "capabilities": frozenset({Capability.EMBEDDING}),
        "embedding_model": _MODEL,
    }
    values.update(overrides)
    return ChannelConfig.model_validate(values)


def _make_rerank_channel(**overrides: object) -> ChannelConfig:
    values: dict[str, object] = {
        "name": "rerank",
        "base_url": "http://127.0.0.1:8080",
        "protocol": ChannelProtocol.COHERE_JINA_RERANK,
        "capabilities": frozenset({Capability.RERANK}),
        "rerank_model": "test-rerank-model",
    }
    values.update(overrides)
    return ChannelConfig.model_validate(values)


def _make_app(**overrides: object) -> AppConfig:
    values: dict[str, object] = {
        "instance": InstanceConfig(),
        "knowledge_base": KnowledgeBaseConfig(name="test-kb"),
        "qdrant": QdrantConfig(url="http://127.0.0.1:6333"),
        "transport": TransportConfig(),
        "http": HttpConfig(),
        "channels": (_make_channel(),),
        "embedding": EmbeddingConfig(channel="embed", model=_MODEL),
        "rerank": RerankConfig(),
        "upload": UploadConfig(),
        "chunk": ChunkConfig(),
        "retrieval": RetrievalConfig(),
        "find": FindConfig(),
        "dedup": DedupConfig(),
        "processing": ProcessingConfig(),
        "consistency": ConsistencyConfig(),
        "compat": CompatConfig(),
        "recovery": RecoveryConfig(),
        "request": RequestConfig(),
        "timeouts": TimeoutsConfig(),
        "retry": RetryConfig(),
        "circuit_breaker": CircuitBreakerConfig(),
        "concurrency": ConcurrencyConfig(),
        "log": LogConfig(),
        "health": HealthConfig(),
        "security": SecurityConfig(),
        "config_path": Path("/tmp/mcppaw-test/config.toml"),
        "config_sources": (),
        "instance_id": "00000000-0000-4000-8000-000000000001",
        "program_version": "0.1.2",
    }
    values.update(overrides)
    return AppConfig.model_validate(values)


def _cross_lines(exc: ValidationError) -> list[str]:
    message = str(exc.errors()[0]["msg"])
    prefix = "Value error, "
    if message.startswith(prefix):
        message = message[len(prefix) :]
    return [line for line in message.splitlines() if line.strip()]


def _assert_issue(exc: ValidationError, key: str) -> None:
    lines = _cross_lines(exc)
    assert any(line.startswith(f"{key}：") for line in lines), lines


def test_extra_forbidden_and_ranges() -> None:
    with pytest.raises(ValidationError):
        HttpConfig.model_validate({"unknown_field": 1})
    with pytest.raises(ValidationError):
        HttpConfig(port=0)
    with pytest.raises(ValidationError):
        QdrantConfig(url="http://127.0.0.1:6333", timeout_ms=999)
    with pytest.raises(ValidationError):
        EmbeddingConfig(channel="embed", model=_MODEL, batch_size=0)
    with pytest.raises(ValidationError):
        ChannelConfig(
            name="embed",
            base_url="http://127.0.0.1:8080",
            protocol=ChannelProtocol.OPENAI_EMBEDDINGS,
            capabilities=frozenset({Capability.EMBEDDING}),
            top_n=101,
        )

    chunk = ChunkConfig(min=100, max=2000)
    assert chunk.min_size == 100
    assert chunk.max_size == 2000
    assert ChunkConfig.model_validate({"min_size": 100, "max_size": 2000}) == chunk
    assert "chunk.min" in EXPECTED_NON_CHANNEL_KEYS
    assert "chunk.min_size" not in EXPECTED_NON_CHANNEL_KEYS

    assert len(EXPECTED_NON_CHANNEL_KEYS) == 109
    assert len(EXPECTED_CHANNEL_KEYS) == 14
    assert _non_channel_keys() == EXPECTED_NON_CHANNEL_KEYS
    assert _channel_keys() == EXPECTED_CHANNEL_KEYS
    assert len(_EXPECTED_SUBMODEL_NAMES) == 24
    assert set(AppConfig.model_fields) == _EXPECTED_APP_FIELDS


def test_diagnostics_are_required() -> None:
    for name in _EXPECTED_DIAGNOSTIC_FIELDS:
        assert AppConfig.model_fields[name].is_required()


def test_minimal_app_config_is_valid() -> None:
    config = _make_app()
    assert config.instance.id == ""
    assert config.qdrant.url == "http://127.0.0.1:6333"
    assert config.qdrant.collection == ""
    assert config.rerank.enabled is None
    assert config.channels[0].name == "embed"


def test_empty_strings_and_normalization() -> None:
    qdrant = QdrantConfig.model_validate(
        {
            "url": "HTTP://127.0.0.1:80/",
            "api_key": "",
            "tls_ca_file": "",
        }
    )
    assert qdrant.url == "http://127.0.0.1"
    assert qdrant.api_key is None
    assert qdrant.tls_ca_file is None
    assert qdrant.collection == ""
    assert LogConfig.model_validate({"file": ""}).file is None
    assert _make_channel(api_key="").api_key is None
    assert RerankConfig().channel == ""
    assert InstanceConfig(id="01234567-89AB-CDEF-0123-456789ABCDEF").id == (
        "01234567-89ab-cdef-0123-456789abcdef"
    )
    assert KnowledgeBaseConfig(name="  会议知识库  ").name == "会议知识库"


def test_channel_base_url_http_and_log_rules() -> None:
    assert _make_channel(base_url="http://127.0.0.1:8080/").base_url == (
        "http://127.0.0.1:8080"
    )
    for bad_url in (
        "http://user:pass@127.0.0.1:8080",
        "http://127.0.0.1:8080?x=1",
        "http://127.0.0.1:8080#frag",
        "http://127.0.0.1:8080/v1",
        "http://127.0.0.1:8080/v1/embeddings",
        "http://127.0.0.1:8080/v1/rerank",
        "ftp://127.0.0.1:8080",
    ):
        with pytest.raises(ValidationError):
            _make_channel(base_url=bad_url)

    assert HttpConfig(host="localhost").host == "127.0.0.1"
    with pytest.raises(ValidationError):
        HttpConfig(host="0.0.0.0")
    with pytest.raises(ValidationError):
        HttpConfig(path="mcp")
    assert HttpConfig(allowed_origins=("http://127.0.0.1:8787",)).allowed_origins == (
        "http://127.0.0.1:8787",
    )
    with pytest.raises(ValidationError):
        HttpConfig(allowed_origins=("*",))
    assert LogConfig.model_validate({"destination": "stderr,file"}).destination == (
        LogDestination.STDERR,
        LogDestination.FILE,
    )
    with pytest.raises(ValidationError):
        LogConfig.model_validate({"destination": "stderr,stderr"})
    with pytest.raises(ValidationError):
        LogConfig.model_validate({"destination": ""})


def test_cross_field_collects_all_issues() -> None:
    with pytest.raises(ValidationError) as excinfo:
        _make_app(
            rerank=RerankConfig(enabled=True),
            retrieval=RetrievalConfig(top_k=40),
            log=LogConfig(destination=(LogDestination.STDOUT,)),
            processing=ProcessingConfig(heartbeat_interval_ms=500_000),
        )
    lines = _cross_lines(excinfo.value)
    for key in (
        "rerank.channel",
        "rerank.model",
        "retrieval.top_k",
        "log.destination",
        "processing.heartbeat_interval_ms",
    ):
        assert any(line.startswith(f"{key}：") for line in lines), lines
    assert all(_LINE_PATTERN.fullmatch(line) for line in lines), lines


def test_embedding_channel_bindings() -> None:
    with pytest.raises(ValidationError) as excinfo:
        _make_app(embedding=EmbeddingConfig(channel="missing", model=_MODEL))
    _assert_issue(excinfo.value, "embedding.channel")

    with pytest.raises(ValidationError) as excinfo:
        _make_app(
            channels=(_make_channel(enabled=False),),
            embedding=EmbeddingConfig(channel="embed", model=_MODEL),
        )
    _assert_issue(excinfo.value, "embedding.channel")

    other = _make_channel(name="embed2", embedding_model="other-model")
    with pytest.raises(ValidationError) as excinfo:
        _make_app(
            channels=(_make_channel(), other),
            embedding=EmbeddingConfig(
                channel="embed",
                model=_MODEL,
                fallback_channels=("embed2",),
            ),
        )
    _assert_issue(excinfo.value, "embedding.fallback_channels")


def test_rerank_bindings() -> None:
    rerank_channel = _make_rerank_channel()
    valid = _make_app(
        channels=(_make_channel(), rerank_channel),
        rerank=RerankConfig(enabled=True, channel="rerank", model="test-rerank-model"),
    )
    assert valid.rerank.enabled is True

    disabled = _make_app(rerank=RerankConfig(enabled=False, channel="missing"))
    assert disabled.rerank.enabled is False

    with pytest.raises(ValidationError) as excinfo:
        _make_app(channels=(_make_channel(), rerank_channel), rerank=RerankConfig(channel="rerank"))
    _assert_issue(excinfo.value, "rerank.model")

    with pytest.raises(ValidationError) as excinfo:
        _make_app(
            channels=(_make_channel(), _make_rerank_channel(top_n=5)),
            rerank=RerankConfig(enabled=True, channel="rerank", model="test-rerank-model"),
        )
    _assert_issue(excinfo.value, "channels")

    with pytest.raises(ValidationError) as excinfo:
        _make_app(
            channels=(_make_channel(), _make_rerank_channel(return_documents=True)),
            rerank=RerankConfig(enabled=True, channel="rerank", model="test-rerank-model"),
        )
    _assert_issue(excinfo.value, "channels")


def test_timeout_hierarchy() -> None:
    with pytest.raises(ValidationError) as excinfo:
        _make_app(request=RequestConfig(timeout_ms=1000))
    _assert_issue(excinfo.value, "embedding.query_timeout_ms")
    _assert_issue(excinfo.value, "rerank.timeout_ms")

    with pytest.raises(ValidationError) as excinfo:
        _make_app(channels=(_make_channel(timeout_ms=1000),))
    _assert_issue(excinfo.value, "channels")


def test_retrieval_and_batch_limits() -> None:
    with pytest.raises(ValidationError) as excinfo:
        _make_app(retrieval=RetrievalConfig(candidate_limit=10))
    _assert_issue(excinfo.value, "retrieval.candidate_limit")

    with pytest.raises(ValidationError) as excinfo:
        _make_app(retrieval=RetrievalConfig(top_k=30))
    _assert_issue(excinfo.value, "retrieval.top_k")

    with pytest.raises(ValidationError) as excinfo:
        _make_app(rerank=RerankConfig(max_documents=10))
    _assert_issue(excinfo.value, "rerank.candidate_limit")


def test_score_threshold_requires_cosine() -> None:
    with pytest.raises(ValidationError) as excinfo:
        _make_app(
            qdrant=QdrantConfig(
                url="http://127.0.0.1:6333",
                distance=DistanceMetric.DOT,
            ),
            retrieval=RetrievalConfig(score_threshold=0.5),
        )
    _assert_issue(excinfo.value, "retrieval.score_threshold")

    _make_app(retrieval=RetrievalConfig(score_threshold=0.5))


def test_security_rules(tmp_path: Path) -> None:
    with pytest.raises(ValidationError) as excinfo:
        _make_app(
            qdrant=QdrantConfig(
                url="http://doc.example.com:6333",
                tls_verify=False,
            )
        )
    _assert_issue(excinfo.value, "qdrant.tls_verify")

    with pytest.raises(ValidationError) as excinfo:
        _make_app(security=SecurityConfig(require_https_channels=True))
    _assert_issue(excinfo.value, "channels")

    ca_file = tmp_path / "ca.pem"
    ca_file.write_text("PEM", encoding="utf-8")
    with pytest.raises(ValidationError) as excinfo:
        _make_app(qdrant=QdrantConfig(url="http://127.0.0.1:6333", tls_ca_file=ca_file))
    _assert_issue(excinfo.value, "qdrant.tls_ca_file")
    _make_app(qdrant=QdrantConfig(url="https://127.0.0.1:6333", tls_ca_file=ca_file))

    with pytest.raises(ValidationError):
        SecurityConfig(extra_redact_patterns=("(",))


def test_transport_and_logging_rules() -> None:
    _make_app()
    with pytest.raises(ValidationError) as excinfo:
        _make_app(log=LogConfig(destination=(LogDestination.STDOUT,)))
    _assert_issue(excinfo.value, "log.destination")

    _make_app(
        transport=TransportConfig(mode=TransportMode.HTTP),
        log=LogConfig(destination=(LogDestination.STDOUT, LogDestination.FILE)),
    )
