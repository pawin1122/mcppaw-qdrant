"""Configuration loading, merging, validation, and CLI-side commands.

The loader owns the single merge/precedence implementation:

    CLI > environment > TOML > built-in defaults

Two-phase construction (QR-03): validate the 25 business sections first, derive
the normalized URL / collection / instance ID second, then construct ``AppConfig``
once with its four diagnostic fields. Runtime code never re-reads env or TOML.
"""

from __future__ import annotations

import copy
import importlib.resources
import json
import os
import re
import socket
import stat
import tomllib
from collections.abc import Mapping, MutableSequence, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import UnionType
from typing import Any, Union, get_args, get_origin

from pydantic import BaseModel, ConfigDict, SecretStr, ValidationError

from mcppaw_qdrant import __version__
from mcppaw_qdrant.config.collection import resolve_collection
from mcppaw_qdrant.config.dataspace import _instance_id_from_values, normalize_qdrant_url
from mcppaw_qdrant.config.defaults import default_config_path
from mcppaw_qdrant.config.models import (
    AppConfig,
    ChannelConfig,
    ChunkConfig,
    CircuitBreakerConfig,
    CompatConfig,
    ConcurrencyConfig,
    ConfigSource,
    ConfigSourceEntry,
    ConsistencyConfig,
    DedupConfig,
    EmbeddingConfig,
    FindConfig,
    HealthConfig,
    HttpConfig,
    InstanceConfig,
    KnowledgeBaseConfig,
    LogConfig,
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
from mcppaw_qdrant.config.secrets import (
    is_env_placeholder,
    is_template_placeholder,
    resolve_secret_placeholders,
)
from mcppaw_qdrant.runtime.errors import ConfigError

_MAX_TOML_BYTES = 1_048_576
_MAX_ISSUES = 20

_SECTION_CLASSES: dict[str, type[BaseModel]] = {
    "instance": InstanceConfig,
    "knowledge_base": KnowledgeBaseConfig,
    "qdrant": QdrantConfig,
    "transport": TransportConfig,
    "http": HttpConfig,
    "embedding": EmbeddingConfig,
    "rerank": RerankConfig,
    "upload": UploadConfig,
    "chunk": ChunkConfig,
    "retrieval": RetrievalConfig,
    "find": FindConfig,
    "dedup": DedupConfig,
    "processing": ProcessingConfig,
    "consistency": ConsistencyConfig,
    "compat": CompatConfig,
    "recovery": RecoveryConfig,
    "request": RequestConfig,
    "timeouts": TimeoutsConfig,
    "retry": RetryConfig,
    "circuit_breaker": CircuitBreakerConfig,
    "concurrency": ConcurrencyConfig,
    "log": LogConfig,
    "health": HealthConfig,
    "security": SecurityConfig,
}

_SECTION_ORDER: tuple[str, ...] = (
    "instance",
    "knowledge_base",
    "qdrant",
    "transport",
    "http",
    "channels",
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
)

_ALLOWED_TOP_LEVEL: frozenset[str] = frozenset(_SECTION_CLASSES) | {"channels"}

_CHANNEL_FIELDS: tuple[str, ...] = (
    "name",
    "base_url",
    "api_key",
    "protocol",
    "capabilities",
    "embedding_model",
    "embedding_dim",
    "encoding_format",
    "batch_size",
    "rerank_model",
    "top_n",
    "return_documents",
    "timeout_ms",
    "enabled",
)

_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "knowledge_base.name",
        "qdrant.url",
        "embedding.channel",
        "embedding.model",
    }
)

_NON_SECRET_PLACEHOLDER_KEYS: tuple[str, ...] = (
    "qdrant.url",
    "knowledge_base.name",
    "embedding.model",
    "embedding.channel",
    "http.host",
)

@dataclass(frozen=True)
class ConfigIssue:
    """One actionable configuration problem."""

    key: str
    source: ConfigSource
    reason: str
    expected: str


@dataclass(frozen=True)
class ConfigWarning:
    """A non-fatal configuration observation."""

    key: str
    reason: str
    source: ConfigSource


@dataclass(frozen=True)
class LoadedConfig:
    """The frozen configuration plus the warnings produced while loading."""

    config: AppConfig
    warnings: tuple[ConfigWarning, ...]


class CliOverrides(BaseModel):
    """Scalar command-line overrides plus repeated ``--set`` assignments."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    config_path: Path | None = None
    transport: TransportMode | None = None
    http_host: str | None = None
    http_port: int | None = None
    log_level: str | None = None
    set_values: tuple[str, ...] = ()


def _build_annotations() -> dict[str, Any]:
    annotations: dict[str, Any] = {}
    for section, cls in _SECTION_CLASSES.items():
        for name, field in cls.model_fields.items():
            alias = field.alias or name
            annotations[f"{section}.{alias}"] = field.annotation
    return annotations


_KEY_ANNOTATIONS = _build_annotations()


def _unwrap_optional(annotation: Any) -> Any:
    origin = get_origin(annotation)
    if origin is Union or origin is UnionType:
        remaining = [arg for arg in get_args(annotation) if arg is not type(None)]
        if len(remaining) == 1:
            return remaining[0]
    return annotation


def _set_dotted(target: dict[str, Any], key: str, value: Any) -> None:
    parts = key.split(".")
    cursor = target
    for part in parts[:-1]:
        nested = cursor.get(part)
        if not isinstance(nested, dict):
            nested = {}
            cursor[part] = nested
        cursor = nested
    cursor[parts[-1]] = value


def _get_dotted(data: Mapping[str, Any], key: str) -> Any:
    cursor: Any = data
    for part in key.split("."):
        if not isinstance(cursor, Mapping) or part not in cursor:
            return None
        cursor = cursor[part]
    return cursor


def _source_for(key: str, sources: Mapping[str, ConfigSource]) -> ConfigSource:
    if key in sources:
        return sources[key]
    if key.startswith("channels["):
        return sources.get("channels", ConfigSource.DEFAULT)
    parts = key.split(".")
    while len(parts) > 1:
        parts.pop()
        candidate = ".".join(parts)
        if candidate in sources:
            return sources[candidate]
    return ConfigSource.DEFAULT


def _truncate(value: str, limit: int) -> str:
    flat = " ".join(value.split())
    if len(flat) <= limit:
        return flat
    return flat[: limit - 1] + "…"


def _is_shared_directory(path: Path) -> bool:
    """Return whether *path* is a system/user root we must not chmod."""

    shared = {
        Path("/"),
        Path("/tmp"),
        Path("/private/tmp"),
        Path("/var/tmp"),
        Path("/private/var/tmp"),
        Path.home().resolve(),
    }
    return path.resolve() in shared


def _display_path(path: Path) -> str:
    try:
        return "~/" + str(path.expanduser().resolve().relative_to(Path.home().resolve()))
    except ValueError:
        return path.name


def _coerce_env_value(
    key: str,
    raw: str,
    annotation: Any,
    issues: MutableSequence[ConfigIssue],
    *,
    source: ConfigSource,
) -> Any:
    target = _unwrap_optional(annotation)
    if target in (str, Path) or (
        isinstance(target, type) and issubclass(target, StrEnum)
    ):
        return raw
    if target is SecretStr:
        return raw
    if target is bool:
        lowered = raw.strip().lower()
        if lowered in {"true", "1"}:
            return True
        if lowered in {"false", "0"}:
            return False
        issues.append(
            ConfigIssue(key, source, "不是合法布尔值", "true/false/1/0")
        )
        return raw
    if target is int:
        try:
            return int(raw, 10)
        except ValueError:
            issues.append(
                ConfigIssue(key, source, "不是合法整数", "十进制整数")
            )
            return raw
    if target is float:
        try:
            return float(raw)
        except ValueError:
            issues.append(
                ConfigIssue(key, source, "不是合法数字", "十进制数字")
            )
            return raw
    if key == "log.destination" and isinstance(raw, str) and not raw.strip().startswith("["):
        return [part.strip() for part in raw.split(",") if part.strip()]
    origin = get_origin(target)
    if origin in (tuple, list, set, frozenset):
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            issues.append(
                ConfigIssue(key, source, "不是合法 JSON 数组", "JSON 数组")
            )
            return raw
        if not isinstance(value, list):
            issues.append(
                ConfigIssue(key, source, "不是合法 JSON 数组", "JSON 数组")
            )
            return raw
        return value
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def _collect_env(
    env: Mapping[str, str],
    issues: MutableSequence[ConfigIssue],
) -> dict[str, Any]:
    collected: dict[str, Any] = {}
    for name in sorted(env):
        if not name.startswith("MCPPAW_"):
            continue
        if name == "MCPPAW_CONFIG":
            continue
        if name == "MCPPAW_FAILPOINT" or name.startswith("MCPPAW_TEST_"):
            continue
        raw = env[name]
        if name == "MCPPAW_CHANNELS":
            try:
                channels = json.loads(raw)
            except json.JSONDecodeError:
                issues.append(
                    ConfigIssue(
                        "channels",
                        ConfigSource.ENV,
                        "MCPPAW_CHANNELS 不是合法 JSON",
                        "JSON 数组",
                    )
                )
                continue
            if not isinstance(channels, list):
                issues.append(
                    ConfigIssue(
                        "channels",
                        ConfigSource.ENV,
                        "MCPPAW_CHANNELS 必须是 JSON 数组",
                        "JSON 数组",
                    )
                )
                continue
            for index, item in enumerate(channels):
                if not isinstance(item, dict):
                    issues.append(
                        ConfigIssue(
                            f"channels[{index}]",
                            ConfigSource.ENV,
                            "渠道元素必须是 JSON 对象",
                            "JSON 对象",
                        )
                    )
                    continue
                api_key = item.get("api_key")
                if api_key:
                    issues.append(
                        ConfigIssue(
                            f"channels[{index}].api_key",
                            ConfigSource.ENV,
                            "MCPPAW_CHANNELS 中不允许非空 api_key",
                            "留空或使用 TOML ${ENV:NAME}",
                        )
                    )
            collected["channels"] = channels
            continue
        key = name[len("MCPPAW_") :].lower().replace("__", ".")
        annotation = _KEY_ANNOTATIONS.get(key)
        if annotation is None:
            issues.append(
                ConfigIssue(
                    key,
                    ConfigSource.ENV,
                    "未知配置键",
                    "已定义的配置键",
                )
            )
            continue
        _set_dotted(
            collected,
            key,
            _coerce_env_value(
                key,
                raw,
                annotation,
                issues,
                source=ConfigSource.ENV,
            ),
        )
    return collected


def _collect_cli(
    cli: CliOverrides,
    issues: MutableSequence[ConfigIssue],
) -> dict[str, Any]:
    collected: dict[str, Any] = {}
    if cli.transport is not None:
        _set_dotted(collected, "transport.mode", cli.transport.value)
    if cli.http_host is not None:
        _set_dotted(collected, "http.host", cli.http_host)
    if cli.http_port is not None:
        _set_dotted(collected, "http.port", cli.http_port)
    if cli.log_level is not None:
        _set_dotted(collected, "log.level", cli.log_level)

    seen: set[str] = set()
    for item in cli.set_values:
        if "=" not in item:
            issues.append(
                ConfigIssue("--set", ConfigSource.CLI, "缺少 key=value", "key=value")
            )
            continue
        key, raw = item.split("=", 1)
        key = key.strip()
        if not key:
            issues.append(
                ConfigIssue("--set", ConfigSource.CLI, "缺少配置键", "key=value")
            )
            continue
        if key in seen:
            issues.append(
                ConfigIssue(key, ConfigSource.CLI, "--set 重复键", "每个键只出现一次")
            )
            continue
        seen.add(key)
        if key.endswith(".api_key"):
            issues.append(
                ConfigIssue(
                    key,
                    ConfigSource.CLI,
                    "密钥不允许通过 --set 传入",
                    "使用 TOML ${ENV:NAME} 或环境变量",
                )
            )
            continue
        annotation = _KEY_ANNOTATIONS.get(key)
        if annotation is None:
            issues.append(
                ConfigIssue(key, ConfigSource.CLI, "未知配置键", "已定义的配置键")
            )
            continue
        _set_dotted(
            collected,
            key,
            _coerce_env_value(
                key,
                raw,
                annotation,
                issues,
                source=ConfigSource.CLI,
            ),
        )
    return collected


def _merge_into(
    target: dict[str, Any],
    layer: Mapping[str, Any],
    source: ConfigSource,
    sources: dict[str, ConfigSource],
    prefix: str,
) -> None:
    for key, value in layer.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, Mapping):
            existing = target.get(key)
            if not isinstance(existing, dict):
                existing = {}
                target[key] = existing
            _merge_into(existing, value, source, sources, path)
        else:
            target[key] = copy.deepcopy(value)
            sources[path] = source


def _deep_merge(
    layers: Sequence[tuple[Mapping[str, Any], ConfigSource]],
) -> tuple[dict[str, Any], dict[str, ConfigSource]]:
    merged: dict[str, Any] = {}
    sources: dict[str, ConfigSource] = {}
    for layer, source in layers:
        _merge_into(merged, layer, source, sources, "")
    return merged, sources


def _resolve_config_path(
    cli_path: Path | None,
    env: Mapping[str, str],
    cwd: Path,
) -> tuple[Path, ConfigSource | None]:
    if cli_path is not None:
        return _absolute_path(cli_path, cwd), ConfigSource.CLI
    env_path = env.get("MCPPAW_CONFIG")
    if env_path:
        return _absolute_path(Path(env_path), cwd), ConfigSource.ENV
    return default_config_path(), None


def _absolute_path(path: Path, cwd: Path) -> Path:
    expanded = path.expanduser()
    if not expanded.is_absolute():
        expanded = cwd / expanded
    return expanded.resolve()


def _read_toml(
    path: Path,
    source: ConfigSource | None,
    issues: MutableSequence[ConfigIssue],
    warnings: MutableSequence[ConfigWarning],
) -> dict[str, Any]:
    if not path.exists():
        if source is None:
            warnings.append(
                ConfigWarning(
                    "config_path",
                    "默认配置文件不存在，使用内置默认值",
                    ConfigSource.DEFAULT,
                )
            )
            return {}
        issues.append(
            ConfigIssue(
                "config_path",
                source,
                "配置文件不存在",
                "可读的 TOML 文件",
            )
        )
        return {}
    issue_source = ConfigSource.TOML
    try:
        data = path.read_bytes()
    except OSError as exc:
        issues.append(
            ConfigIssue(
                "config_path",
                issue_source,
                f"配置文件不可读：{_truncate(str(exc), 120)}",
                "可读的 TOML 文件",
            )
        )
        return {}
    if len(data) > _MAX_TOML_BYTES:
        issues.append(
            ConfigIssue(
                "config_path",
                issue_source,
                "配置文件超过 1 MiB",
                "≤1 MiB",
            )
        )
        return {}
    if data.startswith(b"\xef\xbb\xbf"):
        issues.append(
            ConfigIssue(
                "config_path",
                issue_source,
                "配置文件含 UTF-8 BOM",
                "无 BOM 的 UTF-8",
            )
        )
        return {}
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        issues.append(
            ConfigIssue(
                "config_path",
                issue_source,
                "配置文件不是 UTF-8",
                "无 BOM 的 UTF-8",
            )
        )
        return {}
    try:
        parsed = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        issues.append(
            ConfigIssue(
                "config_path",
                issue_source,
                f"TOML 解析失败：{_truncate(str(exc), 200)}",
                "合法 TOML",
            )
        )
        return {}
    _normalize_chunk_aliases(parsed, issue_source, issues)
    return parsed


def _normalize_chunk_aliases(
    parsed: dict[str, Any],
    source: ConfigSource,
    issues: MutableSequence[ConfigIssue],
) -> None:
    """Normalize non-canonical ``chunk.min_size/max_size`` to ``min/max``."""

    chunk = parsed.get("chunk")
    if not isinstance(chunk, dict):
        return
    for field_name, alias in (("min_size", "min"), ("max_size", "max")):
        if field_name not in chunk:
            continue
        if alias in chunk:
            issues.append(
                ConfigIssue(
                    f"chunk.{alias}",
                    source,
                    f"同时出现 {field_name} 与 {alias}",
                    f"只使用 {alias}",
                )
            )
            chunk.pop(field_name, None)
        else:
            chunk[alias] = chunk.pop(field_name)


def _validate_secret_sources(
    toml_raw: Mapping[str, Any],
    env_raw: Mapping[str, Any],
    cli_raw: Mapping[str, Any],
    issues: MutableSequence[ConfigIssue],
) -> None:
    del env_raw, cli_raw  # env secrets are validated during collection
    qdrant = toml_raw.get("qdrant")
    if isinstance(qdrant, Mapping):
        value = qdrant.get("api_key")
        if isinstance(value, str) and value:
            if not is_env_placeholder(value) and not is_template_placeholder(value):
                issues.append(
                    ConfigIssue(
                        "qdrant.api_key",
                        ConfigSource.TOML,
                        "密钥不允许字面量",
                        "仅 ${ENV:NAME}、模板占位符或空串",
                    )
                )
    channels = toml_raw.get("channels")
    if isinstance(channels, list):
        for index, channel in enumerate(channels):
            if not isinstance(channel, Mapping):
                continue
            value = channel.get("api_key")
            if isinstance(value, str) and value:
                if not is_env_placeholder(value) and not is_template_placeholder(value):
                    issues.append(
                        ConfigIssue(
                            f"channels[{index}].api_key",
                            ConfigSource.TOML,
                            "密钥不允许字面量",
                            "仅 ${ENV:NAME}、模板占位符或空串",
                        )
                    )


def _strip_template_placeholders(
    merged: dict[str, Any],
    *,
    warnings: MutableSequence[ConfigWarning],
    issues: MutableSequence[ConfigIssue],
    sources: Mapping[str, ConfigSource],
) -> None:
    qdrant = merged.get("qdrant")
    if isinstance(qdrant, dict):
        value = qdrant.get("api_key")
        if isinstance(value, str) and is_template_placeholder(value):
            qdrant["api_key"] = ""
            warnings.append(
                ConfigWarning(
                    "qdrant.api_key",
                    "模板占位符已置空；请通过 ${ENV:NAME} 或环境变量配置密钥",
                    _source_for("qdrant.api_key", sources),
                )
            )
    channels = merged.get("channels")
    if isinstance(channels, list):
        for index, channel in enumerate(channels):
            if not isinstance(channel, dict):
                continue
            value = channel.get("api_key")
            if isinstance(value, str) and is_template_placeholder(value):
                channel["api_key"] = ""
                warnings.append(
                    ConfigWarning(
                        f"channels[{index}].api_key",
                        "模板占位符已置空；请通过 ${ENV:NAME} 或环境变量配置密钥",
                        _source_for(f"channels[{index}].api_key", sources),
                    )
                )
            base_url = channel.get("base_url")
            if isinstance(base_url, str) and is_template_placeholder(base_url):
                issues.append(
                    ConfigIssue(
                        f"channels[{index}].base_url",
                        _source_for(f"channels[{index}].base_url", sources),
                        "模板占位符未替换",
                        "真实 URL",
                    )
                )
    for key in _NON_SECRET_PLACEHOLDER_KEYS:
        value = _get_dotted(merged, key)
        if isinstance(value, str) and is_template_placeholder(value):
            issues.append(
                ConfigIssue(
                    key,
                    _source_for(key, sources),
                    "模板占位符未替换",
                    "真实值",
                )
            )


def _join_loc(prefix: str, loc: Sequence[Any]) -> str:
    parts = [str(part) for part in loc]
    if prefix:
        parts = [prefix, *parts]
    if not parts:
        return prefix or "config"
    key = ".".join(parts)
    return key.replace(".[", "[")


def _reason_for(error_type: str, ctx: Mapping[str, Any]) -> tuple[str, str]:
    if error_type == "missing":
        return "缺少必填项", "必填"
    if error_type == "extra_forbidden":
        return "未知配置键", "已定义的配置键"
    if error_type == "greater_than_equal":
        return "小于允许下限", f"≥ {ctx.get('ge')}"
    if error_type == "greater_than":
        return "必须大于下限", f"> {ctx.get('gt')}"
    if error_type == "less_than_equal":
        return "超过允许上限", f"≤ {ctx.get('le')}"
    if error_type == "less_than":
        return "必须小于上限", f"< {ctx.get('lt')}"
    if error_type == "string_too_long":
        return "字符串过长", f"≤ {ctx.get('max_length')} 字符"
    if error_type == "string_too_short":
        return "字符串过短", f"≥ {ctx.get('min_length')} 字符"
    if error_type == "string_pattern_mismatch":
        return "格式不匹配", f"匹配 {ctx.get('pattern')}"
    if error_type == "enum":
        return "取值不在允许集合", str(ctx.get("expected", "允许的枚举值"))
    if error_type == "bool_parsing":
        return "不是合法布尔值", "true/false/1/0"
    if error_type in {"int_parsing", "int_type"}:
        return "不是合法整数", "十进制整数"
    if error_type in {"float_parsing", "float_type"}:
        return "不是合法数字", "十进制数字"
    if error_type in {"list_type", "tuple_type", "set_type", "frozen_set_type"}:
        return "需要数组", "JSON 数组"
    if error_type in {"model_type", "model_attributes_type", "dict_type"}:
        return "需要对象", "JSON 对象"
    if error_type == "string_type":
        return "需要字符串", "字符串"
    return "校验失败", "按提示修正"


def _parse_cross_field_line(
    line: str,
    fallback_key: str,
) -> tuple[str, str, str]:
    body = line.strip().rstrip("。")
    expected = "按提示修正"
    if "；期望：" in body:
        body, expected = body.split("；期望：", 1)
    key = fallback_key or "config"
    reason = body
    if "：" in body:
        candidate, rest = body.split("：", 1)
        if re.fullmatch(r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*", candidate):
            key = candidate
            reason = rest
    return key, reason.strip(), expected.strip()


def _translate_pydantic_errors(
    exc: ValidationError,
    *,
    section: str,
    sources: Mapping[str, ConfigSource],
) -> list[ConfigIssue]:
    issues: list[ConfigIssue] = []
    for error in exc.errors():
        error_type = str(error.get("type", ""))
        loc = error.get("loc", ())
        ctx = error.get("ctx") or {}
        if error_type == "value_error":
            message = str(error.get("msg", ""))
            prefix = "Value error, "
            if message.startswith(prefix):
                message = message[len(prefix) :]
            lines = [line for line in message.splitlines() if line.strip()]
            if not lines:
                lines = [message]
            fallback = _join_loc(section, loc) if loc else _join_loc(section, ())
            for line in lines:
                key, reason, expected = _parse_cross_field_line(line, fallback)
                issues.append(
                    ConfigIssue(
                        key,
                        _source_for(key, sources),
                        reason,
                        expected,
                    )
                )
            continue
        key = _join_loc(section, loc)
        reason, expected = _reason_for(error_type, ctx)
        issues.append(ConfigIssue(key, _source_for(key, sources), reason, expected))
    return issues


def _validate_top_level_keys(
    merged: Mapping[str, Any],
    issues: MutableSequence[ConfigIssue],
) -> None:
    """Reject unknown top-level TOML keys/tables (MAJOR-01)."""

    for key in merged:
        if key not in _ALLOWED_TOP_LEVEL:
            issues.append(
                ConfigIssue(
                    str(key),
                    ConfigSource.TOML,
                    "未知顶层配置键/表",
                    "已定义的配置节",
                )
            )


def _validate_business_submodels(
    merged: Mapping[str, Any],
    *,
    issues: MutableSequence[ConfigIssue],
    sources: Mapping[str, ConfigSource],
) -> dict[str, Any] | None:
    validated: dict[str, Any] = {}
    failed = False
    for section, cls in _SECTION_CLASSES.items():
        raw = merged.get(section, {})
        if raw is None:
            raw = {}
        if not isinstance(raw, Mapping):
            issues.append(
                ConfigIssue(
                    section,
                    _source_for(section, sources),
                    "配置节必须是对象",
                    "TOML 表",
                )
            )
            failed = True
            continue
        try:
            validated[section] = cls(**raw)
        except ValidationError as exc:
            issues.extend(
                _translate_pydantic_errors(exc, section=section, sources=sources)
            )
            failed = True

    channels_raw = merged.get("channels", [])
    if channels_raw is None:
        channels_raw = []
    if not isinstance(channels_raw, list):
        issues.append(
            ConfigIssue(
                "channels",
                _source_for("channels", sources),
                "channels 必须是数组",
                "数组表 [[channels]]",
            )
        )
        failed = True
        channels: list[ChannelConfig] = []
    else:
        channels = []
        for index, item in enumerate(channels_raw):
            if not isinstance(item, Mapping):
                issues.append(
                    ConfigIssue(
                        f"channels[{index}]",
                        _source_for(f"channels[{index}]", sources),
                        "渠道必须是对象",
                        "TOML 表",
                    )
                )
                failed = True
                continue
            try:
                channels.append(ChannelConfig(**item))
            except ValidationError as exc:
                issues.extend(
                    _translate_pydantic_errors(
                        exc,
                        section=f"channels[{index}]",
                        sources=sources,
                    )
                )
                failed = True
    validated["channels"] = tuple(channels)
    return None if failed else validated


def _config_error(issues: Sequence[ConfigIssue], path: Path) -> ConfigError:
    ordered = sorted(issues, key=lambda issue: issue.key)
    shown = ordered[:_MAX_ISSUES]
    lines = [
        (
            f"配置错误：{issue.key}（来源：{issue.source.value}）；"
            f"{issue.reason}；期望：{issue.expected}。"
        )
        for issue in shown
    ]
    omitted = len(ordered) - len(shown)
    if omitted > 0:
        lines.append(f"…（其余 {omitted} 条省略）")
    lines.append(f"请修改 {_display_path(path)} 后重试。")
    first_key = shown[0].key if shown else "config"
    return ConfigError("\n".join(lines), field=first_key or "config")


def _check_permissions(path: Path, warnings: MutableSequence[ConfigWarning]) -> None:
    if os.name != "posix" or not path.exists():
        return
    _warn_if_world_accessible(path, 0o600, "config_path", "配置文件", warnings)
    default_parent = default_config_path().parent
    if path.parent.expanduser().resolve() == default_parent.expanduser().resolve():
        _warn_if_world_accessible(
            path.parent,
            0o700,
            "config_path",
            "配置目录",
            warnings,
        )


def _warn_if_world_accessible(
    path: Path,
    target_mode: int,
    key: str,
    label: str,
    warnings: MutableSequence[ConfigWarning],
) -> None:
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
    except OSError:
        return
    if not mode & 0o077:
        return
    reason = f"{label}权限为 {mode:04o}；已尝试改为 {target_mode:04o}"
    try:
        os.chmod(path, target_mode)
    except OSError:
        reason = f"{label}权限为 {mode:04o}；自动调整失败，请手动改为 {target_mode:04o}"
    warnings.append(ConfigWarning(key, reason, ConfigSource.DEFAULT))


def load_config_detailed(
    *,
    cli: CliOverrides,
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
    apply_permissions: bool = True,
) -> LoadedConfig:
    """Load, merge, validate, and derive the frozen ``AppConfig``."""

    environment = dict(os.environ if env is None else env)
    working_dir = Path.cwd() if cwd is None else cwd
    issues: list[ConfigIssue] = []
    warnings: list[ConfigWarning] = []

    path, path_source = _resolve_config_path(cli.config_path, environment, working_dir)
    toml_raw = _read_toml(path, path_source, issues, warnings)
    env_raw = _collect_env(environment, issues)
    cli_raw = _collect_cli(cli, issues)
    _validate_secret_sources(toml_raw, env_raw, cli_raw, issues)
    merged, sources = _deep_merge(
        [
            (toml_raw, ConfigSource.TOML),
            (env_raw, ConfigSource.ENV),
            (cli_raw, ConfigSource.CLI),
        ]
    )
    _validate_top_level_keys(merged, issues)
    merged, missing = resolve_secret_placeholders(merged, env=environment)
    for key, env_name in missing:
        issues.append(
            ConfigIssue(
                key,
                _source_for(key, sources),
                f"环境变量 {env_name} 未设置",
                "设置该环境变量，或将密钥留空",
            )
        )
    _strip_template_placeholders(
        merged,
        warnings=warnings,
        issues=issues,
        sources=sources,
    )
    if issues:
        raise _config_error(issues, path)

    sub = _validate_business_submodels(merged, issues=issues, sources=sources)
    if issues or sub is None:
        raise _config_error(issues, path)

    normalized_url = normalize_qdrant_url(sub["qdrant"].url)
    sub["qdrant"] = sub["qdrant"].model_copy(update={"url": normalized_url})
    try:
        collection = resolve_collection(
            knowledge_base_name=sub["knowledge_base"].name,
            override=sub["qdrant"].collection,
        )
    except ValueError as exc:
        issues.append(
            ConfigIssue(
                "qdrant.collection",
                _source_for("qdrant.collection", sources),
                str(exc),
                "^[A-Za-z0-9][A-Za-z0-9_-]{0,254}$",
            )
        )
        raise _config_error(issues, path) from exc
    if sub["qdrant"].collection:
        warnings.append(
            ConfigWarning(
                "qdrant.collection",
                "collection 覆盖生效",
                sources.get("qdrant.collection", ConfigSource.DEFAULT),
            )
        )
    try:
        instance_id = _instance_id_from_values(
            instance_id=sub["instance"].id,
            config_path=path.resolve(),
            normalized_url=normalized_url,
            collection=collection,
            hostname=socket.gethostname(),
        )
    except ValueError as exc:
        issues.append(
            ConfigIssue(
                "instance.id",
                _source_for("instance.id", sources),
                str(exc),
                "UUID 或空串",
            )
        )
        raise _config_error(issues, path) from exc

    source_entries = tuple(
        sorted(
            (
                ConfigSourceEntry(key=key, source=source)
                for key, source in sources.items()
            ),
            key=lambda entry: entry.key,
        )
    )
    try:
        app = AppConfig(
            **sub,
            config_path=path,
            instance_id=instance_id,
            program_version=__version__,
            config_sources=source_entries,
        )
    except ValidationError as exc:
        issues.extend(_translate_pydantic_errors(exc, section="", sources=sources))
        raise _config_error(issues, path) from exc

    if apply_permissions:
        _check_permissions(path, warnings)
    return LoadedConfig(config=app, warnings=tuple(warnings))


def _resolve_config_path_for_cli(*, cli_path: Path | None) -> Path:
    """Resolve the effective path for CLI failure output (internal)."""

    path, _ = _resolve_config_path(cli_path, dict(os.environ), Path.cwd())
    return path


def load_config(
    *,
    cli: CliOverrides,
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
) -> AppConfig:
    """Return only the frozen configuration."""

    return load_config_detailed(cli=cli, env=env, cwd=cwd).config


def load_config_for_config_check(
    *,
    cli: CliOverrides,
    env: Mapping[str, str] | None = None,
) -> AppConfig:
    """Load without touching permissions; used by ``config check``."""

    return load_config_detailed(cli=cli, env=env, apply_permissions=False).config


def write_template(*, path: Path, force: bool) -> None:
    """Write the packaged placeholder template to *path*."""

    target = _absolute_path(path, Path.cwd())
    if target.exists() and not force:
        raise ConfigError(
            f"配置文件已存在：{_display_path(target)}；如需覆盖请使用 --force。",
            field="config_path",
        )
    parent = target.parent
    parent_created = not parent.exists()
    try:
        parent.mkdir(parents=True, exist_ok=True)
        if os.name == "posix" and (
            parent_created
            or parent.resolve() == default_config_path().parent.expanduser().resolve()
        ):
            os.chmod(parent, 0o700)
    except OSError as exc:
        raise ConfigError(
            f"无法创建配置目录：{_display_path(parent)}；{_truncate(str(exc), 120)}",
            field="config_path",
            cause=exc,
        ) from exc

    template = (
        importlib.resources.files("mcppaw_qdrant.config")
        .joinpath("template.toml")
        .read_text(encoding="utf-8")
    )
    flags = os.O_WRONLY | os.O_CREAT | (os.O_TRUNC if force else os.O_EXCL)
    try:
        descriptor = os.open(target, flags, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(template)
        if os.name == "posix":
            os.chmod(target, 0o600)
    except FileExistsError as exc:
        raise ConfigError(
            f"配置文件已存在：{_display_path(target)}；如需覆盖请使用 --force。",
            field="config_path",
            cause=exc,
        ) from exc
    except OSError as exc:
        raise ConfigError(
            f"无法写入配置文件：{_display_path(target)}；{_truncate(str(exc), 120)}",
            field="config_path",
            cause=exc,
        ) from exc


def _secret_marker(secret: SecretStr | None) -> str:
    if secret is None:
        return ""
    return "<CONFIGURED_SECRET_REMOVED>" if secret.get_secret_value() else ""


def export_redacted(*, config: AppConfig, output: Path) -> None:
    """Write a reloadable, secret-free TOML copy of *config*."""

    dump = config.model_dump(
        mode="json",
        by_alias=True,
        exclude={"config_path", "config_sources", "instance_id", "program_version"},
    )
    explicit = {entry.key for entry in config.config_sources}
    required = set(_REQUIRED_KEYS)
    if config.rerank.enabled is True:
        required.update({"rerank.channel", "rerank.model"})

    if explicit:
        selected: dict[str, Any] = {}
        for section in _SECTION_ORDER:
            if section == "channels":
                channels = dump.get("channels")
                if channels:
                    selected["channels"] = channels
                continue
            section_data = dump.get(section)
            if not isinstance(section_data, dict):
                continue
            chosen = {
                key: value
                for key, value in section_data.items()
                if f"{section}.{key}" in explicit
                or f"{section}.{key}" in required
            }
            if chosen:
                selected[section] = chosen
        toml_data = selected
    else:
        toml_data = copy.deepcopy(dump)

    qdrant = toml_data.get("qdrant")
    if isinstance(qdrant, dict):
        qdrant["api_key"] = _secret_marker(config.qdrant.api_key)
    channels_out = toml_data.get("channels")
    if isinstance(channels_out, list):
        for index, channel in enumerate(channels_out):
            if isinstance(channel, dict) and index < len(config.channels):
                channel["api_key"] = _secret_marker(config.channels[index].api_key)

    text = _dump_toml(toml_data)
    target = output.expanduser()
    if not target.is_absolute():
        target = (Path.cwd() / target).resolve()
    parent = target.parent
    parent_created = not parent.exists()
    try:
        parent.mkdir(parents=True, exist_ok=True)
        if os.name == "posix" and parent_created:
            os.chmod(parent, 0o700)
        descriptor = os.open(
            target,
            os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
            0o600,
        )
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        if os.name == "posix":
            os.chmod(target, 0o600)
            if not _is_shared_directory(parent):
                try:
                    os.chmod(parent, 0o700)
                except OSError:
                    pass
    except OSError as exc:
        raise ConfigError(
            f"无法写入导出文件：{_display_path(target)}；{_truncate(str(exc), 120)}",
            field="config_path",
            cause=exc,
        ) from exc


def _format_toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_format_toml_value(item) for item in value) + "]"
    return json.dumps(value, ensure_ascii=False)


def _dump_toml(data: Mapping[str, Any]) -> str:
    lines: list[str] = []
    for section in _SECTION_ORDER:
        if section not in data:
            continue
        value = data[section]
        if section == "channels":
            if not isinstance(value, list):
                continue
            for channel in value:
                if not isinstance(channel, Mapping):
                    continue
                lines.append("[[channels]]")
                for key in _CHANNEL_FIELDS:
                    item = channel.get(key)
                    if item is None:
                        continue
                    rendered = _format_toml_value(item)
                    if key == "api_key" and item == "<CONFIGURED_SECRET_REMOVED>":
                        rendered += (
                            "  # 原密钥未导出；请用 ${ENV:...} 或环境变量重新配置"
                        )
                    lines.append(f"{key} = {rendered}")
                lines.append("")
            continue
        if not isinstance(value, Mapping):
            continue
        lines.append(f"[{section}]")
        for key, item in value.items():
            if item is None:
                continue
            rendered = _format_toml_value(item)
            if key == "api_key" and item == "<CONFIGURED_SECRET_REMOVED>":
                rendered += "  # 原密钥未导出；请用 ${ENV:...} 或环境变量重新配置"
            lines.append(f"{key} = {rendered}")
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


__all__ = [
    "CliOverrides",
    "ConfigIssue",
    "ConfigWarning",
    "LoadedConfig",
    "export_redacted",
    "load_config",
    "load_config_detailed",
    "load_config_for_config_check",
    "write_template",
]
