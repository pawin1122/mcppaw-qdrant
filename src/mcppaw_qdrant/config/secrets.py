"""Secret placeholder resolution and redaction helpers.

Only ``SecretStr`` paths are ever expanded: ``qdrant.api_key`` and
``channels[].api_key``. Ordinary strings are never treated as templates.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Any

from pydantic import SecretStr

if TYPE_CHECKING:
    from mcppaw_qdrant.config.models import AppConfig

_ENV_PLACEHOLDER = re.compile(r"\$\{ENV:([A-Za-z_][A-Za-z0-9_]*)\}")
_FULL_ENV_PLACEHOLDER = re.compile(r"\$\{ENV:([A-Za-z_][A-Za-z0-9_]*)\}\Z")
_ANGLE_PLACEHOLDER = re.compile(r"<[^<>]*>\Z")
_YOUR_PLACEHOLDER = re.compile(r"(?:^|[^A-Za-z0-9_])YOUR_[A-Za-z0-9_]*")

#: Dotted keys whose values are ``SecretStr`` fields.
SECRET_KEYS = ("qdrant.api_key", "channels[].api_key")


def is_env_placeholder(value: str) -> bool:
    """Return whether *value* is exactly ``${ENV:NAME}``."""

    return _FULL_ENV_PLACEHOLDER.fullmatch(value) is not None


def is_template_placeholder(value: str) -> bool:
    """Return whether *value* is a template placeholder that must not be used.

    Matches ``<...>``, strings containing ``CHANGE_ME``/``REPLACE_ME``, and
    ``YOUR_*`` tokens.
    """

    if _ANGLE_PLACEHOLDER.fullmatch(value) is not None:
        return True
    if "CHANGE_ME" in value or "REPLACE_ME" in value:
        return True
    return _YOUR_PLACEHOLDER.search(value) is not None


def _secret_items(data: Mapping[str, Any]) -> Iterator[tuple[str, Any]]:
    qdrant = data.get("qdrant")
    if isinstance(qdrant, dict) and "api_key" in qdrant:
        yield ("qdrant.api_key", qdrant["api_key"])
    channels = data.get("channels")
    if isinstance(channels, list):
        for index, channel in enumerate(channels):
            if isinstance(channel, dict) and "api_key" in channel:
                yield (f"channels[{index}].api_key", channel["api_key"])


def _set_secret(data: dict[str, Any], key: str, value: Any) -> None:
    if key == "qdrant.api_key":
        qdrant = data.get("qdrant")
        if isinstance(qdrant, dict):
            qdrant["api_key"] = value
        return
    if key.startswith("channels[") and key.endswith("].api_key"):
        index_text = key[len("channels[") : -len("].api_key")]
        channels = data.get("channels")
        if isinstance(channels, list) and index_text.isdigit():
            index = int(index_text)
            if 0 <= index < len(channels) and isinstance(channels[index], dict):
                channels[index]["api_key"] = value


def _expand_placeholders(
    value: str,
    *,
    key: str,
    env: Mapping[str, str],
    missing: list[tuple[str, str]],
) -> str:
    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in env:
            missing.append((key, name))
            return match.group(0)
        return env[name]

    return _ENV_PLACEHOLDER.sub(replace, value)


def resolve_secret_placeholders(
    merged: Mapping[str, Any],
    *,
    env: Mapping[str, str],
) -> tuple[dict[str, Any], tuple[tuple[str, str], ...]]:
    """Expand ``${ENV:NAME}`` on secret paths only.

    Returns the resolved copy plus missing ``(dotted.key, env_name)`` pairs.
    Missing variables are reported, never silently left as literals.
    """

    resolved = copy.deepcopy(dict(merged))
    missing: list[tuple[str, str]] = []
    for key, value in list(_secret_items(resolved)):
        if not isinstance(value, str):
            continue
        _set_secret(
            resolved,
            key,
            _expand_placeholders(value, key=key, env=env, missing=missing),
        )
    return resolved, tuple(missing)


def iter_secret_values(config: AppConfig) -> Iterator[str]:
    """Yield configured, non-empty secret values for redactor registration."""

    secrets: list[SecretStr | None] = [config.qdrant.api_key]
    secrets.extend(channel.api_key for channel in config.channels)
    for secret in secrets:
        if secret is None:
            continue
        value = secret.get_secret_value()
        if value:
            yield value
