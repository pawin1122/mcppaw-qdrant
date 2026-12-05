"""Unit tests for SecretStr handling and placeholder resolution."""

from __future__ import annotations

from pathlib import Path

import pytest

from mcppaw_qdrant.config.loader import (
    CliOverrides,
    load_config,
    load_config_detailed,
)
from mcppaw_qdrant.config.secrets import iter_secret_values
from mcppaw_qdrant.runtime.errors import ConfigError

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "configs"
MINIMAL = FIXTURES / "minimal.toml"


def test_toml_secret_literal_rejected() -> None:
    with pytest.raises(ConfigError) as excinfo:
        load_config(
            cli=CliOverrides(config_path=FIXTURES / "invalid_secret_literal.toml"),
            env={},
        )
    message = excinfo.value.message
    assert "qdrant.api_key" in message
    assert "密钥不允许字面量" in message
    assert "not-a-real-secret" not in message


def test_env_placeholder_required(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        MINIMAL.read_text(encoding="utf-8").replace(
            'url = "http://127.0.0.1:6333"',
            'url = "http://127.0.0.1:6333"\napi_key = "${ENV:MCPPAW_MISSING_KEY}"',
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError) as excinfo:
        load_config(cli=CliOverrides(config_path=path), env={})
    assert "MCPPAW_MISSING_KEY" in excinfo.value.message


def test_empty_secret_is_unset(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        MINIMAL.read_text(encoding="utf-8").replace(
            'url = "http://127.0.0.1:6333"',
            'url = "http://127.0.0.1:6333"\napi_key = ""',
        ),
        encoding="utf-8",
    )
    config = load_config(cli=CliOverrides(config_path=path), env={})
    assert config.qdrant.api_key is None
    assert list(iter_secret_values(config)) == []


def test_secret_not_in_repr_or_errors() -> None:
    env = {
        "MCPPAW_TEST_QDRANT_KEY": "qdrant-fake-secret",
        "MCPPAW_TEST_EMBEDDING_KEY": "embedding-fake-secret",
    }
    config = load_config_detailed(
        cli=CliOverrides(config_path=FIXTURES / "full.toml"),
        env=env,
        apply_permissions=False,
    ).config
    rendered = repr(config)
    assert "qdrant-fake-secret" not in rendered
    assert "embedding-fake-secret" not in rendered
    assert str(config.qdrant.api_key) == "**********"
    assert str(config.channels[0].api_key) == "**********"

    with pytest.raises(ConfigError) as excinfo:
        load_config(
            cli=CliOverrides(config_path=FIXTURES / "invalid_secret_literal.toml"),
            env={},
        )
    assert "not-a-real-secret" not in excinfo.value.message
