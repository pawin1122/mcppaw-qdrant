"""Fault-test fixtures for the lifecycle upload workflow."""

from __future__ import annotations

from pathlib import Path

import pytest

from mcppaw_qdrant.config.models import AppConfig
from tests.unit.lifecycle.conftest import (
    UploadHarness,
    build_harness,
    load_config_for,
)


@pytest.fixture
def config(tmp_path: Path) -> AppConfig:
    return load_config_for(tmp_path, dim=4)


@pytest.fixture
def harness(config: AppConfig) -> UploadHarness:
    return build_harness(config)
