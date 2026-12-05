"""Fixtures for live Qdrant / real-channel E2E tests."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Iterator

import pytest
import pytest_asyncio
from qdrant_client import QdrantClient

from tests.live.support import (
    COLLECTION_PREFIX,
    TEST_COLLECTION_PREFIX,
    LiveSettings,
    collection_name,
    delete_collection,
    live_residue,
    live_settings,
)

_QDRANT_SKIP = "live Qdrant disabled: set MCPPAW_TEST_LIVE=1 and MCPPAW_TEST_QDRANT_URL"


@pytest.fixture(scope="session")
def settings() -> LiveSettings:
    """Resolved live settings; skips when the live env is incomplete."""

    return live_settings()


@pytest.fixture(scope="session")
def qdrant_live_env() -> tuple[str, str | None]:
    """Qdrant-only live gate; keeps capability tests independent of channels."""

    if os.environ.get("MCPPAW_TEST_LIVE") != "1":
        pytest.skip(_QDRANT_SKIP)
    url = os.environ.get("MCPPAW_TEST_QDRANT_URL")
    if not url:
        pytest.skip(_QDRANT_SKIP)
    return url, os.environ.get("MCPPAW_TEST_QDRANT_API_KEY") or None


def _sync_residue(url: str, api_key: str | None) -> tuple[list[str], list[str]]:
    client = QdrantClient(
        url=url,
        api_key=api_key,
        timeout=30,
        prefer_grpc=False,
        check_compatibility=False,
    )
    try:
        names = [item.name for item in client.get_collections().collections]
    finally:
        client.close()
    return (
        sorted(name for name in names if name.startswith(COLLECTION_PREFIX)),
        sorted(name for name in names if name.startswith(TEST_COLLECTION_PREFIX)),
    )


@pytest.fixture(scope="session", autouse=True)
def live_collection_residue_guard(
    qdrant_live_env: tuple[str, str | None],
) -> Iterator[None]:
    """Fail the session if either live test prefix is non-empty before/after."""

    url, api_key = qdrant_live_env
    before = _sync_residue(url, api_key)
    assert before == ([], []), (
        f"pre-existing live test collections: e2e={before[0]}, test={before[1]}"
    )
    yield
    after = _sync_residue(url, api_key)
    assert after == ([], []), (
        f"residual live test collections: e2e={after[0]}, test={after[1]}"
    )


async def _cleanup(settings: LiveSettings, names: list[str]) -> None:
    for name in names:
        await delete_collection(settings, name)
    e2e, test = await live_residue(settings)
    assert (e2e, test) == ([], []), (
        f"residual live test collections: e2e={e2e}, test={test}"
    )


async def _assert_no_residue(settings: LiveSettings) -> None:
    e2e, test = await live_residue(settings)
    assert (e2e, test) == ([], []), (
        f"pre-existing live test collections: e2e={e2e}, test={test}"
    )


@pytest_asyncio.fixture
async def e2e_collection(settings: LiveSettings) -> AsyncIterator[str]:
    """A unique ``mcppaw_e2e_*`` collection with strict before/after residue checks."""

    await _assert_no_residue(settings)
    name = collection_name()
    try:
        yield name
    finally:
        await _cleanup(settings, [name])


@pytest_asyncio.fixture
async def e2e_collections(settings: LiveSettings) -> AsyncIterator[list[str]]:
    """Two unique collections for dual-instance isolation tests."""

    await _assert_no_residue(settings)
    names = [collection_name(), collection_name()]
    try:
        yield names
    finally:
        await _cleanup(settings, names)
