"""Default parameter resolution and budget entry points.

The numeric defaults for ``chunk.*`` live here; the
``retrieval.*``/``rerank.*``/``request.*`` defaults are imported from
``config.models`` (single source, no duplicated numbers). All functions are
pure: no environment access, no network, no clock. Invalid values raise
``ValueError``; only the ``score_threshold``/distance rule raises ``ConfigError``
as fixed by the configuration contract.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from mcppaw_qdrant.config.models import (
    DEFAULT_FIND_LIMIT,
    DEFAULT_LIST_LIMIT,
    DEFAULT_LIST_TIE_BUFFER,
    DEFAULT_MAX_QUERY_CHARS,
    DEFAULT_RERANK_CANDIDATE_LIMIT,
    DEFAULT_RETRIEVAL_CANDIDATE_LIMIT,
    DEFAULT_RETRIEVAL_TOP_K,
    DEFAULT_SCAN_LIMIT,
)
from mcppaw_qdrant.config.models import (
    default_config_path as default_config_path,
)
from mcppaw_qdrant.config.models import (
    default_log_path as default_log_path,
)
from mcppaw_qdrant.config.models import (
    effective_upload_timeout_ms as effective_upload_timeout_ms,
)
from mcppaw_qdrant.domain.enums import ChunkStrategy, DistanceMetric
from mcppaw_qdrant.domain.models import ChunkParams, RetrievalParams
from mcppaw_qdrant.runtime.errors import ConfigError, ErrorCode, render_message

if TYPE_CHECKING:
    from mcppaw_qdrant.config.models import (
        AppConfig,
        ChunkConfig,
        RerankConfig,
        RetrievalConfig,
    )

_DEFAULT_CHUNK_SIZE = 800
_DEFAULT_CHUNK_OVERLAP = 120
_DEFAULT_CHUNK_MIN = 100
_DEFAULT_CHUNK_MAX = 2000
_DEFAULT_CHUNK_SEPARATORS: tuple[str, ...] = (
    "\n\n",
    "\n",
    "。",
    "！",
    "？",
    "；",
    ". ",
    "! ",
    "? ",
    "; ",
)
_SEPARATOR_MAX_ITEMS = 16
_SEPARATOR_MAX_TOTAL_CHARS = 64
_UPLOAD_TOOL_NAMES = frozenset({"upload_document", "add_text"})


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def resolve_chunk_params(cfg: ChunkConfig) -> ChunkParams:
    """Resolve null ``chunk.*`` values to the frozen defaults and cross-check."""
    strategy = ChunkStrategy.AUTO if cfg.strategy is None else cfg.strategy
    size = _DEFAULT_CHUNK_SIZE if cfg.size is None else cfg.size
    overlap = _DEFAULT_CHUNK_OVERLAP if cfg.overlap is None else cfg.overlap
    min_size = _DEFAULT_CHUNK_MIN if cfg.min_size is None else cfg.min_size
    max_size = _DEFAULT_CHUNK_MAX if cfg.max_size is None else cfg.max_size
    separators = _DEFAULT_CHUNK_SEPARATORS if cfg.separators is None else tuple(cfg.separators)

    _require(100 <= size <= 2000, "chunk.size must be in [100, 2000]")
    _require(0 <= overlap <= 400, "chunk.overlap must be in [0, 400]")
    _require(overlap < size, "chunk.overlap must be < chunk.size")
    _require(20 <= min_size <= size, "chunk.min_size must be in [20, chunk.size]")
    _require(size <= max_size <= 4000, "chunk.max_size must be in [chunk.size, 4000]")
    _require(bool(separators), "chunk.separators must not be empty")
    _require(
        len(separators) <= _SEPARATOR_MAX_ITEMS,
        f"chunk.separators must have at most {_SEPARATOR_MAX_ITEMS} items",
    )
    _require(
        all(separator for separator in separators),
        "chunk.separators items must not be empty",
    )
    total_separator_chars = sum(len(separator) for separator in separators)
    _require(
        total_separator_chars <= _SEPARATOR_MAX_TOTAL_CHARS,
        "chunk.separators total length must be <= 64 code points",
    )
    return ChunkParams(
        strategy=strategy,
        size=size,
        overlap=overlap,
        min_size=min_size,
        max_size=max_size,
        separators=separators,
    )


def resolve_retrieval_params(
    cfg: RetrievalConfig,
    rerank: RerankConfig,
    *,
    distance: DistanceMetric,
) -> RetrievalParams:
    """Resolve null ``retrieval.*`` values and validate C >= N >= k.

    ``score_threshold`` is only valid with the Cosine distance; any other
    non-null combination raises ``ConfigError`` with
    ``field="retrieval.score_threshold"`` .
    """
    candidate_limit = (
        DEFAULT_RETRIEVAL_CANDIDATE_LIMIT if cfg.candidate_limit is None else cfg.candidate_limit
    )
    top_k = DEFAULT_RETRIEVAL_TOP_K if cfg.top_k is None else cfg.top_k
    rerank_limit = (
        DEFAULT_RERANK_CANDIDATE_LIMIT
        if rerank.candidate_limit is None
        else rerank.candidate_limit
    )
    max_query_chars = (
        DEFAULT_MAX_QUERY_CHARS if cfg.max_query_chars is None else cfg.max_query_chars
    )
    find_limit = DEFAULT_FIND_LIMIT if cfg.find_limit is None else cfg.find_limit
    list_limit = DEFAULT_LIST_LIMIT if cfg.list_limit is None else cfg.list_limit
    scan_limit = DEFAULT_SCAN_LIMIT if cfg.scan_limit is None else cfg.scan_limit
    list_tie_buffer = (
        DEFAULT_LIST_TIE_BUFFER if cfg.list_tie_buffer is None else cfg.list_tie_buffer
    )
    score_threshold = cfg.score_threshold

    _require(1 <= candidate_limit <= 200, "retrieval.candidate_limit must be in [1, 200]")
    _require(1 <= top_k <= 50, "retrieval.top_k must be in [1, 50]")
    _require(1 <= rerank_limit <= 100, "rerank.candidate_limit must be in [1, 100]")
    _require(1 <= max_query_chars <= 4000, "retrieval.max_query_chars must be in [1, 4000]")
    _require(1 <= find_limit <= 100, "retrieval.find_limit must be in [1, 100]")
    _require(1 <= list_limit <= 100, "retrieval.list_limit must be in [1, 100]")
    _require(100 <= scan_limit <= 100000, "retrieval.scan_limit must be in [100, 100000]")
    _require(16 <= list_tie_buffer <= 10000, "retrieval.list_tie_buffer must be in [16, 10000]")
    _require(
        candidate_limit >= rerank_limit >= top_k,
        "candidate_limit >= rerank.candidate_limit >= top_k is required",
    )
    _require(
        rerank_limit <= rerank.max_documents,
        "rerank.candidate_limit must be <= rerank.max_documents",
    )
    if score_threshold is not None:
        _require(-1.0 <= score_threshold <= 1.0, "retrieval.score_threshold must be in [-1, 1]")
        if distance != DistanceMetric.COSINE:
            field = "retrieval.score_threshold"
            raise ConfigError(
                render_message(ErrorCode.CONFIG_INVALID, field=field),
                field=field,
            )
    return RetrievalParams(
        candidate_limit=candidate_limit,
        top_k=top_k,
        score_threshold=score_threshold,
        max_query_chars=max_query_chars,
        find_limit=find_limit,
        list_limit=list_limit,
        scan_limit=scan_limit,
        list_tie_buffer=list_tie_buffer,
    )


def select_tool_budget(
    cfg: AppConfig, tool_name: str
) -> tuple[int, Literal["tool", "total"]]:
    """Return ``(effective_ms, deadline_source)`` for *tool_name*."""
    if tool_name in _UPLOAD_TOOL_NAMES:
        budget = effective_upload_timeout_ms(cfg.request)
    else:
        budget = cfg.request.timeout_ms
    total = cfg.request.total_timeout_ms
    if total < budget:
        return (total, "total")
    return (budget, "tool")
