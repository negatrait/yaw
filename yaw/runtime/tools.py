"""Bounded read-only retrieval tool builders for DSPy ReAct QA, Scout, and isolated overlays."""

from __future__ import annotations

import contextlib
import contextvars
import secrets
from collections.abc import Callable, Generator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaw.retrieval as yr
from yaw.core import (
    EmbedFn,
    HydratedPassage,
    YawRuntimeError,
    format_query_for_embedding,
    is_strict_int,
)
from yaw.runtime.harvest import handle_recall_scout_and_harvest
from yaw.runtime.queries import execute_read_chunk, execute_sparse_query, read_chunk_sync, run_sparse_sync
from yaw.runtime.recall_ops import hydrate_result_passages, recall_core_sync
from yaw.runtime.state import MAX_RECALL_TOP_K, RUNTIME_TOOL_ARG_DESCS, YawRuntime

if TYPE_CHECKING:
    import sqlite3

    from yaw.retrieval import RetrievalIndex

_TOOL_SESSION_KEY: contextvars.ContextVar[str | None] = contextvars.ContextVar("_yaw_tool_session_key", default=None)


def build_dspy_tools(
    fns: Sequence[Callable[..., Any]],
    arg_descs: Sequence[dict[str, str]] = RUNTIME_TOOL_ARG_DESCS,
) -> tuple[Any, ...]:
    """Wrap retrieval callables into `dspy.Tool` instances with canonical `arg_desc` metadata."""
    import dspy

    return tuple(dspy.Tool(fn, arg_desc=desc) for fn, desc in zip(fns, arg_descs, strict=True))


def _require_query(query: str) -> str:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string.")
    return query.strip()


def _require_positive_int(val: int, label: str, max_value: int | None = None) -> int:
    if not is_strict_int(val, min_value=1, max_value=max_value):
        if max_value is None:
            raise ValueError(f"{label} must be a positive integer.")
        raise ValueError(f"{label} must be an integer between 1 and {max_value}.")
    return val


def _require_optional_positive_int(val: int | None, label: str, max_value: int | None = None) -> int | None:
    if val is None:
        return None
    return _require_positive_int(val, label, max_value)


def _run_tool_safe[T](fn: Callable[[], T]) -> T:
    try:
        return fn()
    except YawRuntimeError as exc:
        if exc.code == "INVALID_INPUT":
            raise ValueError(exc.detail) from None
        raise


def _build_sync_readonly_tools(
    *,
    chunk_size: int,
    max_chars: int | None,
    include_title: bool,
    search_runner: Callable[[str, int | None, int], str],
    sparse_runner: Callable[
        [
            str,
            int,
            int,
            int | None,
            int,
            Callable[
                [RetrievalIndex, sqlite3.Connection, Path, Path | None, Path | None, int], list[tuple[int, float]]
            ],
        ],
        tuple[HydratedPassage, ...],
    ],
    read_runner: Callable[[int, int], tuple[HydratedPassage, ...]],
) -> tuple[Callable[..., str], Callable[..., str], Callable[..., str], Callable[..., str]]:
    if max_chars is not None and not is_strict_int(max_chars, min_value=0):
        raise YawRuntimeError("INVALID_INPUT", f"max_chars must be None or a non-negative integer, got {max_chars!r}.")
    passage_budget = max(chunk_size * 2, 2000) if max_chars is None else max_chars
    read_budget = max(passage_budget * 4, 8000)

    def search_passages(query: str, top_k: int | None = None) -> str:
        """Hybrid semantic+keyword search returning explanatory-graph passages with next:/links: hop IDs."""
        q, k = _require_query(query), _require_optional_positive_int(top_k, "top_k", MAX_RECALL_TOP_K)
        return _run_tool_safe(lambda: search_runner(q, k, passage_budget))

    def lexical_grep(query: str, top_k: int = 6) -> str:
        """Exact keyword/identifier search (FTS5) over indexed passages."""
        q, k = _require_query(query), _require_positive_int(top_k, "top_k", MAX_RECALL_TOP_K)
        passages = _run_tool_safe(
            lambda: sparse_runner(
                "lexical_grep",
                k,
                0,
                None,
                passage_budget,
                lambda idx, c, _cr, _wr, _rr, rk: yr.lexical_search(idx, q, c, top_k=yr.recall_pool_k(rk)),
            )
        )
        return yr.format_passages_text(passages, include_title=include_title)

    def expand_neighbors(chunk_id: int, top_k: int = 5) -> str:
        """Fetch linked, same-section, and related neighbor passages for a chunk_id."""
        cid, k = _require_positive_int(chunk_id, "chunk_id"), _require_positive_int(top_k, "top_k", MAX_RECALL_TOP_K)
        passages = _run_tool_safe(
            lambda: sparse_runner(
                "expand_neighbors",
                k,
                1,
                cid,
                passage_budget,
                lambda idx, c, cr, wr, rr, rk: yr.expand_citation_neighbors(
                    idx, cid, corpus_root=cr, wiki_root=wr, raw_root=rr, conn=c, top_k=yr.recall_pool_k(rk)
                ),
            )
        )
        return yr.format_passages_text(passages, include_title=include_title)

    def read_chunk(chunk_id: int) -> str:
        """Read the verified passage text for a single chunk_id (bounded to prevent context overflow)."""
        cid = _require_positive_int(chunk_id, "chunk_id")
        passages = _run_tool_safe(lambda: read_runner(cid, read_budget))
        return yr.format_passages_text(passages, include_title=include_title)

    return search_passages, lexical_grep, expand_neighbors, read_chunk


@contextlib.contextmanager
def scoped_tool_session(session_key: str | None = None) -> Generator[str]:
    """Scope a unique per-episode session key for cached runtime tools."""
    key = session_key or f"qa:{secrets.token_hex(6)}"
    tok = _TOOL_SESSION_KEY.set(key)
    try:
        yield key
    finally:
        _TOOL_SESSION_KEY.reset(tok)


def make_runtime_tools(
    rt: YawRuntime,
    *,
    allow_scout: bool = False,
    max_chars: int | None = None,
    include_title: bool = False,
    _admitted: bool = False,
) -> tuple[Callable[..., str], Callable[..., str], Callable[..., str], Callable[..., str]]:
    """Build bounded read-only retrieval callables delegating through YawRuntime."""
    tools_session = f"tools:{secrets.token_hex(6)}"

    def _active_session() -> str:
        return _TOOL_SESSION_KEY.get() or tools_session

    def _search(q: str, k: int | None, budget: int) -> str:
        index, res, passages, next_titles, gen = recall_core_sync(rt, q, top_k=k, max_chars=budget, _admitted=_admitted)
        queued = handle_recall_scout_and_harvest(
            rt, q, index, res, passages, gen, allow_scout=allow_scout, session_key=_active_session()
        )
        return yr.format_passages_text(
            passages,
            index=index,
            search_result=res,
            next_titles=next_titles,
            card_queued=queued,
            include_title=include_title,
        )

    return _build_sync_readonly_tools(
        chunk_size=rt.config.chunk_size,
        max_chars=max_chars,
        include_title=include_title,
        search_runner=_search,
        sparse_runner=lambda op, k, min_size, cid, budget, rank_fn: run_sparse_sync(
            rt,
            op,
            k,
            min_size=min_size,
            rank_fn=rank_fn,
            chunk_id=cid,
            max_chars=budget,
            _admitted=_admitted,
            allow_harvest=allow_scout,
            session_key=_active_session(),
        ),
        read_runner=lambda cid, budget: read_chunk_sync(
            rt, cid, max_chars=budget, _admitted=_admitted, allow_harvest=allow_scout, session_key=_active_session()
        ),
    )


def make_isolated_readonly_tools(
    conn: sqlite3.Connection,
    index: RetrievalIndex,
    corpus_root: Path,
    wiki_root: Path | None,
    raw_root: Path | None,
    embed_fn: EmbedFn,
    task_mode: str,
    *,
    chunk_size: int = 1000,
    max_chars: int | None = None,
    include_title: bool = False,
) -> tuple[Callable[..., str], Callable[..., str], Callable[..., str], Callable[..., str]]:
    """Build bounded sync read-only retrieval callables over an isolated SQLite + RetrievalIndex overlay."""

    def _search(q: str, k: int | None, budget: int) -> str:
        if index.size == 0:
            return yr.NO_MATCHES_TEXT
        q_raw = embed_fn([format_query_for_embedding(q, task_mode)])
        q_vec = yr.normalize_embedding_batch(q_raw, expected_rows=1, expected_dim=index.dim, label="Overlay QA")[0]
        with yr.snapshot_tx(conn, require_fts=True):
            res = yr.search_index(
                index,
                q_vec,
                query_text=q,
                conn=conn,
                top_k=k,
                pool_k=yr.recall_pool_k(k),
                embed_fn=embed_fn,
                corpus_root=corpus_root,
                wiki_root=wiki_root,
                raw_root=raw_root,
                embedding_task_mode=task_mode,
            )
            passages, next_titles = hydrate_result_passages(
                conn, index, res, corpus_root, k, wiki_root, raw_root=raw_root, max_chars=budget
            )
        return yr.format_passages_text(
            passages,
            index=index,
            search_result=res,
            next_titles=next_titles,
            include_title=include_title,
        )

    return _build_sync_readonly_tools(
        chunk_size=chunk_size,
        max_chars=max_chars,
        include_title=include_title,
        search_runner=_search,
        sparse_runner=lambda _op, k, min_size, cid, budget, rank_fn: execute_sparse_query(
            conn,
            index,
            corpus_root,
            wiki_root,
            raw_root,
            k,
            min_size=min_size,
            rank_fn=rank_fn,
            chunk_id=cid,
            max_chars=budget,
        ),
        read_runner=lambda cid, budget: execute_read_chunk(
            conn, index, corpus_root, wiki_root, raw_root, cid, max_chars=budget
        ),
    )
