"""Sparse FTS5/neighbor/chunk runtime query entrypoints."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaw.retrieval as yr
import yaw.wiki as yw
from yaw.core import (
    HydratedPassage,
    YawRuntimeError,
    require_strict_int,
)
from yaw.runtime.harvest import harvest_navigation
from yaw.runtime.state import (
    MAX_RECALL_TOP_K,
    YawRuntime,
    get_ro_conn,
    resolve_raw_root,
    validate_text_input,
)
from yaw.runtime.status import admit_sync_read

if TYPE_CHECKING:
    import sqlite3

    from yaw.retrieval import RetrievalIndex


def execute_sparse_query(
    conn: sqlite3.Connection,
    index: RetrievalIndex,
    corpus_root: Path,
    wiki_root: Path | None,
    raw_root: Path | None,
    k: int,
    *,
    min_size: int,
    rank_fn: Callable[
        [RetrievalIndex, sqlite3.Connection, Path, Path | None, Path | None, int], list[tuple[int, float]]
    ],
    chunk_id: int | None = None,
    max_chars: int | None = None,
) -> tuple[HydratedPassage, ...]:
    """Run one FTS5 or neighbor ranking query inside a snapshot transaction and verify freshness."""
    if chunk_id is not None and index.pos_of(chunk_id) is None:
        raise YawRuntimeError("INVALID_INPUT", f"Unknown chunk_id={chunk_id}.")
    if index.size <= min_size:
        return ()
    with yr.snapshot_tx(conn, require_fts=True):
        raw = yr.hydrate_ranked_passages(
            index,
            rank_fn(index, conn, corpus_root, wiki_root, raw_root, k),
            corpus_root,
            conn=conn,
            top_k=k,
            max_chars=max_chars,
            include_island=True,
            wiki_root=wiki_root,
            raw_root=raw_root,
        )
    return yw.verify_wiki_passages_freshness(raw, corpus_root, wiki_root, raw_root=raw_root)


def run_sparse_sync(
    rt: YawRuntime,
    op_name: str,
    top_k: int,
    *,
    min_size: int,
    rank_fn: Callable[
        [RetrievalIndex, sqlite3.Connection, Path, Path | None, Path | None, int], list[tuple[int, float]]
    ],
    chunk_id: int | None = None,
    max_chars: int | None = None,
    _admitted: bool = False,
    allow_harvest: bool = True,
    session_key: str = "default",
) -> tuple[HydratedPassage, ...]:
    """Execute one admitted synchronous sparse query and optionally harvest navigation chunks."""
    k = require_strict_int(top_k, f"{op_name}(): top_k", min_value=1, max_value=MAX_RECALL_TOP_K)
    if max_chars is not None:
        require_strict_int(max_chars, f"{op_name}(): max_chars", min_value=0)
    raw_root = resolve_raw_root(rt.config)
    with admit_sync_read(rt, op_name, _admitted=_admitted) as (index, db_path, corpus_root, wiki_root):
        passages = execute_sparse_query(
            get_ro_conn(rt, db_path),
            index,
            corpus_root,
            wiki_root,
            raw_root,
            k,
            min_size=min_size,
            rank_fn=rank_fn,
            chunk_id=chunk_id,
            max_chars=max_chars,
        )
    harvest_navigation(rt, passages, allow_scout=allow_harvest, session_key=session_key)
    return passages


async def _run_sparse_payload(
    rt: YawRuntime,
    op_name: str,
    top_k: int,
    *,
    min_size: int,
    rank_fn: Callable[
        [RetrievalIndex, sqlite3.Connection, Path, Path | None, Path | None, int], list[tuple[int, float]]
    ],
    chunk_id: int | None = None,
    max_chars: int | None = None,
    _admitted: bool = False,
    session_key: str = "default",
) -> dict[str, Any]:
    passages = await asyncio.to_thread(
        run_sparse_sync,
        rt,
        op_name,
        top_k,
        min_size=min_size,
        rank_fn=rank_fn,
        chunk_id=chunk_id,
        max_chars=max_chars,
        _admitted=_admitted,
        allow_harvest=False,
        session_key=session_key,
    )
    harvest_navigation(rt, passages, allow_scout=True, session_key=session_key)
    return yr.build_recall_payload(passages)


def execute_read_chunk(
    conn: sqlite3.Connection,
    index: RetrievalIndex,
    corpus_root: Path,
    wiki_root: Path | None,
    raw_root: Path | None,
    cid: int,
    *,
    max_chars: int | None = None,
) -> tuple[HydratedPassage, ...]:
    """Hydrate one verified chunk passage from disk and verify wiki freshness."""
    if index.pos_of(cid) is None:
        raise YawRuntimeError("INVALID_INPUT", f"Unknown chunk_id={cid}.")
    raw = yr.hydrate_ranked_passages(
        index,
        [(cid, 1.0)],
        corpus_root,
        conn=conn,
        top_k=1,
        max_chars=max_chars,
        include_island=False,
        wiki_root=wiki_root,
        raw_root=raw_root,
    )
    return yw.verify_wiki_passages_freshness(raw, corpus_root, wiki_root, raw_root=raw_root)


def read_chunk_sync(
    rt: YawRuntime,
    chunk_id: int,
    *,
    max_chars: int | None = None,
    _admitted: bool = False,
    allow_harvest: bool = True,
    session_key: str = "default",
) -> tuple[HydratedPassage, ...]:
    """Hydrate one admitted chunk span synchronously and optionally harvest navigation chunks."""
    cid = require_strict_int(chunk_id, "chunk_id", min_value=1)
    if max_chars is not None:
        require_strict_int(max_chars, "read_chunk(): max_chars", min_value=0)
    raw_root = resolve_raw_root(rt.config)
    with admit_sync_read(rt, "read_chunk", _admitted=_admitted) as (index, db_path, corpus_root, wiki_root):
        passages = execute_read_chunk(
            get_ro_conn(rt, db_path),
            index,
            corpus_root,
            wiki_root,
            raw_root,
            cid,
            max_chars=max_chars,
        )
    harvest_navigation(rt, passages, allow_scout=allow_harvest, session_key=session_key)
    return passages


async def alexical_grep_payload(
    rt: YawRuntime,
    query: str,
    top_k: int = 10,
    *,
    max_chars: int | None = None,
    _admitted: bool = False,
    session_key: str = "default",
) -> dict[str, Any]:
    """Run zero-embedder FTS5 lexical grep asynchronously and return the canonical sparse slip payload."""
    q = validate_text_input(query, "Query")
    return await _run_sparse_payload(
        rt,
        "lexical_grep",
        top_k,
        min_size=0,
        rank_fn=lambda idx, c, _cr, _wr, _rr, k: yr.lexical_search(idx, q, c, top_k=yr.recall_pool_k(k)),
        max_chars=max_chars,
        _admitted=_admitted,
        session_key=session_key,
    )


async def aexpand_neighbors_payload(
    rt: YawRuntime,
    chunk_id: int,
    *,
    top_k: int = 6,
    max_chars: int | None = None,
    _admitted: bool = False,
    session_key: str = "default",
) -> dict[str, Any]:
    """Expand citation, lexical, semantic, and AST-island neighbors for `chunk_id` asynchronously."""
    cid = require_strict_int(chunk_id, "chunk_id", min_value=1)
    return await _run_sparse_payload(
        rt,
        "expand_neighbors",
        top_k,
        min_size=1,
        chunk_id=cid,
        rank_fn=lambda idx, c, cr, wr, rr, k: yr.expand_citation_neighbors(
            idx, cid, corpus_root=cr, wiki_root=wr, raw_root=rr, conn=c, top_k=yr.recall_pool_k(k)
        ),
        max_chars=max_chars,
        _admitted=_admitted,
        session_key=session_key,
    )


async def aread_chunk_payload(
    rt: YawRuntime,
    chunk_id: int,
    *,
    max_chars: int | None = None,
    _admitted: bool = False,
    session_key: str = "default",
) -> dict[str, Any]:
    """Hydrate the verified disk span for `chunk_id` and return the canonical sparse slip payload."""
    passages = await asyncio.to_thread(
        read_chunk_sync,
        rt,
        chunk_id,
        max_chars=max_chars,
        _admitted=_admitted,
        allow_harvest=False,
        session_key=session_key,
    )
    harvest_navigation(rt, passages, allow_scout=True, session_key=session_key)
    return yr.build_recall_payload(passages)
