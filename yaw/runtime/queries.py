"""Async recall, sparse FTS5/neighbor/chunk queries, and wiki write/read runtime entrypoints."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import secrets
from collections import deque
from collections.abc import Callable, Generator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaw.retrieval as yr
import yaw.wiki as yw
from yaw.core import (
    ChunkPointer,
    EmbedFn,
    HydratedPassage,
    YawRuntimeError,
    format_query_for_embedding,
    get_logger,
    is_strict_int,
    is_wiki_rel_path,
    make_raw_rel_path,
    normalize_ast_heading,
    require_strict_int,
)

from .scout import await_wiki_paths_synced, is_wiki_card_synced, write_validated_wiki_card
from .state import (
    MAX_RECALL_TOP_K,
    ScoutQueueItem,
    YawRuntime,
    admit_runtime_read,
    admit_sync_read,
    call_on_loop,
    ensure_async_primitives,
    ensure_ready,
    get_retrieval_index,
    get_ro_conn,
    reload_retrieval_index,
    resolve_raw_root,
    resolve_rt_paths,
    resolve_wiki_root,
    validate_optional_timeout,
    validate_text_input,
)
from .state import (
    RUNTIME_TOOL_ARG_DESCS as RUNTIME_TOOL_ARG_DESCS,
)

if TYPE_CHECKING:
    import sqlite3

    import numpy as np
    from numpy.typing import NDArray

    from yaw.retrieval import RetrievalIndex, SearchResult, SentenceRescorePlan


async def _aembed_texts(rt: YawRuntime, embed_sem: asyncio.Semaphore, texts: list[str]) -> NDArray[np.float32]:
    from yaw.pipeline import DspyBatchEmbedder

    if isinstance(rt.embed_fn, DspyBatchEmbedder):
        return await rt.embed_fn.acall(texts)
    import numpy as np

    async with embed_sem:
        return np.asarray(await asyncio.to_thread(rt.embed_fn, texts), dtype=np.float32)


def _hydrate_result_passages(
    conn: sqlite3.Connection,
    index: RetrievalIndex,
    res: SearchResult,
    corpus_root: Path,
    top_k: int,
    wiki_root: Path | None,
    *,
    raw_root: Path | None = None,
    max_chars: int | None = None,
) -> tuple[tuple[HydratedPassage, ...], dict[int, str]]:
    raw = yr.hydrate_ranked_passages(
        index,
        res.ranked,
        corpus_root,
        conn=conn,
        top_k=top_k,
        max_chars=max_chars,
        include_island=True,
        wiki_root=wiki_root,
        raw_root=raw_root,
    )
    return yw.verify_wiki_passages_freshness(raw, corpus_root, wiki_root, raw_root=raw_root), yr.fetch_chunk_titles(
        conn, index, [c for c, _ in res.next_candidates]
    )


def _hydrate_keff_passages(
    rt: YawRuntime,
    db_path: Path,
    index: RetrievalIndex,
    prepared: SentenceRescorePlan,
    res: SearchResult,
    corpus_root: Path,
    top_k: int,
    wiki_root: Path | None,
    *,
    raw_root: Path | None = None,
    max_chars: int | None = None,
) -> tuple[tuple[HydratedPassage, ...], dict[int, str]]:
    deduped = yr.dedup_ranked_positions(index, res.ranked, limit=top_k, include_island=True)
    if not deduped:
        return (), {}
    ptr_by_pos = dict(prepared.ptr_by_pos)
    missing_pos = [pos for pos, _, _ in deduped if pos not in ptr_by_pos]
    next_cids = [c for c, _ in res.next_candidates]
    next_titles: dict[int, str] = {}
    if missing_pos or next_cids:
        conn = get_ro_conn(rt, db_path)
        with yr.snapshot_tx(conn, require_fts=False):
            if missing_pos:
                ptr_by_pos.update(yr.fetch_chunk_pointers(conn, index, missing_pos, strict=False))
            if next_cids:
                next_titles = yr.fetch_chunk_titles(conn, index, next_cids)
    file_cache = prepared.hydrated_files
    raw: list[HydratedPassage] = []
    for pos, _cid, score in deduped:
        if (ptr := ptr_by_pos.get(pos)) is None:
            fallback_ptr = ChunkPointer(
                chunk_id=int(index.chunk_ids[pos]),
                rel_path=index.rel_path_at(pos),
                source_hash="",
                start_line=int(index.start_line[pos]),
                end_line=int(index.end_line[pos]),
                char_start=int(index.char_start[pos]),
                char_end=int(index.char_end[pos]),
                ast_island_start=int(index.ast_island_start[pos]),
                ast_island_end=int(index.ast_island_end[pos]),
            )
            raw.append(HydratedPassage(fallback_ptr, "", float(score), stale_on_disk=True))
            continue
        raw.append(
            yr.hydrate_passage(
                ptr,
                corpus_root,
                score=score,
                max_chars=max_chars,
                include_island=True,
                file_cache=file_cache,
                path_cache=index.resolved_path_cache,
                wiki_root=wiki_root,
                raw_root=raw_root,
            )
        )
    return yw.verify_wiki_passages_freshness(raw, corpus_root, wiki_root, raw_root=raw_root), next_titles


async def _arecall_core(
    rt: YawRuntime,
    query: str,
    *,
    top_k: int = 5,
    max_chars: int | None = None,
    fast: bool = False,
    _admitted: bool = False,
) -> tuple[RetrievalIndex, SearchResult | None, tuple[HydratedPassage, ...], dict[int, str], int]:
    q = validate_text_input(query, "Query")
    require_strict_int(top_k, "recall(): top_k", min_value=1, max_value=MAX_RECALL_TOP_K)
    if max_chars is not None:
        require_strict_int(max_chars, "recall(): max_chars", min_value=0)
    if not isinstance(fast, bool):
        raise YawRuntimeError("INVALID_INPUT", "recall(): fast must be a bool.")
    task_mode = rt.config.embedding_task_mode
    raw_root = resolve_raw_root(rt.config)
    async with admit_runtime_read(rt, "recall", _admitted=_admitted) as (_, db_path, corpus_root, wiki_root):
        with rt.index_lock:
            index, gen = rt.retrieval_index, rt.index_generation
        if index.size == 0:
            return index, None, (), {}, gen
        _, embed_sem, _ = ensure_async_primitives(rt)
        raw_emb = await _aembed_texts(rt, embed_sem, [format_query_for_embedding(q, task_mode)])
        q_vec = raw_emb[0] if raw_emb.ndim == 2 else raw_emb.reshape(-1)

        def _prepare() -> tuple[SearchResult | SentenceRescorePlan, tuple[HydratedPassage, ...] | None, dict[int, str]]:
            conn = get_ro_conn(rt, db_path)
            with yr.snapshot_tx(conn, require_fts=True):
                prepared = yr.prepare_search_rescore(
                    index,
                    q_vec,
                    query_text=q,
                    conn=conn,
                    top_k=top_k,
                    pool_k=yr.recall_pool_k(top_k),
                    corpus_root=None if fast else corpus_root,
                    wiki_root=wiki_root,
                    raw_root=raw_root,
                    embedding_task_mode=task_mode,
                    strict=False,
                )
                if isinstance(prepared, yr.SentenceRescorePlan):
                    return prepared, None, {}
                return prepared, *_hydrate_result_passages(
                    conn, index, prepared, corpus_root, top_k, wiki_root, raw_root=raw_root, max_chars=max_chars
                )

        prepared, passages, next_titles = await asyncio.to_thread(_prepare)
        if isinstance(prepared, yr.SentenceRescorePlan):
            sent_vecs = await _aembed_texts(rt, embed_sem, list(prepared.formatted_sentences))

            def _finalize() -> tuple[SearchResult, tuple[HydratedPassage, ...], dict[int, str]]:
                res = yr.finalize_search_rescore(index, prepared, sent_vecs)
                return res, *_hydrate_keff_passages(
                    rt,
                    db_path,
                    index,
                    prepared,
                    res,
                    corpus_root,
                    top_k,
                    wiki_root,
                    raw_root=raw_root,
                    max_chars=max_chars,
                )

            res, hydrated, final_titles = await asyncio.to_thread(_finalize)
            return index, res, hydrated, final_titles, gen
        assert passages is not None
        return index, prepared, passages, next_titles, gen


def _build_scout_tail_candidates(
    passages: Sequence[HydratedPassage], res: SearchResult | None
) -> tuple[tuple[int, float], ...]:
    if res is None:
        return ()
    top_ids = {hp.pointer.chunk_id for hp in passages}
    tail: list[tuple[int, float]] = []
    seen: set[int] = set(top_ids)
    for cid, sc in (*res.next_candidates, *res.ranked[:20]):
        if cid not in seen:
            tail.append((cid, sc))
            seen.add(cid)
            if len(tail) >= 15:
                break
    return tuple(tail)


def _put_scout_item_on_loop(
    rt: YawRuntime, item: ScoutQueueItem, norm_q: str, harvest_key: tuple[str, frozenset[int]] | None = None
) -> bool:
    q = rt.scout_queue
    if q is None:
        with rt.state_lock:
            if rt.scout_seen_gen == item[3]:
                if harvest_key is not None:
                    rt.nav_seen_harvests.discard(harvest_key)
                else:
                    rt.scout_seen_queries.discard(norm_q)
        return False
    try:
        q.put_nowait(item)
    except asyncio.QueueFull:
        get_logger("yaw.runtime").warning("Scout queue full (maxsize=%d); skipped query.", q.maxsize)
        with rt.state_lock:
            if rt.scout_seen_gen == item[3]:
                if harvest_key is not None:
                    rt.nav_seen_harvests.discard(harvest_key)
                else:
                    rt.scout_seen_queries.discard(norm_q)
        return False
    return True


def _enqueue_scout_query(
    rt: YawRuntime,
    stripped_q: str,
    passages: tuple[HydratedPassage, ...],
    tail_cands: tuple[tuple[int, float], ...],
    gen: int,
    *,
    extra_ids: frozenset[int] | None = None,
) -> bool:
    norm_q = stripped_q.casefold()
    harvest_key = (norm_q, extra_ids) if (extra_ids is not None and len(extra_ids) > 0) else None
    with rt.index_lock:
        current_gen = rt.index_generation
    with rt.state_lock:
        if rt.scout_queue is None or rt.stop_event.is_set() or rt.lifecycle != "ready":
            return False
        if gen != current_gen or gen < rt.scout_seen_gen:
            return False
        if gen > rt.scout_seen_gen:
            rt.scout_seen_queries.clear()
            rt.nav_seen_harvests.clear()
            rt.scout_seen_gen = gen
        if harvest_key is not None:
            if harvest_key in rt.nav_seen_harvests:
                return False
            rt.nav_seen_harvests.add(harvest_key)
        else:
            if norm_q in rt.scout_seen_queries:
                return False
            rt.scout_seen_queries.add(norm_q)
        loop = rt.async_loop
    item: ScoutQueueItem = (stripped_q, passages, tail_cands, gen, None)
    try:
        running_loop = asyncio.get_running_loop()
    except RuntimeError:
        running_loop = None
    if loop is None or running_loop is loop:
        return _put_scout_item_on_loop(rt, item, norm_q, harvest_key)
    try:
        loop.call_soon_threadsafe(_put_scout_item_on_loop, rt, item, norm_q, harvest_key)
    except RuntimeError:
        with rt.state_lock:
            if rt.scout_seen_gen == gen:
                if harvest_key is not None:
                    rt.nav_seen_harvests.discard(harvest_key)
                else:
                    rt.scout_seen_queries.discard(norm_q)
        return False
    return True


def _record_recall_for_harvest(
    rt: YawRuntime,
    index: RetrievalIndex,
    stripped_q: str,
    res: SearchResult | None,
    passages: tuple[HydratedPassage, ...],
    tail_cands: tuple[tuple[int, float], ...],
    gen: int,
    *,
    session_key: str = "default",
) -> None:
    if not passages:
        return
    with rt.index_lock:
        current_gen = rt.index_generation
    if gen != current_gen:
        return
    if len(passages) >= 5:
        top5_cids = tuple(hp.pointer.chunk_id for hp in passages[:5])
    elif res is not None and res.ranked:
        top5_cids = tuple(
            cid for _, cid, _ in yr.dedup_ranked_positions(index, res.ranked, limit=5, include_island=True)
        )
    else:
        top5_cids = tuple(hp.pointer.chunk_id for hp in passages[:5])
    with rt.state_lock:
        bucket = rt.nav_recent_recalls.get(session_key)
        if bucket is None:
            while len(rt.nav_recent_recalls) >= 64:
                rt.nav_recent_recalls.pop(next(iter(rt.nav_recent_recalls)))
            bucket = deque(maxlen=8)
            rt.nav_recent_recalls[session_key] = bucket
        bucket.append((stripped_q, top5_cids, passages, tail_cands, gen))


def _harvest_navigation(
    rt: YawRuntime, passages: Sequence[HydratedPassage], *, allow_scout: bool = True, session_key: str = "default"
) -> None:
    if not allow_scout or not passages:
        return
    nav_cids = tuple(
        hp.pointer.chunk_id
        for hp in passages
        if yw.is_fresh_passage(hp) and not is_wiki_rel_path(hp.pointer.rel_posix_path)
    )
    if not nav_cids:
        return
    with rt.index_lock:
        current_gen = rt.index_generation
    with rt.state_lock:
        bucket = rt.nav_recent_recalls.get(session_key)
        recent = (
            next((entry for entry in reversed(bucket) if entry[4] == current_gen), None) if bucket is not None else None
        )
    if recent is None:
        return
    rec_q, top5_cids, rec_passages, rec_tail, rec_gen = recent
    top5_set = frozenset(top5_cids)
    discovered = tuple(cid for cid in nav_cids if cid not in top5_set)
    if not discovered:
        return
    with rt.state_lock:
        rt.nav_harvested.append((rec_q, top5_cids, discovered))
        if rt.scout_queue is None or rt.stop_event.is_set() or rt.lifecycle != "ready":
            return
    seen_tail: set[int] = {hp.pointer.chunk_id for hp in rec_passages}
    merged_tail: list[tuple[int, float]] = []
    for cid, sc in (*((c, 1.0) for c in discovered), *rec_tail):
        if cid not in seen_tail:
            merged_tail.append((cid, sc))
            seen_tail.add(cid)
            if len(merged_tail) >= 15:
                break
    _enqueue_scout_query(rt, rec_q, rec_passages, tuple(merged_tail), rec_gen, extra_ids=frozenset(discovered))


def _handle_recall_scout_and_harvest(
    rt: YawRuntime,
    query: str,
    index: RetrievalIndex,
    res: SearchResult | None,
    passages: tuple[HydratedPassage, ...],
    gen: int,
    *,
    allow_scout: bool,
    session_key: str = "default",
) -> bool:
    if not allow_scout:
        return False
    stripped_q = query.strip()
    tail_cands = _build_scout_tail_candidates(passages, res)
    _record_recall_for_harvest(rt, index, stripped_q, res, passages, tail_cands, gen, session_key=session_key)
    if rt.scout_queue is not None and yw.should_queue_scout(res, passages, query=stripped_q, index=index):
        return _enqueue_scout_query(rt, stripped_q, passages, tail_cands, gen)
    return False


async def arecall_payload(
    rt: YawRuntime,
    query: str,
    *,
    top_k: int = 5,
    allow_scout: bool = True,
    max_chars: int | None = None,
    fast: bool = False,
    _admitted: bool = False,
    session_key: str = "default",
) -> dict[str, Any]:
    """Execute asynchronous zero-LLM recall, queue deduplicated scouting, and build the canonical slip."""
    index, res, passages, next_titles, gen = await _arecall_core(
        rt, query, top_k=top_k, max_chars=max_chars, fast=fast, _admitted=_admitted
    )
    card_queued = _handle_recall_scout_and_harvest(
        rt, query, index, res, passages, gen, allow_scout=allow_scout and not fast, session_key=session_key
    )
    return yr.build_recall_payload(
        passages, index=index, search_result=res, next_titles=next_titles, card_queued=card_queued
    )


def _execute_sparse_query(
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


def _run_sparse_sync(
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
    k = require_strict_int(top_k, f"{op_name}(): top_k", min_value=1, max_value=MAX_RECALL_TOP_K)
    if max_chars is not None:
        require_strict_int(max_chars, f"{op_name}(): max_chars", min_value=0)
    raw_root = resolve_raw_root(rt.config)
    with admit_sync_read(rt, op_name, _admitted=_admitted) as (index, db_path, corpus_root, wiki_root):
        passages = _execute_sparse_query(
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
    _harvest_navigation(rt, passages, allow_scout=allow_harvest, session_key=session_key)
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
        _run_sparse_sync,
        rt,
        op_name,
        top_k,
        min_size=min_size,
        rank_fn=rank_fn,
        chunk_id=chunk_id,
        max_chars=max_chars,
        _admitted=_admitted,
        session_key=session_key,
    )
    return yr.build_recall_payload(passages)


def _execute_read_chunk(
    conn: sqlite3.Connection,
    index: RetrievalIndex,
    corpus_root: Path,
    wiki_root: Path | None,
    raw_root: Path | None,
    cid: int,
    *,
    max_chars: int | None = None,
) -> tuple[HydratedPassage, ...]:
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


def _read_chunk_sync(
    rt: YawRuntime,
    chunk_id: int,
    *,
    max_chars: int | None = None,
    _admitted: bool = False,
    allow_harvest: bool = True,
    session_key: str = "default",
) -> tuple[HydratedPassage, ...]:
    cid = require_strict_int(chunk_id, "chunk_id", min_value=1)
    if max_chars is not None:
        require_strict_int(max_chars, "read_chunk(): max_chars", min_value=0)
    raw_root = resolve_raw_root(rt.config)
    with admit_sync_read(rt, "read_chunk", _admitted=_admitted) as (index, db_path, corpus_root, wiki_root):
        passages = _execute_read_chunk(
            get_ro_conn(rt, db_path),
            index,
            corpus_root,
            wiki_root,
            raw_root,
            cid,
            max_chars=max_chars,
        )
    _harvest_navigation(rt, passages, allow_scout=allow_harvest, session_key=session_key)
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
    return yr.build_recall_payload(
        await asyncio.to_thread(
            _read_chunk_sync, rt, chunk_id, max_chars=max_chars, _admitted=_admitted, session_key=session_key
        )
    )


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
    search_runner: Callable[[str, int, int], str],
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

    def search_passages(query: str, top_k: int = 5) -> str:
        """Hybrid semantic+keyword search returning ranked passages with next:/links: hop IDs."""
        q, k = _require_query(query), _require_positive_int(top_k, "top_k", MAX_RECALL_TOP_K)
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


_TOOL_SESSION_KEY: contextvars.ContextVar[str | None] = contextvars.ContextVar("_yaw_tool_session_key", default=None)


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

    def _search(q: str, k: int, budget: int) -> str:
        index, res, passages, next_titles, gen = call_on_loop(
            rt, _arecall_core(rt, q, top_k=k, max_chars=budget, _admitted=_admitted)
        )
        queued = _handle_recall_scout_and_harvest(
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
        sparse_runner=lambda op, k, min_size, cid, budget, rank_fn: _run_sparse_sync(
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
        read_runner=lambda cid, budget: _read_chunk_sync(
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

    def _search(q: str, k: int, budget: int) -> str:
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
            passages, next_titles = _hydrate_result_passages(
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
        sparse_runner=lambda _op, k, min_size, cid, budget, rank_fn: _execute_sparse_query(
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
        read_runner=lambda cid, budget: _execute_read_chunk(
            conn, index, corpus_root, wiki_root, raw_root, cid, max_chars=budget
        ),
    )


async def _wait_for_path_synced(
    rt: YawRuntime,
    *,
    expected_rel: str,
    changed: bool,
    wait_for_sync: bool,
    sync_timeout: float,
    wait_evt: asyncio.Event,
) -> bool:
    from yaw.pipeline import aupdate_pipeline_once

    if not rt.pipeline.live and changed:
        await aupdate_pipeline_once(rt.pipeline)
        await asyncio.to_thread(reload_retrieval_index, rt)
    if rt.pipeline.live and wait_for_sync:
        return await await_wiki_paths_synced(rt, (expected_rel,), float(sync_timeout), wait_evt)
    db_path, corpus_root, wiki_root = resolve_rt_paths(rt)
    raw_root = resolve_raw_root(rt.config)
    return await asyncio.to_thread(
        lambda: is_wiki_card_synced(
            get_ro_conn(rt, db_path),
            get_retrieval_index(rt),
            expected_rel,
            corpus_root,
            wiki_root,
            raw_root=raw_root,
        )
    )


async def write_wiki_and_sync(
    rt: YawRuntime,
    *,
    slug: str,
    title: str,
    body: str,
    source_chunk_ids: Sequence[int] = (),
    relations: Sequence[Mapping[str, Any]] = (),
    kind: str = "note",
    wait_for_sync: bool = True,
    sync_timeout: float = 30.0,
) -> dict[str, Any]:
    """Validate sources, persist a wiki card under `wiki_root`, and reactively sync `RetrievalIndex`."""
    if not isinstance(wait_for_sync, bool):
        raise YawRuntimeError("INVALID_INPUT", "write_wiki_and_sync(): wait_for_sync must be a bool.")
    validate_optional_timeout(sync_timeout, "write_wiki_and_sync(): sync_timeout", allow_none=False)
    wait_evt = asyncio.Event()
    rt.reconcile_waiters.add(wait_evt)
    try:
        clean_slug, expected_rel, card_path, changed = await write_validated_wiki_card(
            rt,
            slug=slug,
            title=title,
            body=body,
            source_chunk_ids=source_chunk_ids,
            relations=relations,
            kind=kind,
        )
        synced = await _wait_for_path_synced(
            rt,
            expected_rel=expected_rel,
            changed=changed,
            wait_for_sync=wait_for_sync,
            sync_timeout=float(sync_timeout),
            wait_evt=wait_evt,
        )
    finally:
        rt.reconcile_waiters.discard(wait_evt)
    return {
        "slug": clean_slug,
        "rel_path": expected_rel,
        "path": str(card_path),
        "changed": changed,
        "synced": synced,
        "card_queued": not synced,
    }


async def write_raw_and_sync(
    rt: YawRuntime,
    *,
    slug: str,
    title: str,
    body: str,
    kind: str = "note",
    wait_for_sync: bool = False,
    sync_timeout: float = 30.0,
) -> dict[str, Any]:
    """Persist a secret-redacted raw note under `raw_root` and optionally await `RetrievalIndex` sync."""
    if not isinstance(wait_for_sync, bool):
        raise YawRuntimeError("INVALID_INPUT", "write_raw_and_sync(): wait_for_sync must be a bool.")
    validate_optional_timeout(sync_timeout, "write_raw_and_sync(): sync_timeout", allow_none=False)
    try:
        clean_slug = yw.validate_wiki_slug(slug)
    except ValueError as exc:
        raise YawRuntimeError("INVALID_INPUT", str(exc)) from exc
    clean_title = normalize_ast_heading(validate_text_input(title, "Raw title"))
    if not clean_title:
        raise YawRuntimeError("INVALID_INPUT", "write_raw_and_sync(): Raw title must not be empty.")
    clean_body = validate_text_input(body, "Raw body")
    clean_kind = validate_text_input(kind, "Raw kind")
    ensure_ready(rt)
    if (raw_root := resolve_raw_root(rt.config)) is None:
        raise YawRuntimeError("INVALID_INPUT", "write_raw_and_sync(): YawConfig.raw_root must be configured.")
    expected_rel = make_raw_rel_path(f"{clean_slug}.md")
    wait_evt = asyncio.Event()
    rt.reconcile_waiters.add(wait_evt)
    try:
        try:
            note_path, changed = await asyncio.to_thread(
                yw.write_raw_note, raw_root, clean_slug, clean_title, clean_body, kind=clean_kind
            )
        except ValueError as exc:
            raise YawRuntimeError("INVALID_INPUT", str(exc)) from exc
        synced = await _wait_for_path_synced(
            rt,
            expected_rel=expected_rel,
            changed=changed,
            wait_for_sync=wait_for_sync,
            sync_timeout=float(sync_timeout),
            wait_evt=wait_evt,
        )
    finally:
        rt.reconcile_waiters.discard(wait_evt)
    return {
        "slug": clean_slug,
        "rel_path": expected_rel,
        "path": str(note_path),
        "changed": changed,
        "synced": synced,
        "card_queued": not synced,
    }


def list_wiki_entries(rt: YawRuntime) -> list[dict[str, Any]]:
    """Return parsed metadata entries for all active wiki cards under `wiki_root`."""
    ensure_ready(rt)
    if (wiki_root := resolve_wiki_root(rt.config)) is None:
        return []
    return yw.list_wiki_cards(wiki_root)


def read_wiki_entry(rt: YawRuntime, slug: str) -> str:
    """Read LF-normalized Markdown content for a validated wiki card slug under `wiki_root`."""
    try:
        clean_slug = yw.validate_wiki_slug(slug)
    except ValueError as exc:
        raise YawRuntimeError("INVALID_INPUT", str(exc)) from exc
    ensure_ready(rt)
    if (wiki_root := resolve_wiki_root(rt.config)) is None:
        raise YawRuntimeError("INVALID_INPUT", "read_wiki_entry(): YawConfig.wiki_root must be configured.")
    return yw.read_wiki_card(wiki_root, clean_slug)
