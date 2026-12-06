"""Sync and async 1-HTTP zero-LLM recall core and single-snapshot passage hydration."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaw.retrieval as yr
import yaw.wiki as yw
from yaw.core import (
    ChunkPointer,
    HydratedPassage,
    YawRuntimeError,
    format_query_for_embedding,
    require_strict_int,
)
from yaw.runtime.harvest import handle_recall_scout_and_harvest
from yaw.runtime.state import (
    MAX_RECALL_TOP_K,
    YawRuntime,
    aembed_texts,
    embed_texts_sync,
    get_ro_conn,
    resolve_raw_root,
    validate_text_input,
)
from yaw.runtime.status import admit_runtime_read, admit_sync_read

if TYPE_CHECKING:
    import sqlite3

    import numpy as np
    from numpy.typing import NDArray

    from yaw.retrieval import FileCache, RetrievalIndex, SearchResult


def _resolve_hydrate_k(res: SearchResult, top_k: int | None) -> int:
    hyd_k = res.explanatory_k if res.explanatory_k > 0 else (top_k if top_k is not None else 1)
    return min(hyd_k, top_k) if top_k is not None else hyd_k


def _select_with_stale_backfill(
    hyd_k: int, cap_k: int, verified_full: tuple[HydratedPassage, ...]
) -> tuple[HydratedPassage, ...]:
    kept: list[HydratedPassage] = []
    fresh_cnt = 0
    for hp in verified_full[:cap_k]:
        kept.append(hp)
        if not hp.stale_on_disk:
            fresh_cnt += 1
            if fresh_cnt >= hyd_k:
                break
    return tuple(kept)


def _resolve_next_titles(
    conn: sqlite3.Connection,
    index: RetrievalIndex,
    res: SearchResult,
    ptr_by_pos: Mapping[int, ChunkPointer] | None,
) -> dict[int, str]:
    next_cids = [c for c, _ in res.next_candidates]
    if not next_cids:
        return {}
    if ptr_by_pos is None:
        return yr.fetch_chunk_titles(conn, index, next_cids)
    titles: dict[int, str] = {}
    missing_cids: list[int] = []
    for cid in next_cids:
        pos = index.pos_of(cid)
        if pos is not None and (ptr := ptr_by_pos.get(pos)) is not None:
            titles[int(cid)] = ptr.title
        else:
            missing_cids.append(cid)
    if missing_cids:
        titles.update(yr.fetch_chunk_titles(conn, index, missing_cids))
    return titles


def hydrate_result_passages(
    conn: sqlite3.Connection,
    index: RetrievalIndex,
    res: SearchResult,
    corpus_root: Path,
    top_k: int | None,
    wiki_root: Path | None,
    *,
    raw_root: Path | None = None,
    max_chars: int | None = None,
    file_cache: FileCache | None = None,
    ptr_by_pos: Mapping[int, ChunkPointer] | None = None,
) -> tuple[tuple[HydratedPassage, ...], dict[int, str]]:
    """Hydrate ranked passages and verify wiki freshness alongside next-hop titles."""
    hyd_k = _resolve_hydrate_k(res, top_k)
    cap_k = len(res.ranked) if top_k is None else min(len(res.ranked), top_k)
    shared_ptrs: dict[int, ChunkPointer] = dict(ptr_by_pos) if ptr_by_pos is not None else {}
    if res.ranked:
        deduped = yr.dedup_ranked_positions(index, res.ranked, limit=hyd_k, include_island=True)
        need_pos = [pos for pos, _, _ in deduped if pos not in shared_ptrs]
        next_pos = [p for c, _ in res.next_candidates if (p := index.pos_of(c)) is not None and p not in shared_ptrs]
        if batch_pos := list(dict.fromkeys([*need_pos, *next_pos])):
            with yr.snapshot_tx(conn, require_fts=False):
                shared_ptrs.update(yr.fetch_chunk_pointers(conn, index, batch_pos, strict=False))
    raw = yr.hydrate_ranked_passages(
        index,
        res.ranked,
        corpus_root,
        conn=conn,
        top_k=hyd_k,
        max_chars=max_chars,
        include_island=True,
        wiki_root=wiki_root,
        raw_root=raw_root,
        file_cache=file_cache,
        ptr_by_pos=shared_ptrs,
    )
    verified = yw.verify_wiki_passages_freshness(raw, corpus_root, wiki_root, raw_root=raw_root)
    if hyd_k < cap_k and any(hp.stale_on_disk for hp in verified):
        raw_full = yr.hydrate_ranked_passages(
            index,
            res.ranked,
            corpus_root,
            conn=conn,
            top_k=cap_k,
            max_chars=max_chars,
            include_island=True,
            wiki_root=wiki_root,
            raw_root=raw_root,
            file_cache=file_cache,
            ptr_by_pos=shared_ptrs,
        )
        verified_full = yw.verify_wiki_passages_freshness(raw_full, corpus_root, wiki_root, raw_root=raw_root)
        verified = _select_with_stale_backfill(hyd_k, cap_k, verified_full)
    return verified, _resolve_next_titles(conn, index, res, shared_ptrs)


def _validate_recall_args(
    query: str, top_k: int | None, max_chars: int | None, fast: bool, include_wiki: bool = True
) -> str:
    q = validate_text_input(query, "Query")
    if top_k is not None:
        require_strict_int(top_k, "recall(): top_k", min_value=1, max_value=MAX_RECALL_TOP_K)
    if max_chars is not None:
        require_strict_int(max_chars, "recall(): max_chars", min_value=0)
    if not isinstance(fast, bool):
        raise YawRuntimeError("INVALID_INPUT", "recall(): fast must be a bool.")
    if not isinstance(include_wiki, bool):
        raise YawRuntimeError("INVALID_INPUT", "recall(): include_wiki must be a bool.")
    return q


def _run_recall_sync(
    rt: YawRuntime,
    index: RetrievalIndex,
    q_vec: NDArray[np.float32],
    *,
    q: str,
    db_path: Path,
    corpus_root: Path,
    wiki_root: Path | None,
    raw_root: Path | None,
    top_k: int | None,
    max_chars: int | None,
    include_wiki: bool = True,
) -> tuple[SearchResult, tuple[HydratedPassage, ...], dict[int, str]]:
    conn = get_ro_conn(rt, db_path)
    file_cache: FileCache = {}
    ptr_cache: dict[int, ChunkPointer] = {}
    with yr.snapshot_tx(conn, require_fts=True):
        res = yr.search_index(
            index,
            q_vec,
            query_text=q,
            conn=conn,
            top_k=top_k,
            pool_k=yr.recall_pool_k(top_k),
            corpus_root=corpus_root,
            wiki_root=wiki_root,
            raw_root=raw_root,
            strict=False,
            include_wiki=include_wiki,
            file_cache=file_cache,
            ptr_cache=ptr_cache,
        )
        passages, next_titles = hydrate_result_passages(
            conn,
            index,
            res,
            corpus_root,
            top_k,
            wiki_root,
            raw_root=raw_root,
            max_chars=max_chars,
            file_cache=file_cache,
            ptr_by_pos=ptr_cache,
        )
    return res, passages, next_titles


async def _arecall_core(
    rt: YawRuntime,
    query: str,
    *,
    top_k: int | None = None,
    max_chars: int | None = None,
    fast: bool = False,
    _admitted: bool = False,
    include_wiki: bool = True,
) -> tuple[RetrievalIndex, SearchResult | None, tuple[HydratedPassage, ...], dict[int, str], int]:
    q = _validate_recall_args(query, top_k, max_chars, fast, include_wiki)
    task_mode = rt.config.embedding_task_mode
    raw_root = resolve_raw_root(rt.config)
    async with admit_runtime_read(rt, "recall", _admitted=_admitted) as (_, db_path, corpus_root, wiki_root):
        with rt.index_lock:
            index, gen = rt.retrieval_index, rt.index_generation
        if index.size == 0:
            return index, None, (), {}, gen
        raw_emb = await aembed_texts(rt, [format_query_for_embedding(q, task_mode)])
        q_vec = raw_emb[0] if raw_emb.ndim == 2 else raw_emb.reshape(-1)
        res, passages, next_titles = await asyncio.to_thread(
            _run_recall_sync,
            rt,
            index,
            q_vec,
            q=q,
            db_path=db_path,
            corpus_root=corpus_root,
            wiki_root=wiki_root,
            raw_root=raw_root,
            top_k=top_k,
            max_chars=max_chars,
            include_wiki=include_wiki,
        )
        return index, res, passages, next_titles, gen


def recall_core_sync(
    rt: YawRuntime,
    query: str,
    *,
    top_k: int | None = None,
    max_chars: int | None = None,
    fast: bool = False,
    _admitted: bool = False,
    include_wiki: bool = True,
) -> tuple[RetrievalIndex, SearchResult | None, tuple[HydratedPassage, ...], dict[int, str], int]:
    """Execute synchronous zero-LLM recall on the calling thread and return `(index, res, passages, titles, gen)`."""
    q = _validate_recall_args(query, top_k, max_chars, fast, include_wiki)
    task_mode = rt.config.embedding_task_mode
    raw_root = resolve_raw_root(rt.config)
    with admit_sync_read(rt, "recall", _admitted=_admitted) as (_, db_path, corpus_root, wiki_root):
        with rt.index_lock:
            index, gen = rt.retrieval_index, rt.index_generation
        if index.size == 0:
            return index, None, (), {}, gen
        raw_emb = embed_texts_sync(rt, [format_query_for_embedding(q, task_mode)])
        q_vec = raw_emb[0] if raw_emb.ndim == 2 else raw_emb.reshape(-1)
        res, passages, next_titles = _run_recall_sync(
            rt,
            index,
            q_vec,
            q=q,
            db_path=db_path,
            corpus_root=corpus_root,
            wiki_root=wiki_root,
            raw_root=raw_root,
            top_k=top_k,
            max_chars=max_chars,
            include_wiki=include_wiki,
        )
        return index, res, passages, next_titles, gen


def _finish_recall_payload(
    rt: YawRuntime,
    query: str,
    result_tuple: tuple[RetrievalIndex, SearchResult | None, tuple[HydratedPassage, ...], dict[int, str], int],
    *,
    allow_scout: bool,
    fast: bool,
    session_key: str,
) -> dict[str, Any]:
    index, res, passages, next_titles, gen = result_tuple
    card_queued = handle_recall_scout_and_harvest(
        rt, query, index, res, passages, gen, allow_scout=allow_scout and not fast, session_key=session_key
    )
    return yr.build_recall_payload(
        passages, index=index, search_result=res, next_titles=next_titles, card_queued=card_queued
    )


async def arecall_payload(
    rt: YawRuntime,
    query: str,
    *,
    top_k: int | None = None,
    allow_scout: bool = True,
    max_chars: int | None = None,
    fast: bool = False,
    _admitted: bool = False,
    session_key: str = "default",
    include_wiki: bool = True,
) -> dict[str, Any]:
    """Execute asynchronous zero-LLM recall, queue deduplicated scouting, and build the canonical slip."""
    core_res = await _arecall_core(
        rt, query, top_k=top_k, max_chars=max_chars, fast=fast, _admitted=_admitted, include_wiki=include_wiki
    )
    return _finish_recall_payload(rt, query, core_res, allow_scout=allow_scout, fast=fast, session_key=session_key)


def recall_payload_sync(
    rt: YawRuntime,
    query: str,
    *,
    top_k: int | None = None,
    allow_scout: bool = True,
    max_chars: int | None = None,
    fast: bool = False,
    _admitted: bool = False,
    session_key: str = "default",
    include_wiki: bool = True,
) -> dict[str, Any]:
    """Execute synchronous zero-LLM recall on the calling thread and build the canonical slip."""
    core_res = recall_core_sync(
        rt, query, top_k=top_k, max_chars=max_chars, fast=fast, _admitted=_admitted, include_wiki=include_wiki
    )
    return _finish_recall_payload(rt, query, core_res, allow_scout=allow_scout, fast=fast, session_key=session_key)
