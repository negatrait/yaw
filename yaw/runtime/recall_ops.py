"""Sync and async 1-HTTP zero-LLM recall core and single-snapshot passage hydration."""

from __future__ import annotations

import asyncio
import contextlib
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

    from yaw.retrieval import FileCache, RetrievalIndex, SearchResult, Stage1LexPrep


def _resolve_hydrate_k(res: SearchResult, top_k: int | None) -> int:
    if top_k is not None:
        return top_k
    return res.explanatory_k if res.explanatory_k > 0 else 1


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


def _prepare_stage1_lex_thread(
    rt: YawRuntime,
    index: RetrievalIndex,
    *,
    q: str,
    db_path: Path,
    corpus_root: Path,
    wiki_root: Path | None,
    raw_root: Path | None,
    include_wiki: bool,
) -> tuple[Stage1LexPrep, FileCache, dict[int, ChunkPointer]]:
    conn = get_ro_conn(rt, db_path)
    file_cache: FileCache = {}
    ptr_cache: dict[int, ChunkPointer] = {}
    lex_prep = yr.prepare_stage1_lex(
        conn,
        index,
        q,
        include_wiki=include_wiki,
        corpus_root=corpus_root,
        wiki_root=wiki_root,
        raw_root=raw_root,
        strict=False,
        file_cache=file_cache,
        ptr_cache=ptr_cache,
    )
    return lex_prep, file_cache, ptr_cache


def _prepare_recall_embed_inputs(index: RetrievalIndex, q: str, task_mode: str) -> list[str]:
    facet_titles = yr.extract_verified_tref_titles(index, q)
    return [
        format_query_for_embedding(q, task_mode),
        *(format_query_for_embedding(t, task_mode) for t in facet_titles),
    ]


def _unpack_recall_embeddings(
    raw_emb: NDArray[np.float32],
    expected_count: int,
) -> tuple[NDArray[np.float32], NDArray[np.float32] | None]:
    if raw_emb.size == 0:
        raise YawRuntimeError("MODEL_ERROR", "Embedding model returned empty embedding array.")
    if raw_emb.ndim == 1:
        if expected_count != 1:
            raise YawRuntimeError(
                "MODEL_ERROR",
                f"Expected {expected_count} embeddings (2D batch), got 1D vector of length {raw_emb.shape[0]}.",
            )
        return raw_emb, None
    if raw_emb.ndim != 2 or int(raw_emb.shape[0]) != expected_count:
        raise YawRuntimeError(
            "MODEL_ERROR",
            f"Expected {expected_count} embeddings from batch call, got shape {raw_emb.shape}.",
        )
    q_vec = raw_emb[0]
    facet_q_vecs = raw_emb[1:] if expected_count > 1 else None
    return q_vec, facet_q_vecs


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
    lex_prep: Stage1LexPrep | None = None,
    file_cache: FileCache | None = None,
    ptr_cache: dict[int, ChunkPointer] | None = None,
    facet_q_vecs: NDArray[np.float32] | None = None,
) -> tuple[SearchResult, tuple[HydratedPassage, ...], dict[int, str]]:
    conn = get_ro_conn(rt, db_path)
    local_file_cache: FileCache = {} if file_cache is None else file_cache
    local_ptr_cache: dict[int, ChunkPointer] = {} if ptr_cache is None else ptr_cache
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
            file_cache=local_file_cache,
            ptr_cache=local_ptr_cache,
            lex_prep=lex_prep,
            facet_q_vecs=facet_q_vecs,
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
            file_cache=local_file_cache,
            ptr_by_pos=local_ptr_cache,
        )
    return res, passages, next_titles


async def _drain_shielded_task(task: asyncio.Task[Any]) -> None:
    while not task.done():
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.gather(asyncio.shield(task), return_exceptions=True)
    if not task.cancelled():
        _ = task.exception()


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
        embed_inputs = _prepare_recall_embed_inputs(index, q, task_mode)
        emb_task = asyncio.create_task(aembed_texts(rt, embed_inputs))
        prep_task = asyncio.create_task(
            asyncio.to_thread(
                _prepare_stage1_lex_thread,
                rt,
                index,
                q=q,
                db_path=db_path,
                corpus_root=corpus_root,
                wiki_root=wiki_root,
                raw_root=raw_root,
                include_wiki=include_wiki,
            )
        )
        try:
            emb_res, prep_res = await asyncio.gather(
                emb_task,
                asyncio.shield(prep_task),
                return_exceptions=True,
            )
        finally:
            if not emb_task.done():
                emb_task.cancel()
            await _drain_shielded_task(prep_task)
            await _drain_shielded_task(emb_task)
        if isinstance(emb_res, BaseException):
            raise emb_res
        if isinstance(prep_res, BaseException):
            raise prep_res
        lex_prep, file_cache, ptr_cache = prep_res
        q_vec, facet_q_vecs = _unpack_recall_embeddings(emb_res, len(embed_inputs))
        with rt.index_lock:
            fresh_index, fresh_gen = rt.retrieval_index, rt.index_generation
        if fresh_index.size == 0:
            return fresh_index, None, (), {}, fresh_gen
        if fresh_gen == gen and fresh_index is index:
            use_index, use_gen = index, gen
            use_prep: Stage1LexPrep | None = lex_prep
            use_file_cache: FileCache | None = file_cache
            use_ptr_cache: dict[int, ChunkPointer] | None = ptr_cache
            use_facet_vecs: NDArray[np.float32] | None = facet_q_vecs
        else:
            use_index, use_gen = fresh_index, fresh_gen
            use_prep, use_file_cache, use_ptr_cache, use_facet_vecs = None, None, None, None
        run_task = asyncio.create_task(
            asyncio.to_thread(
                _run_recall_sync,
                rt,
                use_index,
                q_vec,
                q=q,
                db_path=db_path,
                corpus_root=corpus_root,
                wiki_root=wiki_root,
                raw_root=raw_root,
                top_k=top_k,
                max_chars=max_chars,
                include_wiki=include_wiki,
                lex_prep=use_prep,
                file_cache=use_file_cache,
                ptr_cache=use_ptr_cache,
                facet_q_vecs=use_facet_vecs,
            )
        )
        try:
            res, passages, next_titles = await asyncio.shield(run_task)
        finally:
            await _drain_shielded_task(run_task)
        return use_index, res, passages, next_titles, use_gen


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
        embed_inputs = _prepare_recall_embed_inputs(index, q, task_mode)
        raw_emb = embed_texts_sync(rt, embed_inputs)
        q_vec, facet_q_vecs = _unpack_recall_embeddings(raw_emb, len(embed_inputs))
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
            facet_q_vecs=facet_q_vecs,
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
