"""Sync and async zero-LLM recall core and Keff sentence-rescore hydration."""

from __future__ import annotations

import asyncio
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

    from yaw.retrieval import RetrievalIndex, SearchResult, SentenceRescorePlan


def hydrate_result_passages(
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
    """Hydrate ranked passages and verify wiki freshness alongside next-hop titles."""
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


def _validate_recall_args(query: str, top_k: int, max_chars: int | None, fast: bool, include_wiki: bool = True) -> str:
    q = validate_text_input(query, "Query")
    require_strict_int(top_k, "recall(): top_k", min_value=1, max_value=MAX_RECALL_TOP_K)
    if max_chars is not None:
        require_strict_int(max_chars, "recall(): max_chars", min_value=0)
    if not isinstance(fast, bool):
        raise YawRuntimeError("INVALID_INPUT", "recall(): fast must be a bool.")
    if not isinstance(include_wiki, bool):
        raise YawRuntimeError("INVALID_INPUT", "recall(): include_wiki must be a bool.")
    return q


def _prepare_recall_sync(
    rt: YawRuntime,
    index: RetrievalIndex,
    q_vec: NDArray[np.float32],
    *,
    q: str,
    db_path: Path,
    corpus_root: Path,
    wiki_root: Path | None,
    raw_root: Path | None,
    task_mode: str,
    top_k: int,
    max_chars: int | None,
    fast: bool,
    include_wiki: bool = True,
) -> tuple[SearchResult | SentenceRescorePlan, tuple[HydratedPassage, ...] | None, dict[int, str]]:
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
            include_wiki=include_wiki,
        )
        if isinstance(prepared, yr.SentenceRescorePlan):
            return prepared, None, {}
        return prepared, *hydrate_result_passages(
            conn,
            index,
            prepared,
            corpus_root,
            top_k,
            wiki_root,
            raw_root=raw_root,
            max_chars=max_chars,
        )


def _finalize_recall_sync(
    rt: YawRuntime,
    index: RetrievalIndex,
    prepared: SentenceRescorePlan,
    sent_vecs: NDArray[np.float32],
    *,
    db_path: Path,
    corpus_root: Path,
    wiki_root: Path | None,
    raw_root: Path | None,
    top_k: int,
    max_chars: int | None,
) -> tuple[SearchResult, tuple[HydratedPassage, ...], dict[int, str]]:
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


async def _arecall_core(
    rt: YawRuntime,
    query: str,
    *,
    top_k: int = 5,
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
        prepared, passages, next_titles = await asyncio.to_thread(
            _prepare_recall_sync,
            rt,
            index,
            q_vec,
            q=q,
            db_path=db_path,
            corpus_root=corpus_root,
            wiki_root=wiki_root,
            raw_root=raw_root,
            task_mode=task_mode,
            top_k=top_k,
            max_chars=max_chars,
            fast=fast,
            include_wiki=include_wiki,
        )
        if isinstance(prepared, yr.SentenceRescorePlan):
            sent_vecs = await aembed_texts(rt, list(prepared.formatted_sentences))
            res, hydrated, final_titles = await asyncio.to_thread(
                _finalize_recall_sync,
                rt,
                index,
                prepared,
                sent_vecs,
                db_path=db_path,
                corpus_root=corpus_root,
                wiki_root=wiki_root,
                raw_root=raw_root,
                top_k=top_k,
                max_chars=max_chars,
            )
            return index, res, hydrated, final_titles, gen
        assert passages is not None
        return index, prepared, passages, next_titles, gen


def recall_core_sync(
    rt: YawRuntime,
    query: str,
    *,
    top_k: int = 5,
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
        prepared, passages, next_titles = _prepare_recall_sync(
            rt,
            index,
            q_vec,
            q=q,
            db_path=db_path,
            corpus_root=corpus_root,
            wiki_root=wiki_root,
            raw_root=raw_root,
            task_mode=task_mode,
            top_k=top_k,
            max_chars=max_chars,
            fast=fast,
            include_wiki=include_wiki,
        )
        if isinstance(prepared, yr.SentenceRescorePlan):
            sent_vecs = embed_texts_sync(rt, list(prepared.formatted_sentences))
            res, hydrated, final_titles = _finalize_recall_sync(
                rt,
                index,
                prepared,
                sent_vecs,
                db_path=db_path,
                corpus_root=corpus_root,
                wiki_root=wiki_root,
                raw_root=raw_root,
                top_k=top_k,
                max_chars=max_chars,
            )
            return index, res, hydrated, final_titles, gen
        assert passages is not None
        return index, prepared, passages, next_titles, gen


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
    top_k: int = 5,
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
    top_k: int = 5,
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
