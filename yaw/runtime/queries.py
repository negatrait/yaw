"""Async recall, sparse FTS5/neighbor/chunk queries, and wiki write/read runtime entrypoints."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaw.retrieval as yr
import yaw.wiki as yw
from yaw.core import HydratedPassage, YawRuntimeError, format_query_for_embedding, require_strict_int

from .scout import await_wiki_paths_synced, is_wiki_card_synced, write_validated_wiki_card
from .state import (
    MAX_RECALL_TOP_K,
    YawRuntime,
    admit_runtime_read,
    ensure_async_primitives,
    ensure_ready,
    get_retrieval_index,
    get_ro_conn,
    reload_retrieval_index,
    resolve_rt_paths,
    resolve_wiki_root,
    validate_optional_timeout,
    validate_text_input,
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
) -> tuple[tuple[HydratedPassage, ...], dict[int, str]]:
    raw = yr.hydrate_ranked_passages(
        index, res.ranked, corpus_root, conn=conn, top_k=top_k, include_island=True, wiki_root=wiki_root
    )
    return yw.verify_wiki_passages_freshness(raw, corpus_root, wiki_root), yr.fetch_chunk_titles(
        conn, index, [c for c, _ in res.next_candidates]
    )


async def _arecall_core(
    rt: YawRuntime, query: str, *, top_k: int = 5, _admitted: bool = False
) -> tuple[RetrievalIndex, SearchResult | None, tuple[HydratedPassage, ...], dict[int, str], int]:
    q = validate_text_input(query, "Query")
    require_strict_int(top_k, "recall(): top_k", min_value=1, max_value=MAX_RECALL_TOP_K)
    task_mode = rt.config.embedding_task_mode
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
                    corpus_root=corpus_root,
                    wiki_root=wiki_root,
                    embedding_task_mode=task_mode,
                )
                if isinstance(prepared, yr.SentenceRescorePlan):
                    return prepared, None, {}
                return prepared, *_hydrate_result_passages(conn, index, prepared, corpus_root, top_k, wiki_root)

        prepared, passages, next_titles = await asyncio.to_thread(_prepare)
        if isinstance(prepared, yr.SentenceRescorePlan):
            sent_vecs = await _aembed_texts(rt, embed_sem, list(prepared.formatted_sentences))

            def _finalize() -> tuple[SearchResult, tuple[HydratedPassage, ...], dict[int, str]]:
                res = yr.finalize_search_rescore(index, prepared, sent_vecs)
                conn = get_ro_conn(rt, db_path)
                with yr.snapshot_tx(conn, require_fts=False):
                    return res, *_hydrate_result_passages(conn, index, res, corpus_root, top_k, wiki_root)

            res, hydrated, final_titles = await asyncio.to_thread(_finalize)
            return index, res, hydrated, final_titles, gen
        assert passages is not None
        return index, prepared, passages, next_titles, gen


async def arecall_payload(
    rt: YawRuntime, query: str, *, top_k: int = 5, allow_scout: bool = True, _admitted: bool = False
) -> dict[str, Any]:
    """Execute asynchronous zero-LLM recall, queue deduplicated scouting, and build the canonical slip."""
    index, res, passages, next_titles, gen = await _arecall_core(rt, query, top_k=top_k, _admitted=_admitted)
    card_queued = False
    if allow_scout and rt.scout_queue is not None and yw.should_queue_scout(res, passages):
        stripped_q = query.strip()
        norm_q = stripped_q.casefold()
        with rt.index_lock:
            current_gen = rt.index_generation
        with rt.state_lock:
            if gen == current_gen and gen >= rt.scout_seen_gen:
                if gen > rt.scout_seen_gen:
                    rt.scout_seen_queries.clear()
                    rt.scout_seen_gen = gen
                if norm_q not in rt.scout_seen_queries:
                    with contextlib.suppress(asyncio.QueueFull):
                        rt.scout_queue.put_nowait(
                            (stripped_q, passages, res.next_candidates if res is not None else (), gen)
                        )
                        rt.scout_seen_queries.add(norm_q)
                        card_queued = True
    return yr.build_recall_payload(
        passages, index=index, search_result=res, next_titles=next_titles, card_queued=card_queued
    )


async def _run_sparse_payload(
    rt: YawRuntime,
    op_name: str,
    top_k: int,
    *,
    min_size: int,
    rank_fn: Callable[[RetrievalIndex, sqlite3.Connection, Path, Path | None, int], list[tuple[int, float]]],
    chunk_id: int | None = None,
    _admitted: bool = False,
) -> dict[str, Any]:
    k = require_strict_int(top_k, f"{op_name}(): top_k", min_value=1, max_value=MAX_RECALL_TOP_K)
    async with admit_runtime_read(rt, op_name, _admitted=_admitted) as (index, db_path, corpus_root, wiki_root):
        if chunk_id is not None and index.pos_of(chunk_id) is None:
            raise YawRuntimeError("INVALID_INPUT", f"Unknown chunk_id={chunk_id}.")
        if index.size <= min_size:
            return yr.build_recall_payload(())

        def _hydrate() -> tuple[HydratedPassage, ...]:
            conn = get_ro_conn(rt, db_path)
            with yr.snapshot_tx(conn, require_fts=True):
                raw = yr.hydrate_ranked_passages(
                    index,
                    rank_fn(index, conn, corpus_root, wiki_root, k),
                    corpus_root,
                    conn=conn,
                    top_k=k,
                    include_island=True,
                    wiki_root=wiki_root,
                )
            return yw.verify_wiki_passages_freshness(raw, corpus_root, wiki_root)

        return yr.build_recall_payload(await asyncio.to_thread(_hydrate))


async def alexical_grep_payload(rt: YawRuntime, query: str, top_k: int = 10, _admitted: bool = False) -> dict[str, Any]:
    """Run zero-embedder FTS5 lexical grep asynchronously and return the canonical sparse slip payload."""
    q = validate_text_input(query, "Query")
    return await _run_sparse_payload(
        rt,
        "lexical_grep",
        top_k,
        min_size=0,
        rank_fn=lambda idx, c, _cr, _wr, k: yr.lexical_search(idx, q, c, top_k=yr.recall_pool_k(k)),
        _admitted=_admitted,
    )


async def aexpand_neighbors_payload(
    rt: YawRuntime, chunk_id: int, *, top_k: int = 6, _admitted: bool = False
) -> dict[str, Any]:
    """Expand citation, lexical, semantic, and AST-island neighbors for `chunk_id` asynchronously."""
    cid = require_strict_int(chunk_id, "chunk_id", min_value=1)
    return await _run_sparse_payload(
        rt,
        "expand_neighbors",
        top_k,
        min_size=1,
        chunk_id=cid,
        rank_fn=lambda idx, c, cr, wr, k: yr.expand_citation_neighbors(
            idx, cid, corpus_root=cr, wiki_root=wr, conn=c, top_k=yr.recall_pool_k(k)
        ),
        _admitted=_admitted,
    )


async def aread_chunk_payload(rt: YawRuntime, chunk_id: int, *, _admitted: bool = False) -> dict[str, Any]:
    """Hydrate the exact verified disk span for `chunk_id` and return the canonical sparse slip payload."""
    cid = require_strict_int(chunk_id, "chunk_id", min_value=1)
    async with admit_runtime_read(rt, "read_chunk", _admitted=_admitted) as (index, db_path, corpus_root, wiki_root):
        if index.pos_of(cid) is None:
            raise YawRuntimeError("INVALID_INPUT", f"Unknown chunk_id={cid}.")

        def _load() -> tuple[HydratedPassage, ...]:
            raw = yr.hydrate_chunk_ids(
                index, [(cid, 1.0)], corpus_root, conn=get_ro_conn(rt, db_path), wiki_root=wiki_root
            )
            return yw.verify_wiki_passages_freshness(raw, corpus_root, wiki_root)

        return yr.build_recall_payload(await asyncio.to_thread(_load))


async def write_wiki_and_sync(
    rt: YawRuntime,
    *,
    slug: str,
    title: str,
    body: str,
    source_chunk_ids: Sequence[int] = (),
    kind: str = "note",
    wait_for_sync: bool = True,
    sync_timeout: float = 30.0,
) -> dict[str, Any]:
    """Validate sources, persist a wiki card under `wiki_root`, and reactively sync `RetrievalIndex`."""
    from yaw.pipeline import aupdate_pipeline_once

    if not isinstance(wait_for_sync, bool):
        raise YawRuntimeError("INVALID_INPUT", "write_wiki_and_sync(): wait_for_sync must be a bool.")
    validate_optional_timeout(sync_timeout, "write_wiki_and_sync(): sync_timeout", allow_none=False)
    wait_evt = asyncio.Event()
    rt.reconcile_waiters.add(wait_evt)
    try:
        clean_slug, expected_rel, card_path, changed = await write_validated_wiki_card(
            rt, slug=slug, title=title, body=body, source_chunk_ids=source_chunk_ids, kind=kind
        )
        db_path, corpus_root, wiki_root = resolve_rt_paths(rt)
        assert wiki_root is not None
        if not rt.pipeline.live and changed:
            await aupdate_pipeline_once(rt.pipeline)
            await asyncio.to_thread(reload_retrieval_index, rt)
        if rt.pipeline.live and wait_for_sync:
            synced = await await_wiki_paths_synced(rt, (expected_rel,), float(sync_timeout), wait_evt)
        else:
            synced = await asyncio.to_thread(
                lambda: is_wiki_card_synced(
                    get_ro_conn(rt, db_path), get_retrieval_index(rt), expected_rel, corpus_root, wiki_root
                )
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
