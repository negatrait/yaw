"""Async recall, sparse FTS5/neighbor/chunk queries, and wiki write/read runtime entrypoints."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaw.retrieval as yr
import yaw.wiki as yw
from yaw.core import (
    HydratedPassage,
    YawRuntimeError,
    format_query_for_embedding,
    get_logger,
    is_strict_int,
    make_raw_rel_path,
    normalize_ast_heading,
    require_strict_int,
)

from .scout import await_wiki_paths_synced, is_wiki_card_synced, write_validated_wiki_card
from .state import (
    MAX_RECALL_TOP_K,
    YawRuntime,
    admit_runtime_read,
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


async def _arecall_core(
    rt: YawRuntime,
    query: str,
    *,
    top_k: int = 5,
    max_chars: int | None = None,
    _admitted: bool = False,
) -> tuple[RetrievalIndex, SearchResult | None, tuple[HydratedPassage, ...], dict[int, str], int]:
    q = validate_text_input(query, "Query")
    require_strict_int(top_k, "recall(): top_k", min_value=1, max_value=MAX_RECALL_TOP_K)
    if max_chars is not None:
        require_strict_int(max_chars, "recall(): max_chars", min_value=0)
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
                    corpus_root=corpus_root,
                    wiki_root=wiki_root,
                    raw_root=raw_root,
                    embedding_task_mode=task_mode,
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
                conn = get_ro_conn(rt, db_path)
                with yr.snapshot_tx(conn, require_fts=False):
                    return res, *_hydrate_result_passages(
                        conn, index, res, corpus_root, top_k, wiki_root, raw_root=raw_root, max_chars=max_chars
                    )

            res, hydrated, final_titles = await asyncio.to_thread(_finalize)
            return index, res, hydrated, final_titles, gen
        assert passages is not None
        return index, prepared, passages, next_titles, gen


async def arecall_payload(
    rt: YawRuntime,
    query: str,
    *,
    top_k: int = 5,
    allow_scout: bool = True,
    max_chars: int | None = None,
    _admitted: bool = False,
) -> dict[str, Any]:
    """Execute asynchronous zero-LLM recall, queue deduplicated scouting, and build the canonical slip."""
    index, res, passages, next_titles, gen = await _arecall_core(
        rt, query, top_k=top_k, max_chars=max_chars, _admitted=_admitted
    )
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
                    try:
                        rt.scout_queue.put_nowait(
                            (stripped_q, passages, res.next_candidates if res is not None else (), gen)
                        )
                    except asyncio.QueueFull:
                        get_logger("yaw.runtime").warning(
                            "Scout queue full (maxsize=%d); skipped query.", rt.scout_queue.maxsize
                        )
                    else:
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
    rank_fn: Callable[
        [RetrievalIndex, sqlite3.Connection, Path, Path | None, Path | None, int], list[tuple[int, float]]
    ],
    chunk_id: int | None = None,
    max_chars: int | None = None,
    _admitted: bool = False,
) -> dict[str, Any]:
    k = require_strict_int(top_k, f"{op_name}(): top_k", min_value=1, max_value=MAX_RECALL_TOP_K)
    if max_chars is not None:
        require_strict_int(max_chars, f"{op_name}(): max_chars", min_value=0)
    raw_root = resolve_raw_root(rt.config)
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

        return yr.build_recall_payload(await asyncio.to_thread(_hydrate))


async def alexical_grep_payload(
    rt: YawRuntime,
    query: str,
    top_k: int = 10,
    *,
    max_chars: int | None = None,
    _admitted: bool = False,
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
    )


async def aexpand_neighbors_payload(
    rt: YawRuntime,
    chunk_id: int,
    *,
    top_k: int = 6,
    max_chars: int | None = None,
    _admitted: bool = False,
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
    )


async def aread_chunk_payload(
    rt: YawRuntime, chunk_id: int, *, max_chars: int | None = None, _admitted: bool = False
) -> dict[str, Any]:
    """Hydrate the verified disk span for `chunk_id` and return the canonical sparse slip payload."""
    cid = require_strict_int(chunk_id, "chunk_id", min_value=1)
    if max_chars is not None:
        require_strict_int(max_chars, "read_chunk(): max_chars", min_value=0)
    raw_root = resolve_raw_root(rt.config)
    async with admit_runtime_read(rt, "read_chunk", _admitted=_admitted) as (index, db_path, corpus_root, wiki_root):
        if index.pos_of(cid) is None:
            raise YawRuntimeError("INVALID_INPUT", f"Unknown chunk_id={cid}.")

        def _load() -> tuple[HydratedPassage, ...]:
            raw = yr.hydrate_ranked_passages(
                index,
                [(cid, 1.0)],
                corpus_root,
                conn=get_ro_conn(rt, db_path),
                top_k=1,
                max_chars=max_chars,
                include_island=False,
                wiki_root=wiki_root,
                raw_root=raw_root,
            )
            return yw.verify_wiki_passages_freshness(raw, corpus_root, wiki_root, raw_root=raw_root)

        return yr.build_recall_payload(await asyncio.to_thread(_load))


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


def _invoke_tool_text(rt: YawRuntime, coro: Coroutine[Any, Any, dict[str, Any]], *, include_title: bool = False) -> str:
    try:
        payload = call_on_loop(rt, coro)
    except YawRuntimeError as exc:
        if exc.code == "INVALID_INPUT":
            raise ValueError(exc.detail) from None
        raise
    return yr.format_recall_text(payload, include_title=include_title)


def make_runtime_tools(
    rt: YawRuntime,
    *,
    allow_scout: bool = False,
    max_chars: int | None = None,
    include_title: bool = False,
    _admitted: bool = False,
) -> tuple[Callable[..., str], Callable[..., str], Callable[..., str], Callable[..., str]]:
    """Build bounded read-only retrieval callables delegating through YawRuntime."""
    if max_chars is not None and not is_strict_int(max_chars, min_value=0):
        raise YawRuntimeError("INVALID_INPUT", f"max_chars must be None or a non-negative integer, got {max_chars!r}.")
    passage_budget = max(rt.config.chunk_size * 2, 2000) if max_chars is None else max_chars
    read_budget = max(passage_budget * 4, 8000)

    def search_passages(query: str, top_k: int = 5) -> str:
        """Hybrid semantic+keyword search returning ranked passages with next:/links: hop IDs."""
        q, k = _require_query(query), _require_positive_int(top_k, "top_k", MAX_RECALL_TOP_K)
        return _invoke_tool_text(
            rt,
            arecall_payload(rt, q, top_k=k, allow_scout=allow_scout, max_chars=passage_budget, _admitted=_admitted),
            include_title=include_title,
        )

    def lexical_grep(query: str, top_k: int = 6) -> str:
        """Exact keyword/identifier search (FTS5) over indexed passages."""
        q, k = _require_query(query), _require_positive_int(top_k, "top_k", MAX_RECALL_TOP_K)
        return _invoke_tool_text(
            rt,
            alexical_grep_payload(rt, q, top_k=k, max_chars=passage_budget, _admitted=_admitted),
            include_title=include_title,
        )

    def expand_neighbors(chunk_id: int, top_k: int = 5) -> str:
        """Fetch linked, same-section, and related neighbor passages for a chunk_id."""
        cid, k = _require_positive_int(chunk_id, "chunk_id"), _require_positive_int(top_k, "top_k", MAX_RECALL_TOP_K)
        return _invoke_tool_text(
            rt,
            aexpand_neighbors_payload(rt, cid, top_k=k, max_chars=passage_budget, _admitted=_admitted),
            include_title=include_title,
        )

    def read_chunk(chunk_id: int) -> str:
        """Read the verified passage text for a single chunk_id (bounded to prevent context overflow)."""
        cid = _require_positive_int(chunk_id, "chunk_id")
        return _invoke_tool_text(
            rt, aread_chunk_payload(rt, cid, max_chars=read_budget, _admitted=_admitted), include_title=include_title
        )

    return search_passages, lexical_grep, expand_neighbors, read_chunk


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
            rt, slug=slug, title=title, body=body, source_chunk_ids=source_chunk_ids, kind=kind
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
