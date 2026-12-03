"""Lazy Librarian wiki scouting, background worker loop, and predictor reload."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

import yaw.retrieval as yr
import yaw.wiki as yw
from yaw.core import (
    HydratedPassage,
    YawRuntimeError,
    format_doc_for_embedding,
    format_query_for_embedding,
    get_logger,
    make_wiki_rel_path,
    redact_secrets,
    strip_inline_citations,
)
from yaw.runtime.state import (
    ScoutQueueItem,
    YawRuntime,
    aembed_texts,
    ensure_async_primitives,
    get_retrieval_index,
    get_ro_conn,
    is_scout_active,
    resolve_raw_root,
    resolve_rt_paths,
    resolve_scout_path,
    validate_optional_timeout,
)
from yaw.runtime.status import ensure_ready, record_runtime_error
from yaw.runtime.tools import build_dspy_tools
from yaw.runtime.wiki_ops import (
    await_wiki_paths_synced,
    is_wiki_card_synced,
    resolve_and_write_wiki_card_sync,
    validate_wiki_card_args,
    validate_wiki_slug_or_raise,
)

if TYPE_CHECKING:
    import sqlite3

    import dspy

    from yaw.retrieval import RetrievalIndex

# Test-patchable hook resolved lazily from yaw.wiki when None.
synthesize_scout_card: Callable[..., tuple[str, str, str, str, Sequence[int]] | None] | None = None


def _verify_fresh_passages(
    raw: Sequence[HydratedPassage], roots: tuple[Path, Path | None, Path | None]
) -> list[HydratedPassage]:
    corpus_root, wiki_root, raw_root = roots
    return [
        hp
        for hp in yw.verify_wiki_passages_freshness(raw, corpus_root, wiki_root, raw_root=raw_root)
        if yw.is_fresh_passage(hp)
    ]


def _hydrate_verified_top(
    index: RetrievalIndex,
    conn: sqlite3.Connection,
    candidate_top: Sequence[HydratedPassage],
    roots: tuple[Path, Path | None, Path | None],
    passage_budget: int,
) -> tuple[list[HydratedPassage], set[int]]:
    if not candidate_top:
        return [], set()
    corpus_root, wiki_root, raw_root = roots
    raw_top = yr.hydrate_chunk_ids(
        index,
        [(hp.pointer.chunk_id, hp.score) for hp in candidate_top],
        corpus_root,
        conn=conn,
        include_island=True,
        strict=False,
        wiki_root=wiki_root,
        raw_root=raw_root,
    )
    verified = {vhp.pointer.chunk_id: vhp for vhp in _verify_fresh_passages(raw_top, roots)}
    fresh_top: list[HydratedPassage] = []
    seen_cids: set[int] = set()
    for hp in candidate_top:
        cid = hp.pointer.chunk_id
        if cid in seen_cids or (vhp := verified.get(cid)) is None:
            continue
        seen_cids.add(cid)
        same_src = (
            vhp.pointer.rel_posix_path == hp.pointer.rel_posix_path
            and vhp.pointer.source_hash == hp.pointer.source_hash
        )
        chosen = hp if same_src else vhp
        fresh_top.append(
            replace(chosen, text=chosen.text[:passage_budget]) if len(chosen.text) > passage_budget else chosen
        )
    return fresh_top, seen_cids


def _hydrate_verified_next(
    index: RetrievalIndex,
    conn: sqlite3.Connection,
    extra_ranked: Sequence[tuple[int, float]],
    roots: tuple[Path, Path | None, Path | None],
    passage_budget: int,
) -> list[HydratedPassage]:
    if not extra_ranked:
        return []
    corpus_root, wiki_root, raw_root = roots
    raw_next = yr.hydrate_ranked_passages(
        index,
        extra_ranked,
        corpus_root,
        conn=conn,
        top_k=len(extra_ranked),
        max_chars=passage_budget,
        include_island=True,
        wiki_root=wiki_root,
        raw_root=raw_root,
    )
    return _verify_fresh_passages(raw_next, roots)


def prepare_scout_context(
    rt: YawRuntime, passages: Sequence[HydratedPassage], next_candidates: Sequence[tuple[int, float]]
) -> tuple[tuple[HydratedPassage, ...], tuple[str, ...], dict[int, str]]:
    """Hydrate fresh passages/next_candidates, existing wiki slugs, and grounded H1 source titles."""
    db_path, corpus_root, wiki_root = resolve_rt_paths(rt)
    roots = (corpus_root, wiki_root, resolve_raw_root(rt.config))
    passage_budget = max(rt.config.chunk_size * 2, 2000)
    index = get_retrieval_index(rt)
    candidate_top = [hp for hp in passages if yw.is_fresh_passage(hp) and index.pos_of(hp.pointer.chunk_id) is not None]
    fresh_top: list[HydratedPassage] = []
    fresh_next: list[HydratedPassage] = []
    if candidate_top or next_candidates:
        conn = get_ro_conn(rt, db_path)
        with yr.snapshot_tx(conn, require_fts=False):
            fresh_top, seen_cids = _hydrate_verified_top(index, conn, candidate_top, roots, passage_budget)
            extra_ranked = [(cid, sc) for cid, sc in next_candidates if cid not in seen_cids]
            fresh_next = _hydrate_verified_next(index, conn, extra_ranked, roots, passage_budget)
    combined = (*fresh_top, *fresh_next)
    source_titles = _extract_source_titles(index, combined)
    existing_slugs = (
        tuple(
            p.relative_to(wiki_root).with_suffix("").as_posix()
            for p in yw.iter_wiki_card_paths(wiki_root, resolved=True)
        )
        if wiki_root is not None
        else ()
    )
    return combined, existing_slugs, source_titles


def _extract_source_titles(index: RetrievalIndex, passages: Sequence[HydratedPassage]) -> dict[int, str]:
    titles: dict[int, str] = {}
    for hp in passages:
        pos = index.pos_of(hp.pointer.chunk_id)
        if pos is not None and (title := index.doc_titles.get(index.rel_path_at(pos), "")):
            titles[hp.pointer.chunk_id] = title
    return titles


def reload_scout_predictor(rt: YawRuntime, artifact_path: Path | None = None) -> dspy.ReAct:
    """Load or reload `rt.scout_predictor` from `artifact_path` (or `cfg.compiled_scout_path`)."""
    target = artifact_path if artifact_path is not None else resolve_scout_path(rt.config)
    tools = (
        build_dspy_tools(rt.scout_tool_factory(rt, allow_scout=False, include_title=True))
        if rt.scout_tool_factory is not None
        else ()
    )
    predictor = yw.build_scout_predictor(tools=tools, max_iters=yw.SCOUT_MAX_ITERS, artifact_path=target)
    with rt.state_lock:
        rt.scout_predictor = predictor
        rt.scout_dspy_tools = tools
    return predictor


def _build_scout_dspy_tools_and_predictor(
    rt: YawRuntime, base_pred: dspy.ReAct | None
) -> tuple[tuple[Any, ...], dspy.ReAct | None]:
    if rt.scout_tool_factory is None:
        return (), base_pred
    dspy_tools = build_dspy_tools(rt.scout_tool_factory(rt, allow_scout=False, include_title=True))
    if not dspy_tools:
        return dspy_tools, base_pred
    has_tools = base_pred is not None and bool(set(getattr(base_pred, "tools", ()) or ()) - {"submit"})
    if has_tools:
        return dspy_tools, base_pred
    active_pred = yw.build_scout_predictor(tools=dspy_tools, max_iters=yw.SCOUT_MAX_ITERS, use_bundled=True)
    if base_pred is not None:
        base_state = base_pred.dump_state()
        base_react = base_state.get("react") if isinstance(base_state, dict) else None
        if isinstance(base_react, dict) and base_react.get("demos"):
            active_state = active_pred.dump_state()
            active_state["react"]["demos"] = base_react["demos"]
            active_pred.load_state(active_state)
    active_pred.set_lm(None)
    return dspy_tools, active_pred


def _get_or_build_scout_predictor(rt: YawRuntime) -> tuple[tuple[Any, ...], dspy.ReAct | None]:
    with rt.state_lock:
        base_pred = rt.scout_predictor
        cached_tools = rt.scout_dspy_tools
    if base_pred is not None and cached_tools and bool(set(getattr(base_pred, "tools", ()) or ()) - {"submit"}):
        return cached_tools, base_pred
    dspy_tools, predictor = _build_scout_dspy_tools_and_predictor(rt, base_pred)
    with rt.state_lock:
        if rt.scout_predictor is base_pred:
            rt.scout_dspy_tools = dspy_tools
            rt.scout_predictor = predictor
    return dspy_tools, predictor


def _make_scout_chunk_resolver(
    rt: YawRuntime, db_path: Path, corpus_root: Path, wiki_root: Path | None, raw_root: Path | None
) -> Callable[[Sequence[int]], tuple[tuple[HydratedPassage, ...], dict[int, str]]]:
    def _resolve(chunk_ids: Sequence[int]) -> tuple[tuple[HydratedPassage, ...], dict[int, str]]:
        index = get_retrieval_index(rt)
        ranked = [(cid, 1.0) for cid in dict.fromkeys(chunk_ids) if index.pos_of(cid) is not None]
        if not ranked:
            return (), {}
        conn = get_ro_conn(rt, db_path)
        with yr.snapshot_tx(conn, require_fts=False):
            raw = yr.hydrate_chunk_ids(
                index, ranked, corpus_root, conn=conn, strict=False, wiki_root=wiki_root, raw_root=raw_root
            )
        fresh = tuple(_verify_fresh_passages(raw, (corpus_root, wiki_root, raw_root)))
        return fresh, _extract_source_titles(index, fresh)

    return _resolve


def _is_concurrent_source_drift(
    rt: YawRuntime,
    pre_index: RetrievalIndex,
    pre_gen: int,
    cited_ids: Sequence[int],
    roots: tuple[Path, Path, Path, Path | None],
) -> bool:
    if not cited_ids:
        return False
    db_path, corpus_root, wiki_root, raw_root = roots
    unique_ids = list(dict.fromkeys(int(cid) for cid in cited_ids))
    with rt.index_lock:
        cur_index = get_retrieval_index(rt)
        cur_gen = rt.index_generation
    if cur_gen != pre_gen:
        for cid in unique_ids:
            pre_pos = pre_index.pos_of(cid)
            cur_pos = cur_index.pos_of(cid)
            if pre_pos is not None and (
                cur_pos is None
                or pre_index.rel_path_at(pre_pos) != cur_index.rel_path_at(cur_pos)
                or int(pre_index.start_line[pre_pos]) != int(cur_index.start_line[cur_pos])
                or int(pre_index.end_line[pre_pos]) != int(cur_index.end_line[cur_pos])
            ):
                return True
    present = [(cid, 1.0) for cid in unique_ids if cur_index.pos_of(cid) is not None]
    if not present:
        return False
    conn = get_ro_conn(rt, db_path)
    raw = yr.hydrate_chunk_ids(
        cur_index, present, corpus_root, conn=conn, strict=False, wiki_root=wiki_root, raw_root=raw_root
    )
    checked = yw.verify_wiki_passages_freshness(raw, corpus_root, wiki_root, raw_root=raw_root)
    return any(hp.stale_on_disk for hp in checked)


async def _passes_counterfactual_rerank(
    rt: YawRuntime,
    index: RetrievalIndex,
    db_path: Path,
    query: str,
    title: str,
    body: str,
    cited_ids: tuple[int, ...],
) -> bool:
    if index.size == 0 or index.citation_graph is None or index.diffusion_ops is None or index.rotator is None:
        return True
    task_mode = rt.config.embedding_task_mode
    texts = [
        format_query_for_embedding(query, task_mode),
        format_doc_for_embedding(f"# {title}\n\n{strip_inline_citations(body)}", title=title, task_mode=task_mode),
    ]
    embs = await aembed_texts(rt, texts)
    q_vec = np.asarray(embs[0], dtype=np.float32).reshape(-1)
    w_vec = np.asarray(embs[1], dtype=np.float32).reshape(-1)

    def _eval_cf() -> bool:
        return yr.eval_counterfactual_rerank(
            index,
            get_ro_conn(rt, db_path),
            query,
            title,
            body,
            cited_ids,
            q_vec,
            w_vec,
        )

    return await asyncio.to_thread(_eval_cf)


def _can_write_scout_card_sync(
    clean_slug: str,
    roots: tuple[Path, Path, Path, Path | None],
    cited_ids: Sequence[int],
    pass1_top5_ids: frozenset[int] | None,
    pre_index: RetrievalIndex,
) -> tuple[bool, bool]:
    _, corpus_root, wiki_root, raw_root = roots
    target_rel = f"{clean_slug}.md"
    is_existing = (wiki_root / target_rel).is_file()
    is_stale_existing = is_existing and yw.is_wiki_card_stale_on_disk(
        target_rel, corpus_root, wiki_root, raw_root=raw_root
    )
    if is_existing and not is_stale_existing:
        get_logger("yaw.runtime").info("Skipping scout overwrite of fresh existing wiki card %s.", target_rel)
        return False, False
    if not is_stale_existing:
        if pass1_top5_ids is not None and not yw.passes_scout_novelty_gate(cited_ids, pass1_top5_ids, index=pre_index):
            get_logger("yaw.runtime").info("Skipping scout card %s failing novelty gate.", clean_slug)
            return False, False
        return True, True
    return True, False


def _persist_scout_card_sync(
    rt: YawRuntime,
    card: tuple[str, str, str, str, Sequence[int]],
    pre_index: RetrievalIndex,
    pre_gen: int,
    roots: tuple[Path, Path, Path, Path | None],
) -> str | None:
    slug, title, body, kind, cited_ids = card
    db_path, corpus_root, wiki_root, raw_root = roots
    clean_slug, clean_title, clean_body, clean_kind, validated_ids, relation_specs = validate_wiki_card_args(
        slug, title, body, cited_ids, (), kind
    )
    ensure_ready(rt)
    expected_rel = make_wiki_rel_path(f"{clean_slug}.md")
    try:
        _, changed = resolve_and_write_wiki_card_sync(
            rt,
            get_retrieval_index(rt),
            clean_slug=clean_slug,
            clean_title=clean_title,
            clean_body=clean_body,
            clean_kind=clean_kind,
            validated_ids=validated_ids,
            relation_specs=relation_specs,
            db_path=db_path,
            corpus_root=corpus_root,
            wiki_root=wiki_root,
            raw_root=raw_root,
        )
    except YawRuntimeError as exc:
        with rt.index_lock:
            cur_gen = rt.index_generation
        is_concurrent_err = exc.code == "CONSISTENCY_ERROR" or (exc.code == "INVALID_INPUT" and cur_gen != pre_gen)
        if not is_concurrent_err or not _is_concurrent_source_drift(rt, pre_index, pre_gen, cited_ids, roots):
            raise
        get_logger("yaw.runtime").warning(
            "Skipping superseded scout wiki card %s.md after concurrent source edit/reindex (%s): %s",
            clean_slug,
            exc.code,
            redact_secrets(str(exc), rt.config.api_key, rt.config.auth_token),
        )
        return None
    if changed or not is_wiki_card_synced(
        get_ro_conn(rt, db_path), get_retrieval_index(rt), expected_rel, corpus_root, wiki_root, raw_root=raw_root
    ):
        return expected_rel
    return None


async def _run_scout_synthesis_call(
    rt: YawRuntime,
    scout_fn: Callable[..., tuple[str, str, str, str, Sequence[int]] | None],
    query: str,
    fresh: Sequence[HydratedPassage],
    active_lm: dspy.LM,
    slugs: Sequence[str],
    titles: dict[int, str],
    predictor: dspy.ReAct | None,
    dspy_tools: tuple[Any, ...],
    resolve_chunk_fn: Callable[[Sequence[int]], tuple[tuple[HydratedPassage, ...], dict[int, str]]],
    pass1_top5_ids: frozenset[int] | None,
    pre_index: RetrievalIndex,
    lm_sem: asyncio.Semaphore,
) -> tuple[str, str, str, str, Sequence[int]] | None:
    async with lm_sem:
        if not is_scout_active(rt):
            return None
        try:
            return await asyncio.to_thread(
                scout_fn,
                query,
                fresh[:5],
                active_lm,
                existing_slugs=slugs,
                source_titles=titles,
                predictor=predictor,
                tools=dspy_tools,
                max_iters=yw.SCOUT_MAX_ITERS,
                resolve_chunk_fn=resolve_chunk_fn,
                tail_passages=fresh[5:20],
                max_body_bytes=yw.SCOUT_MAX_BODY_BYTES,
                pass1_top5_ids=pass1_top5_ids,
                index=pre_index,
            )
        except YawRuntimeError as exc:
            if not yr.is_source_drift_error(exc):
                raise
            get_logger("yaw.runtime").warning(
                "Skipping superseded scout synthesis after concurrent disk edit: %s",
                redact_secrets(str(exc), rt.config.api_key, rt.config.auth_token),
            )
            return None


async def _synthesize_scout_candidate(
    rt: YawRuntime, item: ScoutQueueItem, active_lm: dspy.LM, roots: tuple[Path, Path, Path, Path | None]
) -> tuple[tuple[str, str, str, str, Sequence[int]], frozenset[int] | None, RetrievalIndex, int] | None:
    query, passages, next_candidates, _, heal_target_rel = item
    db_path, corpus_root, wiki_root, raw_root = roots
    _, lm_sem = ensure_async_primitives(rt)
    scout_fn = synthesize_scout_card if synthesize_scout_card is not None else yw.synthesize_scout_card
    fresh, slugs, titles = await asyncio.to_thread(prepare_scout_context, rt, passages, next_candidates)
    if not fresh or not is_scout_active(rt):
        return None
    with rt.index_lock:
        pre_index, pre_gen = get_retrieval_index(rt), rt.index_generation
    dspy_tools, predictor = _get_or_build_scout_predictor(rt)
    resolve_chunk_fn = _make_scout_chunk_resolver(rt, db_path, corpus_root, wiki_root, raw_root)
    pass1_top5_ids = (
        None
        if heal_target_rel is not None
        else frozenset(
            [hp.pointer.chunk_id for hp in passages[:5]]
            + [cid for cid, _ in next_candidates[: max(0, 5 - len(passages))]]
        )
    )
    card = await _run_scout_synthesis_call(
        rt,
        scout_fn,
        query,
        fresh,
        active_lm,
        slugs,
        titles,
        predictor,
        dspy_tools,
        resolve_chunk_fn,
        pass1_top5_ids,
        pre_index,
        lm_sem,
    )
    if card is None or not is_scout_active(rt):
        return None
    slug, title, body, kind, cited_ids = card
    if heal_target_rel is not None:
        slug = heal_target_rel.removesuffix(".md")
    clean_slug = validate_wiki_slug_or_raise(slug)
    return (clean_slug, title, body, kind, cited_ids), pass1_top5_ids, pre_index, pre_gen


async def _persist_validated_scout_card(
    rt: YawRuntime,
    query: str,
    card: tuple[str, str, str, str, Sequence[int]],
    pass1_top5_ids: frozenset[int] | None,
    pre_index: RetrievalIndex,
    pre_gen: int,
    roots: tuple[Path, Path, Path, Path | None],
) -> None:
    clean_slug, title, body, _, cited_ids = card
    should_write, needs_cf = await asyncio.to_thread(
        _can_write_scout_card_sync, clean_slug, roots, cited_ids, pass1_top5_ids, pre_index
    )
    if not should_write:
        return
    if needs_cf and not await _passes_counterfactual_rerank(
        rt, pre_index, roots[0], query, title, body, tuple(cited_ids)
    ):
        get_logger("yaw.runtime").info("Skipping scout card %s failing counterfactual re-rank check.", clean_slug)
        return
    if (
        needs_sync_rel := await asyncio.to_thread(_persist_scout_card_sync, rt, card, pre_index, pre_gen, roots)
    ) is not None:
        with rt.state_lock:
            rt.scout_written_rels.add(needs_sync_rel)


async def process_scout_item(rt: YawRuntime, item: ScoutQueueItem, active_lm: dspy.LM) -> None:
    """Synthesize and persist one queued wiki scout card when fresh, active, and non-stale."""
    if not is_scout_active(rt):
        return
    db_path, corpus_root, wiki_root = resolve_rt_paths(rt)
    if wiki_root is None:
        return
    roots = (db_path, corpus_root, wiki_root, resolve_raw_root(rt.config))
    if (synth := await _synthesize_scout_candidate(rt, item, active_lm, roots)) is None:
        return
    card, pass1_top5_ids, pre_index, pre_gen = synth
    await _persist_validated_scout_card(rt, item[0], card, pass1_top5_ids, pre_index, pre_gen, roots)


async def run_scout_worker(
    rt: YawRuntime,
    queue: asyncio.Queue[ScoutQueueItem],
    active_lm: dspy.LM,
    on_error: Callable[[Exception], None] | None = None,
) -> None:
    """Drain `queue` sequentially while `rt` stays active, propagating fatal worker errors."""
    try:
        while not rt.stop_event.is_set():
            item = await queue.get()
            try:
                await process_scout_item(rt, item, active_lm)
            finally:
                queue.task_done()
    except Exception as exc:
        get_logger("yaw.runtime").error(
            "Fatal wiki scout worker error: %s",
            redact_secrets(f"{type(exc).__name__}: {exc}", rt.config.api_key, rt.config.auth_token),
        )
        if on_error is not None:
            on_error(exc)
        else:
            record_runtime_error(rt, exc)
        raise


def raise_if_scout_failed(rt: YawRuntime, scout_task: asyncio.Task[None], *, require_nonempty: bool = False) -> None:
    """Raise the underlying worker exception or `NOT_READY` if `scout_task` exited prematurely."""
    if scout_task.cancelled():
        return
    if (exc := scout_task.exception()) is not None:
        raise exc
    if not rt.stop_event.is_set() and (
        not require_nonempty or (rt.scout_queue is not None and not rt.scout_queue.empty())
    ):
        raise YawRuntimeError("NOT_READY", "Wiki scout worker exited unexpectedly.")


async def wait_for_scout_idle(rt: YawRuntime, timeout: float | None = 60.0) -> bool:
    """Drain queued scout synthesis items, fail fast on worker error, and await live RetrievalIndex sync."""
    validated_tmo = validate_optional_timeout(timeout, "timeout")
    deadline = None if validated_tmo is None else time.monotonic() + validated_tmo
    if (queue := rt.scout_queue) is not None:
        scout_task = rt.scout_task
        if scout_task is not None and scout_task.done():
            raise_if_scout_failed(rt, scout_task, require_nonempty=True)
        else:
            join_task = asyncio.create_task(queue.join())
            tasks: set[asyncio.Task[Any]] = {join_task} | ({scout_task} if scout_task is not None else set())
            try:
                wait_tmo = None if deadline is None else max(0.0, deadline - time.monotonic())
                done, _ = await asyncio.wait(tasks, timeout=wait_tmo, return_when=asyncio.FIRST_COMPLETED)
                if not done:
                    assert validated_tmo is not None
                    raise YawRuntimeError(
                        "NOT_READY", f"Timed out waiting for wiki scout queue after {validated_tmo:.1f}s."
                    )
                if scout_task is not None and (scout_task in done or scout_task.done()):
                    raise_if_scout_failed(rt, scout_task)
            finally:
                if not join_task.done():
                    join_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await join_task
    with rt.state_lock:
        pending_rels = tuple(rt.scout_written_rels)
    if pending_rels:
        rem_tmo = None if deadline is None else max(0.0, deadline - time.monotonic())
        await await_wiki_paths_synced(rt, pending_rels, rem_tmo, raise_on_failure=True)
    return True
