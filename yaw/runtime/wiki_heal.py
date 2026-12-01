"""Stale wiki card healing and PMI blind-spot consolidation orchestration."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

import yaw.retrieval as yr
import yaw.wiki as yw
from yaw.core import YawRuntimeError, format_query_for_embedding, get_logger, make_wiki_rel_path, require_strict_int
from yaw.runtime.state import (
    ScoutQueueItem,
    YawRuntime,
    aembed_texts,
    get_retrieval_index,
    get_ro_conn,
    is_scout_active,
    resolve_raw_root,
    resolve_rt_paths,
)
from yaw.runtime.status import ensure_ready

if TYPE_CHECKING:
    from yaw.retrieval import RetrievalIndex

_RESERVED_QUERY_PREFIX_RE = re.compile(r"^task:\s*[^|\n]*\|\s*query:\s*", re.IGNORECASE)


def _sanitize_heal_query_heading(heading: str, fallback: str) -> str:
    cleaned = heading.strip()
    while (stripped := _RESERVED_QUERY_PREFIX_RE.sub("", cleaned)) != cleaned:
        cleaned = stripped.strip()
    if cleaned.startswith("task:"):
        cleaned = f"topic:{cleaned[5:]}"
    return cleaned or fallback


def build_heal_item_sync(
    rt: YawRuntime,
    index: RetrievalIndex,
    gen: int,
    db_path: Path,
    corpus_root: Path,
    wiki_root: Path,
    raw_root: Path | None,
    card_rel: str,
    card_title: str,
    src_rels: Sequence[str],
    q_vec: NDArray[np.float32],
) -> ScoutQueueItem | None:
    """Build one pinned heal `ScoutQueueItem` for `card_rel` against current index and sources."""
    if index.size == 0:
        return None
    card_wiki_rel = make_wiki_rel_path(card_rel)
    conn = get_ro_conn(rt, db_path)
    with yr.snapshot_tx(conn, require_fts=True):
        res = yr.prepare_search_rescore(
            index,
            q_vec,
            query_text=card_title,
            conn=conn,
            top_k=5,
            pool_k=yr.recall_pool_k(5),
            corpus_root=None,
            wiki_root=wiki_root,
            raw_root=raw_root,
            embedding_task_mode=rt.config.embedding_task_mode,
            strict=False,
        )
        assert not isinstance(res, yr.SentenceRescorePlan)
        filtered = [
            (cid, sc)
            for cid, sc in res.ranked
            if (p := index.pos_of(cid)) is not None and index.rel_path_at(p) != card_wiki_rel
        ]
        raw_top = yr.hydrate_ranked_passages(
            index,
            filtered[:5],
            corpus_root,
            conn=conn,
            top_k=5,
            include_island=True,
            wiki_root=wiki_root,
            raw_root=raw_root,
        )
    fresh_top = tuple(
        hp
        for hp in yw.verify_wiki_passages_freshness(raw_top, corpus_root, wiki_root, raw_root=raw_root)
        if yw.is_fresh_passage(hp)
    )
    top_ids = {hp.pointer.chunk_id for hp in fresh_top}
    src_set = set(src_rels)
    src_cands = [
        (int(index.chunk_ids[p]), 1.0)
        for p in range(index.size)
        if index.rel_path_at(p) in src_set and int(index.chunk_ids[p]) not in top_ids
    ]
    tail_cands: list[tuple[int, float]] = list(src_cands)
    seen = top_ids | {cid for cid, _ in tail_cands}
    for cid, sc in filtered[5:20]:
        if cid not in seen:
            tail_cands.append((cid, sc))
            seen.add(cid)
    if not fresh_top and not tail_cands:
        return None
    return (card_title, fresh_top, tuple(tail_cands[:15]), gen, card_rel)


def _parse_heal_cards_sync(wiki_root: Path, to_heal: Sequence[str]) -> list[yw.WikiCard]:
    return [yw.parse_wiki_card(wiki_root / rel, wiki_root, rel_path=rel) for rel in to_heal]


def _build_heal_items_batch_sync(
    rt: YawRuntime,
    index: RetrievalIndex,
    gen: int,
    db_path: Path,
    corpus_root: Path,
    wiki_root: Path,
    raw_root: Path | None,
    to_heal: Sequence[str],
    cards: Sequence[yw.WikiCard],
    q_embs: NDArray[np.float32],
) -> list[tuple[str, ScoutQueueItem | None]]:
    items: list[tuple[str, ScoutQueueItem | None]] = []
    for idx_c, (card_rel, card) in enumerate(zip(to_heal, cards, strict=True)):
        q_vec = np.asarray(q_embs[idx_c], dtype=np.float32).reshape(-1)
        item = build_heal_item_sync(
            rt,
            index,
            gen,
            db_path,
            corpus_root,
            wiki_root,
            raw_root,
            card_rel,
            card.title,
            tuple(s.rel_path for s in card.sources),
            q_vec,
        )
        items.append((card_rel, item))
    return items


async def _enqueue_heal_items(
    rt: YawRuntime,
    to_heal: Sequence[str],
    db_path: Path,
    corpus_root: Path,
    wiki_root: Path,
) -> tuple[list[str], list[str]]:
    if (q := rt.scout_queue) is None or not is_scout_active(rt):
        return [], list(to_heal)
    raw_root = resolve_raw_root(rt.config)
    task_mode = rt.config.embedding_task_mode
    cards = await asyncio.to_thread(_parse_heal_cards_sync, wiki_root, to_heal)
    safe_headings = [
        _sanitize_heal_query_heading(card.title, card_rel) for card_rel, card in zip(to_heal, cards, strict=True)
    ]
    q_embs = await aembed_texts(
        rt, [format_query_for_embedding(safe_heading, task_mode) for safe_heading in safe_headings]
    )
    with rt.index_lock:
        index, gen = rt.retrieval_index, rt.index_generation
    built = await asyncio.to_thread(
        _build_heal_items_batch_sync,
        rt,
        index,
        gen,
        db_path,
        corpus_root,
        wiki_root,
        raw_root,
        to_heal,
        cards,
        q_embs,
    )
    return _enqueue_bounded_scout_items(rt, q, built, action_label="healing")


def _enqueue_bounded_scout_items(
    rt: YawRuntime,
    q: asyncio.Queue[ScoutQueueItem],
    built: Sequence[tuple[str, ScoutQueueItem | None]],
    *,
    action_label: str,
) -> tuple[list[str], list[str]]:
    queued: list[str] = []
    skipped: list[str] = []
    for label, item in built:
        if item is None:
            skipped.append(label)
            continue
        enqueued = False
        with rt.state_lock:
            if q.maxsize <= 0 or (q.qsize() + rt.scout_queue_reserved) < q.maxsize:
                try:
                    q.put_nowait(item)
                    enqueued = True
                except asyncio.QueueFull:
                    pass
        if enqueued:
            queued.append(label)
        else:
            get_logger("yaw.runtime").warning(
                "Scout queue full (maxsize=%d); skipped %s %s.", q.maxsize, action_label, label
            )
            skipped.append(label)
    return queued, skipped


def _build_consolidation_items_sync(
    rt: YawRuntime,
    index: RetrievalIndex,
    gen: int,
    db_path: Path,
    corpus_root: Path,
    wiki_root: Path,
    raw_root: Path | None,
    blindspots: Sequence[yr.PmiCitationBlindspot],
) -> list[tuple[str, ScoutQueueItem | None]]:
    all_seed_ids = list(dict.fromkeys(cid for b in blindspots for cid in b.seed_chunk_ids))
    ranked = [(cid, 1.0) for cid in all_seed_ids if index.pos_of(cid) is not None]
    if not ranked:
        return [(f"{b.doc_a} <-> {b.doc_b}", None) for b in blindspots]
    conn = get_ro_conn(rt, db_path)
    with yr.snapshot_tx(conn, require_fts=False):
        raw = yr.hydrate_chunk_ids(
            index,
            ranked,
            corpus_root,
            conn=conn,
            include_island=True,
            strict=False,
            wiki_root=wiki_root,
            raw_root=raw_root,
        )
    fresh_by_cid = {
        hp.pointer.chunk_id: hp
        for hp in yw.verify_wiki_passages_freshness(raw, corpus_root, wiki_root, raw_root=raw_root)
        if yw.is_fresh_passage(hp)
    }
    items: list[tuple[str, ScoutQueueItem | None]] = []
    for b in blindspots:
        label = f"{b.doc_a} <-> {b.doc_b}"
        fresh_seeds = [fresh_by_cid[cid] for cid in b.seed_chunk_ids if cid in fresh_by_cid]
        if len(fresh_seeds) < 2:
            items.append((label, None))
            continue
        title_a = _sanitize_heal_query_heading(b.title_a, b.doc_a)
        title_b = _sanitize_heal_query_heading(b.title_b, b.doc_b)
        query = f"Bridge {title_a} ({b.doc_a}) and {title_b} ({b.doc_b})"
        item: ScoutQueueItem = (
            query,
            tuple(fresh_seeds[:5]),
            tuple((hp.pointer.chunk_id, 1.0) for hp in fresh_seeds[5:]),
            gen,
            None,
        )
        items.append((label, item))
    return items


async def aheal_stale_wiki(rt: YawRuntime, *, max_cards: int = 10) -> dict[str, Any]:
    """Run read-only lint_wiki and enqueue bounded Scout re-scouts for STALE_SOURCE and CARD_MARKED_STALE cards."""
    require_strict_int(max_cards, "aheal_stale_wiki(): max_cards", min_value=1)
    ensure_ready(rt)
    db_path, corpus_root, wiki_root = resolve_rt_paths(rt)
    if wiki_root is None:
        return {
            "wiki_root": None,
            "cards_checked": 0,
            "stale_cards": [],
            "issues": [],
            "queued": [],
            "skipped": [],
            "ok": True,
        }
    report = await asyncio.to_thread(yw.lint_wiki, rt.config)
    stale_rels = list(
        dict.fromkeys(
            issue.card_rel_path for issue in report.issues if issue.code in ("STALE_SOURCE", "CARD_MARKED_STALE")
        )
    )
    to_heal, skipped = stale_rels[:max_cards], list(stale_rels[max_cards:])
    queued: list[str] = []
    if to_heal:
        q_now, s_now = await _enqueue_heal_items(rt, to_heal, db_path, corpus_root, wiki_root)
        queued.extend(q_now)
        skipped.extend(s_now)
    return {
        "wiki_root": report.wiki_root,
        "cards_checked": report.cards_checked,
        "stale_cards": list(report.stale_cards),
        "issues": report.to_dict()["issues"],
        "queued": queued,
        "skipped": skipped,
        "ok": report.ok,
    }


async def aconsolidate_graph_blindspots(
    rt: YawRuntime,
    *,
    max_cards: int = 5,
    apply: bool = False,
) -> dict[str, Any]:
    """Mine PMI-vs-citation blind spots and optionally queue bounded cross-document Scout synthesis cards."""
    require_strict_int(max_cards, "aconsolidate_graph_blindspots(): max_cards", min_value=1)
    if not isinstance(apply, bool):
        raise YawRuntimeError("INVALID_INPUT", "aconsolidate_graph_blindspots(): apply must be a bool.")
    ensure_ready(rt)
    db_path, corpus_root, wiki_root = resolve_rt_paths(rt)
    with rt.index_lock:
        index = get_retrieval_index(rt)
        gen = rt.index_generation
    blindspots = await asyncio.to_thread(yr.find_pmi_citation_blindspots, index, max_pairs=max_cards)
    blindspot_rows = [
        {
            "doc_a": b.doc_a,
            "doc_b": b.doc_b,
            "title_a": b.title_a,
            "title_b": b.title_b,
            "pmi_score": float(b.pmi_score),
            "seed_chunk_ids": list(b.seed_chunk_ids),
        }
        for b in blindspots
    ]
    base_report: dict[str, Any] = {
        "wiki_root": str(wiki_root) if wiki_root is not None else None,
        "apply": apply,
        "blindspots": blindspot_rows,
        "queued": [],
        "skipped": [],
        "ok": True,
    }
    if not apply or not blindspots:
        return base_report
    q = rt.scout_queue
    if wiki_root is None or not rt.config.qa_model.strip() or q is None or not is_scout_active(rt):
        base_report["skipped"] = [f"{b.doc_a} <-> {b.doc_b}" for b in blindspots]
        return base_report
    raw_root = resolve_raw_root(rt.config)
    built = await asyncio.to_thread(
        _build_consolidation_items_sync, rt, index, gen, db_path, corpus_root, wiki_root, raw_root, blindspots
    )
    if not is_scout_active(rt, expected_gen=gen):
        base_report["skipped"] = [label for label, _ in built]
        return base_report
    queued, skipped = _enqueue_bounded_scout_items(rt, q, built, action_label="consolidating")
    base_report["queued"] = queued
    base_report["skipped"] = skipped
    return base_report
