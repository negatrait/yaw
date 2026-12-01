"""Stale wiki card healing orchestration (`aheal_stale_wiki`) and bounded batch enqueue."""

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
from yaw.core import format_query_for_embedding, get_logger, make_wiki_rel_path, require_strict_int
from yaw.runtime.state import (
    ScoutQueueItem,
    YawRuntime,
    aembed_texts,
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
    queued: list[str] = []
    skipped: list[str] = []
    if (q := rt.scout_queue) is None or not is_scout_active(rt):
        return queued, list(to_heal)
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
    for card_rel, item in built:
        if item is None:
            skipped.append(card_rel)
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
            queued.append(card_rel)
        else:
            get_logger("yaw.runtime").warning("Scout queue full (maxsize=%d); skipped healing %s.", q.maxsize, card_rel)
            skipped.append(card_rel)
    return queued, skipped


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
