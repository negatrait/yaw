"""Thread-safe background scout queue scheduling and passive navigation harvesting."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Sequence
from typing import TYPE_CHECKING

import yaw.retrieval as yr
import yaw.wiki as yw
from yaw.core import HydratedPassage, get_logger, is_wiki_rel_path
from yaw.runtime.state import ScoutQueueItem, YawRuntime

if TYPE_CHECKING:
    from yaw.retrieval import RetrievalIndex, SearchResult


def collect_scout_tail_candidates(
    passages: Sequence[HydratedPassage], res: SearchResult | None
) -> tuple[tuple[int, float], ...]:
    """Collect up to 15 unique rank 6-20 tail `(chunk_id, score)` candidates outside `passages`."""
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


def _discard_seen_scout_key(
    rt: YawRuntime,
    norm_q: str,
    harvest_key: tuple[str, frozenset[int]] | None,
    gen: int,
    *,
    decrement_reserved: bool = False,
) -> None:
    with rt.state_lock:
        if decrement_reserved:
            rt.scout_queue_reserved = max(0, rt.scout_queue_reserved - 1)
        if rt.scout_seen_gen != gen:
            return
        if harvest_key is not None:
            rt.nav_seen_harvests.discard(harvest_key)
        else:
            rt.scout_seen_queries.discard(norm_q)


def _put_scout_item_on_loop(
    rt: YawRuntime,
    item: ScoutQueueItem,
    norm_q: str,
    harvest_key: tuple[str, frozenset[int]] | None = None,
    reserved: bool = False,
) -> bool:
    try:
        if (q := rt.scout_queue) is not None:
            try:
                q.put_nowait(item)
                return True
            except asyncio.QueueFull:
                get_logger("yaw.runtime").warning("Scout queue full (maxsize=%d); skipped query.", q.maxsize)
        _discard_seen_scout_key(rt, norm_q, harvest_key, item[3])
        return False
    finally:
        if reserved:
            with rt.state_lock:
                rt.scout_queue_reserved = max(0, rt.scout_queue_reserved - 1)


def _try_reserve_scout_slot(
    rt: YawRuntime,
    norm_q: str,
    harvest_key: tuple[str, frozenset[int]] | None,
    gen: int,
    current_gen: int,
    running_loop: asyncio.AbstractEventLoop | None,
) -> tuple[bool, bool]:
    with rt.state_lock:
        q = rt.scout_queue
        if q is None or rt.stop_event.is_set() or rt.lifecycle != "ready":
            return False, False
        if gen != current_gen or gen < rt.scout_seen_gen:
            return False, False
        if gen > rt.scout_seen_gen:
            rt.scout_seen_queries.clear()
            rt.nav_seen_harvests.clear()
            rt.scout_seen_gen = gen
        already_seen = (
            harvest_key in rt.nav_seen_harvests if harvest_key is not None else norm_q in rt.scout_seen_queries
        )
        if already_seen:
            return False, False
        if q.maxsize > 0 and (q.qsize() + rt.scout_queue_reserved) >= q.maxsize:
            get_logger("yaw.runtime").warning("Scout queue full (maxsize=%d); skipped query.", q.maxsize)
            return False, False
        if harvest_key is not None:
            rt.nav_seen_harvests.add(harvest_key)
        else:
            rt.scout_seen_queries.add(norm_q)
        is_direct = rt.async_loop is None or running_loop is rt.async_loop
        if not is_direct:
            rt.scout_queue_reserved += 1
        return True, is_direct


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
    try:
        running_loop = asyncio.get_running_loop()
    except RuntimeError:
        running_loop = None
    accepted, is_direct = _try_reserve_scout_slot(rt, norm_q, harvest_key, gen, current_gen, running_loop)
    if not accepted:
        return False
    item: ScoutQueueItem = (stripped_q, passages, tail_cands, gen, None)
    if is_direct or rt.async_loop is None:
        return _put_scout_item_on_loop(rt, item, norm_q, harvest_key, reserved=False)
    try:
        rt.async_loop.call_soon_threadsafe(_put_scout_item_on_loop, rt, item, norm_q, harvest_key, True)
    except RuntimeError:
        _discard_seen_scout_key(rt, norm_q, harvest_key, gen, decrement_reserved=True)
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


def _latest_session_recall(
    rt: YawRuntime, session_key: str
) -> tuple[str, tuple[int, ...], tuple[HydratedPassage, ...], tuple[tuple[int, float], ...], int] | None:
    with rt.index_lock:
        current_gen = rt.index_generation
    with rt.state_lock:
        bucket = rt.nav_recent_recalls.get(session_key)
        if bucket is None:
            return None
        return next((entry for entry in reversed(bucket) if entry[4] == current_gen), None)


def _merge_harvest_tail(
    rec_passages: Sequence[HydratedPassage],
    rec_tail: Sequence[tuple[int, float]],
    discovered: Sequence[int],
) -> tuple[tuple[int, float], ...]:
    seen_tail: set[int] = {hp.pointer.chunk_id for hp in rec_passages}
    merged_tail: list[tuple[int, float]] = []
    for cid, sc in (*((c, 1.0) for c in discovered), *rec_tail):
        if cid in seen_tail:
            continue
        merged_tail.append((cid, sc))
        seen_tail.add(cid)
        if len(merged_tail) >= 15:
            break
    return tuple(merged_tail)


def harvest_navigation(
    rt: YawRuntime, passages: Sequence[HydratedPassage], *, allow_scout: bool = True, session_key: str = "default"
) -> None:
    """Enrich recent session recall with newly read/expanded corpus chunks and enqueue scout if active."""
    if not allow_scout or not passages:
        return
    nav_cids = tuple(
        hp.pointer.chunk_id
        for hp in passages
        if yw.is_fresh_passage(hp) and not is_wiki_rel_path(hp.pointer.rel_posix_path)
    )
    if not nav_cids or (recent := _latest_session_recall(rt, session_key)) is None:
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
    merged_tail = _merge_harvest_tail(rec_passages, rec_tail, discovered)
    _enqueue_scout_query(rt, rec_q, rec_passages, merged_tail, rec_gen, extra_ids=frozenset(discovered))


def handle_recall_scout_and_harvest(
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
    """Record recall context for session navigation harvest and enqueue background scout when gated."""
    if not allow_scout:
        return False
    stripped_q = query.strip()
    tail_cands = collect_scout_tail_candidates(passages, res)
    _record_recall_for_harvest(rt, index, stripped_q, res, passages, tail_cands, gen, session_key=session_key)
    if rt.scout_queue is not None and yw.should_queue_scout(res, passages, query=stripped_q, index=index):
        return _enqueue_scout_query(rt, stripped_q, passages, tail_cands, gen)
    return False
