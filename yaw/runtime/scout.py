"""Lazy Librarian wiki scouting, background worker loop, and live RetrievalIndex sync checks."""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaw.retrieval as yr
import yaw.wiki as yw
from yaw.core import (
    HydratedPassage,
    YawRuntimeError,
    get_logger,
    make_wiki_rel_path,
    normalize_ast_heading,
    redact_secrets,
    require_strict_int,
)

from .state import (
    RUNTIME_TOOL_ARG_DESCS,
    ScoutQueueItem,
    YawRuntime,
    ensure_async_primitives,
    ensure_ready,
    get_retrieval_index,
    get_ro_conn,
    record_runtime_error,
    resolve_raw_root,
    resolve_rt_paths,
    validate_optional_timeout,
    validate_text_input,
)

if TYPE_CHECKING:
    import dspy

    from yaw.retrieval import RetrievalIndex
    from yaw.wiki import WikiCardSource

# Test-patchable hook resolved lazily from yaw.wiki when None.
synthesize_scout_card: Callable[..., Any] | None = None


def is_scout_active(rt: YawRuntime, *, expected_gen: int | None = None) -> bool:
    """Return True when runtime is ready, unstopped, and optionally at `expected_gen`."""
    with rt.state_lock:
        if rt.stop_event.is_set() or rt.lifecycle != "ready":
            return False
    if expected_gen is not None:
        with rt.index_lock:
            return rt.index_generation == expected_gen
    return True


def prepare_scout_context(
    rt: YawRuntime, passages: Sequence[HydratedPassage], next_candidates: Sequence[tuple[int, float]]
) -> tuple[tuple[HydratedPassage, ...], tuple[str, ...], dict[int, str]]:
    """Hydrate fresh passages/next_candidates, existing wiki slugs, and grounded H1 source titles."""
    db_path, corpus_root, wiki_root = resolve_rt_paths(rt)
    raw_root = resolve_raw_root(rt.config)
    passage_budget = max(rt.config.chunk_size * 2, 2000)
    index = get_retrieval_index(rt)
    candidate_top = [hp for hp in passages if yw.is_fresh_passage(hp) and index.pos_of(hp.pointer.chunk_id) is not None]
    fresh_top: list[HydratedPassage] = []
    seen_cids: set[int] = set()
    fresh_next: list[HydratedPassage] = []
    if candidate_top or next_candidates:
        conn = get_ro_conn(rt, db_path)
        with yr.snapshot_tx(conn, require_fts=False):
            if candidate_top:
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
                verified_top = {
                    vhp.pointer.chunk_id: vhp
                    for vhp in yw.verify_wiki_passages_freshness(raw_top, corpus_root, wiki_root, raw_root=raw_root)
                    if yw.is_fresh_passage(vhp)
                }
                for hp in candidate_top:
                    cid = hp.pointer.chunk_id
                    if cid in seen_cids or (vhp := verified_top.get(cid)) is None:
                        continue
                    seen_cids.add(cid)
                    same_src = (
                        vhp.pointer.rel_posix_path == hp.pointer.rel_posix_path
                        and vhp.pointer.source_hash == hp.pointer.source_hash
                    )
                    chosen = hp if same_src else vhp
                    fresh_top.append(
                        replace(chosen, text=chosen.text[:passage_budget])
                        if len(chosen.text) > passage_budget
                        else chosen
                    )
            extra_ranked = [(cid, sc) for cid, sc in next_candidates if cid not in seen_cids]
            if extra_ranked:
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
                fresh_next = [
                    hp
                    for hp in yw.verify_wiki_passages_freshness(raw_next, corpus_root, wiki_root, raw_root=raw_root)
                    if yw.is_fresh_passage(hp)
                ]
    combined = (*fresh_top, *fresh_next)
    source_titles = _extract_source_titles(index, combined)
    existing_slugs = tuple(str(e["slug"]) for e in yw.list_wiki_cards(wiki_root)) if wiki_root is not None else ()
    return combined, existing_slugs, source_titles


def _extract_source_titles(index: RetrievalIndex, passages: Sequence[HydratedPassage]) -> dict[int, str]:
    titles: dict[int, str] = {}
    for hp in passages:
        pos = index.pos_of(hp.pointer.chunk_id)
        if pos is not None and (title := index.doc_titles.get(index.rel_path_at(pos), "")):
            titles[hp.pointer.chunk_id] = title
    return titles


def is_wiki_card_synced(
    conn: sqlite3.Connection | Path,
    index: RetrievalIndex,
    expected_rel: str,
    corpus_root: Path,
    wiki_root: Path | None = None,
    *,
    raw_root: Path | None = None,
) -> bool:
    """Return True when `expected_rel` is indexed in `index` and matches SQLite + disk fingerprints."""
    try:
        doc_i = index.distinct_paths.index(expected_rel)
    except ValueError:
        return False
    if (cg := index.citation_graph) is not None:
        positions = cg.dc_indices[int(cg.dc_indptr[doc_i]) : int(cg.dc_indptr[doc_i + 1])]
    else:
        positions = (index.path_idx == doc_i).nonzero()[0]
    if positions.size == 0:
        return False
    expected_cids = [int(index.chunk_ids[p]) for p in positions]
    ctx = (
        contextlib.nullcontext(conn)
        if isinstance(conn, sqlite3.Connection)
        else contextlib.closing(yr.open_readonly_db(conn))
    )
    with ctx as db_conn, yr.snapshot_tx(db_conn, require_fts=False):
        rows = db_conn.execute(
            "SELECT chunk_id, start_line, end_line, source_hash FROM chunks WHERE rel_path = ? ORDER BY chunk_id ASC",
            (expected_rel,),
        ).fetchall()
    if [int(r[0]) for r in rows] != expected_cids:
        return False
    for _, sl, el, sh in rows:
        if not yr.verify_source_fingerprint(
            corpus_root, expected_rel, int(sl), int(el), str(sh or ""), wiki_root=wiki_root, raw_root=raw_root
        )[0]:
            return False
    return True


def _resolve_wiki_card_sources(
    rt: YawRuntime,
    index: RetrievalIndex,
    validated_ids: Sequence[int],
    db_path: Path,
    corpus_root: Path,
    wiki_root: Path,
    raw_root: Path | None = None,
) -> tuple[WikiCardSource, ...]:
    if not validated_ids:
        return ()
    ranked: list[tuple[int, float]] = []
    for cid in dict.fromkeys(validated_ids):
        if index.pos_of(cid) is None:
            raise YawRuntimeError("INVALID_INPUT", f"Unknown source chunk_id={cid}.")
        ranked.append((cid, 1.0))
    raw = yr.hydrate_chunk_ids(
        index, ranked, corpus_root, conn=get_ro_conn(rt, db_path), strict=True, wiki_root=wiki_root, raw_root=raw_root
    )
    out: list[WikiCardSource] = []
    for hp in yw.verify_wiki_passages_freshness(raw, corpus_root, wiki_root, raw_root=raw_root):
        if hp.stale_on_disk:
            raise YawRuntimeError(
                "CONSISTENCY_ERROR", f"Source chunk_id={hp.pointer.chunk_id} failed disk fingerprint verification."
            )
        p = hp.pointer
        out.append(
            yw.WikiCardSource(
                rel_path=p.rel_posix_path, start_line=p.start_line, end_line=p.end_line, source_hash=p.source_hash
            )
        )
    return tuple(out)


async def write_validated_wiki_card(
    rt: YawRuntime,
    *,
    slug: str,
    title: str,
    body: str,
    source_chunk_ids: Sequence[int] = (),
    kind: str = "note",
) -> tuple[str, str, Path, bool]:
    """Validate inputs/sources and persist a Markdown wiki card under `wiki_root`."""
    try:
        clean_slug = yw.validate_wiki_slug(slug)
    except ValueError as exc:
        raise YawRuntimeError("INVALID_INPUT", str(exc)) from exc
    clean_title = normalize_ast_heading(validate_text_input(title, "Wiki title"))
    if not clean_title:
        raise YawRuntimeError("INVALID_INPUT", "write_wiki_and_sync(): Wiki title must not be empty.")
    clean_body = validate_text_input(body, "Wiki body")
    clean_kind = validate_text_input(kind, "Wiki kind")
    if isinstance(source_chunk_ids, (str, bytes)) or not isinstance(source_chunk_ids, Sequence):
        raise YawRuntimeError(
            "INVALID_INPUT", "write_wiki_and_sync(): source_chunk_ids must be a sequence of positive integers."
        )
    validated_ids = [require_strict_int(c, "source_chunk_ids element", min_value=1) for c in source_chunk_ids]
    ensure_ready(rt)
    if rt.config.wiki_root is None:
        raise YawRuntimeError("INVALID_INPUT", "write_wiki_and_sync(): YawConfig.wiki_root must be configured.")
    db_path, corpus_root, wiki_root = resolve_rt_paths(rt)
    assert wiki_root is not None
    idx = get_retrieval_index(rt)
    sources = await asyncio.to_thread(
        _resolve_wiki_card_sources, rt, idx, validated_ids, db_path, corpus_root, wiki_root, resolve_raw_root(rt.config)
    )
    expected_rel = make_wiki_rel_path(f"{clean_slug}.md")
    card_path, changed = await asyncio.to_thread(
        yw.write_wiki_card, wiki_root, clean_slug, clean_title, clean_body, sources=sources, kind=clean_kind
    )
    return clean_slug, expected_rel, card_path, changed


def _build_scout_dspy_tools_and_predictor(
    rt: YawRuntime, base_pred: dspy.ReAct | None
) -> tuple[tuple[Any, ...], dspy.ReAct | None]:
    if rt.scout_tool_factory is None:
        return (), base_pred
    import dspy

    fns = rt.scout_tool_factory(rt, allow_scout=False, include_title=True)
    dspy_tools = tuple(dspy.Tool(fn, arg_desc=desc) for fn, desc in zip(fns, RUNTIME_TOOL_ARG_DESCS, strict=True))
    if not dspy_tools:
        return dspy_tools, base_pred
    active_pred = yw.build_scout_predictor(tools=dspy_tools, max_iters=4)
    if base_pred is not None:
        base_state = base_pred.dump_state()
        base_react = base_state.get("react") if isinstance(base_state, dict) else None
        if bool(set(getattr(base_pred, "tools", ()) or ()) - {"submit"}):
            active_pred.load_state(base_state)
        elif isinstance(base_react, dict) and base_react.get("demos"):
            active_state = active_pred.dump_state()
            active_state["react"]["demos"] = base_react["demos"]
            active_pred.load_state(active_state)
    active_pred.set_lm(None)
    return dspy_tools, active_pred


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
        fresh = tuple(
            hp
            for hp in yw.verify_wiki_passages_freshness(raw, corpus_root, wiki_root, raw_root=raw_root)
            if yw.is_fresh_passage(hp)
        )
        return fresh, _extract_source_titles(index, fresh)

    return _resolve


def _is_concurrent_source_drift(
    rt: YawRuntime,
    pre_index: RetrievalIndex,
    pre_gen: int,
    cited_ids: Sequence[int],
    db_path: Path,
    corpus_root: Path,
    wiki_root: Path,
    raw_root: Path | None,
) -> bool:
    if not cited_ids:
        return False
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


async def process_scout_item(rt: YawRuntime, item: ScoutQueueItem, active_lm: dspy.LM) -> None:
    """Synthesize and persist one queued wiki scout card when fresh, active, and non-stale."""
    query, passages, next_candidates, _ = item
    if not is_scout_active(rt):
        return
    db_path, corpus_root, wiki_root = resolve_rt_paths(rt)
    if wiki_root is None:
        return
    raw_root = resolve_raw_root(rt.config)
    _, _, lm_sem = ensure_async_primitives(rt)
    scout_fn = synthesize_scout_card if synthesize_scout_card is not None else yw.synthesize_scout_card
    fresh, slugs, titles = await asyncio.to_thread(prepare_scout_context, rt, passages, next_candidates)
    if not fresh or not is_scout_active(rt):
        return
    with rt.index_lock:
        pre_index = get_retrieval_index(rt)
        pre_gen = rt.index_generation
    with rt.state_lock:
        base_pred = rt.scout_predictor
    dspy_tools, predictor = _build_scout_dspy_tools_and_predictor(rt, base_pred)
    resolve_chunk_fn = _make_scout_chunk_resolver(rt, db_path, corpus_root, wiki_root, raw_root)
    async with lm_sem:
        if not is_scout_active(rt):
            return
        card = await asyncio.to_thread(
            scout_fn,
            query,
            fresh,
            active_lm,
            existing_slugs=slugs,
            source_titles=titles,
            predictor=predictor,
            tools=dspy_tools,
            max_iters=4,
            resolve_chunk_fn=resolve_chunk_fn,
        )
    if card is None or not is_scout_active(rt):
        return
    slug, title, body, kind, cited_ids = card
    target_rel = f"{slug}.md"
    if (wiki_root / target_rel).is_file() and not await asyncio.to_thread(
        yw.is_wiki_card_stale_on_disk, target_rel, corpus_root, wiki_root, raw_root=raw_root
    ):
        get_logger("yaw.runtime").info("Skipping scout overwrite of fresh existing wiki card %s.", target_rel)
        return
    try:
        _, expected_rel, _, changed = await write_validated_wiki_card(
            rt, slug=slug, title=title, body=body, source_chunk_ids=cited_ids, kind=kind
        )
    except YawRuntimeError as exc:
        with rt.index_lock:
            cur_gen = rt.index_generation
        is_concurrent_err = exc.code == "CONSISTENCY_ERROR" or (exc.code == "INVALID_INPUT" and cur_gen != pre_gen)
        if not is_concurrent_err or not await asyncio.to_thread(
            _is_concurrent_source_drift,
            rt,
            pre_index,
            pre_gen,
            cited_ids,
            db_path,
            corpus_root,
            wiki_root,
            raw_root,
        ):
            raise
        get_logger("yaw.runtime").warning(
            "Skipping superseded scout wiki card %s after concurrent source edit/reindex (%s): %s",
            target_rel,
            exc.code,
            redact_secrets(str(exc), rt.config.api_key),
        )
        return
    needs_sync = changed
    if not needs_sync:
        needs_sync = not await asyncio.to_thread(
            lambda: is_wiki_card_synced(
                get_ro_conn(rt, db_path),
                get_retrieval_index(rt),
                expected_rel,
                corpus_root,
                wiki_root,
                raw_root=raw_root,
            )
        )
    if needs_sync:
        with rt.state_lock:
            rt.scout_written_rels.add(expected_rel)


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
            "Fatal wiki scout worker error: %s", redact_secrets(f"{type(exc).__name__}: {exc}", rt.config.api_key)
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


async def await_wiki_paths_synced(
    rt: YawRuntime,
    expected_rels: Collection[str],
    timeout: float | None,
    wait_evt: asyncio.Event | None = None,
    *,
    raise_on_failure: bool = False,
) -> bool:
    """Await live RetrievalIndex and SQLite fingerprint synchronization for `expected_rels`."""
    pending = set(expected_rels)
    if not pending:
        return True
    db_path, corpus_root, wiki_root = resolve_rt_paths(rt)
    raw_root = resolve_raw_root(rt.config)
    if wiki_root is None and raw_root is None:
        return True
    validated_tmo = validate_optional_timeout(timeout, "timeout")
    deadline = None if validated_tmo is None else time.monotonic() + validated_tmo
    evt = wait_evt or asyncio.Event()
    if wait_evt is None:
        rt.reconcile_waiters.add(evt)
    try:
        while pending:
            evt.clear()

            def _check_batch(rels: tuple[str, ...], snap: RetrievalIndex) -> set[str]:
                conn = get_ro_conn(rt, db_path)
                return {
                    rel
                    for rel in rels
                    if is_wiki_card_synced(conn, snap, rel, corpus_root, wiki_root, raw_root=raw_root)
                }

            synced_now = await asyncio.to_thread(_check_batch, tuple(pending), get_retrieval_index(rt))
            pending -= synced_now
            with rt.state_lock:
                rt.scout_written_rels -= synced_now
            if not pending:
                return True
            err: BaseException | None = rt.pipeline.error
            if err is None and (rt.stop_event.is_set() or rt.lifecycle in ("error", "stopping", "stopped")):
                err = YawRuntimeError("SHUTTING_DOWN", "Runtime stopped while waiting for wiki scout sync.")
            elif err is None and deadline is not None and deadline - time.monotonic() <= 0.0:
                err = YawRuntimeError(
                    "NOT_READY",
                    f"Timed out waiting for wiki scout cards to sync after {validated_tmo:.1f}s: {sorted(pending)}",
                )
            if err is not None:
                if raise_on_failure:
                    raise err
                return False
            with contextlib.suppress(TimeoutError):
                if deadline is None:
                    await evt.wait()
                else:
                    await asyncio.wait_for(evt.wait(), timeout=max(0.0, deadline - time.monotonic()))
        return True
    finally:
        if wait_evt is None:
            rt.reconcile_waiters.discard(evt)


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
