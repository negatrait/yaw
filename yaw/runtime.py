"""Plain zero-wrapper async YawRuntime lifecycle, Lazy Librarian scouting, and query entrypoints."""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import os
import secrets
import sqlite3
import threading
import time
from collections.abc import AsyncGenerator, Callable, Collection, Coroutine, Generator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import dspy
import filelock
import numpy as np
from dspy.lm15 import LM15Error
from dspy.utils.exceptions import DSPyError
from numpy.typing import NDArray

from yaw.core import (
    DaemonStatus,
    EmbedFn,
    HydratedPassage,
    YawConfig,
    YawRuntimeError,
    configure_logging,
    format_query_for_embedding,
    get_logger,
    make_wiki_rel_path,
    normalize_ast_heading,
    redact_secrets,
    require_path,
    require_strict_int,
    write_text_atomic,
)
from yaw.pipeline import DspyBatchEmbedder, PipelineSession, aupdate_pipeline_once, open_pipeline_lifespan
from yaw.retrieval import (
    RetrievalIndex,
    SearchResult,
    SentenceRescorePlan,
    build_retrieval_index,
    empty_retrieval_index,
    expand_citation_neighbors,
    fetch_chunk_titles,
    finalize_search_rescore,
    hydrate_chunk_ids,
    hydrate_ranked_passages,
    lexical_search,
    open_readonly_db,
    prepare_search_rescore,
    recall_pool_k,
    snapshot_tx,
    verify_source_fingerprint,
)
from yaw.retrieval import (
    build_recall_payload as build_recall_payload,
)
from yaw.retrieval import (
    dump_recall_json as dump_recall_json,
)
from yaw.retrieval import (
    format_recall_text as format_recall_text,
)
from yaw.wiki import (
    WikiCardSource,
    build_scout_predictor,
    create_lm,
    is_fresh_passage,
    is_wiki_card_stale_on_disk,
    list_wiki_cards,
    read_wiki_card,
    should_queue_scout,
    synthesize_scout_card,
    validate_wiki_slug,
    verify_wiki_passages_freshness,
    write_wiki_card,
)

MAX_RECALL_TOP_K = 20

type ScoutQueueItem = tuple[str, tuple[HydratedPassage, ...], tuple[tuple[int, float], ...], int]


@dataclass(slots=True)
class YawRuntime:
    """Mutable async runtime state owning lock, CocoIndex pipeline, semaphores, and RetrievalIndex."""

    config: YawConfig
    pipeline: PipelineSession
    lm: dspy.LM | None
    embed_fn: EmbedFn
    file_lock: filelock.FileLock
    index_lock: threading.RLock = field(default_factory=threading.RLock)
    retrieval_index: RetrievalIndex = field(default_factory=empty_retrieval_index)
    lifecycle: str = "starting"
    last_error: str | None = None
    last_sync_at: float | None = None
    stop_event: threading.Event = field(default_factory=threading.Event)
    owns_file_lock: bool = True
    index_generation: int = 0
    ready_evt: asyncio.Event | None = None
    async_loop: asyncio.AbstractEventLoop | None = None
    async_loop_thread_id: int | None = None
    async_query_sem: asyncio.Semaphore | None = None
    async_embed_sem: asyncio.Semaphore | None = None
    async_lm_sem: asyncio.Semaphore | None = None
    embed_uses_async: bool = False
    state_lock: threading.Lock = field(default_factory=threading.Lock)
    active_queries: int = 0
    active_op: str | None = None
    reconcile_waiters: set[asyncio.Event] = field(default_factory=set)
    scout_queue: asyncio.Queue[ScoutQueueItem] | None = None
    scout_predictor: dspy.Predict | None = None
    scout_task: asyncio.Task[None] | None = None
    scout_seen_queries: set[str] = field(default_factory=set)
    scout_seen_gen: int = 0
    scout_written_rels: set[str] = field(default_factory=set)
    active_qa_tasks: set[asyncio.Task[Any]] = field(default_factory=set)


def control_token_path(cfg: YawConfig) -> Path:
    """Return the path of the daemon HTTP control token beside yaw.db.lock."""
    return require_path(cfg.lock_path, "lock_path").parent / "control.token"


def _acquire_file_lock(cfg: YawConfig) -> filelock.FileLock:
    lock_path = require_path(cfg.lock_path, "lock_path")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = filelock.FileLock(str(lock_path), timeout=0)
    try:
        lock.acquire(timeout=0)
    except filelock.Timeout as exc:
        raise YawRuntimeError("BUSY", f"Lock {lock_path} is already held by another YAW instance.") from exc
    return lock


@contextlib.contextmanager
def acquire_daemon_control(cfg: YawConfig) -> Generator[tuple[filelock.FileLock, str]]:
    """Acquire exclusive yaw.db.lock first, then write/cleanup 0o600 .yaw/control.token under lock."""
    file_lock = _acquire_file_lock(cfg)
    tok_path = control_token_path(cfg)
    token = secrets.token_hex(32)
    tmp_path = tok_path.with_name(f".{tok_path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(fd, token.encode("ascii"))
        finally:
            os.close(fd)
        tmp_path.replace(tok_path)
        yield file_lock, token
    finally:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        with contextlib.suppress(OSError):
            tok_path.unlink(missing_ok=True)
        if file_lock.is_locked:
            file_lock.release()


def sync_embed_concurrency_limit(embed_max_in_flight: int) -> int:
    """Clamp sync embed_fn thread offload concurrency to leave >= 4 default-executor workers free."""
    default_pool_cap = min(32, (os.process_cpu_count() or 1) + 4)
    return max(1, min(int(embed_max_in_flight), default_pool_cap - 4))


def get_retrieval_index(rt: YawRuntime) -> RetrievalIndex:
    """Return the active immutable RetrievalIndex snapshot under short RLock."""
    with rt.index_lock:
        return rt.retrieval_index


def reload_retrieval_index(rt: YawRuntime, conn: sqlite3.Connection | None = None) -> RetrievalIndex:
    """Rebuild RetrievalIndex from ?mode=ro WAL outside index_lock and atomically swap it in."""
    db_path = require_path(rt.config.db_path, "db_path")
    with contextlib.nullcontext(conn) if conn is not None else contextlib.closing(open_readonly_db(db_path)) as ro_conn:
        try:
            new_idx = build_retrieval_index(
                ro_conn,
                expected_embedding_model=rt.config.embedding_model,
                expected_task_mode=rt.config.embedding_task_mode,
            )
        except YawRuntimeError as exc:
            if exc.code == "INDEX_NOT_READY":
                with rt.index_lock:
                    if rt.pipeline.live and rt.index_generation > 0:
                        return rt.retrieval_index
            raise
    with rt.index_lock:
        rt.retrieval_index = new_idx
        rt.index_generation += 1
        current_idx = rt.retrieval_index
    now = time.time()
    with rt.state_lock:
        rt.last_sync_at = now
    return current_idx


def _resolve_existing_path(raw: Path | str | None) -> Path | None:
    return Path(raw) if raw is not None and Path(raw).is_file() else None


def resolve_program_path(cfg: YawConfig) -> Path | None:
    """Resolve the configured compiled QA program path when present on disk."""
    return _resolve_existing_path(cfg.compiled_program_path)


def resolve_scout_path(cfg: YawConfig) -> Path | None:
    """Resolve the configured compiled scout predictor path when present on disk."""
    return _resolve_existing_path(cfg.compiled_scout_path)


def reload_scout_predictor(rt: YawRuntime, artifact_path: Path | None = None) -> dspy.Predict:
    """Load or reload `rt.scout_predictor` from `artifact_path` (or `cfg.compiled_scout_path`)."""
    target = artifact_path if artifact_path is not None else resolve_scout_path(rt.config)
    predictor = build_scout_predictor(artifact_path=target)
    with rt.state_lock:
        rt.scout_predictor = predictor
    return predictor


def _resolve_active_lm(cfg: YawConfig, lm: dspy.LM | None) -> dspy.LM | None:
    return lm if lm is not None else (create_lm(cfg) if cfg.qa_model.strip() else None)


def _resolve_wiki_root(cfg: YawConfig) -> Path | None:
    return Path(cfg.wiki_root).resolve() if cfg.wiki_root is not None else None


def _notify_reconcile_waiters(rt: YawRuntime | None) -> None:
    if rt is not None:
        for waiter in tuple(rt.reconcile_waiters):
            waiter.set()


def _record_runtime_error(rt: YawRuntime, exc: BaseException) -> None:
    msg = redact_secrets(f"{type(exc).__name__}: {exc}", rt.config.api_key)
    with rt.state_lock:
        rt.last_error = msg
        if rt.lifecycle not in ("stopping", "stopped"):
            rt.lifecycle = "error"


def _mark_ready(rt: YawRuntime) -> None:
    now = time.time()
    with rt.state_lock:
        if rt.lifecycle in ("stopping", "stopped") or rt.stop_event.is_set():
            return
        if rt.lifecycle == "starting":
            rt.lifecycle = "ready"
        rt.last_sync_at = now
        rt.last_error = None


def _is_scout_active(rt: YawRuntime, *, expected_gen: int | None = None) -> bool:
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
    corpus_root = require_path(rt.config.corpus_root, "corpus_root")
    wiki_root, db_path = _resolve_wiki_root(rt.config), require_path(rt.config.db_path, "db_path")
    fresh_top = [hp for hp in passages if is_fresh_passage(hp)]
    seen_cids = {hp.pointer.chunk_id for hp in fresh_top}
    extra_ranked = [(cid, sc) for cid, sc in next_candidates if cid not in seen_cids]
    index = get_retrieval_index(rt)
    fresh_next: list[HydratedPassage] = []
    if extra_ranked:
        with contextlib.closing(open_readonly_db(db_path)) as conn, snapshot_tx(conn, require_fts=False):
            raw_next = hydrate_ranked_passages(
                index,
                extra_ranked,
                corpus_root,
                conn=conn,
                top_k=len(extra_ranked),
                include_island=True,
                wiki_root=wiki_root,
            )
        fresh_next = [
            hp for hp in verify_wiki_passages_freshness(raw_next, corpus_root, wiki_root) if is_fresh_passage(hp)
        ]
    combined = (*fresh_top, *fresh_next)
    source_titles = {
        hp.pointer.chunk_id: title
        for hp in combined
        if (pos := index.pos_of(hp.pointer.chunk_id)) is not None
        and (title := index.doc_titles.get(index.rel_path_at(pos), ""))
    }
    existing_slugs = tuple(str(e["slug"]) for e in list_wiki_cards(wiki_root)) if wiki_root is not None else ()
    return combined, existing_slugs, source_titles


async def _process_scout_item(rt: YawRuntime, item: ScoutQueueItem, active_lm: dspy.LM) -> None:
    query, passages, next_candidates, gen = item
    if not _is_scout_active(rt, expected_gen=gen) or (wiki_root := _resolve_wiki_root(rt.config)) is None:
        return
    corpus_root = require_path(rt.config.corpus_root, "corpus_root")
    _, _, lm_sem = _ensure_async_primitives(rt)
    try:
        fresh, slugs, titles = await asyncio.to_thread(prepare_scout_context, rt, passages, next_candidates)
        if not fresh or not _is_scout_active(rt, expected_gen=gen):
            return
        with rt.state_lock:
            predictor = rt.scout_predictor
        async with lm_sem:
            if not _is_scout_active(rt, expected_gen=gen):
                return
            card = await asyncio.to_thread(
                synthesize_scout_card,
                query,
                fresh,
                active_lm,
                existing_slugs=slugs,
                source_titles=titles,
                predictor=predictor,
            )
        if card is None or not _is_scout_active(rt, expected_gen=gen):
            return
        slug, title, body, kind, cited_ids = card
        target_rel = f"{slug}.md"
        if (wiki_root / target_rel).is_file() and not await asyncio.to_thread(
            is_wiki_card_stale_on_disk, target_rel, corpus_root, wiki_root
        ):
            get_logger("yaw.runtime").info("Skipping scout overwrite of fresh existing wiki card %s.", target_rel)
            return
        res = await write_wiki_and_sync(
            rt, slug=slug, title=title, body=body, source_chunk_ids=cited_ids, kind=kind, wait_for_sync=False
        )
        if res["changed"] or not res["synced"]:
            with rt.state_lock:
                rt.scout_written_rels.add(str(res["rel_path"]))
    except (YawRuntimeError, OSError, TimeoutError, ValueError, DSPyError, LM15Error) as exc:
        get_logger("yaw.runtime").warning(
            "Non-fatal wiki scout synthesis/write error: %s",
            redact_secrets(f"{type(exc).__name__}: {exc}", rt.config.api_key),
        )


async def _run_scout_worker(
    rt: YawRuntime,
    queue: asyncio.Queue[ScoutQueueItem],
    active_lm: dspy.LM,
    on_error: Callable[[Exception], None] | None = None,
) -> None:
    try:
        while not rt.stop_event.is_set():
            item = await queue.get()
            try:
                await _process_scout_item(rt, item, active_lm)
            finally:
                queue.task_done()
    except Exception as exc:
        get_logger("yaw.runtime").error(
            "Fatal wiki scout worker error: %s", redact_secrets(f"{type(exc).__name__}: {exc}", rt.config.api_key)
        )
        if on_error is not None:
            on_error(exc)
        else:
            _record_runtime_error(rt, exc)
        raise


async def _stop_scout_task(scout_task: asyncio.Task[None] | None) -> None:
    if scout_task is None:
        return
    if not scout_task.done():
        scout_task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await scout_task


async def _drain_qa_tasks(rt: YawRuntime, *, timeout: float = 5.0) -> None:
    current = asyncio.current_task()
    with rt.state_lock:
        tasks = [t for t in rt.active_qa_tasks if not t.done() and t is not current]
    if not tasks:
        return
    _, pending = await asyncio.wait(tasks, timeout=timeout)
    for task in pending:
        task.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)


async def _cleanup_lifespan_rt(
    rt_box: dict[str, YawRuntime],
    active_embed: EmbedFn | None,
    evt: asyncio.Event,
    active_lock: filelock.FileLock,
    *,
    owns_file_lock: bool,
) -> None:
    try:
        if isinstance(active_embed, DspyBatchEmbedder):
            await active_embed.aclose()
    finally:
        try:
            if (active_rt := rt_box.get("rt")) is not None:
                with active_rt.state_lock:
                    active_rt.lifecycle = "stopped"
                    active_rt.active_op = None
                await asyncio.to_thread(get_status, active_rt)
                _notify_reconcile_waiters(active_rt)
            evt.set()
        finally:
            if owns_file_lock and active_lock.is_locked:
                active_lock.release()


def _validate_optional_timeout(timeout: float | None, label: str) -> float | None:
    if timeout is None:
        return None
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout < 0:
        raise YawRuntimeError(
            "INVALID_INPUT", f"{label} must be None or a non-negative finite number, got {timeout!r}."
        )
    return float(timeout)


@contextlib.asynccontextmanager
async def runtime_lifespan(
    cfg: YawConfig,
    *,
    live: bool = True,
    wait_for_ready: bool = False,
    ready_timeout: float | None = 30.0,
    embed_fn: EmbedFn | None = None,
    lm: dspy.LM | None = None,
    file_lock: filelock.FileLock | None = None,
    ready_evt: asyncio.Event | None = None,
    enable_scout: bool | None = None,
) -> AsyncGenerator[YawRuntime]:
    """Run unified CocoIndex + YawRuntime lifecycle directly on the caller's asyncio event loop."""
    _validate_optional_timeout(ready_timeout, "ready_timeout")
    owns_file_lock = file_lock is None
    active_lock = file_lock if file_lock is not None else _acquire_file_lock(cfg)
    evt = ready_evt if ready_evt is not None else asyncio.Event()
    loop = asyncio.get_running_loop()
    rt_box: dict[str, YawRuntime] = {}
    active_embed: EmbedFn | None = None

    def _on_error(exc: Exception) -> None:
        active_rt = rt_box.get("rt")
        if active_rt is not None and not active_rt.stop_event.is_set():
            _record_runtime_error(active_rt, exc)
            get_status(active_rt)
        evt.set()
        _notify_reconcile_waiters(active_rt)

    async def _on_reconciled(changed: bool, is_initial: bool) -> None:
        if (active_rt := rt_box.get("rt")) is None or active_rt.stop_event.is_set():
            return
        if changed or is_initial:
            await asyncio.to_thread(reload_retrieval_index, active_rt)
        if is_initial:
            _mark_ready(active_rt)
        await asyncio.to_thread(get_status, active_rt)
        evt.set()
        _notify_reconcile_waiters(active_rt)

    try:
        if cfg.log_path is not None:
            configure_logging(cfg.log_path)
        active_embed = embed_fn or DspyBatchEmbedder(cfg)
        active_lm = _resolve_active_lm(cfg, lm)
        scout_enabled = live and cfg.wiki_root is not None and active_lm is not None and enable_scout is not False
        scout_queue: asyncio.Queue[ScoutQueueItem] | None = asyncio.Queue(maxsize=16) if scout_enabled else None
        scout_predictor = build_scout_predictor(artifact_path=resolve_scout_path(cfg)) if scout_enabled else None
        async with open_pipeline_lifespan(
            cfg, embed_fn=active_embed, live=live, on_reconciled=_on_reconciled, on_error=_on_error
        ) as pipeline:
            uses_async = isinstance(active_embed, DspyBatchEmbedder)
            embed_cap = cfg.embed_max_in_flight if uses_async else sync_embed_concurrency_limit(cfg.embed_max_in_flight)
            rt = YawRuntime(
                config=cfg,
                pipeline=pipeline,
                lm=active_lm,
                embed_fn=active_embed,
                file_lock=active_lock,
                owns_file_lock=owns_file_lock,
                ready_evt=evt,
                async_loop=loop,
                async_loop_thread_id=threading.get_ident(),
                async_query_sem=asyncio.Semaphore(cfg.queue_maxsize),
                async_embed_sem=asyncio.Semaphore(embed_cap),
                async_lm_sem=asyncio.Semaphore(1),
                embed_uses_async=uses_async,
                scout_queue=scout_queue,
                scout_predictor=scout_predictor,
            )
            rt_box["rt"] = rt
            if not live and rt.lifecycle == "starting":
                await asyncio.to_thread(reload_retrieval_index, rt)
                _mark_ready(rt)
            await asyncio.to_thread(get_status, rt)
            if not live:
                evt.set()
                _notify_reconcile_waiters(rt)
            elif wait_for_ready and not await wait_ready_async(rt, timeout=ready_timeout):
                raise YawRuntimeError("NOT_READY", "Timed out waiting for initial indexing readiness.")
            rt.scout_task = (
                asyncio.create_task(_run_scout_worker(rt, scout_queue, active_lm, on_error=_on_error))
                if scout_queue is not None and active_lm is not None
                else None
            )
            try:
                yield rt
            finally:
                rt.stop_event.set()
                with rt.state_lock:
                    if rt.lifecycle != "stopped":
                        rt.lifecycle = "stopping"
                evt.set()
                _notify_reconcile_waiters(rt)
                try:
                    await _stop_scout_task(rt.scout_task)
                finally:
                    await _drain_qa_tasks(rt)
    finally:
        await _cleanup_lifespan_rt(rt_box, active_embed, evt, active_lock, owns_file_lock=owns_file_lock)


async def wait_ready_async(rt: YawRuntime, timeout: float | None = 30.0) -> bool:
    """Await initial indexing readiness on the running asyncio loop."""
    _validate_optional_timeout(timeout, "timeout")
    if (evt := rt.ready_evt or rt.pipeline.ready_event) is not None:
        try:
            await (evt.wait() if timeout is None else asyncio.wait_for(evt.wait(), timeout=timeout))
        except TimeoutError:
            return False
    lc, _ = _sync_pipeline_error(rt)
    if rt.pipeline.error is not None:
        raise rt.pipeline.error
    return lc == "ready" and not rt.stop_event.is_set()


def _raise_if_scout_failed(rt: YawRuntime, scout_task: asyncio.Task[None], *, require_nonempty: bool = False) -> None:
    if scout_task.cancelled():
        return
    if (exc := scout_task.exception()) is not None:
        raise exc
    if not rt.stop_event.is_set() and (
        not require_nonempty or (rt.scout_queue is not None and not rt.scout_queue.empty())
    ):
        raise YawRuntimeError("NOT_READY", "Wiki scout worker exited unexpectedly.")


async def _await_scout_queue_join(rt: YawRuntime, deadline: float, timeout: float) -> None:
    if (queue := rt.scout_queue) is None:
        return
    scout_task = rt.scout_task
    if scout_task is not None and scout_task.done():
        _raise_if_scout_failed(rt, scout_task, require_nonempty=True)
        return
    join_task = asyncio.create_task(queue.join())
    tasks: set[asyncio.Task[Any]] = {join_task} | ({scout_task} if scout_task is not None else set())
    done, _ = await asyncio.wait(
        tasks, timeout=max(0.0, deadline - time.monotonic()), return_when=asyncio.FIRST_COMPLETED
    )
    if not done:
        join_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await join_task
        raise YawRuntimeError("NOT_READY", f"Timed out waiting for wiki scout queue after {timeout:.1f}s.")
    if scout_task is not None and (scout_task in done or scout_task.done()):
        if not join_task.done():
            join_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await join_task
        _raise_if_scout_failed(rt, scout_task)


def _check_sync_failure(
    rt: YawRuntime, pending: set[str], timeout: float, deadline: float, raise_on_failure: bool
) -> bool:
    err: BaseException | None = rt.pipeline.error
    if err is None and (rt.stop_event.is_set() or rt.lifecycle in ("error", "stopping", "stopped")):
        err = YawRuntimeError("SHUTTING_DOWN", "Runtime stopped while waiting for wiki scout sync.")
    elif err is None and deadline - time.monotonic() <= 0.0:
        err = YawRuntimeError(
            "NOT_READY", f"Timed out waiting for wiki scout cards to sync after {timeout:.1f}s: {sorted(pending)}"
        )
    if err is not None:
        if raise_on_failure:
            raise err
        return True
    return False


async def _await_wiki_paths_synced(
    rt: YawRuntime,
    expected_rels: Collection[str],
    timeout: float,
    wait_evt: asyncio.Event | None = None,
    *,
    raise_on_failure: bool = False,
) -> bool:
    pending = set(expected_rels)
    if not pending or (wiki_root := _resolve_wiki_root(rt.config)) is None:
        return True
    db_path, corpus_root = (
        require_path(rt.config.db_path, "db_path"),
        require_path(rt.config.corpus_root, "corpus_root"),
    )
    deadline, evt = time.monotonic() + timeout, wait_evt or asyncio.Event()
    if wait_evt is None:
        rt.reconcile_waiters.add(evt)
    try:
        while pending:
            evt.clear()
            idx = get_retrieval_index(rt)
            synced_now = await asyncio.to_thread(
                lambda rels=tuple(pending), snap=idx, w=wiki_root: {
                    rel for rel in rels if _is_wiki_card_synced(db_path, snap, rel, corpus_root, w)
                }
            )
            pending -= synced_now
            with rt.state_lock:
                rt.scout_written_rels -= synced_now
            if not pending:
                return True
            if _check_sync_failure(rt, pending, timeout, deadline, raise_on_failure):
                return False
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(evt.wait(), timeout=max(0.0, deadline - time.monotonic()))
        return True
    finally:
        if wait_evt is None:
            rt.reconcile_waiters.discard(evt)


async def wait_for_scout_idle(rt: YawRuntime, timeout: float = 60.0) -> bool:
    """Drain queued scout synthesis items, fail fast on worker error, and await live RetrievalIndex sync."""
    validated_tmo = _validate_optional_timeout(timeout, "timeout")
    assert validated_tmo is not None
    deadline = time.monotonic() + validated_tmo
    await _await_scout_queue_join(rt, deadline, validated_tmo)
    with rt.state_lock:
        pending_rels = tuple(rt.scout_written_rels)
    if pending_rels:
        await _await_wiki_paths_synced(rt, pending_rels, max(0.0, deadline - time.monotonic()), raise_on_failure=True)
    return True


def _validate_text_input(raw: str, label: str) -> str:
    if not isinstance(raw, str):
        raise YawRuntimeError("INVALID_INPUT", f"_validate_text_input(): {label} must be a string.")
    if not (cleaned := raw.strip()):
        raise YawRuntimeError("INVALID_INPUT", f"_validate_text_input(): {label} must not be empty.")
    return cleaned


def _sync_pipeline_error(rt: YawRuntime) -> tuple[str, str | None]:
    pipe_err = rt.pipeline.error
    err_msg = (
        redact_secrets(f"{type(pipe_err).__name__}: {pipe_err}", rt.config.api_key) if pipe_err is not None else None
    )
    with rt.state_lock:
        if err_msg is not None:
            if rt.last_error is None or not rt.last_error or rt.lifecycle not in ("error", "stopping", "stopped"):
                rt.last_error = err_msg
            if rt.lifecycle not in ("stopping", "stopped"):
                rt.lifecycle = "error"
        return rt.lifecycle, rt.last_error


def _ensure_ready(rt: YawRuntime) -> None:
    lc, _ = _sync_pipeline_error(rt)
    if rt.stop_event.is_set() or lc in ("stopping", "stopped"):
        raise YawRuntimeError("SHUTTING_DOWN", "Daemon runtime is stopping or stopped.")
    if lc == "error":
        get_status(rt)
    if lc != "ready":
        raise YawRuntimeError("NOT_READY", f"Daemon runtime is not ready (lifecycle={lc}).")


def _ensure_async_primitives(rt: YawRuntime) -> tuple[asyncio.Semaphore, asyncio.Semaphore, asyncio.Semaphore]:
    loop = asyncio.get_running_loop()
    if rt.async_loop is not loop or rt.async_query_sem is None or rt.async_embed_sem is None or rt.async_lm_sem is None:
        embed_cap = (
            rt.config.embed_max_in_flight
            if rt.embed_uses_async
            else sync_embed_concurrency_limit(rt.config.embed_max_in_flight)
        )
        rt.async_loop = loop
        rt.async_loop_thread_id = threading.get_ident()
        rt.async_query_sem = asyncio.Semaphore(rt.config.queue_maxsize)
        rt.async_embed_sem = asyncio.Semaphore(embed_cap)
        rt.async_lm_sem = asyncio.Semaphore(1)
    return rt.async_query_sem, rt.async_embed_sem, rt.async_lm_sem


def call_on_loop[T](rt: YawRuntime, coro: Coroutine[Any, Any, T]) -> T:
    """Execute a coroutine on `rt.async_loop` from a worker thread, rejecting missing/closed or same-thread calls."""
    loop = rt.async_loop
    if loop is None or loop.is_closed() or not loop.is_running():
        coro.close()
        raise YawRuntimeError("NOT_READY", "Runtime asyncio loop is not running.")
    try:
        running = asyncio.get_running_loop()
    except RuntimeError:
        running = None
    if running is loop or (rt.async_loop_thread_id is not None and threading.get_ident() == rt.async_loop_thread_id):
        coro.close()
        raise YawRuntimeError(
            "CONSISTENCY_ERROR", "call_on_loop() cannot be called from inside rt.async_loop's thread."
        )
    return asyncio.run_coroutine_threadsafe(coro, loop).result()


def _release_query_slot(rt: YawRuntime) -> None:
    with rt.state_lock:
        rt.active_queries = max(0, rt.active_queries - 1)
        if rt.active_queries == 0:
            rt.active_op = None


@contextlib.asynccontextmanager
async def _admit_query_async(rt: YawRuntime, op_name: str) -> AsyncGenerator[None]:
    q_sem, _, _ = _ensure_async_primitives(rt)
    with rt.state_lock:
        if rt.active_queries >= rt.config.queue_maxsize or q_sem.locked():
            raise YawRuntimeError("BUSY", f"Runtime query capacity ({rt.config.queue_maxsize}) saturated.")
        rt.active_queries += 1
        rt.active_op = op_name
    try:
        await q_sem.acquire()
    except BaseException:
        _release_query_slot(rt)
        raise
    try:
        yield
    finally:
        q_sem.release()
        _release_query_slot(rt)


@contextlib.asynccontextmanager
async def _admit_runtime_read(
    rt: YawRuntime, op_name: str, *, _admitted: bool = False
) -> AsyncGenerator[tuple[RetrievalIndex, Path, Path, Path | None]]:
    _ensure_ready(rt)
    db_path = require_path(rt.config.db_path, "db_path")
    corpus_root = require_path(rt.config.corpus_root, "corpus_root")
    wiki_root = _resolve_wiki_root(rt.config)
    admit_cm = contextlib.nullcontext() if _admitted else _admit_query_async(rt, op_name)
    async with admit_cm:
        yield get_retrieval_index(rt), db_path, corpus_root, wiki_root


@contextlib.asynccontextmanager
async def admit_qa_run(rt: YawRuntime) -> AsyncGenerator[None]:
    """Admit a QA episode under upfront query+LM semaphores and track the active asyncio Task."""
    _ensure_ready(rt)
    if rt.lm is None:
        raise YawRuntimeError("MODEL_ERROR", "QA requires a configured qa_model or explicit LM instance.")
    _, _, lm_sem = _ensure_async_primitives(rt)
    task = asyncio.current_task()
    with rt.state_lock:
        if task is not None:
            rt.active_qa_tasks.add(task)
    try:
        async with _admit_query_async(rt, "qa"), lm_sem:
            yield
    finally:
        with rt.state_lock:
            if task is not None:
                rt.active_qa_tasks.discard(task)


def read_db_chunk_count(db_path: Path) -> int:
    """Return indexed chunk count from a read-only SQLite DB, or 0 if uninitialized."""
    if not db_path.is_file():
        return 0
    with contextlib.closing(open_readonly_db(db_path)) as conn:
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks'").fetchone() is None:
            return 0
        row = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
        return int(row[0]) if row else 0


async def _aembed_texts(rt: YawRuntime, embed_sem: asyncio.Semaphore, texts: list[str]) -> NDArray[np.float32]:
    if isinstance(rt.embed_fn, DspyBatchEmbedder):
        return await rt.embed_fn.acall(texts)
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
    raw = hydrate_ranked_passages(
        index, res.ranked, corpus_root, conn=conn, top_k=top_k, include_island=True, wiki_root=wiki_root
    )
    return verify_wiki_passages_freshness(raw, corpus_root, wiki_root), fetch_chunk_titles(
        conn, index, [c for c, _ in res.next_candidates]
    )


def _prepare_recall_search(
    db_path: Path,
    index: RetrievalIndex,
    corpus_root: Path,
    q_vec: NDArray[np.float32],
    query: str,
    top_k: int,
    wiki_root: Path | None = None,
    embedding_task_mode: str = "distinct-titled",
) -> tuple[SearchResult | SentenceRescorePlan, tuple[HydratedPassage, ...] | None, dict[int, str]]:
    with contextlib.closing(open_readonly_db(db_path)) as conn, snapshot_tx(conn, require_fts=True):
        prepared = prepare_search_rescore(
            index,
            q_vec,
            query_text=query,
            conn=conn,
            top_k=top_k,
            pool_k=recall_pool_k(top_k),
            corpus_root=corpus_root,
            wiki_root=wiki_root,
            embedding_task_mode=embedding_task_mode,
        )
        if isinstance(prepared, SentenceRescorePlan):
            return prepared, None, {}
        return prepared, *_hydrate_result_passages(conn, index, prepared, corpus_root, top_k, wiki_root)


def _finalize_and_hydrate_recall(
    db_path: Path,
    index: RetrievalIndex,
    plan: SentenceRescorePlan,
    sent_vecs: NDArray[np.float32],
    corpus_root: Path,
    top_k: int,
    wiki_root: Path | None = None,
) -> tuple[SearchResult, tuple[HydratedPassage, ...], dict[int, str]]:
    res = finalize_search_rescore(index, plan, sent_vecs)
    with contextlib.closing(open_readonly_db(db_path)) as conn, snapshot_tx(conn, require_fts=False):
        return res, *_hydrate_result_passages(conn, index, res, corpus_root, top_k, wiki_root)


async def _arecall_core(
    rt: YawRuntime, query: str, *, top_k: int = 5, _admitted: bool = False
) -> tuple[RetrievalIndex, SearchResult | None, tuple[HydratedPassage, ...], dict[int, str], int]:
    q = _validate_text_input(query, "Query")
    require_strict_int(top_k, "recall(): top_k", min_value=1, max_value=MAX_RECALL_TOP_K)
    task_mode = rt.config.embedding_task_mode
    async with _admit_runtime_read(rt, "recall", _admitted=_admitted) as (_, db_path, corpus_root, wiki_root):
        with rt.index_lock:
            index, gen = rt.retrieval_index, rt.index_generation
        if index.size == 0:
            return index, None, (), {}, gen
        _, embed_sem, _ = _ensure_async_primitives(rt)
        raw_emb = await _aembed_texts(rt, embed_sem, [format_query_for_embedding(q, task_mode)])
        q_vec = raw_emb[0] if raw_emb.ndim == 2 else raw_emb.reshape(-1)
        prepared, passages, next_titles = await asyncio.to_thread(
            _prepare_recall_search, db_path, index, corpus_root, q_vec, q, top_k, wiki_root, task_mode
        )
        if isinstance(prepared, SentenceRescorePlan):
            sent_vecs = await _aembed_texts(rt, embed_sem, list(prepared.formatted_sentences))
            res, hydrated, final_titles = await asyncio.to_thread(
                _finalize_and_hydrate_recall, db_path, index, prepared, sent_vecs, corpus_root, top_k, wiki_root
            )
            return index, res, hydrated, final_titles, gen
        assert passages is not None
        return index, prepared, passages, next_titles, gen


async def arecall_payload(
    rt: YawRuntime, query: str, *, top_k: int = 5, allow_scout: bool = True, _admitted: bool = False
) -> dict[str, Any]:
    """Execute asynchronous zero-LLM recall, queue deduplicated scouting, and build the canonical slip."""
    index, res, passages, next_titles, gen = await _arecall_core(rt, query, top_k=top_k, _admitted=_admitted)
    card_queued = False
    if allow_scout and rt.scout_queue is not None and should_queue_scout(res, passages):
        norm_q = query.strip().casefold()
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
                            (query.strip(), passages, res.next_candidates if res is not None else (), gen)
                        )
                        rt.scout_seen_queries.add(norm_q)
                        card_queued = True
    return build_recall_payload(
        passages, index=index, search_result=res, next_titles=next_titles, card_queued=card_queued
    )


def _run_sparse_hydration(
    db_path: Path,
    index: RetrievalIndex,
    corpus_root: Path,
    wiki_root: Path | None,
    top_k: int,
    rank_fn: Callable[[sqlite3.Connection], list[tuple[int, float]]],
) -> tuple[HydratedPassage, ...]:
    with contextlib.closing(open_readonly_db(db_path)) as conn, snapshot_tx(conn, require_fts=True):
        raw = hydrate_ranked_passages(
            index, rank_fn(conn), corpus_root, conn=conn, top_k=top_k, include_island=True, wiki_root=wiki_root
        )
    return verify_wiki_passages_freshness(raw, corpus_root, wiki_root)


async def alexical_grep_payload(rt: YawRuntime, query: str, top_k: int = 10, _admitted: bool = False) -> dict[str, Any]:
    """Run zero-embedder FTS5 lexical grep asynchronously and return the canonical sparse slip payload."""
    q = _validate_text_input(query, "Query")
    k = require_strict_int(top_k, "lexical_grep(): top_k", min_value=1, max_value=MAX_RECALL_TOP_K)
    async with _admit_runtime_read(rt, "lexical_grep", _admitted=_admitted) as (index, db_path, corpus_root, wiki_root):
        if index.size == 0:
            return build_recall_payload(())
        passages = await asyncio.to_thread(
            _run_sparse_hydration,
            db_path,
            index,
            corpus_root,
            wiki_root,
            k,
            lambda c: lexical_search(index, q, c, top_k=recall_pool_k(k)),
        )
        return build_recall_payload(passages)


async def aexpand_neighbors_payload(
    rt: YawRuntime, chunk_id: int, *, top_k: int = 6, _admitted: bool = False
) -> dict[str, Any]:
    """Expand citation, lexical, semantic, and AST-island neighbors for `chunk_id` asynchronously."""
    cid = require_strict_int(chunk_id, "chunk_id", min_value=1)
    k = require_strict_int(top_k, "expand_neighbors(): top_k", min_value=1, max_value=MAX_RECALL_TOP_K)
    async with _admit_runtime_read(rt, "expand_neighbors", _admitted=_admitted) as ctx:
        index, db_path, corpus_root, wiki_root = ctx
        if index.pos_of(cid) is None:
            raise YawRuntimeError("INVALID_INPUT", f"Unknown chunk_id={cid}.")
        if index.size <= 1:
            return build_recall_payload(())
        passages = await asyncio.to_thread(
            _run_sparse_hydration,
            db_path,
            index,
            corpus_root,
            wiki_root,
            k,
            lambda c: expand_citation_neighbors(
                index, cid, corpus_root=corpus_root, wiki_root=wiki_root, conn=c, top_k=recall_pool_k(k)
            ),
        )
        return build_recall_payload(passages)


async def aread_chunk_payload(rt: YawRuntime, chunk_id: int, *, _admitted: bool = False) -> dict[str, Any]:
    """Hydrate the exact verified disk span for `chunk_id` and return the canonical sparse slip payload."""
    cid = require_strict_int(chunk_id, "chunk_id", min_value=1)
    async with _admit_runtime_read(rt, "read_chunk", _admitted=_admitted) as (index, db_path, corpus_root, wiki_root):
        if index.pos_of(cid) is None:
            raise YawRuntimeError("INVALID_INPUT", f"Unknown chunk_id={cid}.")
        raw = await asyncio.to_thread(
            hydrate_chunk_ids, index, [(cid, 1.0)], corpus_root, conn=db_path, wiki_root=wiki_root
        )
        return build_recall_payload(verify_wiki_passages_freshness(raw, corpus_root, wiki_root))


def _resolve_wiki_sources(
    db_path: Path, index: RetrievalIndex, source_chunk_ids: Sequence[int], corpus_root: Path, wiki_root: Path
) -> tuple[WikiCardSource, ...]:
    if not source_chunk_ids:
        return ()
    ranked: list[tuple[int, float]] = []
    for cid in dict.fromkeys(source_chunk_ids):
        if index.pos_of(cid) is None:
            raise YawRuntimeError("INVALID_INPUT", f"Unknown source chunk_id={cid}.")
        ranked.append((cid, 1.0))
    raw = hydrate_chunk_ids(index, ranked, corpus_root, conn=db_path, strict=True, wiki_root=wiki_root)
    sources: list[WikiCardSource] = []
    for hp in verify_wiki_passages_freshness(raw, corpus_root, wiki_root):
        if hp.stale_on_disk:
            raise YawRuntimeError(
                "CONSISTENCY_ERROR", f"Source chunk_id={hp.pointer.chunk_id} failed disk fingerprint verification."
            )
        p = hp.pointer
        sources.append(
            WikiCardSource(
                rel_path=p.rel_posix_path, start_line=p.start_line, end_line=p.end_line, source_hash=p.source_hash
            )
        )
    return tuple(sources)


def _validate_write_wiki_args(
    slug: str,
    title: str,
    body: str,
    source_chunk_ids: Sequence[int],
    kind: str,
    wait_for_sync: bool,
    sync_timeout: float,
) -> tuple[str, str, str, str, tuple[int, ...]]:
    try:
        clean_slug = validate_wiki_slug(slug)
    except ValueError as exc:
        raise YawRuntimeError("INVALID_INPUT", str(exc)) from exc
    if not (clean_title := normalize_ast_heading(_validate_text_input(title, "Wiki title"))):
        raise YawRuntimeError("INVALID_INPUT", "write_wiki_and_sync(): Wiki title must not be empty.")
    clean_body, clean_kind = _validate_text_input(body, "Wiki body"), _validate_text_input(kind, "Wiki kind")
    if not isinstance(wait_for_sync, bool):
        raise YawRuntimeError("INVALID_INPUT", "write_wiki_and_sync(): wait_for_sync must be a bool.")
    if _validate_optional_timeout(sync_timeout, "sync_timeout") is None:
        raise YawRuntimeError("INVALID_INPUT", "write_wiki_and_sync(): sync_timeout must be finite and >= 0.")
    if isinstance(source_chunk_ids, (str, bytes)) or not isinstance(source_chunk_ids, Sequence):
        raise YawRuntimeError(
            "INVALID_INPUT", "write_wiki_and_sync(): source_chunk_ids must be a sequence of positive integers."
        )
    return (
        clean_slug,
        clean_title,
        clean_body,
        clean_kind,
        tuple(require_strict_int(c, "source_chunk_ids element", min_value=1) for c in source_chunk_ids),
    )


def _is_wiki_card_synced(
    db_path: Path, index: RetrievalIndex, expected_rel: str, corpus_root: Path, wiki_root: Path
) -> bool:
    if expected_rel not in index.distinct_paths:
        return False
    positions = np.flatnonzero(index.path_idx == index.distinct_paths.index(expected_rel)).tolist()
    if not positions:
        return False
    expected_cids = [int(index.chunk_ids[p]) for p in positions]
    with contextlib.closing(open_readonly_db(db_path)) as conn, snapshot_tx(conn, require_fts=False):
        rows = conn.execute(
            "SELECT chunk_id, start_line, end_line, source_hash FROM chunks WHERE rel_path = ? ORDER BY chunk_id ASC",
            (expected_rel,),
        ).fetchall()
    if [int(r[0]) for r in rows] != expected_cids:
        return False
    return all(
        verify_source_fingerprint(
            corpus_root, expected_rel, int(r[1]), int(r[2]), str(r[3] or ""), wiki_root=wiki_root
        )[0]
        for r in rows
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
    clean_slug, clean_title, clean_body, clean_kind, validated_ids = _validate_write_wiki_args(
        slug, title, body, source_chunk_ids, kind, wait_for_sync, sync_timeout
    )
    _ensure_ready(rt)
    if (wiki_root := _resolve_wiki_root(rt.config)) is None:
        raise YawRuntimeError("INVALID_INPUT", "write_wiki_and_sync(): YawConfig.wiki_root must be configured.")
    db_path = require_path(rt.config.db_path, "db_path")
    corpus_root = require_path(rt.config.corpus_root, "corpus_root")
    sources = await asyncio.to_thread(
        _resolve_wiki_sources, db_path, get_retrieval_index(rt), validated_ids, corpus_root, wiki_root
    )
    expected_rel = make_wiki_rel_path(f"{clean_slug}.md")
    wait_evt = asyncio.Event()
    rt.reconcile_waiters.add(wait_evt)
    try:
        card_path, changed = await asyncio.to_thread(
            write_wiki_card, wiki_root, clean_slug, clean_title, clean_body, sources=sources, kind=clean_kind
        )
        if not rt.pipeline.live and changed:
            await aupdate_pipeline_once(rt.pipeline)
            await asyncio.to_thread(reload_retrieval_index, rt)
        if rt.pipeline.live and wait_for_sync:
            synced = await _await_wiki_paths_synced(rt, (expected_rel,), float(sync_timeout), wait_evt)
        else:
            synced = await asyncio.to_thread(
                _is_wiki_card_synced, db_path, get_retrieval_index(rt), expected_rel, corpus_root, wiki_root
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
    _ensure_ready(rt)
    return list_wiki_cards(wiki_root) if (wiki_root := _resolve_wiki_root(rt.config)) is not None else []


def read_wiki_entry(rt: YawRuntime, slug: str) -> str:
    """Read LF-normalized Markdown content for a validated wiki card slug under `wiki_root`."""
    try:
        clean_slug = validate_wiki_slug(slug)
    except ValueError as exc:
        raise YawRuntimeError("INVALID_INPUT", str(exc)) from exc
    _ensure_ready(rt)
    if (wiki_root := _resolve_wiki_root(rt.config)) is None:
        raise YawRuntimeError("INVALID_INPUT", "read_wiki_entry(): YawConfig.wiki_root must be configured.")
    return read_wiki_card(wiki_root, clean_slug)


def snapshot_status(rt: YawRuntime) -> DaemonStatus:
    """Return lock-free redacted DaemonStatus snapshot without disk I/O."""
    num_chunks = rt.retrieval_index.size
    lc, raw_err = _sync_pipeline_error(rt)
    with rt.state_lock:
        queue_depth, active_op, last_sync_at = rt.active_queries, rt.active_op, rt.last_sync_at
    redacted_err = redact_secrets(raw_err, rt.config.api_key) if raw_err is not None and bool(raw_err) else None
    sync_state = "error" if redacted_err is not None else ("syncing" if lc == "starting" else "idle")
    return DaemonStatus(
        lifecycle=lc,
        provider_ready=lc in ("starting", "ready") and not rt.stop_event.is_set(),
        sync_state=sync_state,
        queue_depth=queue_depth,
        active_op=active_op,
        last_error=redacted_err,
        last_sync_at=last_sync_at,
        pid=os.getpid() if lc != "stopped" else None,
        num_chunks=num_chunks,
    )


def get_status(rt: YawRuntime) -> DaemonStatus:
    """Return lock-free redacted DaemonStatus snapshot and persist status.json atomically."""
    status = snapshot_status(rt)
    if rt.config.status_path is not None:
        try:
            write_text_atomic(rt.config.status_path, json.dumps(status.to_dict(), indent=2))
        except OSError as exc:
            get_logger("yaw.runtime").error("Failed to persist status.json: %s", exc)
    return status
