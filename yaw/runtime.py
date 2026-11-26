"""Plain zero-wrapper YawRuntime lifecycle, async lifespan orchestration, and query entrypoints."""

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
from collections.abc import AsyncGenerator, Callable, Generator, Sequence
from contextlib import AbstractContextManager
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
    QAResult,
    YawConfig,
    YawRuntimeError,
    configure_logging,
    format_query_for_embedding,
    get_logger,
    make_wiki_rel_path,
    normalize_ast_heading,
    redact_secrets,
    write_text_atomic,
)
from yaw.pipeline import (
    DspyBatchEmbedder,
    PipelineSession,
    aupdate_pipeline_once,
    close_pipeline,
    make_dspy_embed_fn,
    open_pipeline_lifespan,
    start_pipeline,
    update_pipeline_once,
)
from yaw.qa import ask_question, build_qa_agent, create_lm, make_qa_tools
from yaw.retrieval import (
    RetrievalIndex,
    SearchResult,
    SentenceRescorePlan,
    build_retrieval_index,
    empty_retrieval_index,
    expand_citation_neighbors,
    fetch_chunk_pointers,
    fetch_chunk_titles,
    finalize_search_rescore,
    hydrate_passage,
    hydrate_ranked_passages,
    open_readonly_db,
    prepare_search_rescore,
    search_index,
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
    is_fresh_passage,
    lint_wiki,
    list_wiki_cards,
    read_wiki_card,
    should_queue_scout,
    synthesize_scout_card,
    validate_wiki_slug,
    write_wiki_card,
)


@dataclass(slots=True)
class YawRuntime:
    """Mutable runtime state owning lock, CocoIndex pipeline, semaphores, and RetrievalIndex."""

    config: YawConfig
    pipeline: PipelineSession
    lm: dspy.LM | None
    embed_fn: EmbedFn
    lm_sem: threading.Semaphore
    query_sem: threading.BoundedSemaphore
    index_lock: threading.RLock
    retrieval_index: RetrievalIndex
    lifecycle: str
    last_error: str | None
    last_sync_at: float | None
    file_lock: filelock.FileLock
    stop_event: threading.Event
    owns_file_lock: bool = True
    index_generation: int = 0
    ready_evt: asyncio.Event | None = None
    async_loop: asyncio.AbstractEventLoop | None = None
    async_query_sem: asyncio.Semaphore | None = None
    async_embed_sem: asyncio.Semaphore | None = None
    async_lm_sem: asyncio.Semaphore | None = None
    embed_uses_async: bool = False
    state_lock: threading.Lock = field(default_factory=threading.Lock)
    active_queries: int = 0
    active_op: str | None = None
    reconcile_waiters: set[asyncio.Event] = field(default_factory=set)
    scout_queue: asyncio.Queue[tuple[str, tuple[HydratedPassage, ...]]] | None = None


def require_path(path: Path | None, label: str) -> Path:
    """Resolve a required configuration path or raise INVALID_INPUT when omitted."""
    if path is None:
        raise YawRuntimeError("INVALID_INPUT", f"require_path(): YawConfig.{label} must not be None.")
    return Path(path).resolve()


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
    cpu_count = os.process_cpu_count() or 1
    default_pool_cap = min(32, cpu_count + 4)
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


def _resolve_active_lm(cfg: YawConfig, lm: dspy.LM | None) -> dspy.LM | None:
    if lm is not None:
        return lm
    return create_lm(cfg) if cfg.qa_model.strip() else None


def _resolve_wiki_root(cfg: YawConfig) -> Path | None:
    return Path(cfg.wiki_root).resolve() if cfg.wiki_root is not None else None


def _notify_reconcile_waiters(rt: YawRuntime | None) -> None:
    if rt is None:
        return
    for waiter in tuple(rt.reconcile_waiters):
        waiter.set()


def _build_runtime_instance(
    cfg: YawConfig,
    pipeline: PipelineSession,
    lm: dspy.LM | None,
    embed_fn: EmbedFn,
    file_lock: filelock.FileLock,
    *,
    owns_file_lock: bool,
    ready_evt: asyncio.Event | None = None,
    async_loop: asyncio.AbstractEventLoop | None = None,
    scout_queue: asyncio.Queue[tuple[str, tuple[HydratedPassage, ...]]] | None = None,
) -> YawRuntime:
    uses_async = isinstance(embed_fn, DspyBatchEmbedder)
    embed_cap = cfg.embed_max_in_flight if uses_async else sync_embed_concurrency_limit(cfg.embed_max_in_flight)
    return YawRuntime(
        config=cfg,
        pipeline=pipeline,
        lm=lm,
        embed_fn=embed_fn,
        lm_sem=threading.Semaphore(1),
        query_sem=threading.BoundedSemaphore(cfg.queue_maxsize),
        index_lock=threading.RLock(),
        retrieval_index=empty_retrieval_index(),
        lifecycle="starting",
        last_error=None,
        last_sync_at=None,
        file_lock=file_lock,
        stop_event=threading.Event(),
        owns_file_lock=owns_file_lock,
        ready_evt=ready_evt,
        async_loop=async_loop,
        async_query_sem=asyncio.Semaphore(cfg.queue_maxsize) if async_loop is not None else None,
        async_embed_sem=asyncio.Semaphore(embed_cap) if async_loop is not None else None,
        async_lm_sem=asyncio.Semaphore(1) if async_loop is not None else None,
        embed_uses_async=uses_async,
        scout_queue=scout_queue,
    )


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


def _is_scout_active(rt: YawRuntime) -> bool:
    with rt.state_lock:
        return not rt.stop_event.is_set() and rt.lifecycle == "ready"


def _run_sync_scout(
    rt: YawRuntime,
    query: str,
    passages: tuple[HydratedPassage, ...],
    active_lm: dspy.LM,
) -> tuple[str, str, str, str] | None:
    with rt.lm_sem:
        return synthesize_scout_card(query, passages, active_lm)


async def _process_scout_item(
    rt: YawRuntime,
    query: str,
    passages: tuple[HydratedPassage, ...],
    active_lm: dspy.LM,
) -> None:
    if not _is_scout_active(rt):
        return
    fresh_passages = tuple(p for p in passages if is_fresh_passage(p))
    if not fresh_passages:
        return
    _, _, lm_sem = _ensure_async_primitives(rt)
    try:
        async with lm_sem:
            if not _is_scout_active(rt):
                return
            card = await asyncio.to_thread(_run_sync_scout, rt, query, fresh_passages, active_lm)
        if card is None or not _is_scout_active(rt):
            return
        slug, title, body, kind = card
        await write_wiki_and_sync(
            rt,
            slug=slug,
            title=title,
            body=body,
            source_chunk_ids=tuple(p.pointer.chunk_id for p in fresh_passages),
            kind=kind,
            wait_for_sync=False,
        )
    except (YawRuntimeError, OSError, TimeoutError, ValueError, DSPyError, LM15Error) as exc:
        get_logger("yaw.runtime").warning(
            "Non-fatal wiki scout synthesis/write error: %s",
            redact_secrets(f"{type(exc).__name__}: {exc}", rt.config.api_key),
        )


async def _run_scout_worker(
    rt: YawRuntime,
    queue: asyncio.Queue[tuple[str, tuple[HydratedPassage, ...]]],
    active_lm: dspy.LM,
    on_error: Callable[[Exception], None] | None = None,
) -> None:
    try:
        while not rt.stop_event.is_set():
            query, passages = await queue.get()
            try:
                await _process_scout_item(rt, query, passages, active_lm)
            finally:
                queue.task_done()
    except Exception as exc:
        get_logger("yaw.runtime").error(
            "Fatal wiki scout worker error: %s",
            redact_secrets(f"{type(exc).__name__}: {exc}", rt.config.api_key),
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


@contextlib.asynccontextmanager
async def runtime_lifespan(
    cfg: YawConfig,
    *,
    live: bool = True,
    wait_for_ready: bool = False,
    embed_fn: EmbedFn | None = None,
    lm: dspy.LM | None = None,
    file_lock: filelock.FileLock | None = None,
    ready_evt: asyncio.Event | None = None,
    enable_scout: bool | None = None,
) -> AsyncGenerator[YawRuntime]:
    """Run unified CocoIndex + YawRuntime lifecycle directly on the caller's asyncio event loop."""
    owns_file_lock = file_lock is None
    active_lock = file_lock if file_lock is not None else _acquire_file_lock(cfg)
    evt = ready_evt if ready_evt is not None else asyncio.Event()
    loop = asyncio.get_running_loop()
    rt_box: dict[str, YawRuntime] = {}
    active_embed: EmbedFn | None = None

    def _on_error(exc: Exception) -> None:
        active_rt = rt_box.get("rt")
        if active_rt is None or active_rt.stop_event.is_set():
            evt.set()
            _notify_reconcile_waiters(active_rt)
            return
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
        active_embed = embed_fn or make_dspy_embed_fn(cfg)
        active_lm = _resolve_active_lm(cfg, lm)
        scout_enabled = live and cfg.wiki_root is not None and active_lm is not None and enable_scout is not False
        scout_queue: asyncio.Queue[tuple[str, tuple[HydratedPassage, ...]]] | None = (
            asyncio.Queue(maxsize=16) if scout_enabled else None
        )
        async with open_pipeline_lifespan(
            cfg,
            embed_fn=active_embed,
            live=live,
            on_reconciled=_on_reconciled,
            on_error=_on_error,
        ) as pipeline:
            rt = _build_runtime_instance(
                cfg,
                pipeline,
                active_lm,
                active_embed,
                active_lock,
                owns_file_lock=owns_file_lock,
                ready_evt=evt,
                async_loop=loop,
                scout_queue=scout_queue,
            )
            rt_box["rt"] = rt
            if not live and rt.lifecycle == "starting":
                await asyncio.to_thread(reload_retrieval_index, rt)
                _mark_ready(rt)
                await asyncio.to_thread(get_status, rt)
                evt.set()
                _notify_reconcile_waiters(rt)
            else:
                await asyncio.to_thread(get_status, rt)
                if wait_for_ready and not await wait_ready_async(rt, timeout=30.0):
                    raise YawRuntimeError("NOT_READY", "Timed out waiting for initial indexing readiness.")
            scout_task = (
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
                await _stop_scout_task(scout_task)
    finally:
        await _cleanup_lifespan_rt(rt_box, active_embed, evt, active_lock, owns_file_lock=owns_file_lock)


def start_runtime(
    cfg: YawConfig,
    *,
    live: bool = False,
    wait_for_ready: bool = True,
    embed_fn: EmbedFn | None = None,
    lm: dspy.LM | None = None,
    file_lock: filelock.FileLock | None = None,
) -> YawRuntime:
    """Acquire yaw.db.lock (when not pre-acquired) and start catch-up YawRuntime (live=False only)."""
    if live:
        raise YawRuntimeError(
            "INVALID_INPUT",
            "start_runtime() supports live=False only; use runtime_lifespan() for live mode.",
        )
    owns_file_lock = file_lock is None
    active_lock = file_lock if file_lock is not None else _acquire_file_lock(cfg)
    pipeline: PipelineSession | None = None
    rt: YawRuntime | None = None
    try:
        if cfg.log_path is not None:
            configure_logging(cfg.log_path)
        active_embed = embed_fn or make_dspy_embed_fn(cfg)
        active_lm = _resolve_active_lm(cfg, lm)
        pipeline = start_pipeline(cfg, embed_fn=active_embed, live=False)
        rt = _build_runtime_instance(
            cfg,
            pipeline,
            active_lm,
            active_embed,
            active_lock,
            owns_file_lock=owns_file_lock,
        )
        get_status(rt)
        if wait_for_ready and not wait_ready(rt, timeout=30.0):
            raise YawRuntimeError("NOT_READY", "Timed out waiting for initial indexing readiness.")
        return rt
    except BaseException:
        if rt is not None:
            close_runtime(rt)
        else:
            if pipeline is not None:
                close_pipeline(pipeline)
            if owns_file_lock and active_lock.is_locked:
                active_lock.release()
        raise


def wait_ready(rt: YawRuntime, timeout: float = 30.0) -> bool:
    """Execute initial catch-up indexing synchronously, load RetrievalIndex, and mark runtime ready."""
    _ = timeout
    if rt.pipeline.live:
        raise YawRuntimeError("INVALID_INPUT", "wait_ready() supports catch-up mode only; use wait_ready_async().")
    try:
        if rt.lifecycle == "starting":
            update_pipeline_once(rt.pipeline)
    except BaseException as exc:
        if not rt.stop_event.is_set():
            _record_runtime_error(rt, exc)
            get_status(rt)
        raise
    if rt.stop_event.is_set():
        return False
    reload_retrieval_index(rt)
    _mark_ready(rt)
    get_status(rt)
    return rt.lifecycle == "ready"


async def wait_ready_async(rt: YawRuntime, timeout: float = 30.0) -> bool:
    """Await initial indexing readiness on the running asyncio loop."""
    if not rt.pipeline.live:
        if rt.lifecycle == "starting":
            await asyncio.to_thread(wait_ready, rt, timeout)
        return rt.lifecycle == "ready"
    evt = rt.ready_evt or rt.pipeline.ready_event
    if evt is not None:
        try:
            await asyncio.wait_for(evt.wait(), timeout=timeout)
        except TimeoutError:
            return False
    lc, _ = _sync_pipeline_error(rt)
    if rt.pipeline.error is not None:
        raise rt.pipeline.error
    return lc == "ready" and not rt.stop_event.is_set()


def _validate_text_input(raw: str, label: str) -> str:
    if not isinstance(raw, str):
        raise YawRuntimeError("INVALID_INPUT", f"_validate_text_input(): {label} must be a string.")
    cleaned = raw.strip()
    if not cleaned:
        raise YawRuntimeError("INVALID_INPUT", f"_validate_text_input(): {label} must not be empty.")
    return cleaned


def _sync_pipeline_error(rt: YawRuntime) -> tuple[str, str | None]:
    pipe_err = rt.pipeline.error
    err_msg = (
        redact_secrets(f"{type(pipe_err).__name__}: {pipe_err}", rt.config.api_key) if pipe_err is not None else None
    )
    with rt.state_lock:
        if err_msg is not None:
            if rt.last_error is None or not bool(rt.last_error) or rt.lifecycle not in ("error", "stopping", "stopped"):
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
        rt.async_query_sem = asyncio.Semaphore(rt.config.queue_maxsize)
        rt.async_embed_sem = asyncio.Semaphore(embed_cap)
        rt.async_lm_sem = asyncio.Semaphore(1)
    return rt.async_query_sem, rt.async_embed_sem, rt.async_lm_sem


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
        with rt.state_lock:
            rt.active_queries = max(0, rt.active_queries - 1)
            if rt.active_queries == 0:
                rt.active_op = None
        raise
    try:
        yield
    finally:
        q_sem.release()
        with rt.state_lock:
            rt.active_queries = max(0, rt.active_queries - 1)
            if rt.active_queries == 0:
                rt.active_op = None


@contextlib.contextmanager
def _admit_query(rt: YawRuntime, op_name: str) -> Generator[None]:
    if not rt.query_sem.acquire(blocking=False):
        raise YawRuntimeError("BUSY", f"Runtime query capacity ({rt.config.queue_maxsize}) saturated.")
    with rt.state_lock:
        if rt.active_queries >= rt.config.queue_maxsize:
            rt.query_sem.release()
            raise YawRuntimeError("BUSY", f"Runtime query capacity ({rt.config.queue_maxsize}) saturated.")
        rt.active_queries += 1
        rt.active_op = op_name
    try:
        yield
    finally:
        with rt.state_lock:
            rt.active_queries = max(0, rt.active_queries - 1)
            if rt.active_queries == 0:
                rt.active_op = None
        rt.query_sem.release()


def _validate_recall_args(query: str, top_k: int) -> str:
    q = _validate_text_input(query, "Query")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not (1 <= top_k <= 20):
        raise YawRuntimeError("INVALID_INPUT", "recall(): top_k must be an integer between 1 and 20.")
    return q


def read_db_chunk_count(db_path: Path) -> int:
    """Return indexed chunk count from a read-only SQLite DB, or 0 if uninitialized."""
    if not db_path.is_file():
        return 0
    with contextlib.closing(open_readonly_db(db_path)) as conn:
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks'").fetchone() is None:
            return 0
        row = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
        return int(row[0]) if row else 0


@contextlib.contextmanager
def _open_indexed_search(cfg: YawConfig) -> Generator[tuple[sqlite3.Connection, RetrievalIndex, Path]]:
    db_path = require_path(cfg.db_path, "db_path")
    if not db_path.is_file():
        raise YawRuntimeError("EMPTY_INDEX", f"Database not found: {db_path}")
    corpus_root = require_path(cfg.corpus_root, "corpus_root")
    with contextlib.closing(open_readonly_db(db_path)) as conn:
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks'").fetchone() is None:
            raise YawRuntimeError("EMPTY_INDEX", f"Index table 'chunks' not initialized in {db_path}")
        index = build_retrieval_index(
            conn,
            expected_embedding_model=cfg.embedding_model,
            expected_task_mode=cfg.embedding_task_mode,
        )
        yield conn, index, corpus_root


def _validate_int_id(val: Any, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise YawRuntimeError("INVALID_INPUT", f"{label} must be a positive integer.")
    return val


def _validate_top_k(top_k: int, fn_name: str) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not (1 <= top_k <= 20):
        raise YawRuntimeError("INVALID_INPUT", f"{fn_name}(): top_k must be an integer between 1 and 20.")
    return top_k


async def _aembed_texts(rt: YawRuntime, embed_sem: asyncio.Semaphore, texts: list[str]) -> NDArray[np.float32]:
    async with embed_sem:
        if isinstance(rt.embed_fn, DspyBatchEmbedder):
            return await rt.embed_fn.acall(texts)
        return np.asarray(await asyncio.to_thread(rt.embed_fn, texts), dtype=np.float32)


def _prepare_recall_search(
    db_path: Path,
    index: RetrievalIndex,
    corpus_root: Path,
    q_vec: NDArray[np.float32],
    query: str,
    top_k: int,
    *,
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
            pool_k=max(top_k * 4, 50),
            corpus_root=corpus_root,
            wiki_root=wiki_root,
            embedding_task_mode=embedding_task_mode,
        )
        if isinstance(prepared, SentenceRescorePlan):
            return prepared, None, {}
        passages = hydrate_ranked_passages(
            index, prepared.ranked, corpus_root, conn=conn, top_k=top_k, include_island=True, wiki_root=wiki_root
        )
        next_titles = fetch_chunk_titles(conn, index, [cid for cid, _ in prepared.next_candidates])
        return prepared, passages, next_titles


def _finalize_and_hydrate_recall(
    db_path: Path,
    index: RetrievalIndex,
    plan: SentenceRescorePlan,
    sent_vecs: NDArray[np.float32],
    corpus_root: Path,
    top_k: int,
    *,
    wiki_root: Path | None = None,
) -> tuple[SearchResult, tuple[HydratedPassage, ...], dict[int, str]]:
    res = finalize_search_rescore(index, plan, sent_vecs)
    with contextlib.closing(open_readonly_db(db_path)) as conn, snapshot_tx(conn, require_fts=False):
        passages = hydrate_ranked_passages(
            index, res.ranked, corpus_root, conn=conn, top_k=top_k, include_island=True, wiki_root=wiki_root
        )
        next_titles = fetch_chunk_titles(conn, index, [cid for cid, _ in res.next_candidates])
    return res, passages, next_titles


def _run_recall_with_result(
    cfg: YawConfig,
    conn: sqlite3.Connection,
    index: RetrievalIndex,
    corpus_root: Path,
    embed_fn: EmbedFn | None,
    query: str,
    top_k: int,
) -> tuple[SearchResult | None, tuple[HydratedPassage, ...], dict[int, str]]:
    if index.size == 0:
        return None, (), {}
    active_embed = embed_fn or make_dspy_embed_fn(cfg)
    wiki_root = _resolve_wiki_root(cfg)
    formatted = format_query_for_embedding(query, cfg.embedding_task_mode)
    raw_emb = np.asarray(active_embed([formatted]), dtype=np.float32)
    q_vec = raw_emb[0] if raw_emb.ndim == 2 else raw_emb.reshape(-1)
    with snapshot_tx(conn, require_fts=True):
        res = search_index(
            index,
            q_vec,
            query_text=query,
            conn=conn,
            top_k=top_k,
            pool_k=max(top_k * 4, 50),
            embed_fn=active_embed,
            corpus_root=corpus_root,
            wiki_root=wiki_root,
            embedding_task_mode=cfg.embedding_task_mode,
        )
        passages = hydrate_ranked_passages(
            index, res.ranked, corpus_root, conn=conn, top_k=top_k, include_island=True, wiki_root=wiki_root
        )
        next_titles = fetch_chunk_titles(conn, index, [cid for cid, _ in res.next_candidates])
    return res, passages, next_titles


async def _arecall_core(
    rt: YawRuntime,
    query: str,
    *,
    top_k: int = 5,
) -> tuple[RetrievalIndex, SearchResult | None, tuple[HydratedPassage, ...], dict[int, str]]:
    q = _validate_recall_args(query, top_k)
    _ensure_ready(rt)
    db_path = require_path(rt.config.db_path, "db_path")
    corpus_root = require_path(rt.config.corpus_root, "corpus_root")
    wiki_root = _resolve_wiki_root(rt.config)
    task_mode = rt.config.embedding_task_mode
    async with _admit_query_async(rt, "recall"):
        index = get_retrieval_index(rt)
        if index.size == 0:
            return index, None, (), {}
        _, embed_sem, _ = _ensure_async_primitives(rt)
        formatted = format_query_for_embedding(q, task_mode)
        raw_emb = await _aembed_texts(rt, embed_sem, [formatted])
        q_vec = raw_emb[0] if raw_emb.ndim == 2 else raw_emb.reshape(-1)
        prepared, passages, next_titles = await asyncio.to_thread(
            _prepare_recall_search,
            db_path,
            index,
            corpus_root,
            q_vec,
            q,
            top_k,
            wiki_root=wiki_root,
            embedding_task_mode=task_mode,
        )
        if isinstance(prepared, SentenceRescorePlan):
            sent_vecs = await _aembed_texts(rt, embed_sem, list(prepared.formatted_sentences))
            res, hydrated, final_next_titles = await asyncio.to_thread(
                _finalize_and_hydrate_recall,
                db_path,
                index,
                prepared,
                sent_vecs,
                corpus_root,
                top_k,
                wiki_root=wiki_root,
            )
            return index, res, hydrated, final_next_titles
        assert passages is not None
        return index, prepared, passages, next_titles


async def arecall(rt: YawRuntime, query: str, *, top_k: int = 5) -> tuple[HydratedPassage, ...]:
    """Execute zero-LLM hybrid RetrievalIndex search asynchronously using DspyBatchEmbedder.acall or clamped offload."""
    _, _, passages, _ = await _arecall_core(rt, query, top_k=top_k)
    return passages


async def arecall_payload(rt: YawRuntime, query: str, *, top_k: int = 5) -> dict[str, Any]:
    """Execute asynchronous zero-LLM recall and assemble the canonical sparse slip payload."""
    index, res, passages, next_titles = await _arecall_core(rt, query, top_k=top_k)
    card_queued = False
    if rt.scout_queue is not None and should_queue_scout(res, passages):
        with contextlib.suppress(asyncio.QueueFull):
            rt.scout_queue.put_nowait((query.strip(), passages))
            card_queued = True
    return build_recall_payload(
        passages, index=index, search_result=res, next_titles=next_titles, card_queued=card_queued
    )


def _expand_and_hydrate(
    db_path: Path,
    index: RetrievalIndex,
    corpus_root: Path,
    wiki_root: Path | None,
    chunk_id: int,
    top_k: int,
) -> tuple[HydratedPassage, ...]:
    if index.size <= 1:
        return ()
    with contextlib.closing(open_readonly_db(db_path)) as conn, snapshot_tx(conn, require_fts=True):
        ranked = expand_citation_neighbors(
            index,
            chunk_id,
            corpus_root=corpus_root,
            wiki_root=wiki_root,
            conn=conn,
            top_k=max(top_k * 4, 50),
        )
        return hydrate_ranked_passages(
            index, ranked, corpus_root, conn=conn, top_k=top_k, include_island=True, wiki_root=wiki_root
        )


async def aexpand_neighbors_payload(rt: YawRuntime, chunk_id: int, *, top_k: int = 6) -> dict[str, Any]:
    """Expand citation, lexical, semantic, and AST-island neighbors for `chunk_id` asynchronously."""
    cid = _validate_int_id(chunk_id, "chunk_id")
    k = _validate_top_k(top_k, "expand_neighbors")
    _ensure_ready(rt)
    db_path = require_path(rt.config.db_path, "db_path")
    corpus_root = require_path(rt.config.corpus_root, "corpus_root")
    wiki_root = _resolve_wiki_root(rt.config)
    async with _admit_query_async(rt, "expand_neighbors"):
        index = get_retrieval_index(rt)
        if index.pos_of(cid) is None:
            raise YawRuntimeError("INVALID_INPUT", f"Unknown chunk_id={cid}.")
        passages = await asyncio.to_thread(_expand_and_hydrate, db_path, index, corpus_root, wiki_root, cid, k)
        return build_recall_payload(passages)


def _hydrate_single_chunk(
    db_path: Path,
    index: RetrievalIndex,
    pos: int,
    corpus_root: Path,
    wiki_root: Path | None,
) -> HydratedPassage:
    with contextlib.closing(open_readonly_db(db_path)) as conn, snapshot_tx(conn, require_fts=False):
        ptr = fetch_chunk_pointers(conn, index, [pos])[pos]
    return hydrate_passage(ptr, corpus_root, score=1.0, include_island=False, wiki_root=wiki_root)


async def aread_chunk_payload(rt: YawRuntime, chunk_id: int) -> dict[str, Any]:
    """Hydrate the exact verified disk span for `chunk_id` and return the canonical sparse slip payload."""
    cid = _validate_int_id(chunk_id, "chunk_id")
    _ensure_ready(rt)
    db_path = require_path(rt.config.db_path, "db_path")
    corpus_root = require_path(rt.config.corpus_root, "corpus_root")
    wiki_root = _resolve_wiki_root(rt.config)
    async with _admit_query_async(rt, "read_chunk"):
        index = get_retrieval_index(rt)
        if (pos := index.pos_of(cid)) is None:
            raise YawRuntimeError("INVALID_INPUT", f"Unknown chunk_id={cid}.")
        hp = await asyncio.to_thread(_hydrate_single_chunk, db_path, index, pos, corpus_root, wiki_root)
        return build_recall_payload((hp,))


def _resolve_wiki_sources(
    db_path: Path,
    index: RetrievalIndex,
    source_chunk_ids: Sequence[int],
    corpus_root: Path,
    wiki_root: Path,
) -> tuple[WikiCardSource, ...]:
    uniq_positions: list[int] = []
    seen_cids: set[int] = set()
    for cid in source_chunk_ids:
        if cid in seen_cids:
            continue
        seen_cids.add(cid)
        if (pos := index.pos_of(cid)) is None:
            raise YawRuntimeError("INVALID_INPUT", f"Unknown source chunk_id={cid}.")
        uniq_positions.append(pos)
    if not uniq_positions:
        return ()
    with contextlib.closing(open_readonly_db(db_path)) as conn, snapshot_tx(conn, require_fts=False):
        ptr_by_pos = fetch_chunk_pointers(conn, index, uniq_positions)
    sources: list[WikiCardSource] = []
    for pos in uniq_positions:
        cid = int(index.chunk_ids[pos])
        hp = hydrate_passage(ptr_by_pos[pos], corpus_root, include_island=False, wiki_root=wiki_root)
        if hp.stale_on_disk:
            raise YawRuntimeError("CONSISTENCY_ERROR", f"Source chunk_id={cid} failed disk fingerprint verification.")
        sources.append(
            WikiCardSource(
                rel_path=hp.pointer.rel_posix_path,
                start_line=hp.pointer.start_line,
                end_line=hp.pointer.end_line,
                source_hash=hp.pointer.source_hash,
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
    clean_title = normalize_ast_heading(_validate_text_input(title, "Wiki title"))
    if not clean_title:
        raise YawRuntimeError("INVALID_INPUT", "write_wiki_and_sync(): Wiki title must not be empty.")
    clean_body = _validate_text_input(body, "Wiki body")
    clean_kind = _validate_text_input(kind, "Wiki kind")
    if not isinstance(wait_for_sync, bool):
        raise YawRuntimeError("INVALID_INPUT", "write_wiki_and_sync(): wait_for_sync must be a bool.")
    if isinstance(sync_timeout, bool) or not isinstance(sync_timeout, (int, float)) or not math.isfinite(sync_timeout):
        raise YawRuntimeError("INVALID_INPUT", "write_wiki_and_sync(): sync_timeout must be finite.")
    if sync_timeout < 0.0:
        raise YawRuntimeError("INVALID_INPUT", "write_wiki_and_sync(): sync_timeout must be >= 0.")
    if isinstance(source_chunk_ids, (str, bytes)) or not isinstance(source_chunk_ids, Sequence):
        raise YawRuntimeError(
            "INVALID_INPUT",
            "write_wiki_and_sync(): source_chunk_ids must be a sequence of positive integers.",
        )
    validated_source_ids = tuple(_validate_int_id(raw_cid, "source_chunk_ids element") for raw_cid in source_chunk_ids)
    return clean_slug, clean_title, clean_body, clean_kind, validated_source_ids


def _is_wiki_card_synced(
    db_path: Path, index: RetrievalIndex, expected_rel: str, corpus_root: Path, wiki_root: Path
) -> bool:
    if expected_rel not in index.distinct_paths:
        return False
    rel_di = index.distinct_paths.index(expected_rel)
    positions = np.flatnonzero(index.path_idx == rel_di).tolist()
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
            corpus_root,
            expected_rel,
            int(r[1]),
            int(r[2]),
            str(r[3] or ""),
            wiki_root=wiki_root,
        )[0]
        for r in rows
    )


async def _await_wiki_card_sync(
    rt: YawRuntime,
    *,
    db_path: Path,
    corpus_root: Path,
    wiki_root: Path,
    expected_rel: str,
    sync_timeout: float,
    wait_evt: asyncio.Event,
) -> bool:
    deadline = time.monotonic() + sync_timeout
    while True:
        wait_evt.clear()
        if await asyncio.to_thread(
            _is_wiki_card_synced, db_path, get_retrieval_index(rt), expected_rel, corpus_root, wiki_root
        ):
            return True
        if rt.stop_event.is_set() or rt.pipeline.error is not None or rt.lifecycle in ("error", "stopping", "stopped"):
            return False
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            return False
        try:
            await asyncio.wait_for(wait_evt.wait(), timeout=remaining)
        except TimeoutError:
            return await asyncio.to_thread(
                _is_wiki_card_synced, db_path, get_retrieval_index(rt), expected_rel, corpus_root, wiki_root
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
    clean_slug, clean_title, clean_body, clean_kind, validated_source_ids = _validate_write_wiki_args(
        slug, title, body, source_chunk_ids, kind, wait_for_sync, sync_timeout
    )

    _ensure_ready(rt)
    if (wiki_root := _resolve_wiki_root(rt.config)) is None:
        raise YawRuntimeError("INVALID_INPUT", "write_wiki_and_sync(): YawConfig.wiki_root must be configured.")
    db_path = require_path(rt.config.db_path, "db_path")
    corpus_root = require_path(rt.config.corpus_root, "corpus_root")
    sources = await asyncio.to_thread(
        _resolve_wiki_sources, db_path, get_retrieval_index(rt), validated_source_ids, corpus_root, wiki_root
    )

    expected_rel = make_wiki_rel_path(f"{clean_slug}.md")
    wait_evt = asyncio.Event()
    rt.reconcile_waiters.add(wait_evt)
    try:
        card_path, changed = await asyncio.to_thread(
            write_wiki_card,
            wiki_root,
            clean_slug,
            clean_title,
            clean_body,
            sources=sources,
            kind=clean_kind,
        )
        if not rt.pipeline.live:
            if changed:
                await aupdate_pipeline_once(rt.pipeline)
                await asyncio.to_thread(reload_retrieval_index, rt)
            synced = await asyncio.to_thread(
                _is_wiki_card_synced, db_path, get_retrieval_index(rt), expected_rel, corpus_root, wiki_root
            )
        elif not wait_for_sync:
            synced = await asyncio.to_thread(
                _is_wiki_card_synced, db_path, get_retrieval_index(rt), expected_rel, corpus_root, wiki_root
            )
        else:
            synced = await _await_wiki_card_sync(
                rt,
                db_path=db_path,
                corpus_root=corpus_root,
                wiki_root=wiki_root,
                expected_rel=expected_rel,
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


def list_wiki_entries(rt: YawRuntime) -> list[dict[str, Any]]:
    """Return parsed metadata entries for all active wiki cards under `wiki_root`."""
    _ensure_ready(rt)
    if (wiki_root := _resolve_wiki_root(rt.config)) is None:
        return []
    return list_wiki_cards(wiki_root)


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


def lint_workspace(cfg: YawConfig) -> dict[str, Any]:
    """Run strictly read-only wiki fingerprint linting and return a JSON-ready report dictionary."""
    return lint_wiki(cfg).to_dict()


def recall(rt: YawRuntime, query: str, *, top_k: int = 5) -> tuple[HydratedPassage, ...]:
    """Execute zero-LLM hybrid RetrievalIndex search synchronously with MaxP disk hydration."""
    q = _validate_recall_args(query, top_k)
    _ensure_ready(rt)
    db_path = require_path(rt.config.db_path, "db_path")
    corpus_root = require_path(rt.config.corpus_root, "corpus_root")
    with _admit_query(rt, "recall"), contextlib.closing(open_readonly_db(db_path)) as conn:
        index = get_retrieval_index(rt)
        _, passages, _ = _run_recall_with_result(rt.config, conn, index, corpus_root, rt.embed_fn, q, top_k)
        return passages


def recall_once(cfg: YawConfig, query: str, *, top_k: int = 5) -> tuple[HydratedPassage, ...]:
    """Execute standalone read-only zero-LLM recall without acquiring the daemon lock."""
    q = _validate_recall_args(query, top_k)
    with _open_indexed_search(cfg) as (conn, index, corpus_root):
        _, passages, _ = _run_recall_with_result(cfg, conn, index, corpus_root, None, q, top_k)
        return passages


def recall_once_payload(cfg: YawConfig, query: str, *, top_k: int = 5) -> dict[str, Any]:
    """Execute standalone read-only zero-LLM recall and return the canonical sparse slip payload."""
    q = _validate_recall_args(query, top_k)
    with _open_indexed_search(cfg) as (conn, index, corpus_root):
        res, passages, next_titles = _run_recall_with_result(cfg, conn, index, corpus_root, None, q, top_k)
        return build_recall_payload(passages, index=index, search_result=res, next_titles=next_titles)


def resolve_program_path(cfg: YawConfig) -> Path | None:
    """Resolve the configured compiled program path when present on disk."""
    if cfg.compiled_program_path is not None and Path(cfg.compiled_program_path).is_file():
        return Path(cfg.compiled_program_path)
    return None


def _run_qa(
    cfg: YawConfig,
    conn: sqlite3.Connection,
    index: RetrievalIndex,
    corpus_root: Path,
    embed_fn: EmbedFn,
    lm: dspy.LM | None,
    question: str,
    *,
    lm_lock: AbstractContextManager[Any] | None = None,
) -> QAResult:
    if lm is None:
        raise YawRuntimeError("MODEL_ERROR", "QA requires a configured qa_model or explicit LM instance.")
    if index.size == 0:
        raise YawRuntimeError("EMPTY_INDEX", "Cannot answer question on an empty corpus index.")
    wiki_root = _resolve_wiki_root(cfg)
    tools = make_qa_tools(index, corpus_root, embed_fn, conn, task_mode=cfg.embedding_task_mode, wiki_root=wiki_root)
    agent = build_qa_agent(tools, max_iters=cfg.react_max_iters, artifact_path=resolve_program_path(cfg))
    lock_ctx = lm_lock if lm_lock is not None else contextlib.nullcontext()
    with lock_ctx, dspy.context(lm=lm):
        return ask_question(question, corpus_root=corpus_root, index=index, agent=agent, conn=conn, wiki_root=wiki_root)


def _ask_with_index(rt: YawRuntime, db_path: Path, corpus_root: Path, index: RetrievalIndex, q: str) -> QAResult:
    with contextlib.closing(open_readonly_db(db_path)) as conn:
        try:
            result = _run_qa(rt.config, conn, index, corpus_root, rt.embed_fn, rt.lm, q, lm_lock=rt.lm_sem)
        except YawRuntimeError as exc:
            if exc.code in ("MODEL_ERROR", "CONSISTENCY_ERROR"):
                with rt.state_lock:
                    rt.last_error = redact_secrets(str(exc), rt.config.api_key)
            raise
    with rt.state_lock:
        rt.last_error = None
    return result


async def aask(rt: YawRuntime, question: str) -> QAResult:
    """Execute bounded bare dspy.ReAct QA asynchronously serialized under async_lm_sem."""
    q = _validate_text_input(question, "Question")
    _ensure_ready(rt)
    if rt.lm is None:
        raise YawRuntimeError("MODEL_ERROR", "QA requires a configured qa_model or explicit LM instance.")
    db_path = require_path(rt.config.db_path, "db_path")
    corpus_root = require_path(rt.config.corpus_root, "corpus_root")
    async with _admit_query_async(rt, "qa"):
        index = get_retrieval_index(rt)
        _, _, lm_sem = _ensure_async_primitives(rt)
        async with lm_sem:
            return await asyncio.to_thread(_ask_with_index, rt, db_path, corpus_root, index, q)


def ask(rt: YawRuntime, question: str) -> QAResult:
    """Execute bounded bare dspy.ReAct QA synchronously over indexed corpus passages."""
    q = _validate_text_input(question, "Question")
    _ensure_ready(rt)
    if rt.lm is None:
        raise YawRuntimeError("MODEL_ERROR", "QA requires a configured qa_model or explicit LM instance.")
    db_path = require_path(rt.config.db_path, "db_path")
    corpus_root = require_path(rt.config.corpus_root, "corpus_root")
    with _admit_query(rt, "qa"):
        index = get_retrieval_index(rt)
        return _ask_with_index(rt, db_path, corpus_root, index, q)


def ask_once(cfg: YawConfig, question: str) -> QAResult:
    """Execute standalone read-only ReAct QA without acquiring the daemon lock."""
    q = _validate_text_input(question, "Question")
    with _open_indexed_search(cfg) as (conn, index, corpus_root):
        return _run_qa(cfg, conn, index, corpus_root, make_dspy_embed_fn(cfg), _resolve_active_lm(cfg, None), q)


def snapshot_status(rt: YawRuntime) -> DaemonStatus:
    """Return lock-free redacted DaemonStatus snapshot without disk I/O."""
    num_chunks = rt.retrieval_index.size
    lc, raw_err = _sync_pipeline_error(rt)
    with rt.state_lock:
        queue_depth = rt.active_queries
        active_op = rt.active_op
        last_sync_at = rt.last_sync_at
    redacted_err = redact_secrets(raw_err, rt.config.api_key) if raw_err is not None and bool(raw_err) else None
    sync_state = (
        "error" if redacted_err is not None and bool(redacted_err) else ("syncing" if lc == "starting" else "idle")
    )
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


def close_runtime(rt: YawRuntime) -> None:
    """Stop catch-up runtime cleanly, close CocoIndex/SQLite handles, and release owned lock."""
    rt.stop_event.set()
    with rt.state_lock:
        if rt.lifecycle == "stopped":
            if rt.owns_file_lock and rt.file_lock.is_locked:
                rt.file_lock.release()
            return
        rt.lifecycle = "stopping"
    try:
        close_pipeline(rt.pipeline)
    finally:
        with rt.state_lock:
            rt.lifecycle = "stopped"
            rt.active_op = None
        get_status(rt)
        if rt.owns_file_lock and rt.file_lock.is_locked:
            rt.file_lock.release()
