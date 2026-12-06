"""Runtime error tracking, readiness checks, query admission, and atomic status persistence."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
from collections.abc import AsyncGenerator, Generator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaw.retrieval as yr
from yaw.core import (
    DaemonStatus,
    YawRuntimeError,
    get_logger,
    redact_secrets,
    write_text_atomic,
)
from yaw.runtime.state import (
    YawRuntime,
    ensure_async_primitives,
    get_retrieval_index,
    resolve_rt_paths,
)

if TYPE_CHECKING:
    from yaw.retrieval import RetrievalIndex


def record_runtime_error(rt: YawRuntime, exc: BaseException) -> None:
    """Record a redacted runtime error and transition lifecycle to `'error'` when active."""
    msg = redact_secrets(f"{type(exc).__name__}: {exc}", rt.config.api_key, rt.config.auth_token)
    with rt.state_lock:
        prev_err, prev_lc = rt.last_error, rt.lifecycle
        rt.last_error = msg
        if rt.lifecycle not in ("stopping", "stopped"):
            rt.lifecycle = "error"
        if prev_lc != "error" or prev_err != msg:
            rt.error_status_persisted = False
            rt.status_dirty = True


def mark_ready(rt: YawRuntime) -> None:
    """Transition lifecycle from `'starting'` to `'ready'` and clear any prior error."""
    now = time.time()
    with rt.state_lock:
        if rt.lifecycle in ("stopping", "stopped") or rt.stop_event.is_set():
            return
        if rt.lifecycle == "starting":
            rt.lifecycle = "ready"
        rt.last_sync_at = now
        rt.last_error = None
        rt.error_status_persisted = False
        rt.status_dirty = False


def sync_pipeline_error(rt: YawRuntime) -> tuple[str, str | None]:
    """Propagate any pipeline failure into runtime state and return `(lifecycle, last_error)`."""
    pipe_err = rt.pipeline.error
    err_msg = (
        redact_secrets(f"{type(pipe_err).__name__}: {pipe_err}", rt.config.api_key, rt.config.auth_token)
        if pipe_err is not None
        else None
    )
    with rt.state_lock:
        if err_msg is not None:
            changed = False
            if (
                rt.last_error is None or rt.last_error == "" or rt.lifecycle not in ("error", "stopping", "stopped")
            ) and rt.last_error != err_msg:
                rt.last_error = err_msg
                changed = True
            if rt.lifecycle not in ("stopping", "stopped") and rt.lifecycle != "error":
                rt.lifecycle = "error"
                changed = True
            if changed:
                rt.error_status_persisted = False
                rt.status_dirty = True
        return rt.lifecycle, rt.last_error


def _discard_status_task(rt: YawRuntime, task: asyncio.Task[Any]) -> None:
    should_repersist = False
    with rt.state_lock:
        rt.status_tasks.discard(task)
        if rt.status_dirty and not rt.status_tasks and not rt.stop_event.is_set():
            should_repersist = True
    if not task.cancelled():
        _ = task.exception()
    if should_repersist:
        persist_status_off_loop(rt)


def _pop_status_dirty(rt: YawRuntime) -> bool:
    with rt.state_lock:
        was_dirty = rt.status_dirty
        rt.status_dirty = False
        return was_dirty


def _run_persisted_status_sync(rt: YawRuntime) -> None:
    while True:
        with rt.state_lock:
            rt.status_dirty = False
        get_status(rt)
        if not _pop_status_dirty(rt):
            return


def persist_status_off_loop(rt: YawRuntime) -> None:
    """Persist status.json off-loop when an event loop is running, deduplicating in-flight writes."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    with rt.state_lock:
        if rt.lifecycle == "error" and rt.error_status_persisted and not rt.status_dirty:
            return
        if loop is not None and loop.is_running():
            if rt.status_tasks:
                return
            task = loop.create_task(asyncio.to_thread(_run_persisted_status_sync, rt))
            rt.status_tasks.add(task)
            task.add_done_callback(lambda t: _discard_status_task(rt, t))
            return
    _run_persisted_status_sync(rt)


def ensure_ready(rt: YawRuntime) -> None:
    """Ensure the runtime is active and ready, raising `SHUTTING_DOWN` or `NOT_READY` otherwise."""
    lc, _ = sync_pipeline_error(rt)
    if rt.stop_event.is_set() or lc in ("stopping", "stopped"):
        raise YawRuntimeError("SHUTTING_DOWN", "Daemon runtime is stopping or stopped.")
    if lc == "error":
        persist_status_off_loop(rt)
    if lc != "ready":
        raise YawRuntimeError("NOT_READY", f"Daemon runtime is not ready (lifecycle={lc}).")


@contextlib.contextmanager
def _acquire_query_slot(rt: YawRuntime, op_name: str) -> Generator[None]:
    with rt.state_lock:
        if rt.active_queries >= rt.config.queue_maxsize:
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


@contextlib.asynccontextmanager
async def admit_query_async(rt: YawRuntime, op_name: str) -> AsyncGenerator[None]:
    """Admit a query operation under `active_queries` and track active count/op name."""
    ensure_async_primitives(rt)
    with _acquire_query_slot(rt, op_name):
        yield


def _prepare_read_tuple(rt: YawRuntime) -> tuple[RetrievalIndex, Path, Path, Path | None]:
    ensure_ready(rt)
    db_path, corpus_root, wiki_root = resolve_rt_paths(rt)
    return get_retrieval_index(rt), db_path, corpus_root, wiki_root


@contextlib.asynccontextmanager
async def admit_runtime_read(
    rt: YawRuntime, op_name: str, *, _admitted: bool = False
) -> AsyncGenerator[tuple[RetrievalIndex, Path, Path, Path | None]]:
    """Verify runtime readiness, admit query capacity, and yield `(index, db_path, corpus_root, wiki_root)`."""
    read_tuple = _prepare_read_tuple(rt)
    admit_cm = contextlib.nullcontext() if _admitted else admit_query_async(rt, op_name)
    async with admit_cm:
        yield read_tuple


@contextlib.contextmanager
def admit_sync_read(
    rt: YawRuntime, op_name: str, *, _admitted: bool = False
) -> Generator[tuple[RetrievalIndex, Path, Path, Path | None]]:
    """Verify readiness synchronously, admit query capacity, and yield `(index, db_path, corpus_root, wiki_root)`."""
    read_tuple = _prepare_read_tuple(rt)
    cm = contextlib.nullcontext() if _admitted else _acquire_query_slot(rt, op_name)
    with cm:
        yield read_tuple


@contextlib.asynccontextmanager
async def admit_qa_run(rt: YawRuntime) -> AsyncGenerator[None]:
    """Admit a QA episode under upfront query+LM semaphores and track the active asyncio Task."""
    ensure_ready(rt)
    if rt.lm is None:
        raise YawRuntimeError("MODEL_ERROR", "QA requires a configured qa_model or explicit LM instance.")
    _, lm_sem = ensure_async_primitives(rt)
    task = asyncio.current_task()
    if task is not None:
        with rt.state_lock:
            rt.active_qa_tasks.add(task)
    try:
        async with admit_query_async(rt, "qa"), lm_sem:
            yield
    finally:
        if task is not None:
            with rt.state_lock:
                rt.active_qa_tasks.discard(task)


def inspect_sqlite_health(db_path: Path | str | None) -> dict[str, Any]:
    """Read-only SQLite WAL and schema health probe delegated to L1."""
    return yr.inspect_sqlite_health(db_path)


def read_db_chunk_count(db_path: Path) -> int:
    """Return indexed chunk count from a read-only SQLite DB, or 0 if uninitialized."""
    if not db_path.is_file():
        return 0
    with contextlib.closing(yr.open_readonly_db(db_path)) as conn:
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks'").fetchone() is None:
            return 0
        row = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
        return int(row[0]) if row else 0


def snapshot_status(rt: YawRuntime) -> DaemonStatus:
    """Return lock-free redacted DaemonStatus snapshot without disk I/O."""
    num_chunks = rt.retrieval_index.size
    lc, raw_err = sync_pipeline_error(rt)
    with rt.state_lock:
        queue_depth, active_op, last_sync_at = rt.active_queries, rt.active_op, rt.last_sync_at
    redacted_err = (
        redact_secrets(raw_err, rt.config.api_key, rt.config.auth_token)
        if raw_err is not None and raw_err != ""
        else None
    )
    if redacted_err is not None:
        sync_state = "error"
    elif lc == "starting":
        sync_state = "syncing"
    else:
        sync_state = "idle"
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
    with rt.state_lock:
        if status.lifecycle == "error" and rt.lifecycle == "error" and not rt.status_dirty:
            rt.error_status_persisted = True
    return status
