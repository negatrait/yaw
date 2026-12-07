"""YawRuntime mutable state, file lock/control token, index swap, RO pool, and embed dispatch."""

from __future__ import annotations

import asyncio
import contextlib
import math
import os
import secrets
import sqlite3
import threading
import time
from collections import deque
from collections.abc import Callable, Coroutine, Generator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaw.retrieval as yr
from yaw.core import (
    EmbedFn,
    HydratedPassage,
    YawConfig,
    YawRuntimeError,
    require_path,
    write_via_temp_atomic,
)

if TYPE_CHECKING:
    import dspy
    import filelock
    import numpy as np
    from numpy.typing import NDArray

    from yaw.pipeline import PipelineSession
    from yaw.retrieval import RetrievalIndex

MAX_RECALL_TOP_K = 20

_SEARCH_DESC = {
    "query": "Non-empty search query.",
    "top_k": (
        f"Optional explicit passage budget (1..{MAX_RECALL_TOP_K}, backfilling ranked tail after consensus); "
        "omit for adaptive arbitrary-n explanatory graph."
    ),
}
_QUERY_DESC = {"query": "Non-empty search query.", "top_k": f"Max passages to return (1..{MAX_RECALL_TOP_K})."}
_CHUNK_DESC = "Positive chunk ID from a [chunk_id=<int>] header, next:, or links:."
RUNTIME_TOOL_ARG_DESCS: tuple[dict[str, str], ...] = (
    _SEARCH_DESC,
    _QUERY_DESC,
    {"chunk_id": _CHUNK_DESC, "top_k": _QUERY_DESC["top_k"]},
    {"chunk_id": _CHUNK_DESC},
)

ScoutQueueItem = tuple[str, tuple[HydratedPassage, ...], tuple[tuple[int, float], ...], int, str | None]


def _default_retrieval_index() -> RetrievalIndex:
    return yr.empty_retrieval_index()


@dataclass(slots=True)
class YawRuntime:
    """Mutable async runtime state owning lock, CocoIndex pipeline, semaphores, and RetrievalIndex."""

    config: YawConfig
    pipeline: PipelineSession
    lm: dspy.LM | None
    embed_fn: EmbedFn
    file_lock: filelock.FileLock
    index_lock: threading.RLock = field(default_factory=threading.RLock)
    retrieval_index: RetrievalIndex = field(default_factory=_default_retrieval_index)
    lifecycle: str = "starting"
    last_error: str | None = None
    last_sync_at: float | None = None
    stop_event: threading.Event = field(default_factory=threading.Event)
    owns_file_lock: bool = True
    index_generation: int = 0
    ready_evt: asyncio.Event | None = None
    async_loop: asyncio.AbstractEventLoop | None = None
    async_loop_thread_id: int | None = None
    async_embed_sem: asyncio.Semaphore | None = None
    async_lm_sem: asyncio.Semaphore | None = None
    sync_embed_sem: threading.BoundedSemaphore | None = None
    embed_uses_async: bool = False
    state_lock: threading.Lock = field(default_factory=threading.Lock)
    active_queries: int = 0
    active_op: str | None = None
    error_status_persisted: bool = False
    status_dirty: bool = False
    reconcile_waiters: set[asyncio.Event] = field(default_factory=set)
    scout_queue: asyncio.Queue[ScoutQueueItem] | None = None
    scout_queue_reserved: int = 0
    scout_predictor: dspy.ReAct | None = None
    scout_tool_factory: (
        Callable[..., tuple[Callable[..., str], Callable[..., str], Callable[..., str], Callable[..., str]]] | None
    ) = None
    scout_task: asyncio.Task[None] | None = None
    scout_seen_queries: set[str] = field(default_factory=set)
    nav_seen_harvests: set[tuple[str, frozenset[int]]] = field(default_factory=set)
    scout_seen_gen: int = 0
    scout_written_rels: set[str] = field(default_factory=set)
    scout_dspy_tools: tuple[Any, ...] = ()
    active_qa_tasks: set[asyncio.Task[Any]] = field(default_factory=set)
    qa_agents: dict[tuple[Any, ...], dspy.ReAct] = field(default_factory=dict)
    status_tasks: set[asyncio.Task[Any]] = field(default_factory=set)
    nav_recent_recalls: dict[
        str,
        deque[tuple[str, tuple[int, ...], tuple[HydratedPassage, ...], tuple[tuple[int, float], ...], int]],
    ] = field(default_factory=dict)
    nav_harvested: deque[tuple[str, tuple[int, ...], tuple[int, ...]]] = field(default_factory=lambda: deque(maxlen=64))
    ro_local: threading.local = field(default_factory=threading.local)
    ro_conns: set[sqlite3.Connection] = field(default_factory=set)
    ro_conn_lock: threading.Lock = field(default_factory=threading.Lock)
    ro_conn_epoch: int = 0
    resolved_paths: tuple[Path, Path, Path | None] | None = None


def control_token_path(cfg: YawConfig) -> Path:
    """Return the path of the daemon HTTP control token beside yaw.db.lock."""
    return require_path(cfg.lock_path, "lock_path").parent / "control.token"


def acquire_file_lock(cfg: YawConfig) -> filelock.FileLock:
    """Acquire the exclusive non-blocking workspace lock on `cfg.lock_path`."""
    import filelock

    lock_path = require_path(cfg.lock_path, "lock_path")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = filelock.FileLock(str(lock_path), timeout=0)
    try:
        lock.acquire(timeout=0)
    except filelock.Timeout as exc:
        raise YawRuntimeError("BUSY", f"Lock {lock_path} is already held by another YAW instance.") from exc
    return lock


def _write_secret_file(path: Path, payload: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, payload)
    finally:
        os.close(fd)


@contextlib.contextmanager
def acquire_daemon_control(cfg: YawConfig) -> Generator[tuple[filelock.FileLock, str]]:
    """Acquire exclusive yaw.db.lock first, then write/cleanup 0o600 .yaw/control.token under lock."""
    file_lock = acquire_file_lock(cfg)
    tok_path = control_token_path(cfg)
    token = secrets.token_hex(32)
    try:
        write_via_temp_atomic(tok_path, lambda tmp: _write_secret_file(tmp, token.encode("ascii")))
        yield file_lock, token
    finally:
        with contextlib.suppress(OSError):
            tok_path.unlink(missing_ok=True)
        if file_lock.is_locked:
            file_lock.release()


def _available_cpu_count() -> int:
    sched_getaffinity = getattr(os, "sched_getaffinity", None)
    if callable(sched_getaffinity):
        try:
            aff = sched_getaffinity(0)
            if isinstance(aff, (set, frozenset, list, tuple)):
                return max(1, len(aff))
        except OSError:
            pass
    return os.cpu_count() or 1


def is_async_embedder(embed_fn: EmbedFn) -> bool:
    """Return True when `embed_fn` is a thread-safe `OpenAIBatchEmbedder` managing its own concurrency."""
    from yaw.pipeline import OpenAIBatchEmbedder

    return isinstance(embed_fn, OpenAIBatchEmbedder)


def sync_embed_concurrency_limit(embed_max_in_flight: int) -> int:
    """Clamp sync embed_fn thread offload concurrency to leave >= 4 default-executor workers free."""
    default_pool_cap = min(32, _available_cpu_count() + 4)
    return max(1, min(int(embed_max_in_flight), default_pool_cap - 4))


def _get_sync_embed_sem(rt: YawRuntime) -> threading.BoundedSemaphore:
    with rt.state_lock:
        if rt.sync_embed_sem is None:
            rt.sync_embed_sem = threading.BoundedSemaphore(sync_embed_concurrency_limit(rt.config.embed_max_in_flight))
        return rt.sync_embed_sem


def embed_texts_sync(rt: YawRuntime, texts: list[str]) -> NDArray[np.float32]:
    """Embed `texts` synchronously via `OpenAIBatchEmbedder` or bounded custom `embed_fn`."""
    import numpy as np

    from yaw.pipeline import OpenAIBatchEmbedder

    if isinstance(rt.embed_fn, OpenAIBatchEmbedder):
        return rt.embed_fn(texts)
    with _get_sync_embed_sem(rt):
        return np.asarray(rt.embed_fn(texts), dtype=np.float32)


async def aembed_texts(rt: YawRuntime, texts: list[str]) -> NDArray[np.float32]:
    """Embed `texts` asynchronously via `OpenAIBatchEmbedder.acall` or bounded thread offload."""
    from yaw.pipeline import OpenAIBatchEmbedder

    if isinstance(rt.embed_fn, OpenAIBatchEmbedder):
        return await rt.embed_fn.acall(texts)
    embed_sem, _ = ensure_async_primitives(rt)
    async with embed_sem:
        return await asyncio.to_thread(embed_texts_sync, rt, texts)


def get_retrieval_index(rt: YawRuntime) -> RetrievalIndex:
    """Return the active immutable RetrievalIndex snapshot under short RLock."""
    with rt.index_lock:
        return rt.retrieval_index


def reload_retrieval_index(rt: YawRuntime, conn: sqlite3.Connection | None = None) -> RetrievalIndex:
    """Rebuild RetrievalIndex from ?mode=ro WAL outside index_lock and atomically swap it in."""
    db_path = require_path(rt.config.db_path, "db_path")
    ctx = contextlib.nullcontext(conn) if conn is not None else contextlib.closing(yr.open_readonly_db(db_path))
    with ctx as ro_conn:
        try:
            new_idx = yr.build_retrieval_index(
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


def resolve_program_path(cfg: YawConfig) -> Path | None:
    """Resolve the configured compiled QA program path when present on disk."""
    if cfg.compiled_program_path is None:
        return None
    path = Path(cfg.compiled_program_path)
    return path if path.is_file() else None


def resolve_scout_path(cfg: YawConfig) -> Path | None:
    """Resolve the configured compiled scout predictor path when present on disk."""
    if cfg.compiled_scout_path is None:
        return None
    path = Path(cfg.compiled_scout_path)
    return path if path.is_file() else None


def is_scout_active(rt: YawRuntime, *, expected_gen: int | None = None) -> bool:
    """Return True when runtime is ready, unstopped, and optionally at `expected_gen`."""
    with rt.state_lock:
        if rt.stop_event.is_set() or rt.lifecycle != "ready":
            return False
    if expected_gen is not None:
        with rt.index_lock:
            return rt.index_generation == expected_gen
    return True


def resolve_wiki_root(cfg: YawConfig) -> Path | None:
    """Return the resolved `wiki_root` path when configured."""
    return Path(cfg.wiki_root).resolve() if cfg.wiki_root is not None else None


def resolve_raw_root(cfg: YawConfig) -> Path | None:
    """Return the resolved `raw_root` path when configured."""
    return Path(cfg.raw_root).resolve() if cfg.raw_root is not None else None


def resolve_rt_paths(rt: YawRuntime) -> tuple[Path, Path, Path | None]:
    """Resolve and cache `(db_path, corpus_root, wiki_root)` on the runtime instance."""
    if rt.resolved_paths is not None:
        return rt.resolved_paths
    paths = (
        require_path(rt.config.db_path, "db_path"),
        require_path(rt.config.corpus_root, "corpus_root"),
        resolve_wiki_root(rt.config),
    )
    rt.resolved_paths = paths
    return paths


def close_ro_conn(rt: YawRuntime) -> None:
    """Close and clear all tracked thread-local read-only SQLite connections."""
    with rt.ro_conn_lock:
        rt.ro_conn_epoch += 1
        conns = tuple(rt.ro_conns)
        rt.ro_conns.clear()
    rt.ro_local.conn_entry = None
    for conn in conns:
        with contextlib.suppress(sqlite3.Error):
            conn.close()


def get_ro_conn(rt: YawRuntime, db_path: Path) -> sqlite3.Connection:
    """Return a thread-local read-only SQLite connection for `db_path`, reopening if changed."""
    raw_entry: object = getattr(rt.ro_local, "conn_entry", None)
    if (
        isinstance(raw_entry, tuple)
        and len(raw_entry) == 3
        and isinstance(raw_entry[0], sqlite3.Connection)
        and raw_entry[1] == db_path
        and raw_entry[2] == rt.ro_conn_epoch
    ):
        return raw_entry[0]
    if isinstance(raw_entry, tuple) and raw_entry and isinstance(raw_entry[0], sqlite3.Connection):
        old_conn = raw_entry[0]
        with rt.ro_conn_lock:
            rt.ro_conns.discard(old_conn)
        with contextlib.suppress(sqlite3.Error):
            old_conn.close()
        rt.ro_local.conn_entry = None
    conn = yr.open_readonly_db(db_path)
    with rt.ro_conn_lock:
        epoch = rt.ro_conn_epoch
        rt.ro_conns.add(conn)
    rt.ro_local.conn_entry = (conn, db_path, epoch)
    return conn


def notify_reconcile_waiters(rt: YawRuntime | None) -> None:
    """Wake all registered reconciliation waiter events."""
    if rt is not None:
        for waiter in tuple(rt.reconcile_waiters):
            waiter.set()


def validate_optional_timeout(timeout: float | None, label: str, *, allow_none: bool = True) -> float | None:
    """Validate that `timeout` is `None` (when allowed) or a finite non-negative number."""
    if timeout is None and allow_none:
        return None
    if (
        timeout is None
        or isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout < 0
    ):
        raise YawRuntimeError(
            "INVALID_INPUT", f"{label} must be None or a non-negative finite number, got {timeout!r}."
        )
    return float(timeout)


def validate_text_input(raw: str, label: str) -> str:
    """Validate that `raw` is a non-empty string after stripping surrounding whitespace."""
    if not isinstance(raw, str):
        raise YawRuntimeError("INVALID_INPUT", f"validate_text_input(): {label} must be a string.")
    cleaned = raw.strip()
    if not cleaned:
        raise YawRuntimeError("INVALID_INPUT", f"validate_text_input(): {label} must not be empty.")
    return cleaned


def ensure_async_primitives(rt: YawRuntime) -> tuple[asyncio.Semaphore, asyncio.Semaphore]:
    """Bind asyncio loop identity and semaphores on `rt` for the active running loop."""
    if rt.config.queue_maxsize < 1:
        raise ValueError(f"queue_maxsize must be >= 1, got {rt.config.queue_maxsize}.")
    loop = asyncio.get_running_loop()
    if rt.async_loop is not loop or rt.async_embed_sem is None or rt.async_lm_sem is None:
        embed_cap = (
            rt.config.embed_max_in_flight
            if rt.embed_uses_async
            else sync_embed_concurrency_limit(rt.config.embed_max_in_flight)
        )
        rt.async_loop = loop
        rt.async_loop_thread_id = threading.get_ident()
        rt.async_embed_sem = asyncio.Semaphore(embed_cap)
        rt.async_lm_sem = asyncio.Semaphore(1)
    return rt.async_embed_sem, rt.async_lm_sem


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
    if running is loop or threading.get_ident() == rt.async_loop_thread_id:
        coro.close()
        raise YawRuntimeError(
            "CONSISTENCY_ERROR", "call_on_loop() cannot be called from inside rt.async_loop's thread."
        )
    return asyncio.run_coroutine_threadsafe(coro, loop).result()
