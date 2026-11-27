"""Plain zero-wrapper async YawRuntime lifecycle, Lazy Librarian scouting, and query entrypoints."""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import os
import secrets
import threading
import time
from collections.abc import AsyncGenerator, Callable, Collection, Coroutine, Generator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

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

if TYPE_CHECKING:
    import sqlite3

    import dspy
    import filelock
    import numpy as np
    from numpy.typing import NDArray

    from yaw.pipeline import PipelineSession
    from yaw.retrieval import (
        RetrievalIndex,
        SearchResult,
        SentenceRescorePlan,
    )
    from yaw.wiki import WikiCardSource

MAX_RECALL_TOP_K = 20

ScoutQueueItem = tuple[str, tuple[HydratedPassage, ...], tuple[tuple[int, float], ...], int]

# Test-patchable hook resolved lazily from yaw.wiki when None.
synthesize_scout_card: Callable[..., Any] | None = None


def __getattr__(name: str) -> Any:
    if name in ("SearchResult", "build_recall_payload", "dump_recall_json", "format_recall_text"):
        import yaw.retrieval as yr

        val = getattr(yr, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _default_retrieval_index() -> RetrievalIndex:
    from yaw.retrieval import empty_retrieval_index

    return empty_retrieval_index()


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
    ro_conn: sqlite3.Connection | None = None
    ro_db_path: Path | None = None
    ro_conn_lock: threading.RLock = field(default_factory=threading.RLock)
    resolved_paths: tuple[Path, Path, Path | None] | None = None


def control_token_path(cfg: YawConfig) -> Path:
    """Return the path of the daemon HTTP control token beside yaw.db.lock."""
    return require_path(cfg.lock_path, "lock_path").parent / "control.token"


def _acquire_file_lock(cfg: YawConfig) -> filelock.FileLock:
    import filelock

    lock_path = require_path(cfg.lock_path, "lock_path")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = filelock.FileLock(str(lock_path), timeout=0)
    try:
        lock.acquire(timeout=0)
    except filelock.Timeout as exc:
        raise YawRuntimeError("BUSY", f"Lock {lock_path} is already held by another YAW instance.") from exc
    return lock


def _cleanup_control_files(tmp_path: Path, tok_path: Path, file_lock: filelock.FileLock) -> None:
    with contextlib.suppress(OSError):
        tmp_path.unlink(missing_ok=True)
        tok_path.unlink(missing_ok=True)
    if file_lock.is_locked:
        file_lock.release()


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
        _cleanup_control_files(tmp_path, tok_path, file_lock)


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
    from yaw.retrieval import build_retrieval_index, open_readonly_db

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


def resolve_program_path(cfg: YawConfig) -> Path | None:
    """Resolve the configured compiled QA program path when present on disk."""
    return Path(p) if (p := cfg.compiled_program_path) is not None and Path(p).is_file() else None


def resolve_scout_path(cfg: YawConfig) -> Path | None:
    """Resolve the configured compiled scout predictor path when present on disk."""
    return Path(p) if (p := cfg.compiled_scout_path) is not None and Path(p).is_file() else None


def reload_scout_predictor(rt: YawRuntime, artifact_path: Path | None = None) -> dspy.Predict:
    """Load or reload `rt.scout_predictor` from `artifact_path` (or `cfg.compiled_scout_path`)."""
    from yaw.wiki import build_scout_predictor

    target = artifact_path if artifact_path is not None else resolve_scout_path(rt.config)
    predictor = build_scout_predictor(artifact_path=target)
    with rt.state_lock:
        rt.scout_predictor = predictor
    return predictor


def _resolve_wiki_root(cfg: YawConfig) -> Path | None:
    return Path(cfg.wiki_root).resolve() if cfg.wiki_root is not None else None


def _resolve_rt_paths(rt: YawRuntime) -> tuple[Path, Path, Path | None]:
    if rt.resolved_paths is not None:
        return rt.resolved_paths
    paths = (
        require_path(rt.config.db_path, "db_path"),
        require_path(rt.config.corpus_root, "corpus_root"),
        _resolve_wiki_root(rt.config),
    )
    rt.resolved_paths = paths
    return paths


def _close_ro_conn(rt: YawRuntime) -> None:
    with rt.ro_conn_lock:
        if rt.ro_conn is not None:
            import sqlite3

            with contextlib.suppress(sqlite3.Error):
                rt.ro_conn.close()
            rt.ro_conn = None
            rt.ro_db_path = None


def _get_ro_conn(rt: YawRuntime, db_path: Path) -> sqlite3.Connection:
    with rt.ro_conn_lock:
        if rt.ro_conn is not None and rt.ro_db_path == db_path:
            return rt.ro_conn
        _close_ro_conn(rt)
        from yaw.retrieval import open_readonly_db

        conn = open_readonly_db(db_path)
        rt.ro_conn = conn
        rt.ro_db_path = db_path
        return conn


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
    import yaw.retrieval as yr
    import yaw.wiki as yw

    db_path, corpus_root, wiki_root = _resolve_rt_paths(rt)
    fresh_top = [hp for hp in passages if yw.is_fresh_passage(hp)]
    seen_cids = {hp.pointer.chunk_id for hp in fresh_top}
    extra_ranked = [(cid, sc) for cid, sc in next_candidates if cid not in seen_cids]
    index = get_retrieval_index(rt)
    fresh_next: list[HydratedPassage] = []
    if extra_ranked:
        conn = _get_ro_conn(rt, db_path)
        with yr.snapshot_tx(conn, require_fts=False):
            raw_next = yr.hydrate_ranked_passages(
                index,
                extra_ranked,
                corpus_root,
                conn=conn,
                top_k=len(extra_ranked),
                include_island=True,
                wiki_root=wiki_root,
            )
        fresh_next = [
            hp for hp in yw.verify_wiki_passages_freshness(raw_next, corpus_root, wiki_root) if yw.is_fresh_passage(hp)
        ]
    combined = (*fresh_top, *fresh_next)
    source_titles = {}
    for hp in combined:
        if (pos := index.pos_of(hp.pointer.chunk_id)) is not None and (
            title := index.doc_titles.get(index.rel_path_at(pos), "")
        ):
            source_titles[hp.pointer.chunk_id] = title
    existing_slugs = tuple([str(e["slug"]) for e in yw.list_wiki_cards(wiki_root)]) if wiki_root is not None else ()
    return combined, existing_slugs, source_titles


async def _process_scout_item(rt: YawRuntime, item: ScoutQueueItem, active_lm: dspy.LM) -> None:
    from dspy.lm15 import LM15Error
    from dspy.utils.exceptions import DSPyError

    from yaw.wiki import is_wiki_card_stale_on_disk

    query, passages, next_candidates, gen = item
    if not _is_scout_active(rt, expected_gen=gen):
        return
    _, corpus_root, wiki_root = _resolve_rt_paths(rt)
    if wiki_root is None:
        return
    _, _, lm_sem = _ensure_async_primitives(rt)
    scout_fn = synthesize_scout_card
    if scout_fn is None:
        from yaw.wiki import synthesize_scout_card as scout_fn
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
                scout_fn,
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


async def _shutdown_rt(rt: YawRuntime, evt: asyncio.Event) -> None:
    rt.stop_event.set()
    with rt.state_lock:
        if rt.lifecycle != "stopped":
            rt.lifecycle = "stopping"
    evt.set()
    _notify_reconcile_waiters(rt)
    try:
        if rt.scout_task is not None:
            if not rt.scout_task.done():
                rt.scout_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await rt.scout_task
    finally:
        await _drain_qa_tasks(rt)


async def _finalize_lifespan_state(
    rt_box: dict[str, YawRuntime], evt: asyncio.Event, active_lock: filelock.FileLock, *, owns_file_lock: bool
) -> None:
    if (active_rt := rt_box.get("rt")) is not None:
        _close_ro_conn(active_rt)
        with active_rt.state_lock:
            active_rt.lifecycle = "stopped"
            active_rt.active_op = None
        await asyncio.to_thread(get_status, active_rt)
        _notify_reconcile_waiters(active_rt)
    evt.set()
    if owns_file_lock and active_lock.is_locked:
        active_lock.release()


def _validate_optional_timeout(timeout: float | None, label: str, *, allow_none: bool = True) -> float | None:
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
    from yaw.pipeline import DspyBatchEmbedder, open_pipeline_lifespan

    _validate_optional_timeout(ready_timeout, "ready_timeout")
    owns_file_lock = file_lock is None
    active_lock = file_lock if file_lock is not None else _acquire_file_lock(cfg)
    evt = ready_evt if ready_evt is not None else asyncio.Event()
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
        if lm is not None:
            active_lm: dspy.LM | None = lm
        elif cfg.qa_model.strip():
            from yaw.wiki import create_lm

            active_lm = create_lm(cfg)
        else:
            active_lm = None
        scout_queue: asyncio.Queue[ScoutQueueItem] | None = None
        scout_predictor: dspy.Predict | None = None
        if live and cfg.wiki_root is not None and active_lm is not None and enable_scout is not False:
            from yaw.wiki import build_scout_predictor

            scout_queue = asyncio.Queue(maxsize=16)
            scout_predictor = build_scout_predictor(artifact_path=resolve_scout_path(cfg))
        async with open_pipeline_lifespan(
            cfg, embed_fn=active_embed, live=live, on_reconciled=_on_reconciled, on_error=_on_error
        ) as pipeline:
            rt = YawRuntime(
                config=cfg,
                pipeline=pipeline,
                lm=active_lm,
                embed_fn=active_embed,
                file_lock=active_lock,
                owns_file_lock=owns_file_lock,
                ready_evt=evt,
                embed_uses_async=isinstance(active_embed, DspyBatchEmbedder),
                scout_queue=scout_queue,
                scout_predictor=scout_predictor,
            )
            _ensure_async_primitives(rt)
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
                await _shutdown_rt(rt, evt)
    finally:
        try:
            if isinstance(active_embed, DspyBatchEmbedder):
                await active_embed.aclose()
        finally:
            await _finalize_lifespan_state(rt_box, evt, active_lock, owns_file_lock=owns_file_lock)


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


async def _await_wiki_paths_synced(
    rt: YawRuntime,
    expected_rels: Collection[str],
    timeout: float,
    wait_evt: asyncio.Event | None = None,
    *,
    raise_on_failure: bool = False,
) -> bool:
    pending = set(expected_rels)
    if not pending or rt.config.wiki_root is None:
        return True
    db_path, corpus_root, wiki_root = _resolve_rt_paths(rt)
    assert wiki_root is not None
    w_root = wiki_root
    deadline, evt = time.monotonic() + timeout, wait_evt or asyncio.Event()
    if wait_evt is None:
        rt.reconcile_waiters.add(evt)
    try:
        while pending:
            evt.clear()

            def _check_batch(rels: tuple[str, ...], snap: RetrievalIndex) -> set[str]:
                conn = _get_ro_conn(rt, db_path)
                return {rel for rel in rels if _is_wiki_card_synced(conn, snap, rel, corpus_root, w_root)}

            synced_now = await asyncio.to_thread(_check_batch, tuple(pending), get_retrieval_index(rt))
            pending -= synced_now
            with rt.state_lock:
                rt.scout_written_rels -= synced_now
            if not pending:
                return True
            err: BaseException | None = rt.pipeline.error
            if err is None and (rt.stop_event.is_set() or rt.lifecycle in ("error", "stopping", "stopped")):
                err = YawRuntimeError("SHUTTING_DOWN", "Runtime stopped while waiting for wiki scout sync.")
            elif err is None and deadline - time.monotonic() <= 0.0:
                err = YawRuntimeError(
                    "NOT_READY",
                    f"Timed out waiting for wiki scout cards to sync after {timeout:.1f}s: {sorted(pending)}",
                )
            if err is not None:
                if raise_on_failure:
                    raise err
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
    if (queue := rt.scout_queue) is not None:
        scout_task = rt.scout_task
        if scout_task is not None and scout_task.done():
            _raise_if_scout_failed(rt, scout_task, require_nonempty=True)
        else:
            join_task = asyncio.create_task(queue.join())
            tasks: set[asyncio.Task[Any]] = {join_task} | ({scout_task} if scout_task is not None else set())
            try:
                done, _ = await asyncio.wait(
                    tasks, timeout=max(0.0, deadline - time.monotonic()), return_when=asyncio.FIRST_COMPLETED
                )
                if not done:
                    raise YawRuntimeError(
                        "NOT_READY", f"Timed out waiting for wiki scout queue after {validated_tmo:.1f}s."
                    )
                if scout_task is not None and (scout_task in done or scout_task.done()):
                    _raise_if_scout_failed(rt, scout_task)
            finally:
                if not join_task.done():
                    join_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await join_task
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
    if running is loop or threading.get_ident() == rt.async_loop_thread_id:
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
        try:
            yield
        finally:
            q_sem.release()
    finally:
        _release_query_slot(rt)


@contextlib.asynccontextmanager
async def _admit_runtime_read(
    rt: YawRuntime, op_name: str, *, _admitted: bool = False
) -> AsyncGenerator[tuple[RetrievalIndex, Path, Path, Path | None]]:
    _ensure_ready(rt)
    db_path, corpus_root, wiki_root = _resolve_rt_paths(rt)
    admit_cm = contextlib.nullcontext() if _admitted else _admit_query_async(rt, op_name)
    async with admit_cm:
        yield get_retrieval_index(rt), db_path, corpus_root, wiki_root


def _track_qa_task(rt: YawRuntime, task: asyncio.Task[Any] | None, *, active: bool) -> None:
    if task is not None:
        with rt.state_lock:
            (rt.active_qa_tasks.add if active else rt.active_qa_tasks.discard)(task)


@contextlib.asynccontextmanager
async def admit_qa_run(rt: YawRuntime) -> AsyncGenerator[None]:
    """Admit a QA episode under upfront query+LM semaphores and track the active asyncio Task."""
    _ensure_ready(rt)
    if rt.lm is None:
        raise YawRuntimeError("MODEL_ERROR", "QA requires a configured qa_model or explicit LM instance.")
    _, _, lm_sem = _ensure_async_primitives(rt)
    task = asyncio.current_task()
    _track_qa_task(rt, task, active=True)
    try:
        async with _admit_query_async(rt, "qa"), lm_sem:
            yield
    finally:
        _track_qa_task(rt, task, active=False)


def read_db_chunk_count(db_path: Path) -> int:
    """Return indexed chunk count from a read-only SQLite DB, or 0 if uninitialized."""
    if not db_path.is_file():
        return 0
    from yaw.retrieval import open_readonly_db

    with contextlib.closing(open_readonly_db(db_path)) as conn:
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks'").fetchone() is None:
            return 0
        row = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
        return int(row[0]) if row else 0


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
) -> tuple[tuple[HydratedPassage, ...], dict[int, str]]:
    import yaw.retrieval as yr
    import yaw.wiki as yw

    raw = yr.hydrate_ranked_passages(
        index, res.ranked, corpus_root, conn=conn, top_k=top_k, include_island=True, wiki_root=wiki_root
    )
    return yw.verify_wiki_passages_freshness(raw, corpus_root, wiki_root), yr.fetch_chunk_titles(
        conn, index, [c for c, _ in res.next_candidates]
    )


async def _arecall_core(
    rt: YawRuntime, query: str, *, top_k: int = 5, _admitted: bool = False
) -> tuple[RetrievalIndex, SearchResult | None, tuple[HydratedPassage, ...], dict[int, str], int]:
    import yaw.retrieval as yr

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

        def _prepare() -> tuple[SearchResult | SentenceRescorePlan, tuple[HydratedPassage, ...] | None, dict[int, str]]:
            conn = _get_ro_conn(rt, db_path)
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
                    embedding_task_mode=task_mode,
                )
                if isinstance(prepared, yr.SentenceRescorePlan):
                    return prepared, None, {}
                return prepared, *_hydrate_result_passages(conn, index, prepared, corpus_root, top_k, wiki_root)

        prepared, passages, next_titles = await asyncio.to_thread(_prepare)
        if isinstance(prepared, yr.SentenceRescorePlan):
            sent_vecs = await _aembed_texts(rt, embed_sem, list(prepared.formatted_sentences))

            def _finalize() -> tuple[SearchResult, tuple[HydratedPassage, ...], dict[int, str]]:
                res = yr.finalize_search_rescore(index, prepared, sent_vecs)
                conn = _get_ro_conn(rt, db_path)
                with yr.snapshot_tx(conn, require_fts=False):
                    return res, *_hydrate_result_passages(conn, index, res, corpus_root, top_k, wiki_root)

            res, hydrated, final_titles = await asyncio.to_thread(_finalize)
            return index, res, hydrated, final_titles, gen
        assert passages is not None
        return index, prepared, passages, next_titles, gen


async def arecall_payload(
    rt: YawRuntime, query: str, *, top_k: int = 5, allow_scout: bool = True, _admitted: bool = False
) -> dict[str, Any]:
    """Execute asynchronous zero-LLM recall, queue deduplicated scouting, and build the canonical slip."""
    import yaw.retrieval as yr
    import yaw.wiki as yw

    index, res, passages, next_titles, gen = await _arecall_core(rt, query, top_k=top_k, _admitted=_admitted)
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
                    with contextlib.suppress(asyncio.QueueFull):
                        rt.scout_queue.put_nowait(
                            (stripped_q, passages, res.next_candidates if res is not None else (), gen)
                        )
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
    rank_fn: Callable[[RetrievalIndex, sqlite3.Connection, Path, Path | None, int], list[tuple[int, float]]],
    chunk_id: int | None = None,
    _admitted: bool = False,
) -> dict[str, Any]:
    import yaw.retrieval as yr
    import yaw.wiki as yw

    k = require_strict_int(top_k, f"{op_name}(): top_k", min_value=1, max_value=MAX_RECALL_TOP_K)
    async with _admit_runtime_read(rt, op_name, _admitted=_admitted) as (index, db_path, corpus_root, wiki_root):
        if chunk_id is not None and index.pos_of(chunk_id) is None:
            raise YawRuntimeError("INVALID_INPUT", f"Unknown chunk_id={chunk_id}.")
        if index.size <= min_size:
            return yr.build_recall_payload(())

        def _hydrate() -> tuple[HydratedPassage, ...]:
            conn = _get_ro_conn(rt, db_path)
            with yr.snapshot_tx(conn, require_fts=True):
                raw = yr.hydrate_ranked_passages(
                    index,
                    rank_fn(index, conn, corpus_root, wiki_root, k),
                    corpus_root,
                    conn=conn,
                    top_k=k,
                    include_island=True,
                    wiki_root=wiki_root,
                )
            return yw.verify_wiki_passages_freshness(raw, corpus_root, wiki_root)

        return yr.build_recall_payload(await asyncio.to_thread(_hydrate))


async def alexical_grep_payload(rt: YawRuntime, query: str, top_k: int = 10, _admitted: bool = False) -> dict[str, Any]:
    """Run zero-embedder FTS5 lexical grep asynchronously and return the canonical sparse slip payload."""
    import yaw.retrieval as yr

    q = _validate_text_input(query, "Query")
    return await _run_sparse_payload(
        rt,
        "lexical_grep",
        top_k,
        min_size=0,
        rank_fn=lambda idx, c, _cr, _wr, k: yr.lexical_search(idx, q, c, top_k=yr.recall_pool_k(k)),
        _admitted=_admitted,
    )


async def aexpand_neighbors_payload(
    rt: YawRuntime, chunk_id: int, *, top_k: int = 6, _admitted: bool = False
) -> dict[str, Any]:
    """Expand citation, lexical, semantic, and AST-island neighbors for `chunk_id` asynchronously."""
    import yaw.retrieval as yr

    cid = require_strict_int(chunk_id, "chunk_id", min_value=1)
    return await _run_sparse_payload(
        rt,
        "expand_neighbors",
        top_k,
        min_size=1,
        chunk_id=cid,
        rank_fn=lambda idx, c, cr, wr, k: yr.expand_citation_neighbors(
            idx, cid, corpus_root=cr, wiki_root=wr, conn=c, top_k=yr.recall_pool_k(k)
        ),
        _admitted=_admitted,
    )


async def aread_chunk_payload(rt: YawRuntime, chunk_id: int, *, _admitted: bool = False) -> dict[str, Any]:
    """Hydrate the exact verified disk span for `chunk_id` and return the canonical sparse slip payload."""
    from yaw.retrieval import build_recall_payload, hydrate_chunk_ids
    from yaw.wiki import verify_wiki_passages_freshness

    cid = require_strict_int(chunk_id, "chunk_id", min_value=1)
    async with _admit_runtime_read(rt, "read_chunk", _admitted=_admitted) as (index, db_path, corpus_root, wiki_root):
        if index.pos_of(cid) is None:
            raise YawRuntimeError("INVALID_INPUT", f"Unknown chunk_id={cid}.")

        def _load() -> tuple[HydratedPassage, ...]:
            raw = hydrate_chunk_ids(
                index, [(cid, 1.0)], corpus_root, conn=_get_ro_conn(rt, db_path), wiki_root=wiki_root
            )
            return verify_wiki_passages_freshness(raw, corpus_root, wiki_root)

        return build_recall_payload(await asyncio.to_thread(_load))


def _is_wiki_card_synced(
    conn: sqlite3.Connection | Path,
    index: RetrievalIndex,
    expected_rel: str,
    corpus_root: Path,
    wiki_root: Path,
) -> bool:
    if expected_rel not in index.distinct_paths:
        return False
    import sqlite3

    from yaw.retrieval import open_readonly_db, snapshot_tx, verify_source_fingerprint

    positions = (index.path_idx == index.distinct_paths.index(expected_rel)).nonzero()[0]
    if positions.size == 0:
        return False
    expected_cids = [int(index.chunk_ids[p]) for p in positions]
    ctx = (
        contextlib.nullcontext(conn)
        if isinstance(conn, sqlite3.Connection)
        else contextlib.closing(open_readonly_db(conn))
    )
    with ctx as db_conn, snapshot_tx(db_conn, require_fts=False):
        rows = db_conn.execute(
            "SELECT chunk_id, start_line, end_line, source_hash FROM chunks WHERE rel_path = ? ORDER BY chunk_id ASC",
            (expected_rel,),
        ).fetchall()
    if [int(r[0]) for r in rows] != expected_cids:
        return False
    for _, sl, el, sh in rows:
        if not verify_source_fingerprint(
            corpus_root, expected_rel, int(sl), int(el), str(sh or ""), wiki_root=wiki_root
        )[0]:
            return False
    return True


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
    from yaw.pipeline import aupdate_pipeline_once
    from yaw.retrieval import hydrate_chunk_ids
    from yaw.wiki import WikiCardSource, validate_wiki_slug, verify_wiki_passages_freshness, write_wiki_card

    try:
        clean_slug = validate_wiki_slug(slug)
    except ValueError as exc:
        raise YawRuntimeError("INVALID_INPUT", str(exc)) from exc
    if not (clean_title := normalize_ast_heading(_validate_text_input(title, "Wiki title"))):
        raise YawRuntimeError("INVALID_INPUT", "write_wiki_and_sync(): Wiki title must not be empty.")
    clean_body, clean_kind = _validate_text_input(body, "Wiki body"), _validate_text_input(kind, "Wiki kind")
    if not isinstance(wait_for_sync, bool):
        raise YawRuntimeError("INVALID_INPUT", "write_wiki_and_sync(): wait_for_sync must be a bool.")
    _validate_optional_timeout(sync_timeout, "write_wiki_and_sync(): sync_timeout", allow_none=False)
    if isinstance(source_chunk_ids, (str, bytes)) or not isinstance(source_chunk_ids, Sequence):
        raise YawRuntimeError(
            "INVALID_INPUT", "write_wiki_and_sync(): source_chunk_ids must be a sequence of positive integers."
        )
    validated_ids = [require_strict_int(c, "source_chunk_ids element", min_value=1) for c in source_chunk_ids]
    _ensure_ready(rt)
    if rt.config.wiki_root is None:
        raise YawRuntimeError("INVALID_INPUT", "write_wiki_and_sync(): YawConfig.wiki_root must be configured.")
    db_path, corpus_root, wiki_root = _resolve_rt_paths(rt)
    assert wiki_root is not None
    idx = get_retrieval_index(rt)

    def _resolve_sources() -> tuple[WikiCardSource, ...]:
        if not validated_ids:
            return ()
        ranked: list[tuple[int, float]] = []
        for cid in dict.fromkeys(validated_ids):
            if idx.pos_of(cid) is None:
                raise YawRuntimeError("INVALID_INPUT", f"Unknown source chunk_id={cid}.")
            ranked.append((cid, 1.0))
        raw = hydrate_chunk_ids(
            idx, ranked, corpus_root, conn=_get_ro_conn(rt, db_path), strict=True, wiki_root=wiki_root
        )
        out: list[WikiCardSource] = []
        for hp in verify_wiki_passages_freshness(raw, corpus_root, wiki_root):
            if hp.stale_on_disk:
                raise YawRuntimeError(
                    "CONSISTENCY_ERROR", f"Source chunk_id={hp.pointer.chunk_id} failed disk fingerprint verification."
                )
            p = hp.pointer
            out.append(
                WikiCardSource(
                    rel_path=p.rel_posix_path, start_line=p.start_line, end_line=p.end_line, source_hash=p.source_hash
                )
            )
        return tuple(out)

    sources = await asyncio.to_thread(_resolve_sources)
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
                lambda: _is_wiki_card_synced(
                    _get_ro_conn(rt, db_path), get_retrieval_index(rt), expected_rel, corpus_root, wiki_root
                )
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
    from yaw.wiki import list_wiki_cards

    return list_wiki_cards(wiki_root)


def read_wiki_entry(rt: YawRuntime, slug: str) -> str:
    """Read LF-normalized Markdown content for a validated wiki card slug under `wiki_root`."""
    from yaw.wiki import read_wiki_card, validate_wiki_slug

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
    redacted_err = redact_secrets(raw_err, rt.config.api_key) if raw_err is not None and raw_err != "" else None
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
