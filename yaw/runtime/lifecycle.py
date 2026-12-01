"""Async YawRuntime lifecycle, readiness barrier, and graceful shutdown/drain."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncGenerator, Callable
from typing import TYPE_CHECKING, Any

import yaw.wiki as yw
from yaw.core import EmbedFn, YawConfig, YawRuntimeError, configure_logging
from yaw.runtime.scout import reload_scout_predictor, run_scout_worker
from yaw.runtime.state import (
    ScoutQueueItem,
    YawRuntime,
    acquire_file_lock,
    close_ro_conn,
    ensure_async_primitives,
    notify_reconcile_waiters,
    reload_retrieval_index,
    resolve_scout_path,
    validate_optional_timeout,
)
from yaw.runtime.status import (
    get_status,
    mark_ready,
    persist_status_off_loop,
    record_runtime_error,
    sync_pipeline_error,
)
from yaw.runtime.tools import make_runtime_tools

if TYPE_CHECKING:
    import dspy
    import filelock


async def _drain_qa_tasks(rt: YawRuntime, *, timeout: float = 5.0) -> None:
    current = asyncio.current_task()
    with rt.state_lock:
        tasks = [t for t in (*rt.active_qa_tasks, *rt.status_tasks) if not t.done() and t is not current]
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
    notify_reconcile_waiters(rt)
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
        close_ro_conn(active_rt)
        with active_rt.state_lock:
            active_rt.lifecycle = "stopped"
            active_rt.active_op = None
        await asyncio.to_thread(get_status, active_rt)
        notify_reconcile_waiters(active_rt)
    evt.set()
    if owns_file_lock and active_lock.is_locked:
        active_lock.release()


def _resolve_initial_lm_and_scout(
    cfg: YawConfig, lm: dspy.LM | None, *, live: bool, enable_scout: bool | None
) -> tuple[dspy.LM | None, asyncio.Queue[ScoutQueueItem] | None, dspy.ReAct | None]:
    active_lm: dspy.LM | None = lm if lm is not None else (yw.create_lm(cfg) if cfg.qa_model.strip() else None)
    if not (live and cfg.wiki_root is not None and active_lm is not None and enable_scout is not False):
        return active_lm, None, None
    return active_lm, asyncio.Queue(maxsize=max(64, cfg.queue_maxsize * 4)), None


def _sync_index_and_status_sync(rt: YawRuntime, *, reload_index: bool, set_ready: bool) -> None:
    if reload_index:
        reload_retrieval_index(rt)
    if set_ready:
        mark_ready(rt)
    get_status(rt)


def _make_lifespan_callbacks(
    rt_box: dict[str, YawRuntime], evt: asyncio.Event
) -> tuple[Callable[[Exception], None], Callable[[bool, bool], Any]]:
    def _on_error(exc: Exception) -> None:
        active_rt = rt_box.get("rt")
        if active_rt is not None and not active_rt.stop_event.is_set():
            record_runtime_error(active_rt, exc)
            persist_status_off_loop(active_rt)
        evt.set()
        notify_reconcile_waiters(active_rt)

    async def _on_reconciled(changed: bool, is_initial: bool) -> None:
        if (active_rt := rt_box.get("rt")) is None or active_rt.stop_event.is_set():
            return
        await asyncio.to_thread(
            _sync_index_and_status_sync, active_rt, reload_index=changed or is_initial, set_ready=is_initial
        )
        evt.set()
        notify_reconcile_waiters(active_rt)

    return _on_error, _on_reconciled


async def _init_lifespan_runtime(
    cfg: YawConfig,
    pipeline: Any,
    *,
    active_lm: dspy.LM | None,
    active_embed: EmbedFn,
    active_lock: filelock.FileLock,
    owns_file_lock: bool,
    evt: asyncio.Event,
    scout_queue: asyncio.Queue[ScoutQueueItem] | None,
    scout_predictor: dspy.ReAct | None,
    rt_box: dict[str, YawRuntime],
    on_error: Callable[[Exception], None],
    live: bool,
    wait_for_ready: bool,
    ready_timeout: float | None,
) -> YawRuntime:
    from yaw.pipeline import OpenAIBatchEmbedder

    rt = YawRuntime(
        config=cfg,
        pipeline=pipeline,
        lm=active_lm,
        embed_fn=active_embed,
        file_lock=active_lock,
        owns_file_lock=owns_file_lock,
        ready_evt=evt,
        embed_uses_async=isinstance(active_embed, OpenAIBatchEmbedder),
        scout_queue=scout_queue,
        scout_predictor=scout_predictor,
        scout_tool_factory=make_runtime_tools,
    )
    ensure_async_primitives(rt)
    rt_box["rt"] = rt
    if scout_queue is not None and resolve_scout_path(cfg) is not None:
        reload_scout_predictor(rt)
    needs_init = not live and rt.lifecycle == "starting"
    await asyncio.to_thread(_sync_index_and_status_sync, rt, reload_index=needs_init, set_ready=needs_init)
    if not live:
        evt.set()
        notify_reconcile_waiters(rt)
    elif wait_for_ready and not await wait_ready_async(rt, timeout=ready_timeout):
        raise YawRuntimeError("NOT_READY", "Timed out waiting for initial indexing readiness.")
    rt.scout_task = (
        asyncio.create_task(run_scout_worker(rt, scout_queue, active_lm, on_error=on_error))
        if scout_queue is not None and active_lm is not None
        else None
    )
    return rt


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
    from yaw.pipeline import OpenAIBatchEmbedder, open_pipeline_lifespan

    validate_optional_timeout(ready_timeout, "ready_timeout")
    owns_file_lock = file_lock is None
    active_lock = file_lock if file_lock is not None else acquire_file_lock(cfg)
    evt = ready_evt if ready_evt is not None else asyncio.Event()
    rt_box: dict[str, YawRuntime] = {}
    active_embed: EmbedFn | None = None
    on_error, on_reconciled = _make_lifespan_callbacks(rt_box, evt)
    try:
        if cfg.log_path is not None:
            configure_logging(cfg.log_path)
        active_embed = embed_fn or OpenAIBatchEmbedder(cfg)
        active_lm, scout_queue, scout_predictor = _resolve_initial_lm_and_scout(
            cfg, lm, live=live, enable_scout=enable_scout
        )
        async with open_pipeline_lifespan(
            cfg, embed_fn=active_embed, live=live, on_reconciled=on_reconciled, on_error=on_error
        ) as pipeline:
            rt = await _init_lifespan_runtime(
                cfg,
                pipeline,
                active_lm=active_lm,
                active_embed=active_embed,
                active_lock=active_lock,
                owns_file_lock=owns_file_lock,
                evt=evt,
                scout_queue=scout_queue,
                scout_predictor=scout_predictor,
                rt_box=rt_box,
                on_error=on_error,
                live=live,
                wait_for_ready=wait_for_ready,
                ready_timeout=ready_timeout,
            )
            try:
                yield rt
            finally:
                await _shutdown_rt(rt, evt)
    finally:
        try:
            if isinstance(active_embed, OpenAIBatchEmbedder):
                await active_embed.aclose()
        finally:
            await _finalize_lifespan_state(rt_box, evt, active_lock, owns_file_lock=owns_file_lock)


async def wait_ready_async(rt: YawRuntime, timeout: float | None = 30.0) -> bool:
    """Await initial indexing readiness on the running asyncio loop."""
    validate_optional_timeout(timeout, "timeout")
    if (evt := rt.ready_evt or rt.pipeline.ready_event) is not None:
        try:
            await (evt.wait() if timeout is None else asyncio.wait_for(evt.wait(), timeout=timeout))
        except TimeoutError:
            return False
    lc, _ = sync_pipeline_error(rt)
    if rt.pipeline.error is not None:
        with rt.state_lock:
            pending = [t for t in rt.status_tasks if not t.done()]
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        raise rt.pipeline.error
    return lc == "ready" and not rt.stop_event.is_set()
