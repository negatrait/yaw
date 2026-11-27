"""Async YawRuntime lifecycle, readiness barrier, and graceful shutdown/drain."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING

import yaw.wiki as yw
from yaw.core import EmbedFn, YawConfig, YawRuntimeError, configure_logging

from .scout import run_scout_worker
from .state import (
    ScoutQueueItem,
    YawRuntime,
    acquire_file_lock,
    close_ro_conn,
    ensure_async_primitives,
    get_status,
    mark_ready,
    notify_reconcile_waiters,
    record_runtime_error,
    reload_retrieval_index,
    resolve_scout_path,
    sync_pipeline_error,
    validate_optional_timeout,
)

if TYPE_CHECKING:
    import dspy
    import filelock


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

    validate_optional_timeout(ready_timeout, "ready_timeout")
    owns_file_lock = file_lock is None
    active_lock = file_lock if file_lock is not None else acquire_file_lock(cfg)
    evt = ready_evt if ready_evt is not None else asyncio.Event()
    rt_box: dict[str, YawRuntime] = {}
    active_embed: EmbedFn | None = None

    def _on_error(exc: Exception) -> None:
        active_rt = rt_box.get("rt")
        if active_rt is not None and not active_rt.stop_event.is_set():
            record_runtime_error(active_rt, exc)
            get_status(active_rt)
        evt.set()
        notify_reconcile_waiters(active_rt)

    async def _on_reconciled(changed: bool, is_initial: bool) -> None:
        if (active_rt := rt_box.get("rt")) is None or active_rt.stop_event.is_set():
            return
        if changed or is_initial:
            await asyncio.to_thread(reload_retrieval_index, active_rt)
        if is_initial:
            mark_ready(active_rt)
        await asyncio.to_thread(get_status, active_rt)
        evt.set()
        notify_reconcile_waiters(active_rt)

    try:
        if cfg.log_path is not None:
            configure_logging(cfg.log_path)
        active_embed = embed_fn or DspyBatchEmbedder(cfg)
        if lm is not None:
            active_lm: dspy.LM | None = lm
        elif cfg.qa_model.strip():
            active_lm = yw.create_lm(cfg)
        else:
            active_lm = None
        scout_queue: asyncio.Queue[ScoutQueueItem] | None = None
        scout_predictor: dspy.Predict | None = None
        if live and cfg.wiki_root is not None and active_lm is not None and enable_scout is not False:
            scout_queue = asyncio.Queue(maxsize=16)
            scout_predictor = yw.build_scout_predictor(artifact_path=resolve_scout_path(cfg))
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
            ensure_async_primitives(rt)
            rt_box["rt"] = rt
            if not live and rt.lifecycle == "starting":
                await asyncio.to_thread(reload_retrieval_index, rt)
                mark_ready(rt)
            await asyncio.to_thread(get_status, rt)
            if not live:
                evt.set()
                notify_reconcile_waiters(rt)
            elif wait_for_ready and not await wait_ready_async(rt, timeout=ready_timeout):
                raise YawRuntimeError("NOT_READY", "Timed out waiting for initial indexing readiness.")
            rt.scout_task = (
                asyncio.create_task(run_scout_worker(rt, scout_queue, active_lm, on_error=_on_error))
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
    validate_optional_timeout(timeout, "timeout")
    if (evt := rt.ready_evt or rt.pipeline.ready_event) is not None:
        try:
            await (evt.wait() if timeout is None else asyncio.wait_for(evt.wait(), timeout=timeout))
        except TimeoutError:
            return False
    lc, _ = sync_pipeline_error(rt)
    if rt.pipeline.error is not None:
        raise rt.pipeline.error
    return lc == "ready" and not rt.stop_event.is_set()
