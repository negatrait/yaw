"""Shared-loop CocoIndex live watch/reconcile lifecycle and clean shutdown."""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from typing import TYPE_CHECKING, Any

import cocoindex as coco

from yaw.core import YawConfig, YawRuntimeError, get_logger
from yaw.pipeline.session import (
    PipelineSession,
    build_coco_env_and_app,
    init_session,
    make_component_error_handler,
    notify_session_error,
    reconcile_session,
    to_thread_joined,
)
from yaw.pipeline.targets import SinkMutationTracker
from yaw.retrieval import is_source_drift_error

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


async def _reconcile_snapshot_step(
    session: PipelineSession,
    tracker: SinkMutationTracker,
    last_reconciled_seq: int,
    *,
    is_initial: bool,
    stop_requested: list[bool],
    on_reconciled: Callable[[bool, bool], Awaitable[None]] | None,
) -> tuple[int, bool]:
    while (is_initial or tracker.seq != last_reconciled_seq) and not stop_requested[0]:
        seq_snapshot = tracker.seq
        try:
            changed = await to_thread_joined(reconcile_session, session)
        except YawRuntimeError as exc:
            if not is_source_drift_error(exc):
                raise
            get_logger("yaw.pipeline").warning(
                "Deferring live index reconcile after concurrent disk edit (%s); awaiting next CocoIndex snapshot.",
                exc.detail,
            )
            if tracker.seq != seq_snapshot:
                continue
            return last_reconciled_seq, False
        last_reconciled_seq = seq_snapshot
        if on_reconciled is not None:
            await on_reconciled(changed, is_initial)
        if session.ready_event is not None:
            session.ready_event.set()
        is_initial = False
    return last_reconciled_seq, True


async def _consume_watch_snapshots(
    session: PipelineSession,
    snaps: AsyncIterator[Any],
    tracker: SinkMutationTracker,
    inflight_reconcile: list[asyncio.Task[tuple[int, bool]] | None],
    stop_requested: list[bool],
    on_reconciled: Callable[[bool, bool], Awaitable[None]] | None,
) -> int:
    initial_ready_done = False
    last_reconciled_seq = 0
    had_errors = 0
    async for snap in snaps:
        if stop_requested[0] or session.error is not None:
            break
        if snap.stats.total.num_errors:
            had_errors = int(snap.stats.total.num_errors)
            if snap.status.name == "READY":
                break
            continue
        if snap.status.name == "READY" and snap.stats.total.num_in_progress == 0:
            is_initial = not initial_ready_done
            if is_initial or tracker.seq != last_reconciled_seq:
                task = asyncio.create_task(
                    _reconcile_snapshot_step(
                        session,
                        tracker,
                        last_reconciled_seq,
                        is_initial=is_initial,
                        stop_requested=stop_requested,
                        on_reconciled=on_reconciled,
                    )
                )
                inflight_reconcile[0] = task
                try:
                    last_reconciled_seq, reconciled_ok = await asyncio.shield(task)
                    inflight_reconcile[0] = None
                except BaseException as exc:
                    if not isinstance(exc, asyncio.CancelledError) and task.done():
                        inflight_reconcile[0] = None
                    raise
                if reconciled_ok:
                    initial_ready_done = True
    return had_errors


def _rethrow_if_fatal(res: object, cur: asyncio.Task[Any] | None = None) -> None:
    if isinstance(res, (KeyboardInterrupt, SystemExit)) or (
        isinstance(res, asyncio.CancelledError) and cur is not None and cur.cancelling() > 0
    ):
        raise res


async def _watch_pipeline(
    session: PipelineSession,
    handle: coco.UpdateHandle[Any],
    tracker: SinkMutationTracker,
    *,
    inflight_reconcile: list[asyncio.Task[tuple[int, bool]] | None],
    stop_requested: list[bool],
    on_reconciled: Callable[[bool, bool], Awaitable[None]] | None,
    on_error: Callable[[Exception], None] | None,
) -> None:
    snaps_box: list[AsyncIterator[Any]] = []
    cur = asyncio.current_task()

    async def _run_watch() -> int:
        snaps = handle.watch()
        snaps_box.append(snaps)
        return await _consume_watch_snapshots(
            session, snaps, tracker, inflight_reconcile, stop_requested, on_reconciled
        )

    try:
        (watch_res,) = await asyncio.gather(_run_watch(), return_exceptions=True)
        _rethrow_if_fatal(watch_res, cur)
        if isinstance(watch_res, BaseException):
            notify_session_error(session, watch_res)
        elif watch_res and session.error is None:
            session.error = YawRuntimeError(
                "CONSISTENCY_ERROR",
                f"CocoIndex live update reported {int(watch_res)} component error(s).",
            )
    finally:
        try:
            notify_session_error(session, on_error=on_error)
        finally:
            if snaps_box and isinstance(snaps_box[0], AsyncGenerator):
                await snaps_box[0].aclose()


async def _stop_live_handle(
    session: PipelineSession,
    handle: coco.UpdateHandle[Any],
    watch_task: asyncio.Task[None],
    loop: asyncio.AbstractEventLoop,
    on_error: Callable[[Exception], None] | None,
    *,
    inflight_reconcile: list[asyncio.Task[tuple[int, bool]] | None],
    stop_requested: list[bool],
) -> None:
    stop_requested[0] = True
    watch_task.cancel()
    pending_tasks: list[asyncio.Task[Any]] = [watch_task]
    if (pending_reconcile := inflight_reconcile[0]) is not None:
        inflight_reconcile[0] = None
        pending_tasks.append(pending_reconcile)
    cur = asyncio.current_task()
    for res in await asyncio.gather(*pending_tasks, return_exceptions=True):
        _rethrow_if_fatal(res, cur)
        if isinstance(res, BaseException) and not isinstance(res, asyncio.CancelledError):
            notify_session_error(session, res, on_error=on_error)
    live_tasks = [
        t
        for t in asyncio.all_tasks(loop)
        if t is not cur and not t.done() and getattr(t.get_coro(), "__qualname__", None) == "_process_live_wrapper"
    ]
    for task in live_tasks:
        task.cancel()
    if live_tasks:
        await asyncio.gather(*live_tasks, return_exceptions=True)
    (shutdown_res,) = await asyncio.gather(asyncio.wait_for(handle.result(), timeout=2.0), return_exceptions=True)
    _rethrow_if_fatal(shutdown_res, cur)
    if isinstance(shutdown_res, BaseException) and not isinstance(shutdown_res, (TimeoutError, asyncio.CancelledError)):
        notify_session_error(session, shutdown_res, on_error=on_error)


@contextlib.asynccontextmanager
async def open_pipeline_lifespan(
    cfg: YawConfig,
    *,
    embed_fn: Callable[[list[str]], NDArray[np.float32]] | None = None,
    live: bool = True,
    app_name: str | None = None,
    on_reconciled: Callable[[bool, bool], Awaitable[None]] | None = None,
    on_error: Callable[[Exception], None] | None = None,
) -> AsyncGenerator[PipelineSession]:
    """Run declarative CocoIndex lifecycle directly on the caller's asyncio event loop."""
    loop = asyncio.get_running_loop()
    ready_event = asyncio.Event()
    session = init_session(cfg, embed_fn=embed_fn, live=live, app_name=app_name, ready_event=ready_event)
    err_lock = threading.Lock()
    holder: dict[str, Any] = {"session": session, "error": None}
    error_notified = False

    def _notify_once(exc: Exception) -> None:
        nonlocal error_notified
        if error_notified:
            return
        error_notified = True
        if on_error is not None:
            on_error(exc)

    on_err = make_component_error_handler(holder, err_lock, loop, ready_event, _notify_once)
    env: coco.Environment | None = None
    try:
        env, app, tracker = build_coco_env_and_app(
            state_dir=session.state_dir,
            corpus_root=session.corpus_root,
            wiki_root=session.wiki_root,
            raw_root=session.raw_root,
            conn_mgr=session.conn_mgr,
            embedder=session.embedder,
            cfg=cfg,
            resolved_app=session.resolved_app,
            live=live,
            loop=loop,
            on_component_error=on_err,
        )
        session.env = env
        session.app = app
        session.sink_tracker = tracker
        if live:
            handle = app.update(live=True)
            inflight_reconcile: list[asyncio.Task[tuple[int, bool]] | None] = [None]
            stop_requested = [False]
            watch_task = asyncio.create_task(
                _watch_pipeline(
                    session,
                    handle,
                    tracker,
                    inflight_reconcile=inflight_reconcile,
                    stop_requested=stop_requested,
                    on_reconciled=on_reconciled,
                    on_error=_notify_once,
                )
            )
            try:
                yield session
            finally:
                await _stop_live_handle(
                    session,
                    handle,
                    watch_task,
                    loop,
                    _notify_once,
                    inflight_reconcile=inflight_reconcile,
                    stop_requested=stop_requested,
                )
        else:
            await app.update(live=False).result()
            changed = await to_thread_joined(reconcile_session, session)
            if on_reconciled is not None:
                await on_reconciled(changed, True)
            ready_event.set()
            yield session
    finally:
        try:
            try:
                await session.embedder.aclose()
            finally:
                if env is not None:
                    env.close()
        finally:
            session.conn_mgr.close()
