"""Pipeline session handle, catch-up execution, and fail-fast worker error mapping."""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cocoindex as coco
from cocoindex.connectorkits.fingerprint import fingerprint_str
from cocoindex.connectors import sqlite
from dspy.utils.exceptions import DSPyError

from yaw.core import YawConfig, YawRuntimeError, resolve_coco_state_root, write_text_atomic
from yaw.pipeline.embedder import EMBEDDER, OpenAIBatchEmbedder, PipelineEmbedder
from yaw.pipeline.flow import CORPUS_ROOT, RAW_ROOT, SQLITE_DB, WIKI_ROOT, indexing_main
from yaw.pipeline.targets import (
    CHUNK_INDEX_MODE,
    SINK_TRACKER,
    SinkMutationTracker,
    drop_chunk_index_tables,
    has_any_chunk_index_tables,
    open_managed_db,
    reconcile_index_tables,
)

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

WORKER_ERROR_TYPES: tuple[type[Exception], ...] = (
    YawRuntimeError,
    sqlite3.Error,
    OSError,
    RuntimeError,
    ValueError,
    TypeError,
    LookupError,
    ArithmeticError,
    AttributeError,
    TimeoutError,
    DSPyError,
)


def _normalize_worker_error(exc: BaseException) -> Exception:
    if isinstance(exc, WORKER_ERROR_TYPES):
        return exc
    detail = (
        f"{type(exc).__name__}: {exc} ({'; '.join(f'{type(sub).__name__}: {sub}' for sub in exc.exceptions)})"
        if isinstance(exc, BaseExceptionGroup)
        else f"{type(exc).__name__}: {exc}"
    )
    err = RuntimeError(detail)
    err.__cause__ = exc
    return err


@dataclass(slots=True)
class PipelineSession:
    """Handle bundle owning CocoIndex environment/app handles, embedder, and SQLite connection."""

    db_path: Path
    state_dir: Path
    corpus_root: Path
    embedding_model: str
    task_mode: str
    cfg: YawConfig
    resolved_app: str
    embedder: PipelineEmbedder
    conn_mgr: sqlite.ManagedConnection
    live: bool
    wiki_root: Path | None = None
    raw_root: Path | None = None
    env: coco.Environment | None = None
    app: coco.App[Any, Any] | None = None
    sink_tracker: SinkMutationTracker | None = None
    ready_event: asyncio.Event | None = None
    error: Exception | None = None


def _build_embedder_memo_key(
    cfg: YawConfig,
    active_embed: Callable[[list[str]], NDArray[np.float32]],
) -> object:
    base_memo: tuple[object, ...] = (cfg.provider, cfg.embedding_model, cfg.base_url, cfg.embedding_task_mode)
    if isinstance(active_embed, OpenAIBatchEmbedder):
        return (*base_memo, "dspy")
    custom_id = (
        getattr(active_embed, "__module__", ""),
        getattr(active_embed, "__qualname__", type(active_embed).__qualname__),
    )
    return (*base_memo, "custom", custom_id)


def notify_session_error(
    session: PipelineSession | None,
    exc: BaseException | None = None,
    *,
    loop: asyncio.AbstractEventLoop | None = None,
    ready_event: asyncio.Event | None = None,
    on_error: Callable[[Exception], None] | None = None,
) -> None:
    """Normalize and record `exc` onto `session`, notifying callback and ready_event on `loop`."""
    if exc is not None:
        norm = _normalize_worker_error(exc)
        if session is not None and session.error is None:
            session.error = norm
    else:
        norm = session.error if session is not None else None
    if norm is None:
        return
    target_evt = ready_event if ready_event is not None else (session.ready_event if session is not None else None)

    def _notify() -> None:
        if on_error is not None:
            on_error(norm)
        if target_evt is not None:
            target_evt.set()

    if loop is None:
        _notify()
        return
    try:
        running = asyncio.get_running_loop()
    except RuntimeError:
        running = None
    if running is loop:
        _notify()
    elif not loop.is_closed() and loop.is_running():
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(_notify)


def make_component_error_handler(
    holder: dict[str, Any],
    err_lock: threading.Lock,
    loop: asyncio.AbstractEventLoop,
    ready_event: asyncio.Event | None = None,
    on_error: Callable[[Exception], None] | None = None,
) -> Callable[[BaseException, coco.ExceptionContext], None]:
    """Build a CocoIndex Environment exception_handler capturing worker errors onto session."""

    def _on_component_error(exc: BaseException, _ctx: coco.ExceptionContext) -> None:
        if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt, SystemExit)):
            raise exc
        norm = _normalize_worker_error(exc)
        with err_lock:
            session = holder.get("session")
            if session is not None and session.error is None:
                session.error = norm
            elif holder.get("error") is None:
                holder["error"] = norm
        notify_session_error(None, norm, loop=loop, ready_event=ready_event, on_error=on_error)
        raise exc

    return _on_component_error


def build_coco_env_and_app(
    *,
    state_dir: Path,
    corpus_root: Path,
    wiki_root: Path | None,
    raw_root: Path | None,
    conn_mgr: sqlite.ManagedConnection,
    embedder: PipelineEmbedder,
    cfg: YawConfig,
    resolved_app: str,
    live: bool,
    loop: asyncio.AbstractEventLoop,
    on_component_error: Callable[[BaseException, coco.ExceptionContext], None],
) -> tuple[coco.Environment, coco.App[Any, Any], SinkMutationTracker]:
    """Construct the CocoIndex ContextProvider, Environment, App, and SinkMutationTracker."""
    tracker = SinkMutationTracker()
    ctx = coco.ContextProvider()
    ctx.provide(CORPUS_ROOT, corpus_root)
    if wiki_root is not None:
        ctx.provide(WIKI_ROOT, wiki_root)
    if raw_root is not None:
        ctx.provide(RAW_ROOT, raw_root)
    ctx.provide(SQLITE_DB, conn_mgr)
    ctx.provide(EMBEDDER, embedder)
    ctx.provide(SINK_TRACKER, tracker)
    env = coco.Environment(
        settings=coco.Settings(db_path=state_dir),
        context_provider=ctx,
        event_loop=loop,
        exception_handler=on_component_error,
    )
    success = False
    try:
        app = coco.App(
            coco.AppConfig(name=resolved_app, environment=env),
            indexing_main,
            tuple(cfg.included_patterns),
            tuple(cfg.excluded_patterns),
            cfg.chunk_size,
            cfg.chunk_overlap,
            cfg.min_chunk_size,
            cfg.embedding_task_mode,
            live,
            wiki_root is not None,
            raw_root is not None,
            tuple(cfg.corpus_subpaths),
        )
        success = True
        return env, app, tracker
    finally:
        if not success:
            env.close()


async def to_thread_joined[T](fn: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
    """Offload `fn` to a worker thread and join the thread on cancellation before re-raising."""
    task = asyncio.create_task(asyncio.to_thread(fn, *args, **kwargs))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.gather(task, return_exceptions=True)
        raise


def reconcile_session(session: PipelineSession) -> bool:
    """Reconcile FTS5/RaBitQ/CitationGraph tables for `session`."""
    return reconcile_index_tables(
        session.conn_mgr,
        embedding_model=session.embedding_model,
        task_mode=session.task_mode,
        corpus_root=session.corpus_root,
        wiki_root=session.wiki_root,
        raw_root=session.raw_root,
    )


def _ensure_chunk_index_schema(state_dir: Path, conn_mgr: sqlite.ManagedConnection) -> None:
    stamp_path = state_dir / ".chunk_index_schema"
    stamped = stamp_path.read_text(encoding="utf-8").strip() if stamp_path.is_file() else None
    if stamped == CHUNK_INDEX_MODE:
        return
    mdb_dir = state_dir / "mdb"
    if mdb_dir.exists() or has_any_chunk_index_tables(conn_mgr):
        drop_chunk_index_tables(conn_mgr)
        if mdb_dir.exists():
            shutil.rmtree(mdb_dir)
    write_text_atomic(stamp_path, CHUNK_INDEX_MODE)


def init_session(
    cfg: YawConfig,
    *,
    embed_fn: Callable[[list[str]], NDArray[np.float32]] | None,
    live: bool,
    app_name: str | None,
    ready_event: asyncio.Event | None = None,
) -> PipelineSession:
    """Initialize directory state, embedder adapter, and SQLite ManagedConnection for a session."""
    assert cfg.db_path is not None and cfg.state_dir is not None and cfg.corpus_root is not None
    db_path = Path(cfg.db_path).resolve()
    corpus_root = Path(cfg.corpus_root).resolve()
    if cfg.corpus_subpaths:
        if not corpus_root.is_dir():
            raise YawRuntimeError(
                "CONSISTENCY_ERROR", f"corpus_root does not exist or is not a directory: {corpus_root}"
            )
        for sub in cfg.corpus_subpaths:
            entry = corpus_root / sub
            if not entry.exists():
                raise YawRuntimeError("CONSISTENCY_ERROR", f"corpus_root entry does not exist: {entry}")
    else:
        corpus_root.mkdir(parents=True, exist_ok=True)
    wiki_root = Path(cfg.wiki_root).resolve() if cfg.wiki_root is not None else None
    if wiki_root is not None:
        wiki_root.mkdir(parents=True, exist_ok=True)
    raw_root = Path(cfg.raw_root).resolve() if cfg.raw_root is not None else None
    if raw_root is not None:
        raw_root.mkdir(parents=True, exist_ok=True)
    state_dir = resolve_coco_state_root(cfg.state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("COCOINDEX_BANNER", "false")
    active_embed = embed_fn or OpenAIBatchEmbedder(cfg)
    embedder = PipelineEmbedder(
        active_embed,
        memo_key=_build_embedder_memo_key(cfg, active_embed),
        batch_size=cfg.embed_batch_size,
        max_in_flight=cfg.embed_max_in_flight,
    )
    conn_mgr = open_managed_db(db_path)
    try:
        _ensure_chunk_index_schema(state_dir, conn_mgr)
    except BaseException:
        conn_mgr.close()
        raise
    return PipelineSession(
        db_path=db_path,
        state_dir=state_dir,
        corpus_root=corpus_root,
        embedding_model=cfg.embedding_model,
        task_mode=cfg.embedding_task_mode,
        cfg=cfg,
        resolved_app=app_name or f"yaw_{fingerprint_str(db_path.as_posix()).hex()[:12]}",
        embedder=embedder,
        conn_mgr=conn_mgr,
        live=live,
        wiki_root=wiki_root,
        raw_root=raw_root,
        ready_event=ready_event,
    )


def start_pipeline(
    cfg: YawConfig,
    *,
    embed_fn: Callable[[list[str]], NDArray[np.float32]] | None = None,
    live: bool = False,
    app_name: str | None = None,
) -> PipelineSession:
    """Create a thread-free catch-up CocoIndex PipelineSession (live=False only)."""
    if live:
        raise YawRuntimeError(
            "INVALID_INPUT",
            "start_pipeline() supports live=False only; use open_pipeline_lifespan() for live pipelines.",
        )
    return init_session(cfg, embed_fn=embed_fn, live=False, app_name=app_name)


async def _run_catchup_action(session: PipelineSession, *, drop: bool) -> None:
    loop = asyncio.get_running_loop()
    err_lock = threading.Lock()
    holder: dict[str, Any] = {"session": session, "error": None}
    on_err = make_component_error_handler(holder, err_lock, loop)
    env, app, _ = build_coco_env_and_app(
        state_dir=session.state_dir,
        corpus_root=session.corpus_root,
        wiki_root=session.wiki_root,
        raw_root=session.raw_root,
        conn_mgr=session.conn_mgr,
        embedder=session.embedder,
        cfg=session.cfg,
        resolved_app=session.resolved_app,
        live=False,
        loop=loop,
        on_component_error=on_err,
    )
    try:
        if drop:
            await app.drop()
        else:
            await app.update(live=False).result()
    finally:
        try:
            await session.embedder.aclose()
        finally:
            env.close()


def update_pipeline_once(session: PipelineSession) -> None:
    """Execute one catch-up CocoIndex update synchronously and reconcile persisted index tables."""
    if session.error is not None:
        raise session.error
    asyncio.run(_run_catchup_action(session, drop=False))
    if session.error is not None:
        raise session.error
    reconcile_session(session)


async def aupdate_pipeline_once(session: PipelineSession) -> None:
    """Execute one catch-up CocoIndex update on an active session App or fallback catch-up session."""
    if session.error is not None:
        raise session.error
    if session.app is None:
        await _run_catchup_action(session, drop=False)
    else:
        await session.app.update(live=False).result()
    if session.error is not None:
        raise session.error
    await to_thread_joined(reconcile_session, session)


def drop_pipeline(session: PipelineSession) -> None:
    """Drop all CocoIndex target states and tracking memos for a catch-up session."""
    asyncio.run(_run_catchup_action(session, drop=True))


def close_pipeline(session: PipelineSession) -> None:
    """Close any open CocoIndex Environment and SQLite ManagedConnection."""
    try:
        if session.env is not None:
            session.env.close()
            session.env = None
    finally:
        session.conn_mgr.close()
