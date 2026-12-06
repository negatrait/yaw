"""Unmocked integration tests for declarative CocoIndex 5-table SQLite, unicode61 FTS5, and SoA RaBitQ pipeline."""

from __future__ import annotations

import asyncio
import gc
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import yaw.pipeline as yaw_pipeline
import yaw.pipeline.session as pipeline_session
import yaw.pipeline.watch as pipeline_watch
from tests.pipeline.pipeline_helpers import (
    _hash_embed,
    _make_cfg,
    _open_ro,
)
from yaw.core import (
    YawConfig,
    YawRuntimeError,
    load_config,
    resolve_source_path,
)
from yaw.pipeline import (
    SinkMutationTracker,
    aupdate_pipeline_once,
    close_pipeline,
    open_pipeline_lifespan,
    start_pipeline,
    update_pipeline_once,
)


def test_live_mode_reconciles_disk_changes_and_allows_concurrent_wal_reads(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    corpus_root, db_path = cfg.corpus_root, cfg.db_path
    corpus_root.mkdir(parents=True)
    (corpus_root / "seed.md").write_text("# Seed\nInitial quartz oscillator specification.\n", encoding="utf-8")

    async def _run() -> None:
        async with open_pipeline_lifespan(cfg, embed_fn=lambda ts: _hash_embed(ts, dim=8), live=True) as session:
            assert session.ready_event is not None
            await asyncio.wait_for(session.ready_event.wait(), timeout=20.0)
            with _open_ro(db_path) as reader:
                assert reader.execute("SELECT count(*) FROM chunks").fetchone()[0] == 1
                v0 = reader.execute("PRAGMA data_version").fetchone()[0]

                (corpus_root / "live_added.md").write_text(
                    "# Live\nSuperconducting niobium cavity resonance test.\n",
                    encoding="utf-8",
                )
                deadline = time.monotonic() + 15.0
                seen_two = False
                while time.monotonic() < deadline:
                    cnt = reader.execute("SELECT count(*) FROM chunks").fetchone()[0]
                    fts_hit = reader.execute("SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH 'niobium'").fetchall()
                    if cnt == 2 and len(fts_hit) == 1:
                        seen_two = True
                        break
                    await asyncio.sleep(0.05)
                assert seen_two
                v1 = reader.execute("PRAGMA data_version").fetchone()[0]
                assert v1 >= v0

    asyncio.run(_run())


def test_batch_pipeline_propagates_component_failures(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    assert cfg.corpus_root is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "alpha.md").write_text("# Alpha\nFailing embedder batch check.\n", encoding="utf-8")

    def failing_embed(texts: list[str]) -> NDArray[np.float32]:
        _ = texts
        raise RuntimeError("Embedder exploded in batch mode")

    session = start_pipeline(cfg, embed_fn=failing_embed, live=False)
    try:
        with pytest.raises(RuntimeError, match="Embedder exploded in batch mode"):
            update_pipeline_once(session)
    finally:
        close_pipeline(session)


def test_live_pipeline_propagates_component_failures(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    cfg = _make_cfg(tmp_path)
    assert cfg.corpus_root is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "alpha.md").write_text("# Alpha\nFailing embedder live initial check.\n", encoding="utf-8")

    def failing_embed(texts: list[str]) -> NDArray[np.float32]:
        _ = texts
        raise RuntimeError("Model server is down 503")

    async def _run() -> None:
        err_evt = asyncio.Event()
        errors: list[Exception] = []

        def _on_err(exc: Exception) -> None:
            errors.append(exc)
            err_evt.set()

        async with open_pipeline_lifespan(cfg, embed_fn=failing_embed, live=True, on_error=_on_err) as session:
            assert session.ready_event is not None
            await asyncio.wait_for(session.ready_event.wait(), timeout=10.0)
            await asyncio.wait_for(err_evt.wait(), timeout=2.0)
            assert session.error is not None
            assert "Model server is down 503" in str(session.error)
            assert errors and "Model server is down 503" in str(errors[0])

    capfd.readouterr()
    asyncio.run(_run())
    time.sleep(0.05)
    captured = capfd.readouterr()
    assert "Failed to clean up pending stage token" not in captured.err
    assert "environment is closed" not in captured.err


def test_live_pipeline_propagates_incremental_failures_after_ready(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    cfg = _make_cfg(tmp_path)
    assert cfg.corpus_root is not None
    corpus_root = cfg.corpus_root
    corpus_root.mkdir(parents=True)
    (corpus_root / "alpha.md").write_text("# Alpha\nInitial healthy file.\n", encoding="utf-8")
    calls = 0

    def flaky_embed(texts: list[str]) -> NDArray[np.float32]:
        nonlocal calls
        calls += 1
        if calls > 1:
            raise RuntimeError("Mid-stream failure after ready")
        return _hash_embed(texts, dim=4)

    async def _run() -> None:
        err_evt = asyncio.Event()

        async with open_pipeline_lifespan(
            cfg, embed_fn=flaky_embed, live=True, on_error=lambda _exc: err_evt.set()
        ) as session:
            assert session.ready_event is not None
            await asyncio.wait_for(session.ready_event.wait(), timeout=15.0)
            (corpus_root / "beta.md").write_text("# Beta\nTriggers second embed call.\n", encoding="utf-8")
            await asyncio.wait_for(err_evt.wait(), timeout=10.0)
            assert session.error is not None
            assert "Mid-stream failure after ready" in str(session.error)

    capfd.readouterr()
    asyncio.run(_run())
    time.sleep(0.05)
    captured = capfd.readouterr()
    assert "Failed to clean up pending stage token" not in captured.err
    assert "environment is closed" not in captured.err


def test_pipeline_uses_native_exception_handler_without_error_sink() -> None:
    assert "INDEXING_ERROR_SINK" not in vars(yaw_pipeline)
    assert not hasattr(yaw_pipeline, "INDEXING_ERROR_SINK")
    assert not hasattr(yaw_pipeline, "wait_pipeline_ready")
    for exported in (
        "CORPUS_ROOT",
        "SQLITE_DB",
        "EMBEDDER",
        "SINK_TRACKER",
        "SinkMutationTracker",
        "OpenAIBatchEmbedder",
        "PipelineEmbedder",
        "PipelineSession",
        "open_managed_db",
        "open_pipeline_lifespan",
        "chunk_file_content",
        "reconcile_index_tables",
        "start_pipeline",
        "update_pipeline_once",
        "drop_pipeline",
        "close_pipeline",
        "list_user_tables",
    ):
        assert hasattr(yaw_pipeline, exported), f"Missing export {exported}"
    assert yaw_pipeline.__file__ is not None
    py_files = sorted(Path(yaw_pipeline.__file__).parent.rglob("*.py"))
    sources = [py_file.read_text(encoding="utf-8") for py_file in py_files]
    for forbidden in ("INDEXING_ERROR_SINK", "_loop_runner", "yaw-cocoindex-session"):
        assert all(forbidden not in s for s in sources)
    assert all("update_blocking" not in s and "drop_blocking" not in s for s in sources)
    assert any("exception_handler=" in s for s in sources)


def test_live_pipeline_clean_shutdown_no_task_or_context_leaks(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    cfg = _make_cfg(tmp_path / "inproc")
    assert cfg.corpus_root is not None
    corpus_root = cfg.corpus_root
    corpus_root.mkdir(parents=True)
    (corpus_root / "seed.md").write_text("# Seed\nInitial content.\n", encoding="utf-8")
    capfd.readouterr()

    async def _inproc() -> None:
        async with open_pipeline_lifespan(cfg, embed_fn=lambda ts: _hash_embed(ts, dim=8), live=True) as session:
            assert session.ready_event is not None
            await asyncio.wait_for(session.ready_event.wait(), timeout=20.0)
            churn = corpus_root / "churn.md"
            churn.write_text("# Churn\nCreated right before shutdown.\n", encoding="utf-8")
            churn.write_text("# Churn\nUpdated right before shutdown.\n", encoding="utf-8")

    asyncio.run(_inproc())
    gc.collect()
    captured = capfd.readouterr()
    for bad in ("Failed to clean up pending stage token", "Task was destroyed", "different Context"):
        assert bad not in captured.err

    sub_root = (tmp_path / "subproc").as_posix()
    script = (
        "import asyncio, gc\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "from yaw.core import YawConfig\n"
        "from yaw.pipeline import open_pipeline_lifespan\n"
        f"root = Path({sub_root!r})\n"
        "cfg = YawConfig(\n"
        "    workspace_root=root,\n"
        "    corpus_root=root / 'corpus',\n"
        "    db_path=root / '.yaw' / 'yaw.db',\n"
        "    lock_path=root / '.yaw' / 'yaw.db.lock',\n"
        "    state_dir=root / '.yaw' / 'coco_lmdb',\n"
        "    log_path=root / '.yaw' / 'yaw.log',\n"
        "    status_path=root / '.yaw' / 'status.json',\n"
        ")\n"
        "assert cfg.corpus_root is not None\n"
        "cfg.corpus_root.mkdir(parents=True)\n"
        "(cfg.corpus_root / 'seed.md').write_text('# Seed\\nInitial.\\n', encoding='utf-8')\n"
        "def emb(ts):\n"
        "    return np.ones((len(ts), 8), dtype=np.float32) / np.sqrt(8.0)\n"
        "async def run():\n"
        "    async with open_pipeline_lifespan(cfg, embed_fn=emb, live=True) as sess:\n"
        "        await asyncio.wait_for(sess.ready_event.wait(), timeout=20.0)\n"
        "        churn = cfg.corpus_root / 'churn.md'\n"
        "        churn.write_text('# Churn\\nCreated before close.\\n', encoding='utf-8')\n"
        "        churn.write_text('# Churn\\nUpdated before close.\\n', encoding='utf-8')\n"
        "asyncio.run(run())\n"
        "gc.collect()\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    for bad in ("Failed to clean up pending stage token", "Task was destroyed", "different Context"):
        assert bad not in proc.stderr


def test_concurrent_live_sessions_isolated_on_close(tmp_path: Path) -> None:
    cfg_a = _make_cfg(tmp_path / "sess_a")
    cfg_b = _make_cfg(tmp_path / "sess_b")
    assert cfg_a.corpus_root is not None and cfg_b.corpus_root is not None and cfg_b.db_path is not None
    cfg_a.corpus_root.mkdir(parents=True)
    cfg_b.corpus_root.mkdir(parents=True)
    (cfg_a.corpus_root / "a1.md").write_text("# Session A\nAlpha session seed.\n", encoding="utf-8")
    (cfg_b.corpus_root / "b1.md").write_text("# Session B\nBeta session seed.\n", encoding="utf-8")

    ready_a = threading.Event()
    ready_b = threading.Event()
    stop_a = threading.Event()
    stop_b = threading.Event()
    loops: dict[str, asyncio.AbstractEventLoop] = {}

    def _run_sess(name: str, cfg: YawConfig, ready_ev: threading.Event, stop_ev: threading.Event) -> None:
        async def _inner() -> None:
            async with open_pipeline_lifespan(cfg, embed_fn=lambda ts: _hash_embed(ts, dim=8), live=True) as sess:
                assert sess.env is not None and sess.ready_event is not None
                loops[name] = sess.env.event_loop
                await asyncio.wait_for(sess.ready_event.wait(), timeout=20.0)
                ready_ev.set()
                while not stop_ev.is_set():
                    await asyncio.sleep(0.05)

        asyncio.run(_inner())

    ta = threading.Thread(target=_run_sess, args=("a", cfg_a, ready_a, stop_a), daemon=True)
    tb = threading.Thread(target=_run_sess, args=("b", cfg_b, ready_b, stop_b), daemon=True)
    ta.start()
    tb.start()
    try:
        assert ready_a.wait(timeout=20.0) and ready_b.wait(timeout=20.0)
        assert loops["a"] is not loops["b"]
        stop_a.set()
        ta.join(timeout=10.0)
        assert not ta.is_alive() and tb.is_alive()
        assert loops["b"].is_running()

        (cfg_b.corpus_root / "b2.md").write_text("# Session B2\nContinued live indexing zircon.\n", encoding="utf-8")
        with _open_ro(cfg_b.db_path) as reader:
            deadline = time.monotonic() + 15.0
            indexed = False
            while time.monotonic() < deadline:
                cnt = reader.execute("SELECT count(*) FROM chunks").fetchone()[0]
                fts = reader.execute("SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH 'zircon'").fetchall()
                if cnt == 2 and len(fts) == 1:
                    indexed = True
                    break
                time.sleep(0.05)
            assert indexed
    finally:
        stop_a.set()
        stop_b.set()
        ta.join(timeout=5.0)
        tb.join(timeout=5.0)


def test_live_pipeline_runs_on_caller_loop_preserves_bystander_and_tracks_real_mutations(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path / "shared_loop")
    assert cfg.corpus_root is not None
    corpus_root = cfg.corpus_root
    corpus_root.mkdir(parents=True)
    (corpus_root / "seed.md").write_text("# Seed\nInitial content.\n", encoding="utf-8")

    with pytest.raises(YawRuntimeError) as exc_live:
        start_pipeline(cfg, embed_fn=lambda ts: _hash_embed(ts, dim=8), live=True)
    assert exc_live.value.code == "INVALID_INPUT"

    reconciled_events: list[tuple[bool, bool]] = []

    async def _on_reconciled(changed: bool, is_initial: bool) -> None:
        reconciled_events.append((changed, is_initial))

    async def _exercise() -> float:
        caller_loop = asyncio.get_running_loop()
        bystander_stop = asyncio.Event()

        async def _bystander() -> str:
            await bystander_stop.wait()
            return "intact"

        bystander_task = asyncio.create_task(_bystander())
        try:
            async with open_pipeline_lifespan(
                cfg,
                embed_fn=lambda ts: _hash_embed(ts, dim=8),
                live=True,
                on_reconciled=_on_reconciled,
            ) as sess:
                assert sess.env is not None and sess.env.event_loop is caller_loop
                assert sess.ready_event is not None and sess.sink_tracker is not None
                assert isinstance(sess.sink_tracker, SinkMutationTracker)
                await asyncio.wait_for(sess.ready_event.wait(), timeout=20.0)
                seq_after_init = sess.sink_tracker.seq
                events_after_init = len(reconciled_events)

                # Empty and excluded files must not advance sink tracker or trigger reconciliation
                (corpus_root / "empty.md").write_text("   \n", encoding="utf-8")
                (corpus_root / "ignored.bin").write_bytes(b"\x00\x01\x02")
                await asyncio.sleep(0.2)
                assert sess.sink_tracker.seq == seq_after_init
                assert len(reconciled_events) == events_after_init

                # Real create/edit/delete advance sink_tracker strictly
                target = corpus_root / "mutated.md"
                target.write_text("# Alpha\nFirst mutation line.\n", encoding="utf-8")
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline and len(reconciled_events) <= events_after_init:
                    await asyncio.sleep(0.05)
                assert len(reconciled_events) > events_after_init
                assert sess.sink_tracker.seq > seq_after_init
                t0 = time.monotonic()
            elapsed = time.monotonic() - t0
            assert not bystander_task.done()
            bystander_stop.set()
            assert await bystander_task == "intact"
            return elapsed
        finally:
            bystander_stop.set()
            if not bystander_task.done():
                bystander_task.cancel()
                await asyncio.gather(bystander_task, return_exceptions=True)

    elapsed = asyncio.run(_exercise())
    assert elapsed < 3.0


def test_live_pipeline_watch_non_worker_error_notifies_and_unblocks_ready_event(tmp_path: Path) -> None:
    class _CustomWatchError(Exception):
        pass

    class _SimulatedRustPanic(BaseException):
        pass

    for label, exc_cls in (("custom_exc", _CustomWatchError), ("rust_panic", _SimulatedRustPanic)):
        cfg = _make_cfg(tmp_path / label)
        assert cfg.corpus_root is not None
        cfg.corpus_root.mkdir(parents=True)
        (cfg.corpus_root / "seed.md").write_text("# Seed\nWatch pipeline error check.\n", encoding="utf-8")

        async def _run(cur_cfg: YawConfig = cfg, err_type: type[BaseException] = exc_cls) -> None:
            errors: list[Exception] = []

            async def _boom_reconciled(_changed: bool, _is_initial: bool) -> None:
                raise err_type("watch consumer exploded")

            async with open_pipeline_lifespan(
                cur_cfg,
                embed_fn=lambda ts: _hash_embed(ts, dim=8),
                live=True,
                on_reconciled=_boom_reconciled,
                on_error=errors.append,
            ) as sess:
                assert sess.ready_event is not None
                await asyncio.wait_for(sess.ready_event.wait(), timeout=15.0)
                assert isinstance(sess.error, RuntimeError)
                assert isinstance(sess.error.__cause__, err_type)
                assert len(errors) == 1
                assert errors[0] is sess.error

        asyncio.run(_run())


def test_live_pipeline_shutdown_joins_inflight_reconcile_before_closing_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path / "join_reconcile")
    assert cfg.corpus_root is not None and cfg.db_path is not None
    corpus_root = cfg.corpus_root
    corpus_root.mkdir(parents=True)
    (corpus_root / "seed.md").write_text("# Seed\nInitial quartz oscillator specification.\n", encoding="utf-8")

    import yaw.pipeline.session as pipeline_session

    real_reconcile = pipeline_session.reconcile_index_tables
    reconcile_entered = threading.Event()
    release_reconcile = threading.Event()
    reconcile_finished = threading.Event()
    reconcile_errors: list[BaseException] = []
    call_count = 0

    def _blocking_reconcile(
        conn_mgr: Any,
        *,
        embedding_model: str,
        task_mode: str,
        corpus_root: Path | str,
        wiki_root: Path | str | None = None,
        raw_root: Path | str | None = None,
    ) -> bool:
        nonlocal call_count
        call_count += 1
        current = call_count
        if current == 1:
            reconcile_entered.set()
            assert release_reconcile.wait(timeout=10.0)
        try:
            return real_reconcile(
                conn_mgr,
                embedding_model=embedding_model,
                task_mode=task_mode,
                corpus_root=corpus_root,
                wiki_root=wiki_root,
                raw_root=raw_root,
            )
        except BaseException as exc:
            reconcile_errors.append(exc)
            raise
        finally:
            if current == 1:
                reconcile_finished.set()

    monkeypatch.setattr(pipeline_session, "reconcile_index_tables", _blocking_reconcile)

    async def _run() -> None:
        cm = open_pipeline_lifespan(cfg, embed_fn=lambda ts: _hash_embed(ts, dim=8), live=True)
        _sess = await cm.__aenter__()
        assert await asyncio.to_thread(reconcile_entered.wait, 15.0)

        exit_task = asyncio.create_task(cm.__aexit__(None, None, None))
        await asyncio.sleep(0.2)
        assert not exit_task.done(), "open_pipeline_lifespan closed env/conn_mgr before worker reconcile finished"
        assert not reconcile_finished.is_set()

        release_reconcile.set()
        await asyncio.wait_for(exit_task, timeout=10.0)
        assert reconcile_finished.is_set()

    try:
        asyncio.run(_run())
    finally:
        release_reconcile.set()
    assert reconcile_errors == []
    with _open_ro(cfg.db_path) as conn:
        assert conn.execute("SELECT n_chunks FROM embedding_meta WHERE id = 1").fetchone()[0] == 1


def test_session_catchup_lifespan_and_error_propagation(tmp_path: Path) -> None:
    # 1. open_pipeline_lifespan(..., live=False) + aupdate_pipeline_once(session with app) + close_pipeline idempotence
    cfg_life = _make_cfg(tmp_path / "life_catchup")
    assert cfg_life.corpus_root is not None and cfg_life.db_path is not None
    cfg_life.corpus_root.mkdir(parents=True)
    (cfg_life.corpus_root / "seed.md").write_text("# Seed\nInitial catchup lifespan doc.\n", encoding="utf-8")
    reconciled: list[tuple[bool, bool]] = []

    async def _on_rec(changed: bool, is_initial: bool) -> None:
        reconciled.append((changed, is_initial))

    async def _run_catchup_lifespan() -> None:
        assert cfg_life.corpus_root is not None and cfg_life.db_path is not None
        async with open_pipeline_lifespan(
            cfg_life,
            embed_fn=lambda ts: _hash_embed(ts, dim=8),
            live=False,
            on_reconciled=_on_rec,
        ) as sess:
            assert sess.ready_event is not None and sess.ready_event.is_set()
            assert sess.app is not None and sess.env is not None
            assert reconciled == [(True, True)]
            (cfg_life.corpus_root / "second.md").write_text("# Second\nAdded via aupdate.\n", encoding="utf-8")
            await aupdate_pipeline_once(sess)
            with _open_ro(cfg_life.db_path) as conn:
                assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 2
            close_pipeline(sess)
            close_pipeline(sess)  # Idempotent when env already closed

    asyncio.run(_run_catchup_lifespan())

    # 2. Catch-up session aupdate_pipeline_once (app is None) and error propagation on both sync & async update
    cfg_err = _make_cfg(tmp_path / "err_catchup")
    assert cfg_err.corpus_root is not None
    cfg_err.corpus_root.mkdir(parents=True)
    (cfg_err.corpus_root / "a.md").write_text("# A\nBody A.\n", encoding="utf-8")
    fail_flag = [False]

    def _maybe_fail(ts: list[str]) -> NDArray[np.float32]:
        if fail_flag[0]:
            raise RuntimeError("embed failed")
        return _hash_embed(ts, dim=8)

    catchup_sess = start_pipeline(cfg_err, embed_fn=_maybe_fail, live=False)
    try:
        asyncio.run(aupdate_pipeline_once(catchup_sess))
        fail_flag[0] = True
        (cfg_err.corpus_root / "b.md").write_text("# B\nBody B.\n", encoding="utf-8")
        with pytest.raises(RuntimeError, match="embed failed"):
            update_pipeline_once(catchup_sess)
        with pytest.raises(RuntimeError, match="embed failed"):
            update_pipeline_once(catchup_sess)
        with pytest.raises(RuntimeError, match="embed failed"):
            asyncio.run(aupdate_pipeline_once(catchup_sess))
    finally:
        close_pipeline(catchup_sess)


def test_session_watch_and_thread_error_helpers(tmp_path: Path) -> None:
    async def _run_session_helpers() -> None:
        entered = threading.Event()
        release = threading.Event()
        finished = threading.Event()

        def _blocking() -> str:
            entered.set()
            assert release.wait(timeout=5.0)
            finished.set()
            return "ok"

        task = asyncio.create_task(pipeline_session.to_thread_joined(_blocking))
        await asyncio.to_thread(entered.wait, 5.0)
        task.cancel()
        await asyncio.sleep(0.05)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert finished.is_set()

        loop = asyncio.get_running_loop()
        ready_ev = asyncio.Event()
        delivered: list[Exception] = []

        def _bg_deliver() -> None:
            pipeline_session.notify_session_error(
                None, RuntimeError("from-bg"), loop=loop, ready_event=ready_ev, on_error=delivered.append
            )

        bg_thread = threading.Thread(target=_bg_deliver, daemon=True)
        bg_thread.start()
        await asyncio.wait_for(ready_ev.wait(), timeout=5.0)
        bg_thread.join(timeout=5.0)
        assert len(delivered) == 1 and "from-bg" in str(delivered[0])

        holder: dict[str, Any] = {"session": None, "error": None}
        handler = pipeline_session.make_component_error_handler(holder, threading.Lock(), loop)
        dummy_ctx: Any = SimpleNamespace()
        with pytest.raises(asyncio.CancelledError):
            handler(asyncio.CancelledError(), dummy_ctx)
        with pytest.raises(RuntimeError, match="pre-session"):
            handler(RuntimeError("pre-session"), dummy_ctx)
        assert isinstance(holder["error"], RuntimeError)

        # Watch snapshot error paths + _watch_pipeline error propagation + _stop_live_handle
        cfg_stub = _make_cfg(tmp_path / "stub_sess")
        stub_sess = start_pipeline(cfg_stub, embed_fn=lambda ts: _hash_embed(ts, dim=8), live=False)
        try:
            stub_sess.ready_event = asyncio.Event()

            async def _err_snaps() -> Any:
                yield SimpleNamespace(
                    status=SimpleNamespace(name="SYNCING"),
                    stats=SimpleNamespace(total=SimpleNamespace(num_errors=1, num_in_progress=1)),
                )
                yield SimpleNamespace(
                    status=SimpleNamespace(name="READY"),
                    stats=SimpleNamespace(total=SimpleNamespace(num_errors=1, num_in_progress=0)),
                )

            had_errs = await pipeline_watch._consume_watch_snapshots(
                stub_sess,
                _err_snaps(),
                SinkMutationTracker(),
                [None],
                [False],
                None,
            )
            assert had_errs == 1

            async def _clean_snaps() -> Any:
                yield SimpleNamespace(
                    status=SimpleNamespace(name="SYNCING"),
                    stats=SimpleNamespace(total=SimpleNamespace(num_errors=0, num_in_progress=1)),
                )

            assert (
                await pipeline_watch._consume_watch_snapshots(
                    stub_sess,
                    _clean_snaps(),
                    SinkMutationTracker(),
                    [None],
                    [False],
                    None,
                )
                == 0
            )

            class _ErrWatchHandle:
                async def watch(self) -> Any:
                    yield SimpleNamespace(
                        status=SimpleNamespace(name="READY"),
                        stats=SimpleNamespace(total=SimpleNamespace(num_errors=2, num_in_progress=0)),
                    )

            err_handle: Any = _ErrWatchHandle()
            watch_errs: list[Exception] = []
            await pipeline_watch._watch_pipeline(
                stub_sess,
                err_handle,
                SinkMutationTracker(),
                inflight_reconcile=[None],
                stop_requested=[False],
                on_reconciled=None,
                on_error=watch_errs.append,
            )
            assert isinstance(stub_sess.error, YawRuntimeError) and stub_sess.error.code == "CONSISTENCY_ERROR"
            assert len(watch_errs) == 1

            stub_sess.error = None
            stub_sess.ready_event.clear()
            rec_errs: list[Exception] = []
            pipeline_session.notify_session_error(stub_sess, RuntimeError("worker-boom"), on_error=rec_errs.append)
            assert len(rec_errs) == 1 and stub_sess.ready_event.is_set()

            stub_sess.error = None
            stub_sess.ready_event.clear()

            class _FailingHandle:
                def __init__(self, exc: BaseException) -> None:
                    self._exc = exc

                async def result(self) -> None:
                    raise self._exc

            async def _noop_watch() -> None:
                await asyncio.sleep(10)

            stop_errs: list[Exception] = []
            watch_t = asyncio.create_task(_noop_watch())
            bad_handle_rt: Any = _FailingHandle(RuntimeError("shutdown-boom"))
            await pipeline_watch._stop_live_handle(
                stub_sess,
                bad_handle_rt,
                watch_t,
                loop,
                stop_errs.append,
                inflight_reconcile=[None],
                stop_requested=[False],
            )
            assert len(stop_errs) == 1 and stub_sess.ready_event.is_set()

            # Cancelling _stop_live_handle while handle.result() raises CancelledError propagates CancelledError
            class _CancellingHandle:
                def __init__(self) -> None:
                    self.entered = asyncio.Event()

                async def result(self) -> None:
                    self.entered.set()
                    await asyncio.sleep(10)

            h = _CancellingHandle()
            h_any: Any = h
            wt = asyncio.create_task(_noop_watch())
            stop_t = asyncio.create_task(
                pipeline_watch._stop_live_handle(
                    stub_sess,
                    h_any,
                    wt,
                    loop,
                    None,
                    inflight_reconcile=[None],
                    stop_requested=[False],
                )
            )
            await h.entered.wait()
            stop_t.cancel()
            with pytest.raises(asyncio.CancelledError):
                await stop_t
        finally:
            close_pipeline(stub_sess)

    asyncio.run(_run_session_helpers())


def test_aupdate_pipeline_once_catchup_runs_on_active_loop_without_nested_asyncio_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path / "catchup_direct")
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "alpha.md").write_text("# Alpha\nDirect event-loop catch-up indexing.\n", encoding="utf-8")

    sess = start_pipeline(cfg, embed_fn=lambda ts: _hash_embed(ts, dim=8), live=False)
    try:
        assert sess.app is None

        async def _run() -> None:
            active_loop = asyncio.get_running_loop()
            active_tid = threading.get_ident()
            seen_catchup: list[tuple[asyncio.AbstractEventLoop, int]] = []
            orig_catchup = pipeline_session._run_catchup_action

            async def _spy_catchup(s: Any, *, drop: bool) -> None:
                seen_catchup.append((asyncio.get_running_loop(), threading.get_ident()))
                await orig_catchup(s, drop=drop)

            monkeypatch.setattr(pipeline_session, "_run_catchup_action", _spy_catchup)

            def _forbid_asyncio_run(*_a: Any, **_kw: Any) -> Any:
                raise AssertionError("aupdate_pipeline_once must not call nested asyncio.run in a worker thread")

            with monkeypatch.context() as mp:
                mp.setattr(asyncio, "run", _forbid_asyncio_run)
                await aupdate_pipeline_once(sess)

            assert seen_catchup == [(active_loop, active_tid)]
            assert cfg.db_path is not None
            with _open_ro(cfg.db_path) as conn:
                assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 1

        asyncio.run(_run())
    finally:
        close_pipeline(sess)


def test_array_corpus_root_indexes_exact_subpaths_without_double_indexing_wiki_or_raw(tmp_path: Path) -> None:
    ws = tmp_path / "repo_ws"
    (ws / "src").mkdir(parents=True)
    (ws / ".agents").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / ".yaw" / "wiki").mkdir(parents=True)
    (ws / ".yaw" / "raw").mkdir(parents=True)

    (ws / "src" / "mod.py").write_text("def alpha_kernel() -> int:\n    return 7\n", encoding="utf-8")
    (ws / ".agents" / "plugin.json").write_text('{"name": "yaw", "disabled": false}\n', encoding="utf-8")
    (ws / "README.md").write_text("# Workspace Title\nRoot architecture guide.\n", encoding="utf-8")
    (ws / "tests" / "ignored.py").write_text("def test_noop() -> None:\n    pass\n", encoding="utf-8")
    (ws / "UNWANTED.md").write_text("# Unwanted\nMust not be indexed.\n", encoding="utf-8")
    (ws / ".yaw" / "wiki" / "card.md").write_text(
        "---\ntitle: Card\nsources:\n  - rel_path: src/mod.py\n    start_line: 1\n    end_line: 2\n---\nCard body.\n",
        encoding="utf-8",
    )
    (ws / ".yaw" / "raw" / "note.md").write_text("# Raw Note\nSession digest entry.\n", encoding="utf-8")

    toml_path = ws / "yaw.toml"
    toml_path.write_text(
        '[paths]\ncorpus_root = ["src", ".agents", "README.md"]\n'
        'wiki_root = ".yaw/wiki"\nraw_root = ".yaw/raw"\n'
        "[ingestion]\nmin_chunk_size = 10\n",
        encoding="utf-8",
    )
    cfg = load_config(toml_path)
    assert cfg.corpus_root == ws.resolve() and cfg.corpus_subpaths == ("src", ".agents", "README.md")

    sess = start_pipeline(cfg, embed_fn=lambda ts: _hash_embed(ts, dim=8), live=False)
    try:
        update_pipeline_once(sess)
        assert cfg.db_path is not None
        with _open_ro(cfg.db_path) as ro:
            rel_paths = sorted(r[0] for r in ro.execute("SELECT DISTINCT rel_path FROM chunks").fetchall())
        assert rel_paths == [".agents/plugin.json", "README.md", "raw:note.md", "src/mod.py", "wiki:card.md"]
        for rel in rel_paths:
            resolved = resolve_source_path(rel, cfg.corpus_root, wiki_root=cfg.wiki_root, raw_root=cfg.raw_root)
            assert resolved.is_file()
    finally:
        close_pipeline(sess)

    missing_toml = ws / "missing.toml"
    missing_toml.write_text('[paths]\ncorpus_root = ["src", "does_not_exist"]\n', encoding="utf-8")
    missing_cfg = load_config(missing_toml)
    with pytest.raises(YawRuntimeError, match="does not exist") as exc_missing:
        start_pipeline(missing_cfg, embed_fn=lambda ts: _hash_embed(ts, dim=8), live=False)
    assert exc_missing.value.code == "CONSISTENCY_ERROR"


def test_live_watch_defers_reconcile_on_concurrent_disk_drift_and_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path / "live_drift")
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    doc_a = cfg.corpus_root / "a.md"
    doc_b = cfg.corpus_root / "b.md"
    doc_a.write_text("# Alpha\nInitial Alpha line.\n", encoding="utf-8")
    doc_b.write_text("# Beta\nInitial Beta line.\n", encoding="utf-8")

    orig_reconcile = pipeline_watch.reconcile_session
    initial_ready = asyncio.Event()
    drift_seen = asyncio.Event()
    recovered_done = asyncio.Event()
    state = {"booted": False, "drifted": False}

    def _spy_reconcile(sess: pipeline_session.PipelineSession) -> bool:
        if state["booted"] and not state["drifted"]:
            state["drifted"] = True
            doc_b.write_text("# Beta\nConcurrent Beta line 2.\nConcurrent Beta line 3.\n", encoding="utf-8")
            try:
                return orig_reconcile(sess)
            except YawRuntimeError:
                drift_seen.set()
                raise
        return orig_reconcile(sess)

    monkeypatch.setattr(pipeline_watch, "reconcile_session", _spy_reconcile)

    async def _on_reconciled(_changed: bool, is_initial: bool) -> None:
        if is_initial:
            state["booted"] = True
            initial_ready.set()
        elif drift_seen.is_set():
            recovered_done.set()

    async def _run() -> None:
        async with open_pipeline_lifespan(
            cfg,
            embed_fn=lambda ts: _hash_embed(ts, dim=8),
            live=True,
            on_reconciled=_on_reconciled,
        ) as sess:
            await asyncio.wait_for(initial_ready.wait(), timeout=15.0)
            doc_a.write_text("# Alpha\nEdited Alpha triggering reconcile race.\n", encoding="utf-8")
            await asyncio.wait_for(drift_seen.wait(), timeout=15.0)
            await asyncio.wait_for(recovered_done.wait(), timeout=15.0)
            assert sess.error is None

            tracker = SinkMutationTracker()
            tracker.bump()
            monkeypatch.setattr(
                pipeline_watch,
                "reconcile_session",
                lambda _s: (_ for _ in ()).throw(YawRuntimeError("CONSISTENCY_ERROR", "Corrupt graph_blob")),
            )
            with pytest.raises(YawRuntimeError, match="Corrupt graph_blob") as exc_non_drift:
                await pipeline_watch._reconcile_snapshot_step(
                    sess, tracker, 0, is_initial=False, stop_requested=[False], on_reconciled=None
                )
            assert exc_non_drift.value.code == "CONSISTENCY_ERROR"

    asyncio.run(_run())
    with _open_ro(cfg.db_path) as ro:
        rows = ro.execute("SELECT end_line FROM chunks WHERE rel_path = 'b.md'").fetchall()
    assert rows and max(int(r[0]) for r in rows) >= 3
