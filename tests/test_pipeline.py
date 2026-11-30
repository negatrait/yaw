"""Unmocked integration tests for declarative CocoIndex 5-table SQLite, unicode61 FTS5, and SoA RaBitQ pipeline."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import gc
import hashlib
import json
import sqlite3
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, override

import cocoindex as coco
import numpy as np
import openai
import pytest
from cocoindex.connectorkits.fingerprint import fingerprint_object, fingerprint_str
from cocoindex.ops.code import CodeSource
from cocoindex.ops.text import RecursiveSplitter, detect_code_language
from numpy.typing import NDArray

import yaw.pipeline as yaw_pipeline
import yaw.pipeline.flow as pipeline_flow
import yaw.pipeline.session as pipeline_session
import yaw.pipeline.targets as pipeline_targets
from tests.wire_replay import (
    make_test_config,
    render_embeddings_response,
    start_wire_replay_server,
    topic_embed,
    topic_embed_vec,
)
from yaw.core import (
    ChunkPointer,
    YawConfig,
    YawRuntimeError,
    format_query_for_embedding,
    load_config,
    split_lf_lines,
)
from yaw.pipeline import (
    DspyBatchEmbedder,
    PipelineEmbedder,
    SinkMutationTracker,
    aupdate_pipeline_once,
    chunk_file_content,
    close_pipeline,
    drop_pipeline,
    list_user_tables,
    open_managed_db,
    open_pipeline_lifespan,
    reconcile_index_tables,
    start_pipeline,
    update_pipeline_once,
)
from yaw.retrieval import hydrate_passage, normalize_embedding_batch, open_readonly_db


def _hash_embed(texts: list[str], *, dim: int = 16) -> NDArray[np.float32]:
    return topic_embed(texts, dim=dim)


def _make_cfg(
    root: Path,
    *,
    chunk_size: int = 300,
    chunk_overlap: int = 40,
    min_chunk_size: int = 20,
    embed_batch_size: int | None = None,
    embed_max_in_flight: int | None = None,
) -> YawConfig:
    overrides: dict[str, Any] = {
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "min_chunk_size": min_chunk_size,
    }
    if embed_batch_size is not None:
        overrides["embed_batch_size"] = embed_batch_size
    if embed_max_in_flight is not None:
        overrides["embed_max_in_flight"] = embed_max_in_flight
    return make_test_config(root, **overrides)


def _open_ro(db_path: Path) -> contextlib.closing[sqlite3.Connection]:
    return contextlib.closing(open_readonly_db(db_path))


@contextlib.contextmanager
def _wire_server(**kwargs: Any) -> Generator[tuple[ThreadingHTTPServer, dict[str, Any]]]:
    srv, state = start_wire_replay_server(**kwargs)
    try:
        yield srv, state
    finally:
        srv.shutdown()
        srv.server_close()


def test_declarative_five_table_schema_edit_and_delete(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    corpus = cfg.corpus_root
    assert corpus is not None and cfg.db_path is not None
    corpus.mkdir(parents=True)
    doc_a = corpus / "alpha.md"
    doc_a.write_text("# Alpha System\nCobalt batteries power lunar rovers reliably.\n", encoding="utf-8")
    doc_b = corpus / "beta.json"
    doc_b.write_text(
        json.dumps({"title": "Beta Protocol", "text": "Zephyr turbine achieves 92% efficiency in arctic tests."}),
        encoding="utf-8",
    )

    seen_embed_inputs: list[str] = []

    def tracked_hash_embed(ts: list[str]) -> NDArray[np.float32]:
        seen_embed_inputs.extend(ts)
        return _hash_embed(ts, dim=16)

    session = start_pipeline(cfg, embed_fn=tracked_hash_embed, live=False)
    try:
        update_pipeline_once(session)
        with _open_ro(cfg.db_path) as conn:
            assert list_user_tables(conn) == (
                "chunk_fts",
                "chunk_vocab",
                "chunks",
                "citation_graph",
                "rabitq_index",
            )
            all_names = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master").fetchall()}
            assert "yaw_stage1" not in all_names
            ddl = str(conn.execute("SELECT sql FROM sqlite_master WHERE name='chunks'").fetchone()[0])
            assert "vec0" not in ddl.lower()
            cols = {str(r[1]) for r in conn.execute('PRAGMA table_info("chunks")').fetchall()}
            assert cols == {
                "chunk_id",
                "embedding_f16",
                "rel_path",
                "source_hash",
                "start_line",
                "end_line",
                "char_start",
                "char_end",
                "ast_island_start",
                "ast_island_end",
                "title",
            }
            assert "tokens_json" not in cols and "entities_json" not in cols

            fts_ddl = str(conn.execute("SELECT sql FROM sqlite_master WHERE name='chunk_fts'").fetchone()[0])
            assert "unicode61 remove_diacritics 1" in fts_ddl

            rows = conn.execute(
                "SELECT chunk_id, embedding_f16, rel_path, source_hash, start_line, end_line, title "
                "FROM chunks ORDER BY rel_path"
            ).fetchall()
            assert len(rows) == 2
            assert conn.execute("SELECT count(*) FROM chunk_fts").fetchone()[0] == 2

            # Verify IEEE <f2> float16 LE blob round-trip matches embedded unit vector
            raw_a = doc_a.read_text(encoding="utf-8")
            expected_input_a = f"title: Alpha System | text: {raw_a.strip()}"
            assert expected_input_a in seen_embed_inputs
            expected_f16 = _hash_embed([expected_input_a], dim=16)[0].astype("<f2").tobytes()
            assert bytes(rows[0][1]) == expected_f16
            assert rows[0][6] == "Alpha System"
            vec_a = np.frombuffer(bytes(rows[0][1]), dtype="<f2").astype(np.float32)
            assert vec_a.shape == (16,) and np.all(np.isfinite(vec_a))
            assert abs(float(np.linalg.norm(vec_a)) - 1.0) < 5e-3

            # Verify FTS5 + fts5vocab + single-row rabitq_index & citation_graph
            fts_hits = conn.execute("SELECT rowid, title FROM chunk_fts WHERE chunk_fts MATCH 'lunar'").fetchall()
            assert [r[0] for r in fts_hits] == [rows[0][0]]
            fts_title_hits = conn.execute(
                "SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH 'title : \"alpha system\"'"
            ).fetchall()
            assert [r[0] for r in fts_title_hits] == [rows[0][0]]
            vocab_row = conn.execute("SELECT doc FROM chunk_vocab WHERE term = 'lunar'").fetchone()
            assert vocab_row is not None and int(vocab_row[0]) == 1

            r_row = conn.execute(
                "SELECT n_chunks, dim, embedding_model, task_mode, n_words, "
                "length(codes_blob), length(ip_norm_blob), length(mean_blob), d_eff_shannon "
                "FROM rabitq_index WHERE id = 1"
            ).fetchone()
            assert r_row is not None
            assert tuple(r_row[:5]) == (2, 16, cfg.embedding_model, cfg.embedding_task_mode, 1)
            assert tuple(r_row[5:8]) == (8 * 2, 4 * 2, 16 * 4)
            assert float(r_row[8]) >= 2.0

            g_row = conn.execute(
                "SELECT n_chunks, length(doc_titles_blob), length(graph_blob) FROM citation_graph WHERE id = 1"
            ).fetchone()
            assert g_row is not None and g_row[0] == 2 and g_row[1] > 0 and g_row[2] > 0

        # Idempotent reconciliation emits False when chunks have not changed
        assert (
            reconcile_index_tables(
                session.conn_mgr,
                embedding_model=cfg.embedding_model,
                task_mode=cfg.embedding_task_mode,
                corpus_root=corpus,
            )
            is False
        )

        # Mutate doc_a and unlink doc_b -> assert clean reconciliation across all 5 tables
        doc_a.write_text("# Alpha System\nTitanium thrusters propel orbital tugs smoothly.\n", encoding="utf-8")
        doc_b.unlink()
        update_pipeline_once(session)

        with _open_ro(cfg.db_path) as conn:
            rows_after = conn.execute("SELECT chunk_id, rel_path FROM chunks").fetchall()
            assert len(rows_after) == 1
            assert rows_after[0][1] == "alpha.md"
            assert conn.execute("SELECT count(*) FROM chunk_fts").fetchone()[0] == 1
            assert conn.execute("SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH 'lunar'").fetchall() == []
            thruster_hits = conn.execute("SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH 'thrusters'").fetchall()
            assert [r[0] for r in thruster_hits] == [rows_after[0][0]]
            assert conn.execute("SELECT n_chunks FROM rabitq_index WHERE id = 1").fetchone()[0] == 1
            assert conn.execute("SELECT n_chunks FROM citation_graph WHERE id = 1").fetchone()[0] == 1

        # Deleting remaining file clears chunks, rabitq_index, and citation_graph cleanly
        doc_a.unlink()
        update_pipeline_once(session)
        with _open_ro(cfg.db_path) as conn:
            assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 0
            assert conn.execute("SELECT count(*) FROM rabitq_index").fetchone()[0] == 0
            assert conn.execute("SELECT count(*) FROM citation_graph").fetchone()[0] == 0
    finally:
        close_pipeline(session)


def test_microbatch_64_plus_64_equals_128_invariance(tmp_path: Path) -> None:
    root_a = tmp_path / "batch_64_64"
    root_b = tmp_path / "batch_128"
    cfg_a = _make_cfg(root_a, chunk_size=500, chunk_overlap=0, min_chunk_size=10, embed_batch_size=64)
    cfg_b = _make_cfg(root_b, chunk_size=500, chunk_overlap=0, min_chunk_size=10, embed_batch_size=64)
    assert cfg_a.corpus_root is not None and cfg_b.corpus_root is not None
    assert cfg_a.db_path is not None and cfg_b.db_path is not None
    cfg_a.corpus_root.mkdir(parents=True)
    cfg_b.corpus_root.mkdir(parents=True)

    batch_sizes_seen: list[int] = []

    def tracked_embed(texts: list[str]) -> NDArray[np.float32]:
        batch_sizes_seen.append(len(texts))
        return _hash_embed(texts, dim=70)

    docs = [
        (f"doc_{i:03d}.md", f"# Note {i}\nEntity{i} collaborates with Laboratory{i} in sector {i % 7}.\n")
        for i in range(128)
    ]
    for name, body in docs[:64]:
        (cfg_a.corpus_root / name).write_text(body, encoding="utf-8")
    for name, body in docs:
        (cfg_b.corpus_root / name).write_text(body, encoding="utf-8")

    sess_a = start_pipeline(cfg_a, embed_fn=tracked_embed, live=False)
    try:
        update_pipeline_once(sess_a)
        for name, body in docs[64:]:
            (cfg_a.corpus_root / name).write_text(body, encoding="utf-8")
        update_pipeline_once(sess_a)
    finally:
        close_pipeline(sess_a)

    sess_b = start_pipeline(cfg_b, embed_fn=tracked_embed, live=False)
    try:
        update_pipeline_once(sess_b)
    finally:
        close_pipeline(sess_b)

    assert max(batch_sizes_seen) <= cfg_a.embed_batch_size

    with _open_ro(cfg_a.db_path) as conn_a, _open_ro(cfg_b.db_path) as conn_b:
        sel = (
            "SELECT chunk_id, embedding_f16, rel_path, source_hash, start_line, end_line, "
            "char_start, char_end, ast_island_start, ast_island_end, title "
            "FROM chunks ORDER BY chunk_id"
        )
        rows_a = conn_a.execute(sel).fetchall()
        rows_b = conn_b.execute(sel).fetchall()
        assert len(rows_a) == 128
        assert rows_a == rows_b

        fts_a = conn_a.execute(
            "SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH 'collaborates' ORDER BY rowid"
        ).fetchall()
        fts_b = conn_b.execute(
            "SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH 'collaborates' ORDER BY rowid"
        ).fetchall()
        assert len(fts_a) == 128
        assert fts_a == fts_b

        vocab_a = conn_a.execute("SELECT term, doc, cnt FROM chunk_vocab ORDER BY term").fetchall()
        vocab_b = conn_b.execute("SELECT term, doc, cnt FROM chunk_vocab ORDER BY term").fetchall()
        assert vocab_a == vocab_b

        rab_a = conn_a.execute("SELECT * FROM rabitq_index").fetchall()
        rab_b = conn_b.execute("SELECT * FROM rabitq_index").fetchall()
        assert len(rab_a) == 1 and rab_a == rab_b
        assert rab_a[0][1] == 128 and rab_a[0][2] == 70 and rab_a[0][7] == 2  # n_words == (70 + 63) // 64
        assert len(bytes(rab_a[0][8])) == 2 * 8 * 128

        cg_a = conn_a.execute("SELECT * FROM citation_graph").fetchall()
        cg_b = conn_b.execute("SELECT * FROM citation_graph").fetchall()
        assert len(cg_a) == 1 and cg_a == cg_b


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


def test_loopback_dspy_embedder_pipeline(tmp_path: Path) -> None:
    with _wire_server(embed_dim=10, embed_vec_fn=lambda t: topic_embed_vec(t, dim=10) * 3.0) as (_srv, state):
        cfg = make_test_config(
            tmp_path,
            base_url=state["base_url"],
            api_key="test-token",
            provider="openai",
            embedding_model="embeddinggemma-2",
            embedding_task_mode="distinct-titled",
        )
        assert cfg.corpus_root is not None and cfg.db_path is not None
        cfg.corpus_root.mkdir(parents=True)
        (cfg.corpus_root / "note.md").write_text("# Photonic Core\nOptical waveguide routing.\n", encoding="utf-8")

        embed_fn = DspyBatchEmbedder(cfg)
        session = start_pipeline(cfg, embed_fn=embed_fn, live=False)
        try:
            update_pipeline_once(session)
            assert any(s.startswith("title: Photonic Core | text: # Photonic Core\n") for s in state["embed_inputs"])
            assert state["embeddings"] >= 1
            with _open_ro(cfg.db_path) as conn:
                blob = conn.execute("SELECT embedding_f16 FROM chunks").fetchone()[0]
                vec = np.frombuffer(blob, dtype="<f2").astype(np.float32)
                assert abs(float(np.linalg.norm(vec)) - 1.0) < 5e-3
        finally:
            close_pipeline(session)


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
        "DspyBatchEmbedder",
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
                await asyncio.sleep(0.4)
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


def test_dspy_batch_embedder_acall_batches_errors_and_drop_pipeline(tmp_path: Path) -> None:
    with _wire_server(embed_dim=8, embed_vec_fn=lambda t: topic_embed_vec(t, dim=8) * 2.0) as (_srv, state):
        cfg = make_test_config(
            tmp_path / "acall_ok",
            base_url=state["base_url"],
            api_key="test-token",
            provider="openai",
            embedding_model="acall-model",
            embedding_task_mode="distinct-titled",
            min_chunk_size=10,
            embed_batch_size=2,
        )
        embedder = DspyBatchEmbedder(cfg)

        async def _check_acall() -> tuple[NDArray[np.float32], NDArray[np.float32]]:
            empty = await embedder.acall([])
            assert empty.shape == (0, 0)
            v1 = await embedder.acall(["one", "two", "b64-three"])
            v2 = await embedder.acall(["four"])
            await embedder.aclose()
            return v1, v2

        v1, v2 = asyncio.run(_check_acall())
        assert v1.shape == (3, 8)
        assert v2.shape == (1, 8)
        assert np.allclose(np.linalg.norm(v1, axis=1), 1.0, atol=1e-5)
        assert np.allclose(v1, _hash_embed(["one", "two", "b64-three"], dim=8), atol=1e-5)
        assert np.allclose(v2, embedder(["four"]), atol=1e-5)
        sent_batches = [
            req[2]["input"] for req in state["requests"] if req[0].endswith("/embeddings") and req[2] is not None
        ]
        assert sorted(sent_batches[:2]) == sorted([["one", "two"], ["b64-three"]])
        assert sent_batches[2:] == [["four"], ["four"]]
        assert all(
            req[2]["encoding_format"] == "base64"
            for req in state["requests"]
            if req[0].endswith("/embeddings") and req[2] is not None
        )

        # Exercise base64 wire shape via wire_replay + DspyBatchEmbedder._decode_embeddings_response
        client = openai.OpenAI(base_url=state["base_url"], api_key="test-token")
        try:
            b64_resp = client.embeddings.create(model="acall-model", input=["alpha", "beta"], encoding_format="base64")
        finally:
            client.close()
        decoded = DspyBatchEmbedder._decode_embeddings_response(b64_resp, 2)
        assert np.allclose(normalize_embedding_batch(decoded), _hash_embed(["alpha", "beta"], dim=8), atol=1e-5)
        rendered_b64 = render_embeddings_response(["alpha"], dim=8, encoding_format="base64")
        assert isinstance(rendered_b64["data"][0]["embedding"], str)

        assert cfg.corpus_root is not None and cfg.db_path is not None
        cfg.corpus_root.mkdir(parents=True)
        (cfg.corpus_root / "note.md").write_text("# Note\nDrop pipeline check.\n", encoding="utf-8")
        sess = start_pipeline(cfg, embed_fn=embedder, live=False)
        try:
            update_pipeline_once(sess)
            with _open_ro(cfg.db_path) as conn:
                assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 1
            drop_pipeline(sess)
            with _open_ro(cfg.db_path) as conn:
                remaining = set(list_user_tables(conn))
                assert "chunks" not in remaining and "chunk_fts" not in remaining
        finally:
            close_pipeline(sess)

    # HTTP 500 fails fast (max_retries=0 -> 1 attempt) and symmetrically across __call__ and acall
    err_attempts = 0

    class _ErrHandler(BaseHTTPRequestHandler):
        @override
        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

        def do_POST(self) -> None:
            nonlocal err_attempts
            err_attempts += 1
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            body = json.dumps({"error": {"message": "upstream fail"}}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with _loopback_embed_server_handler(_ErrHandler) as err_port:
        err_cfg = make_test_config(
            tmp_path / "acall_err",
            base_url=f"http://127.0.0.1:{err_port}/v1",
            api_key="test-token",
            provider="openai",
            embedding_model="err-model",
            embedding_task_mode="distinct-titled",
            min_chunk_size=10,
        )
        err_emb = DspyBatchEmbedder(err_cfg)

        with pytest.raises(Exception) as sync_exc:
            err_emb(["boom"])
        assert type(sync_exc.value).__name__ == "InternalServerError"
        assert err_attempts == 1

        async def _check_err() -> None:
            with pytest.raises(Exception) as async_exc:
                await err_emb.acall(["boom"])
            assert type(async_exc.value).__name__ == "InternalServerError"
            await err_emb.aclose()

        asyncio.run(_check_err())
        assert err_attempts == 2


@contextlib.contextmanager
def _loopback_embed_server_handler(handler_cls: type[BaseHTTPRequestHandler]) -> Generator[int]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def test_memo_hit_and_cross_file_batching(tmp_path: Path) -> None:
    cfg = _make_cfg(
        tmp_path,
        chunk_size=500,
        chunk_overlap=0,
        min_chunk_size=10,
        embed_batch_size=16,
        embed_max_in_flight=1,
    )
    assert cfg.corpus_root is not None and cfg.db_path is not None
    sub_dir = cfg.corpus_root / "sub" / "nested"
    sub_dir.mkdir(parents=True)
    for i in range(9):
        (cfg.corpus_root / f"doc_{i:02d}.md").write_text(
            f"# Note {i}\nCross-file batching content {i}.\n", encoding="utf-8"
        )
    (sub_dir / "deep.md").write_text("# Deep\nCross-file batching content nested.\n", encoding="utf-8")

    batch_sizes: list[int] = []

    def tracked_embed(texts: list[str]) -> NDArray[np.float32]:
        batch_sizes.append(len(texts))
        time.sleep(0.05)
        return _hash_embed(texts, dim=8)

    sess = start_pipeline(cfg, embed_fn=tracked_embed, live=False)
    try:
        update_pipeline_once(sess)
        assert sum(batch_sizes) == 10
        assert max(batch_sizes) > 1
        assert len(batch_sizes) <= 3
        assert max(batch_sizes) <= cfg.embed_batch_size

        with _open_ro(cfg.db_path) as conn:
            sel = "SELECT chunk_id, embedding_f16, rel_path FROM chunks ORDER BY chunk_id"
            rows_before = conn.execute(sel).fetchall()
            fts_before = conn.execute(
                "SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH 'batching' ORDER BY rowid"
            ).fetchall()
            assert len(rows_before) == 10
            assert len(fts_before) == 10
            assert "sub/nested/deep.md" in {r[2] for r in rows_before}

        calls_after_first = len(batch_sizes)
        update_pipeline_once(sess)
        assert len(batch_sizes) == calls_after_first  # 0 new embedder calls on unchanged memo hit

        with _open_ro(cfg.db_path) as conn:
            rows_after = conn.execute(sel).fetchall()
            fts_after = conn.execute(
                "SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH 'batching' ORDER BY rowid"
            ).fetchall()
            assert rows_after == rows_before
            assert fts_after == fts_before
    finally:
        close_pipeline(sess)


def _make_http_cfg(root: Path, *, base_url: str, embedding_model: str, min_chunk_size: int = 10) -> YawConfig:
    return make_test_config(
        root,
        base_url=base_url,
        api_key="test-token",
        provider="openai",
        embedding_model=embedding_model,
        embedding_task_mode="distinct-titled",
        chunk_size=300,
        chunk_overlap=40,
        min_chunk_size=min_chunk_size,
    )


@pytest.mark.parametrize("asynchronous", [False, True])
def test_embedding_requests_obey_configured_batch_size(tmp_path: Path, asynchronous: bool) -> None:
    # Same shape as optimizer query pre-embedding: distinct inputs, not document chunks.
    texts = [format_query_for_embedding(f"Question {i}: " + "routing " * 35) for i in range(16)]
    with _wire_server(embed_dim=8) as (_srv, state):
        cfg = replace(
            _make_http_cfg(tmp_path, base_url=state["base_url"], embedding_model="budget-model"),
            chunk_size=1000,
            embed_batch_size=3,
        )
        embed = DspyBatchEmbedder(cfg)
        vectors = asyncio.run(asyncio.to_thread(embed, texts)) if asynchronous else embed(texts)

    requests = [r[2]["input"] for r in state["requests"] if r[0].endswith("/embeddings") and r[2] is not None]
    assert [text for batch in requests for text in batch] == texts
    assert all(len(batch) <= cfg.embed_batch_size for batch in requests)
    assert np.allclose(vectors, _hash_embed(texts, dim=8))


@pytest.mark.parametrize("suffix", ["txt", "md", "json", "py"])
def test_document_chunks_obey_byte_budget(suffix: str) -> None:
    text = "# Heading\n" + 'Long prose, café 漢字 🧠 and code: {"key": "value"}. ' * 350
    chunks = chunk_file_content(f"sample.{suffix}", text, chunk_size=1000, chunk_overlap=150)
    assert len(chunks) > 1
    assert all(0 < len(chunk.body.encode("utf-8")) <= 1000 for chunk in chunks)


@pytest.mark.parametrize("suffix", ["md", "json"])
def test_native_ast_is_the_only_chunk_boundary_authority(tmp_path: Path, suffix: str) -> None:
    body = "Résumé 漢字 🧠 with a literal \\n and quoted evidence. " * 90
    text = (
        f"# Incident\n\n{body}\n\n```sh\n# not a title\nshow counters\n```\n\n## Recovery\nDone.\n"
        if suffix == "md"
        else json.dumps({"title": "Incident", "text": body}, ensure_ascii=False, indent=2)
    )
    name = f"source.{suffix}"
    (tmp_path / name).write_text(text, encoding="utf-8")
    native = RecursiveSplitter().split(
        CodeSource(text, language=detect_code_language(filename=name)),
        chunk_size=1000,
        chunk_overlap=150,
        min_chunk_size=100,
    )
    chunks = chunk_file_content(name, text)
    assert [chunk.body for chunk in chunks] == [chunk.text for chunk in native if chunk.text.strip()]
    if suffix == "md":
        assert all(chunk.title != "not a title" for chunk in chunks)
        assert chunks[0].title == "Incident"
        assert chunks[-1].title == "Recovery"
        assert all(1 <= c.ast_island_start <= c.start_line <= c.end_line <= c.ast_island_end for c in chunks)
    else:
        assert all(chunk.title == "" for chunk in chunks)
    for chunk in chunks:
        assert text[chunk.char_start : chunk.char_end] == chunk.body
        pointer = ChunkPointer(
            chunk_id=chunk.chunk_id,
            rel_path=name,
            source_hash=chunk.source_hash,
            start_line=chunk.start_line,
            end_line=chunk.end_line,
            char_start=chunk.char_start,
            char_end=chunk.char_end,
        )
        hydrated = hydrate_passage(pointer, tmp_path)
        assert not hydrated.stale_on_disk
        assert hydrated.text == chunk.body


def test_indivisible_native_chunk_fails_instead_of_manual_resplitting() -> None:
    with pytest.raises(ValueError, match="native chunk is 5000 bytes, exceeding chunk_size=1000"):
        chunk_file_content("unbroken.txt", "x" * 5000)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_batching_preserves_long_queries_and_ignores_chunk_size(tmp_path: Path, asynchronous: bool) -> None:
    texts = ["a" * 350, "b" * 350, format_query_for_embedding("long query " * 500), "tail"]
    with _wire_server(embed_dim=8) as (_srv, state):
        base = replace(
            _make_http_cfg(tmp_path, base_url=state["base_url"], embedding_model="budget-model"),
            embed_batch_size=2,
        )
        for chunk_size in (100, 5000):
            state["requests"].clear()
            embed = DspyBatchEmbedder(replace(base, chunk_size=chunk_size))
            vectors = asyncio.run(asyncio.to_thread(embed, texts)) if asynchronous else embed(texts)
            requests = [r[2]["input"] for r in state["requests"] if r[0].endswith("/embeddings") and r[2] is not None]
            assert requests == [texts[:2], texts[2:]]
            assert np.allclose(vectors, _hash_embed(texts, dim=8))


@pytest.mark.parametrize("field", ["embed_batch_size", "embed_max_in_flight"])
@pytest.mark.parametrize("value", [0, -1])
def test_invalid_embedding_budget_fails_at_configuration(tmp_path: Path, field: str, value: int) -> None:
    with pytest.raises(YawRuntimeError, match=field):
        replace(_make_cfg(tmp_path), **{field: value})


def test_retired_character_budget_fails_explicitly(tmp_path: Path) -> None:
    config = tmp_path / "yaw.toml"
    config.write_text("[graph]\nembed_batch_chars = 2048\n", encoding="utf-8")
    with pytest.raises(YawRuntimeError, match="embed_batch_chars is retired"):
        load_config(config)


def test_embedding_settings_have_one_authoritative_section(tmp_path: Path) -> None:
    config = tmp_path / "yaw.toml"
    config.write_text("[ingestion]\nembed_batch_size = 3\n[inference]\nembed_max_in_flight = 1\n", encoding="utf-8")
    cfg = load_config(config)
    assert cfg.embed_batch_size == 3
    assert cfg.embed_max_in_flight == 1
    for key in ("embed_batch_size", "embed_max_in_flight"):
        config.write_text(f"[graph]\n{key} = 4\n", encoding="utf-8")
        with pytest.raises(YawRuntimeError, match="belongs in"):
            load_config(config)


@pytest.mark.parametrize("batch_size", [1, 3, 70])
def test_native_pipeline_batch_size_is_configured(tmp_path: Path, batch_size: int) -> None:
    with _wire_server(embed_dim=8) as (_srv, state):
        cfg = replace(
            _make_http_cfg(tmp_path, base_url=state["base_url"], embedding_model="batch-model"),
            chunk_size=1000,
            embed_batch_size=batch_size,
        )
        assert cfg.corpus_root is not None and cfg.db_path is not None
        cfg.corpus_root.mkdir(parents=True)
        (cfg.corpus_root / "long.txt").write_text("\n\n".join(f"Paragraph {i}: " + "routing " * 90 for i in range(80)))
        pieces = chunk_file_content(
            "long.txt",
            (cfg.corpus_root / "long.txt").read_text(),
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
            min_chunk_size=cfg.min_chunk_size,
        )
        session = start_pipeline(cfg, embed_fn=DspyBatchEmbedder(cfg), live=False)
        try:
            update_pipeline_once(session)
            with _open_ro(cfg.db_path) as conn:
                assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == len(pieces)
        finally:
            close_pipeline(session)
        requests = [r[2]["input"] for r in state["requests"] if r[0].endswith("/embeddings") and r[2] is not None]
    assert sum(map(len, requests)) == len(pieces)
    assert max(map(len, requests)) <= batch_size
    assert all(len(text.encode("utf-8")) <= 1100 for batch in requests for text in batch)
    if batch_size > 1:
        assert max(map(len, requests)) > 1
    if batch_size > 64:
        assert max(map(len, requests)) > 64


def test_batch_size_changes_only_http_grouping_not_chunks(tmp_path: Path) -> None:
    payloads: list[Counter[str]] = []
    snapshots: list[list[Any]] = []
    with _wire_server(embed_dim=8) as (_srv, state):
        for batch_size in (1, 16):
            state["requests"].clear()
            cfg = replace(
                _make_http_cfg(
                    tmp_path / str(batch_size), base_url=state["base_url"], embedding_model="grouping-model"
                ),
                chunk_size=1000,
                embed_batch_size=batch_size,
            )
            assert cfg.corpus_root is not None and cfg.db_path is not None
            cfg.corpus_root.mkdir(parents=True)
            for title in ("Interviewer workload", "Proxy timer skew"):
                body = "\n\n".join(
                    f"Section {i}: " + "Distinct evidence with café, 漢字 and 🧠. " * 20 for i in range(24)
                )
                (cfg.corpus_root / f"{title}.md").write_text(f"# {title}\n\n{body}", encoding="utf-8")
            session = start_pipeline(cfg, embed_fn=DspyBatchEmbedder(cfg), live=False)
            try:
                update_pipeline_once(session)
                with _open_ro(cfg.db_path) as conn:
                    snapshots.append(conn.execute("SELECT * FROM chunks ORDER BY chunk_id").fetchall())
            finally:
                close_pipeline(session)
            requests = [r[2]["input"] for r in state["requests"] if r[0].endswith("/embeddings") and r[2] is not None]
            payloads.append(Counter(text for batch in requests for text in batch))
            assert max(map(len, requests)) <= batch_size
            if batch_size == 16:
                assert max(map(len, requests)) > 1
    # Exact on-wire text (including title/prefix), IDs, spans, features and vectors.
    assert sum(payloads[0].values()) > 16
    assert payloads[0] == payloads[1]
    assert snapshots[0] == snapshots[1]


@pytest.mark.parametrize("max_in_flight", [1, 2])
def test_http_concurrency_is_shared_by_queries_and_ingestion(tmp_path: Path, max_in_flight: int) -> None:
    release = threading.Event()
    with _wire_server(embed_dim=8, embed_gate=release) as (_srv, state):
        cfg = replace(
            _make_http_cfg(tmp_path, base_url=state["base_url"], embedding_model="concurrency-model"),
            embed_batch_size=2,
            embed_max_in_flight=max_in_flight,
        )
        assert cfg.corpus_root is not None
        cfg.corpus_root.mkdir(parents=True)
        for i in range(8):
            (cfg.corpus_root / f"note{i}.txt").write_text(f"Routing example {i}.\n", encoding="utf-8")
        embed = DspyBatchEmbedder(cfg)
        session = start_pipeline(cfg, embed_fn=embed, live=False)
        try:
            with ThreadPoolExecutor(max_workers=5) as pool:
                futures = [pool.submit(update_pipeline_once, session)]
                futures.extend(pool.submit(embed, [format_query_for_embedding(f"Question {i}")]) for i in range(4))
                try:
                    deadline = time.monotonic() + 10.0
                    while time.monotonic() < deadline and state["in_flight"] < max_in_flight:
                        time.sleep(0.01)
                    assert state["in_flight"] >= max_in_flight
                finally:
                    release.set()
                for future in futures:
                    future.result(timeout=20)
        finally:
            release.set()
            close_pipeline(session)
        assert state["peak"] == max_in_flight

        # Shared cap also holds when async PipelineEmbedder.invoke and concurrent DspyBatchEmbedder.acall race
        async def _verify_async_shared_cap() -> None:
            gate = threading.Event()
            with _wire_server(embed_dim=8, embed_gate=gate) as (_asrv, astate):
                acfg = replace(
                    _make_http_cfg(tmp_path / "async_cap", base_url=astate["base_url"], embedding_model="c-async"),
                    embed_batch_size=2,
                    embed_max_in_flight=max_in_flight,
                )
                assert acfg.corpus_root is not None
                acfg.corpus_root.mkdir(parents=True)
                shared = DspyBatchEmbedder(acfg)
                pe = PipelineEmbedder(shared, batch_size=2, max_in_flight=max_in_flight * 2)
                try:
                    t_ing = asyncio.create_task(pe.invoke([f"doc {k}" for k in range(6)]))
                    t_q = asyncio.create_task(shared.acall([f"query {k}" for k in range(6)]))
                    deadline = time.monotonic() + 10.0
                    while time.monotonic() < deadline and astate["in_flight"] < max_in_flight:
                        await asyncio.sleep(0.01)
                    assert astate["in_flight"] == max_in_flight
                    gate.set()
                    await t_ing
                    await t_q
                finally:
                    gate.set()
                    await pe.aclose()
                assert astate["peak"] == max_in_flight

        asyncio.run(_verify_async_shared_cap())


def test_model_change_invalidates_memo_cache(tmp_path: Path) -> None:
    active_vec = [np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)]

    with _wire_server(embed_dim=4, embed_vec_fn=lambda _t: active_vec[0]) as (_srv, state):
        cfg_a = _make_http_cfg(tmp_path, base_url=state["base_url"], embedding_model="model-a")
        assert cfg_a.corpus_root is not None and cfg_a.db_path is not None
        cfg_a.corpus_root.mkdir(parents=True)
        (cfg_a.corpus_root / "alpha.md").write_text(
            "# Alpha Note\nSignal routing across photonic waveguide couplers stays deterministic.\n",
            encoding="utf-8",
        )

        s1 = start_pipeline(cfg_a, embed_fn=DspyBatchEmbedder(cfg_a), live=False)
        try:
            update_pipeline_once(s1)
        finally:
            close_pipeline(s1)

        calls_a = [
            r[2]
            for r in state["requests"]
            if r[2] is not None and r[2].get("model") == "model-a" and any("waveguide" in t for t in r[2]["input"])
        ]
        assert len(calls_a) == 1
        with _open_ro(cfg_a.db_path) as conn:
            blob_a = conn.execute("SELECT embedding_f16 FROM chunks").fetchone()[0]
            assert np.allclose(np.frombuffer(blob_a, dtype="<f2").astype(np.float32), [1.0, 0.0, 0.0, 0.0], atol=1e-3)
            assert conn.execute("SELECT embedding_model FROM rabitq_index WHERE id = 1").fetchone()[0] == "model-a"

        count_before_b = len(state["requests"])
        active_vec[0] = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        cfg_b = _make_http_cfg(tmp_path, base_url=state["base_url"], embedding_model="model-b")
        s2 = start_pipeline(cfg_b, embed_fn=DspyBatchEmbedder(cfg_b), live=False)
        try:
            update_pipeline_once(s2)
        finally:
            close_pipeline(s2)

        calls_b = [
            r[2]
            for r in state["requests"][count_before_b:]
            if r[2] is not None and r[2].get("model") == "model-b" and any("waveguide" in t for t in r[2]["input"])
        ]
        assert len(calls_b) == 1
        assert cfg_b.db_path is not None
        with _open_ro(cfg_b.db_path) as conn:
            blob_b = conn.execute("SELECT embedding_f16 FROM chunks").fetchone()[0]
            assert np.allclose(np.frombuffer(blob_b, dtype="<f2").astype(np.float32), [0.0, 1.0, 0.0, 0.0], atol=1e-3)
            assert conn.execute("SELECT embedding_model FROM rabitq_index WHERE id = 1").fetchone()[0] == "model-b"


def test_restart_memo_hit_with_DspyBatchEmbedder(tmp_path: Path) -> None:
    with _wire_server(embed_dim=8) as (_srv, state):
        cfg = _make_http_cfg(tmp_path, base_url=state["base_url"], embedding_model="model-a")
        assert cfg.corpus_root is not None and cfg.db_path is not None
        cfg.corpus_root.mkdir(parents=True)
        (cfg.corpus_root / "alpha.md").write_text(
            "# Alpha Note\nIncremental memo hits must survive restarts across new DSPy embedders.\n",
            encoding="utf-8",
        )

        s1 = start_pipeline(cfg, embed_fn=DspyBatchEmbedder(cfg), live=False)
        try:
            update_pipeline_once(s1)
        finally:
            close_pipeline(s1)

        calls_after_first = state["embeddings"]
        assert calls_after_first > 0
        with _open_ro(cfg.db_path) as conn:
            rows_first = conn.execute(
                "SELECT chunk_id, rel_path, embedding_f16 FROM chunks ORDER BY chunk_id"
            ).fetchall()
            fts_first = conn.execute(
                "SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH 'memo' ORDER BY rowid"
            ).fetchall()
            assert rows_first and fts_first

        # Fresh start_pipeline + DspyBatchEmbedder on existing 5-table schema
        s2 = start_pipeline(cfg, embed_fn=DspyBatchEmbedder(cfg), live=False)
        try:
            update_pipeline_once(s2)
        finally:
            close_pipeline(s2)

        assert state["embeddings"] == calls_after_first
        with _open_ro(cfg.db_path) as conn:
            rows_second = conn.execute(
                "SELECT chunk_id, rel_path, embedding_f16 FROM chunks ORDER BY chunk_id"
            ).fetchall()
            fts_second = conn.execute(
                "SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH 'memo' ORDER BY rowid"
            ).fetchall()
            assert rows_second == rows_first
            assert fts_second == fts_first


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
        assert conn.execute("SELECT n_chunks FROM rabitq_index WHERE id = 1").fetchone()[0] == 1


@contextlib.contextmanager
def _keepalive_embed_server() -> Generator[tuple[int, dict[str, Any]]]:
    lock = threading.Lock()
    stats: dict[str, Any] = {"tcp_conns": 0, "requests": []}

    class _KeepAliveHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        @override
        def setup(self) -> None:
            with lock:
                stats["tcp_conns"] += 1
            super().setup()

        @override
        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            raw_in = payload["input"]
            texts = [raw_in] if isinstance(raw_in, str) else [str(x) for x in raw_in]
            with lock:
                stats["requests"].append(
                    {"model": payload.get("model"), "encoding_format": payload.get("encoding_format"), "texts": texts}
                )
            vecs = (_hash_embed(texts, dim=8) * 3.0).astype(np.float32)
            items = [
                {
                    "object": "embedding",
                    "index": i,
                    "embedding": (
                        base64.b64encode(vecs[i].astype("<f4").tobytes()).decode("ascii")
                        if "b64" in texts[i]
                        else vecs[i].tolist()
                    ),
                }
                for i in reversed(range(len(texts)))
            ]
            body = json.dumps(
                {
                    "object": "list",
                    "data": items,
                    "model": str(payload.get("model", "")),
                    "usage": {"prompt_tokens": len(texts), "total_tokens": len(texts)},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _KeepAliveHandler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield port, stats
    finally:
        server.shutdown()
        server.server_close()


def test_dspy_batch_embedder_pooled_keepalive_waves_azure_and_aclose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _keepalive_embed_server() as (port, stats):
        cfg = replace(
            _make_http_cfg(tmp_path / "pooled", base_url=f"http://127.0.0.1:{port}/v1", embedding_model="pooled-model"),
            embed_batch_size=2,
        )
        embedder = DspyBatchEmbedder(cfg)

        async def _run_pooled() -> None:
            for i in range(10):
                out = await embedder.acall([f"seq-{i}"])
                assert out.shape == (1, 8)
            assert stats["tcp_conns"] == 1
            assert len(stats["requests"]) == 10
            assert all(r["model"] == "pooled-model" for r in stats["requests"])
            assert all(r["encoding_format"] == "base64" for r in stats["requests"])

            # Verify batch_size slicing + reversed index sorting + base64 decode on pooled client
            sliced = await embedder.acall(["s0", "s1-b64", "s2"])
            assert np.allclose(sliced, _hash_embed(["s0", "s1-b64", "s2"], dim=8), atol=1e-5)
            assert sorted(r["texts"] for r in stats["requests"][-2:]) == sorted([["s0", "s1-b64"], ["s2"]])

            await asyncio.gather(*(embedder.acall([f"w1-{i}"]) for i in range(32)))
            threads_after_w1 = {t.name for t in threading.enumerate() if t.name.startswith("asyncio_")}
            await asyncio.gather(*(embedder.acall([f"w2-{i}"]) for i in range(32)))
            threads_after_w2 = {t.name for t in threading.enumerate() if t.name.startswith("asyncio_")}
            assert threads_after_w2 - threads_after_w1 == set()

            assert embedder._async_client is not None
            orig_close = embedder._async_client.close
            closed_calls = 0

            async def _spy_close() -> None:
                nonlocal closed_calls
                closed_calls += 1
                await orig_close()

            monkeypatch.setattr(embedder._async_client, "close", _spy_close)
            await embedder.aclose()
            assert closed_calls == 1
            assert embedder._async_client is None

        asyncio.run(_run_pooled())

    # Azure provider fallback routes through self._embedder.acall and normalizes batch
    az_cfg = replace(
        _make_http_cfg(tmp_path / "azure", base_url="http://127.0.0.1:1/v1", embedding_model="az-deploy"),
        provider="azure",
    )
    az_embedder = DspyBatchEmbedder(az_cfg)
    az_calls: list[list[str]] = []

    async def _fake_az_acall(texts: list[str]) -> NDArray[np.float32]:
        az_calls.append(list(texts))
        return np.array([[3.0, 4.0] for _ in texts], dtype=np.float32)

    monkeypatch.setattr(az_embedder._embedder, "acall", _fake_az_acall)
    az_out = asyncio.run(az_embedder.acall(["hello", "world"]))
    assert az_calls == [["hello", "world"]]
    assert np.allclose(az_out, np.array([[0.6, 0.8], [0.6, 0.8]], dtype=np.float32), atol=1e-6)
    asyncio.run(az_embedder.aclose())


@pytest.mark.parametrize(
    ("doc_text", "expected_title"),
    [
        ("# H1 Heading\nBody text.\n", "H1 Heading"),
        ("## H2 Heading\nBody text.\n", "H2 Heading"),
        ("### H3 Heading\nBody text.\n", "H3 Heading"),
        ("#### H4 Heading\nBody text.\n", "H4 Heading"),
        ("##### H5 Heading\nBody text.\n", "H5 Heading"),
        ("###### H6 Heading\nBody text.\n", "H6 Heading"),
        ("## Closing ##\nBody text.\n", "Closing"),
        ("Setext Root\n===========\n\nBody text.\n", "Setext Root"),
        ("Setext Sub\n----------\n\nBody text.\n", "Setext Sub"),
        ("# [RFC-12] Tagged Header\nBody text.\n", "Tagged Header"),
        ("## Trailing Sep :\nBody text.\n", "Trailing Sep"),
        ("# Alpha \u2014 Bridge\nBody text.\n", "Alpha - Bridge"),
        ("# Alpha \u2013 Bridge\nBody text.\n", "Alpha - Bridge"),
        ("# Lone Title", "Lone Title"),
    ],
)
def test_ast_heading_normalization_variants(doc_text: str, expected_title: str) -> None:
    pieces = chunk_file_content("variant.md", doc_text, chunk_size=200, chunk_overlap=20, min_chunk_size=1)
    assert len(pieces) == 1
    assert pieces[0].title == expected_title
    assert pieces[0].ast_island_start == 1
    assert pieces[0].ast_island_end == len(doc_text.splitlines())


def test_ast_nested_walkup_fences_quotes_and_continuation() -> None:
    nested_md = (
        "# Doc Root\n\n"
        "Intro paragraph establishing document root context with enough characters.\n\n"
        "## Sec A\n\n"
        "Body A describes primary section alpha mechanisms in clear detail here.\n\n"
        "### Sub A1\n\n"
        "Sub body continues section alpha inside nested subsection A1 clearly.\n\n"
        "## Sec B\n\n"
        "Body B starts an independent second section.\n"
    )
    nested_chunks = chunk_file_content("nested.md", nested_md, chunk_size=110, chunk_overlap=15, min_chunk_size=10)
    assert len(nested_chunks) == 4
    c_intro, c_sec_a, c_sub_a1, c_sec_b = nested_chunks
    assert c_intro.title == "Doc Root"
    assert c_intro.ast_island_start == 1 and c_intro.ast_island_end < 5
    assert c_sec_a.title == "Sec A"
    assert c_sub_a1.title == "Sec A"
    assert c_sec_a.ast_island_start == c_sub_a1.ast_island_start == 5
    assert 11 <= c_sec_a.ast_island_end == c_sub_a1.ast_island_end < 13
    assert c_sec_b.title == "Sec B"
    assert c_sec_b.ast_island_start == 13

    immune_md = (
        "# Enclosing Section\n\n"
        "Intro paragraph inside enclosing section.\n\n"
        "```python\n"
        "# fake comment\n"
        "def inner():\n"
        "    payload = 'inside fenced code block padding for multi chunk split'\n"
        "    return payload\n"
        "```\n\n"
        "    # indented fake heading\n"
        "    indented_line_one = 'indented code block body spanning line one'\n"
        "    indented_line_two = 'indented code block body spanning line two'\n\n"
        "> # quote\n"
        "> blockquote text line one inside markdown quote block.\n"
        "> blockquote text line two continuing quote block.\n\n"
        "- # list\n"
        "  list item body line one continuing inside bullet.\n"
        "  list item body line two continuing inside bullet.\n\n"
        "---\n\n"
        "Trailing paragraph after horizontal rule.\n"
    )
    immune_chunks = chunk_file_content("immune.md", immune_md, chunk_size=120, chunk_overlap=10, min_chunk_size=10)
    assert len(immune_chunks) >= 7
    forbidden_titles = {"fake comment", "def inner()", "def inner():", "indented fake heading", "quote", "list", "---"}
    for piece in immune_chunks:
        assert piece.title == "Enclosing Section"
        assert piece.title not in forbidden_titles

    cont_md = (
        "## Large Section\n\n"
        + "\n\n".join(
            f"Paragraph {i}: detailed engineering evidence block {i} with distinct content." for i in range(1, 6)
        )
        + "\n\n## Next Section\n\nSeparate body.\n"
    )
    cont_chunks = chunk_file_content("cont.md", cont_md, chunk_size=140, chunk_overlap=15, min_chunk_size=10)
    large_chunks = [c for c in cont_chunks if c.start_line < 13]
    next_chunks = [c for c in cont_chunks if c.start_line >= 13]
    assert len(large_chunks) >= 4 and len(next_chunks) == 1
    island_bounds = {(c.ast_island_start, c.ast_island_end) for c in large_chunks}
    assert len(island_bounds) == 1
    es, ee = next(iter(island_bounds))
    assert es == 1 and 11 <= ee < 13
    assert all(c.title == "Large Section" for c in large_chunks)
    assert next_chunks[0].title == "Next Section"
    assert next_chunks[0].ast_island_start == 13


def test_ast_python_walkup_and_headingless_fingerprint_and_app_name(tmp_path: Path) -> None:
    worker_py = (
        "class Worker:\n"
        "    def run(self, items):\n"
        "        if items:\n"
        "            for item in items:\n"
        "                alpha = item + 100\n"
        "                beta = alpha + 200\n"
        "                gamma = beta + 300\n"
        "                yield gamma\n\n"
        "    def stop(self):\n"
        "        return True\n"
    )
    py_chunks = chunk_file_content("worker.py", worker_py, chunk_size=110, chunk_overlap=10, min_chunk_size=10)
    cont_py = [c for c in py_chunks if "yield gamma" in c.body]
    assert len(cont_py) == 1
    run_cont = cont_py[0]
    assert run_cont.title.startswith("def run")
    assert "if " not in run_cont.title and "for " not in run_cont.title and "Worker" not in run_cont.title
    assert run_cont.ast_island_start == 2 and 8 <= run_cont.ast_island_end < 10

    plain_text = (
        "First plain paragraph with no headings anywhere in file.\n\n"
        "Second plain paragraph long enough to force a second chunk in plain file.\n\n"
        "Third plain paragraph closing the unheaded file.\n"
    )
    total_lines = len(plain_text.splitlines())
    for fname in ("plain.txt", "nohead.md"):
        plain_chunks = chunk_file_content(fname, plain_text, chunk_size=90, chunk_overlap=10, min_chunk_size=10)
        assert len(plain_chunks) >= 3
        lines = plain_text.splitlines()
        for piece in plain_chunks:
            assert piece.title == ""
            assert piece.ast_island_start == piece.start_line
            assert piece.ast_island_end == piece.end_line
            if piece.start_line > 1:
                assert (piece.ast_island_start, piece.ast_island_end) != (1, 1)
                assert (piece.ast_island_start, piece.ast_island_end) != (1, total_lines)
            raw_slice = "\n".join(lines[piece.start_line - 1 : piece.end_line])
            assert piece.source_hash == fingerprint_str(raw_slice).hex()
            assert piece.source_hash != hashlib.sha256(raw_slice.encode("utf-8")).hexdigest()

    cfg = _make_cfg(tmp_path, chunk_size=140, chunk_overlap=15, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "plain.txt").write_text("Plain body line without any heading.\n", encoding="utf-8")
    (cfg.corpus_root / "sections.md").write_text(
        "# Doc Title\n\n## Alpha Section\n\n"
        + "\n\n".join(f"Section line {i} with detailed orbital booster data." for i in range(1, 5))
        + "\n",
        encoding="utf-8",
    )
    seen_inputs: list[str] = []

    def cap_embed(texts: list[str]) -> NDArray[np.float32]:
        seen_inputs.extend(texts)
        return _hash_embed(texts, dim=16)

    session = start_pipeline(cfg, embed_fn=cap_embed, live=False)
    try:
        expected_app = f"yaw_{fingerprint_str(cfg.db_path.resolve().as_posix()).hex()[:12]}"
        legacy_app = f"yaw_{hashlib.sha256(cfg.db_path.resolve().as_posix().encode('utf-8')).hexdigest()[:12]}"
        assert session.resolved_app == expected_app
        assert session.resolved_app != legacy_app
        update_pipeline_once(session)
    finally:
        close_pipeline(session)

    assert any(s == "title: none | text: Plain body line without any heading." for s in seen_inputs)
    assert any(s.startswith("title: Alpha Section | text: Section line") for s in seen_inputs)
    with _open_ro(cfg.db_path) as conn:
        sec_rows = conn.execute(
            "SELECT chunk_id, source_hash, start_line, end_line, ast_island_start, ast_island_end, title "
            "FROM chunks WHERE rel_path = 'sections.md' ORDER BY start_line"
        ).fetchall()
        sec_lines = (cfg.corpus_root / "sections.md").read_text(encoding="utf-8").splitlines()
        assert len(sec_rows) >= 2
        for _cid, s_hash, sl, el, _is, _ie, title in sec_rows:
            assert s_hash == fingerprint_str("\n".join(sec_lines[sl - 1 : el])).hex()
            if sl >= 3:
                assert title == "Alpha Section"
        fts_sec = conn.execute(
            "SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH 'title : \"alpha section\"'"
        ).fetchall()
        assert {r[0] for r in fts_sec} == {r[0] for r in sec_rows if r[6] == "Alpha Section"}


def test_ast_top_down_opening_anchor_decorators_nonoverlap_and_single_parse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    multi_py = (
        "def resolve_corpus_path(root: str, rel: str) -> str:\n"
        '    norm = rel.replace("\\\\", "/")\n'
        '    if norm.startswith("/"):\n'
        '        raise ValueError("abs")\n'
        "    return root + '/' + norm\n\n\n"
        "@dataclass(frozen=True, slots=True)\n"
        "class ChunkPointer:\n"
        '    """Zero-copy provenance pointer."""\n\n'
        "    chunk_id: int\n"
        "    rel_path: str\n"
        "    start_line: int\n"
        "    end_line: int\n\n"
        "    @property\n"
        "    def span_label(self) -> str:\n"
        '        return f"{self.rel_path}:{self.start_line}-{self.end_line}"\n'
    )
    py_chunks = chunk_file_content("types_like.py", multi_py, chunk_size=320, chunk_overlap=0, min_chunk_size=10)
    assert len(py_chunks) == 2
    c0, c1 = py_chunks
    assert c0.title.startswith("def resolve_corpus_path")
    assert c1.title == "class ChunkPointer"
    assert c0.ast_island_end < c1.start_line
    assert (tmp_path / "types_like.py").write_text(multi_py, encoding="utf-8") > 0
    ptr1 = ChunkPointer(
        chunk_id=c1.chunk_id,
        rel_path="types_like.py",
        source_hash=c1.source_hash,
        start_line=c1.start_line,
        end_line=c1.end_line,
        char_start=c1.char_start,
        char_end=c1.char_end,
        ast_island_start=c1.ast_island_start,
        ast_island_end=c1.ast_island_end,
        title=c1.title,
    )
    hp1 = hydrate_passage(ptr1, tmp_path)
    assert not hp1.stale_on_disk
    assert hp1.text.startswith("@dataclass(frozen=True, slots=True)\nclass ChunkPointer:")
    assert not hp1.text.startswith("def span_label")
    assert not hp1.text.startswith("class ChunkPointer\n@dataclass")

    deco_py = (
        "class C:\n"
        "    def alpha(self):\n"
        "        return 1\n\n"
        "    @property\n"
        "    def span_label(self) -> str:\n"
        "        if True:\n"
        '            return "x"\n'
        '        return "y"\n'
    )
    deco_chunks = chunk_file_content("deco.py", deco_py, chunk_size=120, chunk_overlap=0, min_chunk_size=10)
    assert len(deco_chunks) == 2
    assert deco_chunks[1].title.startswith("def span_label")
    assert "class C" not in deco_chunks[1].title

    multi_sec_md = "# Main Doc\n\n## Section One\nFirst body.\n\n## Section Two\nSecond body.\n"
    single_md = chunk_file_content("main.md", multi_sec_md, chunk_size=400, chunk_overlap=0, min_chunk_size=10)
    assert len(single_md) == 1 and single_md[0].title == "Main Doc"

    foundational_md = (
        "# YAW Foundations\n\n## 1. Purpose\nBody text describing zero-LLM retrieval.\n\n## 2. Scope\nSecondary body.\n"
    )
    found_chunks = chunk_file_content(
        "FOUNDATIONAL.md", foundational_md, chunk_size=85, chunk_overlap=0, min_chunk_size=10
    )
    assert found_chunks[0].title == "YAW Foundations"

    const_py = "CONST_A = 1\nCONST_B = 2\n\ndef first(x):\n    return x + 1\n\ndef second(y):\n    return y + 2\n"
    const_chunks = chunk_file_content("const.py", const_py, chunk_size=400, chunk_overlap=0, min_chunk_size=10)
    assert len(const_chunks) == 1 and const_chunks[0].title == "def first(x)"

    ff_md = "First line\x0cwith form feed and\u2028unicode sep.\n\n## After Break\n\nBody text here.\n"
    (tmp_path / "ff.md").write_text(ff_md, encoding="utf-8")
    ff_chunks = chunk_file_content("ff.md", ff_md, chunk_size=55, chunk_overlap=0, min_chunk_size=10)
    assert len(ff_chunks) == 2
    ff_lines = split_lf_lines(ff_md)
    assert ff_chunks[0].start_line == 1 and ff_chunks[0].end_line == 1 and ff_chunks[0].title == ""
    assert ff_chunks[1].start_line == 3 and ff_chunks[1].end_line == 5 and ff_chunks[1].title == "After Break"
    for piece in ff_chunks:
        raw_slice = "\n".join(ff_lines[piece.start_line - 1 : piece.end_line])
        assert piece.source_hash == fingerprint_str(raw_slice).hex()
        hp_ff = hydrate_passage(
            ChunkPointer(
                chunk_id=piece.chunk_id,
                rel_path="ff.md",
                source_hash=piece.source_hash,
                start_line=piece.start_line,
                end_line=piece.end_line,
                char_start=piece.char_start,
                char_end=piece.char_end,
                ast_island_start=piece.ast_island_start,
                ast_island_end=piece.ast_island_end,
                title=piece.title,
            ),
            tmp_path,
        )
        assert not hp_ff.stale_on_disk and hp_ff.text == piece.body

    parse_calls = 0
    orig_code_source = pipeline_flow.CodeSource

    def counted_code_source(text: str, language: str | None = None) -> Any:
        nonlocal parse_calls
        parse_calls += 1
        return orig_code_source(text, language=language)

    monkeypatch.setattr(pipeline_flow, "CodeSource", counted_code_source)
    for fname, sample in (
        ("single.md", "# Lone Title"),
        ("multi.md", multi_sec_md),
        ("worker.py", deco_py),
    ):
        parse_calls = 0
        chunk_file_content(fname, sample, chunk_size=200, chunk_overlap=10, min_chunk_size=1)
        assert parse_calls == 1


def test_render_ranges_probe_bounded_and_binary_search_frontmatter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import cocoindex.ops.code as coco_code

    assert pipeline_flow.render_match is coco_code.render_match
    render_calls = 0
    orig_render_match = pipeline_flow.render_match

    def counted_render_match(source: Any, match: Any) -> Any:
        nonlocal render_calls
        render_calls += 1
        return orig_render_match(source, match)

    monkeypatch.setattr(pipeline_flow, "render_match", counted_render_match)

    plain_40 = "\n".join(f"CONST_{i:02d} = {i}" for i in range(40)) + "\n"
    plain_chunks = chunk_file_content("plain.py", plain_40, chunk_size=2000, chunk_overlap=0, min_chunk_size=10)
    assert len(plain_chunks) == 1
    assert plain_chunks[0].title == ""
    assert render_calls <= 2

    render_calls = 0
    frontmatter_md = (
        "---\n"
        "sources:\n"
        "  - alpha.md\n"
        "  - beta.md\n"
        "tags: [orbital, valve]\n"
        "---\n\n"
        "# Card Heading\n\n"
        "Card summary body text.\n"
    )
    fm_chunks = chunk_file_content("card.md", frontmatter_md, chunk_size=600, chunk_overlap=0, min_chunk_size=10)
    assert len(fm_chunks) == 1 and fm_chunks[0].title == "Card Heading"
    assert render_calls <= 8

    render_calls = 0
    consts_and_defs = (
        "\n".join(f"K_{i:02d} = {i}" for i in range(12))
        + "\n\ndef first(x):\n    y = x + 1\n    return y\n\ndef second(z):\n    w = z + 2\n    return w\n"
    )
    def_chunks = chunk_file_content("mods.py", consts_and_defs, chunk_size=800, chunk_overlap=0, min_chunk_size=10)
    assert len(def_chunks) == 1 and def_chunks[0].title == "def first(x)"
    assert render_calls <= 10

    trailing_eof_md = "# Root\n\nIntro paragraph.\n\n## Trailing Section\n"
    eof_chunks = chunk_file_content(
        "trailing_eof.md", trailing_eof_md, chunk_size=30, chunk_overlap=0, min_chunk_size=1
    )
    assert len(eof_chunks) == 2
    assert eof_chunks[0].title == "Root"
    assert eof_chunks[1].title == "Trailing Section"
    assert eof_chunks[1].ast_island_start == 5 and eof_chunks[1].ast_island_end == 5

    mid_empty_md = "# Root\n\nIntro paragraph.\n\n## Empty Section\n\n## Next Section\n\nBody of next section.\n"
    mid_chunks = chunk_file_content("mid_empty.md", mid_empty_md, chunk_size=30, chunk_overlap=0, min_chunk_size=1)
    assert [(c.start_line, c.end_line, c.ast_island_start, c.ast_island_end, c.title) for c in mid_chunks[:3]] == [
        (1, 3, 1, 3, "Root"),
        (5, 5, 5, 5, "Empty Section"),
        (7, 7, 7, 9, "Next Section"),
    ]

    render_calls = 0
    deco_class_py = (
        "class W:\n"
        "    def alpha(self):\n"
        "        return 0\n\n"
        "    @d1\n"
        "    @d2\n"
        "    @d3\n"
        "    def beta(self, x):\n"
        "        return x + 1\n"
    )
    deco_chunks = chunk_file_content("w.py", deco_class_py, chunk_size=90, chunk_overlap=0, min_chunk_size=10)
    assert [(c.start_line, c.end_line, c.ast_island_start, c.ast_island_end, c.title) for c in deco_chunks] == [
        (1, 3, 1, 3, "class W"),
        (5, 9, 5, 9, "def beta(self, x)"),
    ]
    assert render_calls <= 12

    render_calls = 0
    multi_sec_intro_md = (
        "# Doc Root\n\n"
        "Lead overview paragraph padding so the root chunk closes cleanly before intro lines.\n\n"
        "Intro line 1.\n"
        "Intro line 2.\n"
        "Intro line 3.\n"
        "Intro line 4.\n\n"
        "## Sec A\n\n"
        "Alpha body.\n\n"
        "## Sec B\n\n"
        "Beta body.\n"
    )
    intro_sec_chunks = chunk_file_content(
        "intro_sec.md", multi_sec_intro_md, chunk_size=120, chunk_overlap=0, min_chunk_size=10
    )
    assert [(c.start_line, c.end_line, c.ast_island_start, c.ast_island_end, c.title) for c in intro_sec_chunks] == [
        (1, 3, 1, 3, "Doc Root"),
        (5, 16, 5, 16, "Sec A"),
    ]
    assert render_calls <= 12

    nested_py = (
        "def big_func(x):\n"
        "    a = x + 1\n"
        "    b = a * 2\n\n"
        "    def inner_helper(y):\n"
        "        return y + 10\n\n"
        "    return inner_helper(b) + 1\n"
    )
    nested_chunks = chunk_file_content("nested.py", nested_py, chunk_size=60, chunk_overlap=0, min_chunk_size=10)
    assert [(c.start_line, c.end_line, c.ast_island_start, c.ast_island_end, c.title) for c in nested_chunks] == [
        (1, 1, 1, 3, "def big_func(x)"),
        (2, 3, 1, 3, "def big_func(x)"),
        (5, 6, 5, 6, "def inner_helper(y)"),
        (8, 8, 8, 8, "def big_func(x)"),
    ]
    nested_dir = tmp_path / "nested_hydrate"
    nested_dir.mkdir()
    (nested_dir / "nested.py").write_text(nested_py, encoding="utf-8")
    tail_c = nested_chunks[3]
    tail_ptr = ChunkPointer(
        chunk_id=tail_c.chunk_id,
        rel_path=tail_c.rel_path,
        source_hash=tail_c.source_hash,
        start_line=tail_c.start_line,
        end_line=tail_c.end_line,
        char_start=tail_c.char_start,
        char_end=tail_c.char_end,
        ast_island_start=tail_c.ast_island_start,
        ast_island_end=tail_c.ast_island_end,
        title=tail_c.title,
    )
    assert hydrate_passage(tail_ptr, nested_dir, include_island=True).text == (
        "def big_func(x)\n    return inner_helper(b) + 1"
    )

    render_calls = 0
    mid_decl_py = (
        "# c1 comment padding line\n"
        "# c2 comment padding line\n"
        "# c3 comment padding line\n"
        "# c4 comment padding line\n"
        "def beta(self, x):\n"
        "    return x + 1\n"
        "AFTER = 42\n"
    )
    mid_decl_chunks = chunk_file_content("mid_decl.py", mid_decl_py, chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert len(mid_decl_chunks) == 1 and mid_decl_chunks[0].title == "def beta(self, x)"
    assert render_calls <= 12

    miss_py = (
        "\n".join(f"CONST_{i:02d} = {i}" for i in range(13))
        + "\ndef missed_func():\n    return 42\n"
        + "\n".join(f"TAIL_{i:02d} = {i}" for i in range(10))
        + "\n"
    )
    miss_chunks = chunk_file_content("miss.py", miss_py, chunk_size=600, chunk_overlap=0, min_chunk_size=10)
    assert len(miss_chunks) == 1 and miss_chunks[0].title == "def missed_func()"


def test_default_excluded_patterns_prune_root_and_nested_cocoindex_dirs(tmp_path: Path) -> None:
    from cocoindex.resources.file import PatternFilePathMatcher

    from yaw.core.config import DEFAULT_EXCLUDED_PATTERNS, DEFAULT_INCLUDED_PATTERNS

    matcher = PatternFilePathMatcher(
        included_patterns=list(DEFAULT_INCLUDED_PATTERNS),
        excluded_patterns=list(DEFAULT_EXCLUDED_PATTERNS),
    )
    for d in (
        ".git",
        ".venv",
        "__pycache__",
        "sub/__pycache__",
        "build",
        "sub/build",
        "dist",
        "sub/dist",
        "pkg.egg-info",
        "src/pkg.egg-info",
        "node_modules",
        "src/node_modules",
    ):
        assert matcher.is_dir_included(Path(d)) is False, d
    for f in (
        ".env",
        "sub/.hidden.py",
        ".venv/lib/mod.py",
        "__pycache__/mod.py",
        "sub/__pycache__/mod.py",
        "build/lib/a.py",
        "sub/build/lib/a.py",
        "dist/out.js",
        "sub/dist/out.js",
        "pkg.egg-info/PKG-INFO.txt",
        "src/pkg.egg-info/top.txt",
        "node_modules/pkg/index.js",
        "src/node_modules/pkg/index.js",
    ):
        assert matcher.is_file_included(Path(f)) is False, f
    for keep in ("keep.py", "sub/keep.md", "src/builder.py", "src/distribution.py"):
        assert matcher.is_file_included(Path(keep)) is True, keep

    corp = tmp_path / "corpus"
    for rel in (
        ".venv/site/a.py",
        "src/node_modules/pkg/index.js",
        "sub/build/out.py",
        "sub/__pycache__/cached.py",
        "keep.py",
        "src/builder.py",
    ):
        p = corp / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# {rel}\ndef fn():\n    return 1\n", encoding="utf-8")

    cfg = _make_cfg(tmp_path)
    assert cfg.db_path is not None
    sess = start_pipeline(cfg, embed_fn=lambda ts: _hash_embed(ts, dim=8), live=False)
    try:
        update_pipeline_once(sess)
    finally:
        close_pipeline(sess)
    with _open_ro(cfg.db_path) as conn:
        rels = sorted({str(r[0]) for r in conn.execute("SELECT rel_path FROM chunks").fetchall()})
    assert rels == ["keep.py", "src/builder.py"]


def test_pipeline_module_dir_and_unknown_attr() -> None:
    exported = dir(yaw_pipeline)
    assert "start_pipeline" in exported
    assert "reconcile_index_tables" in exported
    with pytest.raises(AttributeError):
        _ = yaw_pipeline.nonexistent_pipeline_symbol


def test_embedder_edge_and_failure_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with _wire_server(embed_dim=4, embed_vec_fn=lambda _t: [0.0, 0.0, 0.0, 0.0]) as (_srv, state):
        cfg = _make_http_cfg(tmp_path, base_url=state["base_url"], embedding_model="zero-model")
        dspy_emb = DspyBatchEmbedder(cfg)
        empty_out = dspy_emb([])
        assert empty_out.shape == (0, 0)

        assert np.allclose(normalize_embedding_batch([3.0, 4.0]), [[0.6, 0.8]], atol=1e-6)
        with pytest.raises(YawRuntimeError) as exc_nan:
            normalize_embedding_batch([[np.nan, 1.0]])
        assert exc_nan.value.code == "MODEL_ERROR"

        with pytest.raises(YawRuntimeError) as exc_zero_http:
            dspy_emb(["zero-vector"])
        assert exc_zero_http.value.code == "MODEL_ERROR"

        client = openai.OpenAI(base_url=state["base_url"], api_key="test-token")
        try:
            resp = client.embeddings.create(model="zero-model", input=["one"], encoding_format="base64")
        finally:
            client.close()
        with pytest.raises(YawRuntimeError) as exc_cnt:
            DspyBatchEmbedder._decode_embeddings_response(resp, 2)
        assert exc_cnt.value.code == "MODEL_ERROR"

    async def _exercise_pipeline_embedder() -> None:
        pe_empty = PipelineEmbedder(lambda ts: np.zeros((len(ts), 4), dtype=np.float32), batch_size=4, max_in_flight=1)
        assert await pe_empty._embed_batch([]) == []

        pe_1d = PipelineEmbedder(lambda _ts: np.array([3.0, 4.0], dtype=np.float32), batch_size=4, max_in_flight=1)
        res_1d = await pe_1d._embed_batch(["single"])
        assert len(res_1d) == 1 and np.allclose(res_1d[0], [0.6, 0.8], atol=1e-6)

        pe_short = PipelineEmbedder(lambda _ts: np.ones((1, 4), dtype=np.float32), batch_size=4, max_in_flight=1)
        with pytest.raises(coco.RetryWithSmallerBatch):
            await pe_short._embed_batch(["a", "b"])

        pe_two = PipelineEmbedder(lambda _ts: np.ones((2, 4), dtype=np.float32), batch_size=4, max_in_flight=1)
        with pytest.raises(YawRuntimeError) as exc_single:
            await pe_two._embed_batch(["only-one"])
        assert exc_single.value.code == "MODEL_ERROR"

        pe_nan = PipelineEmbedder(
            lambda _ts: np.array([[np.nan, 1.0]], dtype=np.float32), batch_size=4, max_in_flight=1
        )
        with pytest.raises(YawRuntimeError) as exc_pnan:
            await pe_nan._embed_batch(["a"])
        assert exc_pnan.value.code == "MODEL_ERROR"

        pe_zero = PipelineEmbedder(lambda _ts: np.zeros((1, 4), dtype=np.float32), batch_size=4, max_in_flight=1)
        with pytest.raises(YawRuntimeError) as exc_pzero:
            await pe_zero._embed_batch(["a"])
        assert exc_pzero.value.code == "MODEL_ERROR"

        dims = iter([4, 8])
        pe_drift = PipelineEmbedder(
            lambda ts: np.ones((len(ts), next(dims)), dtype=np.float32), batch_size=4, max_in_flight=1
        )
        assert len(await pe_drift._embed_batch(["first"])) == 1
        with pytest.raises(YawRuntimeError) as exc_drift:
            await pe_drift._embed_batch(["second"])
        assert exc_drift.value.code == "MODEL_ERROR"

    asyncio.run(_exercise_pipeline_embedder())

    with _wire_server(embed_dim=4) as (_srv, state):
        cfg = _make_http_cfg(tmp_path, base_url=state["base_url"], embedding_model="async-model")

        async def _verify_direct_acall() -> None:
            embedder = DspyBatchEmbedder(cfg)

            def _boom_sync(_texts: list[str]) -> NDArray[np.float32]:
                raise AssertionError("PipelineEmbedder must await DspyBatchEmbedder.acall, never sync __call__")

            pe = PipelineEmbedder(embedder, batch_size=2, max_in_flight=1)
            with monkeypatch.context() as mp:
                mp.setattr(embedder, "__call__", _boom_sync)
                try:
                    out = await pe.invoke(["alpha", "beta"])
                    assert len(out) == 2 and all(len(v) == 4 for v in out)
                finally:
                    await pe.aclose()

        asyncio.run(_verify_direct_acall())


def test_flow_bounded_island_and_edge_inputs() -> None:
    assert chunk_file_content("empty.md", "") == ()
    assert chunk_file_content("ws.md", "   \n\t\n  ") == ()
    nbsp_chunks = chunk_file_content(
        "nbsp.txt", "hello\n\n" + ("\u00a0" * 40) + "\n\nworld\n", chunk_size=30, chunk_overlap=0, min_chunk_size=1
    )
    assert [c.body for c in nbsp_chunks] == ["hello", "world"]

    flat_js = chunk_file_content("flat.js", "function f() {\nreturn 1;\n}\n", chunk_size=200, min_chunk_size=1)
    assert len(flat_js) == 1 and flat_js[0].title == "function f()"

    huge_lines = "\n".join(f"line {i:05d}" for i in range(10_050))
    huge_md = f"# Huge Section\n{huge_lines}\n"
    huge_chunks = chunk_file_content("huge.md", huge_md, chunk_size=1000, chunk_overlap=0, min_chunk_size=10)
    assert len(huge_chunks) > 5
    assert all(c.title == "Huge Section" for c in huge_chunks)
    assert all(1 <= (c.ast_island_end - c.ast_island_start + 1) <= 9999 for c in huge_chunks)
    assert any(c.ast_island_start > 1 for c in huge_chunks)

    # Boundary probes on internal frame helpers with real CodeSource & line spans
    py_text = "def f():\n    x = 1\n"
    py_lines = split_lf_lines(py_text)
    py_src = CodeSource(py_text, language=detect_code_language(filename="f.py"))
    py_spans = pipeline_flow._compute_line_positions(py_lines)
    assert pipeline_flow._probe_opening_frames(py_lines, py_spans, py_src, [], 1, is_markdown=False) == []
    assert pipeline_flow._probe_opening_frames(py_lines, py_spans, py_src, [2], 1, is_markdown=False) == [1]
    assert pipeline_flow._probe_code_candidates(py_lines, [py_spans[0], None], py_src, [1, 2], 1) is None

    md_text = "# Heading\nBody line.\n"
    md_lines = split_lf_lines(md_text)
    md_src = CodeSource(md_text, language=detect_code_language(filename="f.md"))
    assert pipeline_flow._probe_markdown_candidates(md_lines, [None, None], md_src, [1, 2], 1) is None


def test_targets_edge_and_schema_reconcile(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Invalid SQLite identifier"):
        pipeline_targets.validate_identifier("bad-table!")

    pipeline_targets._bump_sink_tracker(coco.ContextProvider())

    empty_mgr = open_managed_db(tmp_path / "empty.db")
    try:
        corpus_dir = tmp_path / "corpus"
        corpus_dir.mkdir(parents=True)
        assert (
            reconcile_index_tables(
                empty_mgr,
                embedding_model="m",
                task_mode="distinct-titled",
                corpus_root=corpus_dir,
            )
            is False
        )
        row_handler = pipeline_targets._FtsRowHandler(empty_mgr, "chunk_fts")
        row_handler._apply(coco.ContextProvider(), [])
        with pytest.raises(TypeError):
            row_handler.reconcile("bad_key", ("t", "b"), (), False)
        assert row_handler.reconcile((1,), coco.NON_EXISTENCE, (), False) is None
        fp = fingerprint_object(("t", "b"))
        assert row_handler.reconcile((1,), ("t", "b"), [fp], False) is None
        with pytest.raises(TypeError):
            pipeline_targets._FtsTableHandler().reconcile("bad_key", "mode", (), False)
    finally:
        empty_mgr.close()

    cfg = _make_cfg(tmp_path / "reconcile_edge")
    assert cfg.corpus_root is not None
    cfg.corpus_root.mkdir(parents=True)
    doc = cfg.corpus_root / "alpha.md"
    doc.write_text("# Alpha\nCobalt telemetry.\n", encoding="utf-8")
    sess = start_pipeline(cfg, embed_fn=lambda ts: _hash_embed(ts, dim=8), live=False)
    try:
        update_pipeline_once(sess)
        doc.unlink()
        update_pipeline_once(sess)
        # Empty clean DB returns False on repeated reconcile
        assert (
            reconcile_index_tables(
                sess.conn_mgr,
                embedding_model=cfg.embedding_model,
                task_mode=cfg.embedding_task_mode,
                corpus_root=cfg.corpus_root,
            )
            is False
        )

        # Recreate missing columns in rabitq_index and citation_graph -> reconcile drops & rebuilds cleanly
        doc.write_text("# Alpha\nRestored telemetry.\n", encoding="utf-8")
        update_pipeline_once(sess)
        with sess.conn_mgr.transaction() as conn:
            conn.execute('DROP TABLE "rabitq_index"')
            conn.execute('CREATE TABLE "rabitq_index" (id INTEGER PRIMARY KEY)')
            conn.execute('DROP TABLE "citation_graph"')
            conn.execute('CREATE TABLE "citation_graph" (id INTEGER PRIMARY KEY)')
        assert (
            reconcile_index_tables(
                sess.conn_mgr,
                embedding_model=cfg.embedding_model,
                task_mode=cfg.embedding_task_mode,
                corpus_root=cfg.corpus_root,
            )
            is True
        )
    finally:
        close_pipeline(sess)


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

        task = asyncio.create_task(pipeline_session._to_thread_joined(_blocking))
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
            pipeline_session._deliver_component_error(RuntimeError("from-bg"), loop, ready_ev, delivered.append)

        bg_thread = threading.Thread(target=_bg_deliver, daemon=True)
        bg_thread.start()
        await asyncio.wait_for(ready_ev.wait(), timeout=5.0)
        bg_thread.join(timeout=5.0)
        assert len(delivered) == 1 and "from-bg" in str(delivered[0])

        holder: dict[str, Any] = {"session": None, "error": None}
        handler = pipeline_session._make_component_error_handler(holder, threading.Lock(), loop)
        dummy_ctx: Any = SimpleNamespace()
        with pytest.raises(asyncio.CancelledError):
            handler(asyncio.CancelledError(), dummy_ctx)
        with pytest.raises(RuntimeError, match="pre-session"):
            handler(RuntimeError("pre-session"), dummy_ctx)
        assert isinstance(holder["error"], RuntimeError)

        # Watch snapshot error paths + _finalize_watch_result + _record_async_results + _stop_live_handle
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

            had_errs = await pipeline_session._consume_watch_snapshots(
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
                await pipeline_session._consume_watch_snapshots(
                    stub_sess,
                    _clean_snaps(),
                    SinkMutationTracker(),
                    [None],
                    [False],
                    None,
                )
                == 0
            )

            pipeline_session._finalize_watch_result(stub_sess, 2, asyncio.current_task())
            assert isinstance(stub_sess.error, YawRuntimeError) and stub_sess.error.code == "CONSISTENCY_ERROR"

            with pytest.raises(KeyboardInterrupt):
                pipeline_session._finalize_watch_result(stub_sess, KeyboardInterrupt(), asyncio.current_task())

            stub_sess.error = None
            stub_sess.ready_event.clear()
            rec_errs: list[Exception] = []
            pipeline_session._record_async_results(stub_sess, [RuntimeError("worker-boom")], rec_errs.append)
            assert len(rec_errs) == 1 and stub_sess.ready_event.is_set()
            with pytest.raises(KeyboardInterrupt):
                pipeline_session._record_async_results(stub_sess, [KeyboardInterrupt()], None)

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
            await pipeline_session._stop_live_handle(
                stub_sess,
                bad_handle_rt,
                watch_t,
                loop,
                stop_errs.append,
                inflight_reconcile=[None],
                stop_requested=[False],
            )
            assert len(stop_errs) == 1 and stub_sess.ready_event.is_set()
        finally:
            close_pipeline(stub_sess)

    asyncio.run(_run_session_helpers())

    # Cancelling _stop_live_handle while handle.result() raises CancelledError propagates CancelledError (L398)
    async def _cancel_stop_handle() -> None:
        class _CancellingHandle:
            def __init__(self) -> None:
                self.entered = asyncio.Event()

            async def result(self) -> None:
                self.entered.set()
                await asyncio.sleep(10)

        async def _noop_watch() -> None:
            await asyncio.sleep(10)

        cfg_c = _make_cfg(tmp_path / "cancel_stop")
        sess_c = start_pipeline(cfg_c, embed_fn=lambda ts: _hash_embed(ts, dim=8), live=False)
        try:
            h = _CancellingHandle()
            h_any: Any = h
            wt = asyncio.create_task(_noop_watch())
            stop_t = asyncio.create_task(
                pipeline_session._stop_live_handle(
                    sess_c,
                    h_any,
                    wt,
                    asyncio.get_running_loop(),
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
            close_pipeline(sess_c)

    asyncio.run(_cancel_stop_handle())


def test_reconcile_gates_fts_optimize_to_initial_large_delta_or_explicit(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path / "fts_opt_gate", chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    for i in range(6):
        (cfg.corpus_root / f"seed_{i:02d}.md").write_text(
            f"# Seed {i}\nBaseline orbital telemetry entry {i}.\n", encoding="utf-8"
        )

    sess = start_pipeline(cfg, embed_fn=lambda ts: _hash_embed(ts, dim=8), live=False)
    sql_log: list[str] = []
    try:
        with sess.conn_mgr.readonly() as conn:
            conn.set_trace_callback(sql_log.append)

        # 1. Initial build optimizes FTS5 down to 1 segment
        update_pipeline_once(sess)
        assert any("VALUES('optimize')" in s for s in sql_log)

        # 2. Small incremental add (+1 file) and in-place edit (delta=0) skip O(N) optimize
        sql_log.clear()
        (cfg.corpus_root / "inc_one.md").write_text("# Inc One\nIncremental lunar relay.\n", encoding="utf-8")
        update_pipeline_once(sess)
        assert not any("VALUES('optimize')" in s for s in sql_log)

        (cfg.corpus_root / "inc_one.md").write_text("# Inc One\nUpdated lunar relay.\n", encoding="utf-8")
        update_pipeline_once(sess)
        assert not any("VALUES('optimize')" in s for s in sql_log)

        with _open_ro(cfg.db_path) as ro:
            assert ro.execute("SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH 'updated'").fetchall()
            assert ro.execute("SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH 'incremental'").fetchall() == []
            assert int(ro.execute("SELECT count(DISTINCT segid) FROM chunk_fts_idx").fetchone()[0]) >= 2

        # 3. Explicit maintenance optimize_fts=True compacts segments even when chunks did not change
        sql_log.clear()
        assert (
            reconcile_index_tables(
                sess.conn_mgr,
                embedding_model=cfg.embedding_model,
                task_mode=cfg.embedding_task_mode,
                corpus_root=cfg.corpus_root,
                optimize_fts=True,
            )
            is True
        )
        assert any("VALUES('optimize')" in s for s in sql_log)
        with _open_ro(cfg.db_path) as ro:
            assert int(ro.execute("SELECT count(DISTINCT segid) FROM chunk_fts_idx").fetchone()[0]) == 1

        # 4. Large batch delta (>= 64 chunks) triggers automatic FTS5 optimize
        sql_log.clear()
        for j in range(65):
            (cfg.corpus_root / f"batch_{j:03d}.md").write_text(
                f"# Batch {j}\nLarge batch delta calibration entry {j}.\n", encoding="utf-8"
            )
        update_pipeline_once(sess)
        assert any("VALUES('optimize')" in s for s in sql_log)
        with _open_ro(cfg.db_path) as ro:
            assert int(ro.execute("SELECT count(DISTINCT segid) FROM chunk_fts_idx").fetchone()[0]) == 1
    finally:
        with sess.conn_mgr.readonly() as conn:
            conn.set_trace_callback(None)
        close_pipeline(sess)


def test_raw_root_empty_corpus_indexing_and_memo_isolation(tmp_path: Path) -> None:
    raw_dir = tmp_path / ".yaw" / "raw"
    wiki_dir = tmp_path / ".yaw" / "wiki"
    cfg = make_test_config(
        tmp_path,
        wiki_root=wiki_dir,
        raw_root=raw_dir,
        chunk_size=300,
        chunk_overlap=0,
        min_chunk_size=10,
    )
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    raw_dir.mkdir(parents=True)
    (raw_dir / "notes.md").write_text("# Raw Notes\nRaw telemetry capture on basalt relay.\n", encoding="utf-8")
    (raw_dir / ".hidden.md").write_text("# Hidden\nMust be ignored.\n", encoding="utf-8")
    (raw_dir / "draft.tmp.md").write_text("# Temp\nMust be ignored.\n", encoding="utf-8")

    embed_calls: list[str] = []

    def tracked_embed(texts: list[str]) -> NDArray[np.float32]:
        embed_calls.extend(texts)
        return _hash_embed(texts, dim=16)

    # Empty corpus_root (0 corpus files, only raw_root) must index cleanly with zero errors
    sess = start_pipeline(cfg, embed_fn=tracked_embed, live=False)
    try:
        update_pipeline_once(sess)
        assert len(embed_calls) == 1
        assert "Raw telemetry capture" in embed_calls[0]
        embed_calls.clear()

        with _open_ro(cfg.db_path) as conn:
            rels = [str(r[0]) for r in conn.execute("SELECT rel_path FROM chunks ORDER BY rel_path").fetchall()]
            assert rels == ["raw:notes.md"]
            assert conn.execute("SELECT n_chunks FROM rabitq_index WHERE id = 1").fetchone()[0] == 1
            assert conn.execute("SELECT n_chunks FROM citation_graph WHERE id = 1").fetchone()[0] == 1

        # Adding colliding corpus_root/notes.md & wiki_root/notes.md must not re-embed unchanged raw:notes.md
        (cfg.corpus_root / "notes.md").write_text("# Corpus Notes\nCorpus basalt reference.\n", encoding="utf-8")
        (wiki_dir / "notes.md").write_text("# Wiki Notes\nWiki synthesis bridge.\n", encoding="utf-8")
        update_pipeline_once(sess)
        assert len(embed_calls) == 2
        assert all("Raw telemetry capture" not in t for t in embed_calls)

        with _open_ro(cfg.db_path) as conn:
            rels = [str(r[0]) for r in conn.execute("SELECT rel_path FROM chunks ORDER BY rel_path").fetchall()]
            assert rels == ["notes.md", "raw:notes.md", "wiki:notes.md"]
    finally:
        close_pipeline(sess)


def test_embedder_base64_parallel_gather_capability_fallback_and_no_double_norm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yaw.pipeline.embedder as embedder_mod

    # 1. Multi-batch acall parallelizes via asyncio.gather under _async_slot()
    with _wire_server(embed_dim=8, embed_delay_s=0.05) as (_srv, state):
        cfg = replace(
            _make_http_cfg(tmp_path / "gather", base_url=state["base_url"], embedding_model="gather-model"),
            embed_batch_size=2,
            embed_max_in_flight=3,
        )
        emb = DspyBatchEmbedder(cfg)

        async def _run_gather() -> NDArray[np.float32]:
            try:
                return await emb.acall([f"item-{i}" for i in range(6)])
            finally:
                await emb.aclose()

        vecs = asyncio.run(_run_gather())
        assert vecs.shape == (6, 8)
        assert np.allclose(vecs, _hash_embed([f"item-{i}" for i in range(6)], dim=8), atol=1e-5)
        assert state["peak"] >= 2 and state["peak"] <= 3

    # 2. Capability fallback: only when endpoint explicitly rejects base64 (400/422 mentioning encoding_format/base64)
    seen_formats: list[str | None] = []
    reject_unrelated_400 = [False]

    class _NoB64Handler(BaseHTTPRequestHandler):
        @override
        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            enc_fmt = payload.get("encoding_format")
            seen_formats.append(enc_fmt)
            if reject_unrelated_400[0]:
                err = json.dumps({"error": {"message": "Invalid model name"}}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return
            if enc_fmt == "base64":
                err = json.dumps({"error": {"message": "Unsupported encoding_format: 'base64'"}}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return
            raw_in = payload["input"]
            texts = [raw_in] if isinstance(raw_in, str) else [str(x) for x in raw_in]
            body = json.dumps(render_embeddings_response(texts, dim=4, encoding_format="float")).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with _loopback_embed_server_handler(_NoB64Handler) as port:
        fb_cfg = _make_http_cfg(tmp_path / "fb", base_url=f"http://127.0.0.1:{port}/v1", embedding_model="fb-model")
        fb_emb = DspyBatchEmbedder(fb_cfg)

        async def _check_fb() -> None:
            v1 = await fb_emb.acall(["alpha"])
            v2 = await fb_emb.acall(["beta"])
            assert np.allclose(v1, _hash_embed(["alpha"], dim=4), atol=1e-5)
            assert np.allclose(v2, _hash_embed(["beta"], dim=4), atol=1e-5)
            await fb_emb.aclose()

        asyncio.run(_check_fb())
        assert seen_formats == ["base64", "float", "float"]
        # Subsequent sync call also remembers float without extra base64 roundtrip
        v3 = fb_emb(["gamma"])
        assert np.allclose(v3, _hash_embed(["gamma"], dim=4), atol=1e-5)
        assert seen_formats == ["base64", "float", "float", "float"]

        # Unrelated 400 fails fast without retrying as float
        seen_formats.clear()
        reject_unrelated_400[0] = True
        fb_emb2 = DspyBatchEmbedder(fb_cfg)
        with pytest.raises(openai.BadRequestError):
            fb_emb2(["bad-model"])
        assert seen_formats == ["base64"]

    # 3. PipelineEmbedder._embed_batch does not double-normalize DspyBatchEmbedder outputs
    with _wire_server(embed_dim=4) as (_srv, state):
        pe_cfg = _make_http_cfg(tmp_path / "no_dup_norm", base_url=state["base_url"], embedding_model="m")
        dspy_emb = DspyBatchEmbedder(pe_cfg)
        pe = PipelineEmbedder(dspy_emb, batch_size=4, max_in_flight=2)
        norm_calls = 0
        orig_norm = embedder_mod.normalize_embedding_batch

        def _counting_norm(*args: Any, **kwargs: Any) -> NDArray[np.float32]:
            nonlocal norm_calls
            norm_calls += 1
            return orig_norm(*args, **kwargs)

        monkeypatch.setattr(embedder_mod, "normalize_embedding_batch", _counting_norm)

        async def _check_no_double_norm() -> None:
            try:
                rows = await pe._embed_batch(["one", "two"])
                assert len(rows) == 2 and rows[0].shape == (4,)
                assert norm_calls == 1
            finally:
                await pe.aclose()

        asyncio.run(_check_no_double_norm())


def test_targets_skip_fts_delete_on_pure_insert_and_skip_noop_transactions(tmp_path: Path) -> None:
    mgr = open_managed_db(tmp_path / "fts_opt.db")
    sql_log: list[str] = []
    tracker = SinkMutationTracker()
    ctx = coco.ContextProvider()
    ctx.provide(pipeline_flow.SQLITE_DB, mgr)
    ctx.provide(pipeline_targets.SINK_TRACKER, tracker)
    try:
        with mgr.readonly() as conn:
            conn.set_trace_callback(sql_log.append)

        tbl_handler = pipeline_targets._FtsTableHandler()
        t_key = (pipeline_flow.SQLITE_DB.key, "chunk_fts")
        init_out = tbl_handler.reconcile(t_key, pipeline_targets.FTS_MODE, (), True)
        assert init_out is not None and init_out.action.action == "insert"
        pipeline_targets._apply_fts_tables(ctx, [init_out.action])
        assert tracker.seq == 1

        # No-op table action opens zero write transactions
        sql_log.clear()
        noop_out = tbl_handler.reconcile(t_key, pipeline_targets.FTS_MODE, [pipeline_targets.FTS_MODE], False)
        assert noop_out is not None and noop_out.action.action is None
        pipeline_targets._apply_fts_tables(ctx, [noop_out.action])
        assert sql_log == []
        assert tracker.seq == 1

        # Pure insert (even with CocoIndex prev_may_be_missing=True) executes INSERT OR REPLACE with zero DELETE
        row_handler = pipeline_targets._FtsRowHandler(mgr, "chunk_fts")
        sql_log.clear()
        ins_out = row_handler.reconcile((1,), ("Title", "pure insert body"), (), True)
        assert ins_out is not None
        row_handler._apply(ctx, [ins_out.action])
        assert any('INSERT OR REPLACE INTO "chunk_fts"' in s for s in sql_log)
        assert not any('DELETE FROM "chunk_fts"' in s for s in sql_log)
        assert tracker.seq == 2

        # Replacing an existing rowid via INSERT OR REPLACE removes stale tokens cleanly in FTS5 + fts5vocab
        sql_log.clear()
        upd_out = row_handler.reconcile((1,), ("Title", "updated replacement"), [ins_out.tracking_record], False)
        assert upd_out is not None
        row_handler._apply(ctx, [upd_out.action])
        assert not any('DELETE FROM "chunk_fts"' in s for s in sql_log)
        assert tracker.seq == 3
        with mgr.readonly() as conn:
            assert conn.execute("SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH 'pure'").fetchall() == []
            assert conn.execute("SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH 'updated'").fetchall() == [(1,)]

        # Explicit delete runs DELETE FROM "chunk_fts"
        sql_log.clear()
        del_out = row_handler.reconcile((1,), coco.NON_EXISTENCE, [upd_out.tracking_record], False)
        assert del_out is not None
        row_handler._apply(ctx, [del_out.action])
        assert any('DELETE FROM "chunk_fts"' in s for s in sql_log)
        assert not any("INSERT" in s for s in sql_log)
        assert tracker.seq == 4

        # Empty action list skips transaction completely
        sql_log.clear()
        row_handler._apply(ctx, [])
        assert sql_log == []
        assert tracker.seq == 4
    finally:
        with mgr.readonly() as conn:
            conn.set_trace_callback(None)
        mgr.close()
