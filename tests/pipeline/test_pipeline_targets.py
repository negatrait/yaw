"""Unmocked integration tests for declarative CocoIndex 5-table SQLite, unicode61 FTS5, and SoA RaBitQ pipeline."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import time
from pathlib import Path

import cocoindex as coco
import numpy as np
import pytest
from cocoindex.connectorkits.fingerprint import fingerprint_object, fingerprint_str
from cocoindex.connectors import sqlite
from cocoindex.ops.code import CodeSource
from cocoindex.ops.text import detect_code_language
from numpy.typing import NDArray

import yaw.pipeline as yaw_pipeline
import yaw.pipeline.flow as pipeline_flow
import yaw.pipeline.targets as pipeline_targets
from tests.pipeline.pipeline_helpers import (
    _hash_embed,
    _make_cfg,
    _make_http_cfg,
    _open_ro,
    _wire_server,
)
from tests.wire_replay import (
    make_test_config,
)
from yaw.core import (
    YawRuntimeError,
    resolve_coco_state_root,
    split_lf_lines,
)
from yaw.pipeline import (
    CHUNK_INDEX_MODE,
    CHUNK_INDEX_TABLES,
    ChunkIndexEntry,
    ChunkRow,
    OpenAIBatchEmbedder,
    SinkMutationTracker,
    chunk_file_content,
    close_pipeline,
    drop_pipeline,
    list_user_tables,
    open_managed_db,
    reconcile_index_tables,
    start_pipeline,
    update_pipeline_once,
)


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
        assert cfg.db_path is not None
        with _open_ro(cfg.db_path) as conn:
            assert list_user_tables(conn) == (
                "chunk_fts",
                "chunk_vocab",
                "chunks",
                "citation_graph",
                "embedding_meta",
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

            # Verify FTS5 + fts5vocab + single-row embedding_meta & citation_graph
            fts_hits = conn.execute("SELECT rowid, title FROM chunk_fts WHERE chunk_fts MATCH 'lunar'").fetchall()
            assert [r[0] for r in fts_hits] == [rows[0][0]]
            fts_title_hits = conn.execute(
                "SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH 'title : \"alpha system\"'"
            ).fetchall()
            assert [r[0] for r in fts_title_hits] == [rows[0][0]]
            vocab_row = conn.execute("SELECT doc FROM chunk_vocab WHERE term = 'lunar'").fetchone()
            assert vocab_row is not None and int(vocab_row[0]) == 1

            r_row = conn.execute(
                "SELECT n_chunks, dim, embedding_model, task_mode, "
                "length(mean_blob), d_eff_shannon "
                "FROM embedding_meta WHERE id = 1"
            ).fetchone()
            assert r_row is not None
            assert tuple(r_row[:4]) == (2, 16, cfg.embedding_model, cfg.embedding_task_mode)
            assert int(r_row[4]) == 16 * 4
            assert float(r_row[5]) >= 2.0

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

        assert cfg.db_path is not None
        with _open_ro(cfg.db_path) as conn:
            rows_after = conn.execute("SELECT chunk_id, rel_path FROM chunks").fetchall()
            assert len(rows_after) == 1
            assert rows_after[0][1] == "alpha.md"
            assert conn.execute("SELECT count(*) FROM chunk_fts").fetchone()[0] == 1
            assert conn.execute("SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH 'lunar'").fetchall() == []
            thruster_hits = conn.execute("SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH 'thrusters'").fetchall()
            assert [r[0] for r in thruster_hits] == [rows_after[0][0]]
            assert conn.execute("SELECT n_chunks FROM embedding_meta WHERE id = 1").fetchone()[0] == 1
            assert conn.execute("SELECT n_chunks FROM citation_graph WHERE id = 1").fetchone()[0] == 1

        # Deleting remaining file clears chunks, embedding_meta, and citation_graph cleanly
        doc_a.unlink()
        update_pipeline_once(session)
        assert cfg.db_path is not None
        with _open_ro(cfg.db_path) as conn:
            assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 0
            assert conn.execute("SELECT count(*) FROM embedding_meta").fetchone()[0] == 0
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

        rab_a = conn_a.execute("SELECT * FROM embedding_meta").fetchall()
        rab_b = conn_b.execute("SELECT * FROM embedding_meta").fetchall()
        assert len(rab_a) == 1 and rab_a == rab_b
        assert rab_a[0][1] == 128 and rab_a[0][2] == 70
        assert len(bytes(rab_a[0][7])) == 70 * 4

        cg_a = conn_a.execute("SELECT * FROM citation_graph").fetchall()
        cg_b = conn_b.execute("SELECT * FROM citation_graph").fetchall()
        assert len(cg_a) == 1 and cg_a == cg_b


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

        assert cfg.db_path is not None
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

        assert cfg.db_path is not None
        with _open_ro(cfg.db_path) as conn:
            rows_after = conn.execute(sel).fetchall()
            fts_after = conn.execute(
                "SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH 'batching' ORDER BY rowid"
            ).fetchall()
            assert rows_after == rows_before
            assert fts_after == fts_before
    finally:
        close_pipeline(sess)


def test_openai_batch_embedder_restart_memo_hit_and_model_change_invalidation(tmp_path: Path) -> None:
    active_vec = [np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)]

    with _wire_server(embed_dim=4, embed_vec_fn=lambda _t: active_vec[0]) as (_srv, state):
        cfg_a = _make_http_cfg(tmp_path, base_url=state["base_url"], embedding_model="model-a")
        assert cfg_a.corpus_root is not None and cfg_a.db_path is not None
        cfg_a.corpus_root.mkdir(parents=True)
        (cfg_a.corpus_root / "alpha.md").write_text(
            "# Alpha Note\nSignal routing across photonic waveguide memo couplers stays deterministic.\n",
            encoding="utf-8",
        )

        s1 = start_pipeline(cfg_a, embed_fn=OpenAIBatchEmbedder(cfg_a), live=False)
        try:
            update_pipeline_once(s1)
        finally:
            close_pipeline(s1)

        calls_after_first = state["embeddings"]
        calls_a = [
            r[2]
            for r in state["requests"]
            if r[2] is not None and r[2].get("model") == "model-a" and any("waveguide" in t for t in r[2]["input"])
        ]
        assert len(calls_a) == 1 and calls_after_first > 0
        with _open_ro(cfg_a.db_path) as conn:
            rows_first = conn.execute(
                "SELECT chunk_id, rel_path, embedding_f16 FROM chunks ORDER BY chunk_id"
            ).fetchall()
            fts_first = conn.execute(
                "SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH 'memo' ORDER BY rowid"
            ).fetchall()
            assert rows_first and fts_first
            assert np.allclose(
                np.frombuffer(rows_first[0][2], dtype="<f2").astype(np.float32), [1.0, 0.0, 0.0, 0.0], atol=1e-3
            )
            assert conn.execute("SELECT embedding_model FROM embedding_meta WHERE id = 1").fetchone()[0] == "model-a"

        # 1. Restart with same model hits CocoIndex memo (0 new embeddings) and preserves DB/FTS rows
        s2 = start_pipeline(cfg_a, embed_fn=OpenAIBatchEmbedder(cfg_a), live=False)
        try:
            update_pipeline_once(s2)
        finally:
            close_pipeline(s2)

        assert state["embeddings"] == calls_after_first
        with _open_ro(cfg_a.db_path) as conn:
            rows_second = conn.execute(
                "SELECT chunk_id, rel_path, embedding_f16 FROM chunks ORDER BY chunk_id"
            ).fetchall()
            fts_second = conn.execute(
                "SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH 'memo' ORDER BY rowid"
            ).fetchall()
            assert rows_second == rows_first
            assert fts_second == fts_first

        # 2. Switching embedding_model invalidates memo cache and re-embeds with new model
        count_before_b = len(state["requests"])
        active_vec[0] = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        cfg_b = _make_http_cfg(tmp_path, base_url=state["base_url"], embedding_model="model-b")
        s3 = start_pipeline(cfg_b, embed_fn=OpenAIBatchEmbedder(cfg_b), live=False)
        try:
            update_pipeline_once(s3)
        finally:
            close_pipeline(s3)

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
            assert conn.execute("SELECT embedding_model FROM embedding_meta WHERE id = 1").fetchone()[0] == "model-b"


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
        entry = _make_entry(1, "b")
        row_handler = pipeline_targets._ChunkIndexRowHandler(empty_mgr)
        row_handler._apply(coco.ContextProvider(), [])
        with pytest.raises(TypeError):
            row_handler.reconcile("bad_key", entry, (), False)
        assert row_handler.reconcile(1, coco.NON_EXISTENCE, (), False) is None
        fp = fingerprint_object(entry)
        assert row_handler.reconcile(1, entry, [fp], False) is None
        with pytest.raises(TypeError):
            pipeline_targets._ChunkIndexTableHandler().reconcile(("bad", "tuple"), "mode", (), False)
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

        # Recreate missing columns in embedding_meta & citation_graph, plus legacy rabitq_index -> rebuilds cleanly
        doc.write_text("# Alpha\nRestored telemetry.\n", encoding="utf-8")
        update_pipeline_once(sess)
        with sess.conn_mgr.transaction() as conn:
            conn.execute('CREATE TABLE IF NOT EXISTS "rabitq_index" (id INTEGER PRIMARY KEY)')
            conn.execute('DROP TABLE "embedding_meta"')
            conn.execute('CREATE TABLE "embedding_meta" (id INTEGER PRIMARY KEY)')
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
        assert cfg.db_path is not None
        with _open_ro(cfg.db_path) as conn:
            assert (
                conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='rabitq_index'").fetchone()
                is None
            )
            assert conn.execute("SELECT n_chunks FROM embedding_meta WHERE id = 1").fetchone()[0] == 1
    finally:
        close_pipeline(sess)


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

        assert cfg.db_path is not None
        with _open_ro(cfg.db_path) as conn:
            rels = [str(r[0]) for r in conn.execute("SELECT rel_path FROM chunks ORDER BY rel_path").fetchall()]
            assert rels == ["raw:notes.md"]
            assert conn.execute("SELECT n_chunks FROM embedding_meta WHERE id = 1").fetchone()[0] == 1
            assert conn.execute("SELECT n_chunks FROM citation_graph WHERE id = 1").fetchone()[0] == 1

        # Adding colliding corpus_root/notes.md & wiki_root/notes.md must not re-embed unchanged raw:notes.md
        (cfg.corpus_root / "notes.md").write_text("# Corpus Notes\nCorpus basalt reference.\n", encoding="utf-8")
        (wiki_dir / "notes.md").write_text("# Wiki Notes\nWiki synthesis bridge.\n", encoding="utf-8")
        update_pipeline_once(sess)
        assert len(embed_calls) == 2
        assert all("Raw telemetry capture" not in t for t in embed_calls)

        assert cfg.db_path is not None
        with _open_ro(cfg.db_path) as conn:
            rels = [str(r[0]) for r in conn.execute("SELECT rel_path FROM chunks ORDER BY rel_path").fetchall()]
            assert rels == ["notes.md", "raw:notes.md", "wiki:notes.md"]
    finally:
        close_pipeline(sess)


def _make_entry(chunk_id: int, body: str, *, fill_byte: int = 0x3C) -> ChunkIndexEntry:
    return ChunkIndexEntry(
        row=ChunkRow(
            chunk_id=chunk_id,
            embedding_f16=bytes([0, fill_byte]) * 4,
            rel_path="doc.md",
            source_hash=f"sha256:{chunk_id:04x}",
            start_line=1,
            end_line=2,
            char_start=0,
            char_end=len(body),
            ast_island_start=1,
            ast_island_end=2,
            title="Title",
        ),
        fts_title="title",
        fts_body=body,
    )


def test_chunk_index_handler_rejects_bool_and_empty_table_keys(tmp_path: Path) -> None:
    mgr = open_managed_db(tmp_path / "bad_keys.db")
    try:
        row_handler = pipeline_targets._ChunkIndexRowHandler(mgr)
        with pytest.raises(TypeError):
            row_handler.reconcile(True, _make_entry(1, "b"), (), False)
        with pytest.raises(TypeError):
            pipeline_targets._ChunkIndexTableHandler().reconcile("", "mode", (), False)
    finally:
        mgr.close()


def test_chunk_index_handler_table_and_upsert_skips_noops(tmp_path: Path) -> None:
    mgr = open_managed_db(tmp_path / "chunk_idx.db")
    sql_log: list[str] = []
    tracker = SinkMutationTracker()
    ctx = coco.ContextProvider()
    ctx.provide(pipeline_flow.SQLITE_DB, mgr)
    ctx.provide(pipeline_targets.SINK_TRACKER, tracker)
    try:
        with mgr.readonly() as conn:
            conn.set_trace_callback(sql_log.append)

        tbl_handler = pipeline_targets._ChunkIndexTableHandler()
        t_key = pipeline_flow.SQLITE_DB.key
        init_out = tbl_handler.reconcile(t_key, CHUNK_INDEX_MODE, (), True)
        assert init_out is not None and init_out.action.action == "insert"
        pipeline_targets._apply_chunk_index_tables(ctx, [init_out.action])
        assert tracker.seq == 1

        sql_log.clear()
        noop_out = tbl_handler.reconcile(t_key, CHUNK_INDEX_MODE, [CHUNK_INDEX_MODE], False)
        assert noop_out is not None and noop_out.action.action is None
        pipeline_targets._apply_chunk_index_tables(ctx, [noop_out.action])
        assert sql_log == []
        assert tracker.seq == 1

        row_handler = pipeline_targets._ChunkIndexRowHandler(mgr)
        sql_log.clear()
        ins_out = row_handler.reconcile(1, _make_entry(1, "pure insert body"), (), True)
        assert ins_out is not None
        row_handler._apply(ctx, [ins_out.action])
        assert 'INSERT INTO "chunks"' in "\n".join(sql_log)
        assert 'INSERT OR REPLACE INTO "chunk_fts"' in "\n".join(sql_log)
        assert tracker.seq == 2

        sql_log.clear()
        row_handler._apply(ctx, [])
        assert sql_log == []
        assert tracker.seq == 2
    finally:
        with mgr.readonly() as conn:
            conn.set_trace_callback(None)
        mgr.close()


def test_chunk_index_handler_replaces_existing_and_deletes(tmp_path: Path) -> None:
    mgr = open_managed_db(tmp_path / "chunk_upd_del.db")
    sql_log: list[str] = []
    tracker = SinkMutationTracker()
    ctx = coco.ContextProvider()
    ctx.provide(pipeline_flow.SQLITE_DB, mgr)
    ctx.provide(pipeline_targets.SINK_TRACKER, tracker)
    try:
        init_out = pipeline_targets._ChunkIndexTableHandler().reconcile(
            pipeline_flow.SQLITE_DB.key, CHUNK_INDEX_MODE, (), True
        )
        assert init_out is not None
        pipeline_targets._apply_chunk_index_tables(ctx, [init_out.action])

        row_handler = pipeline_targets._ChunkIndexRowHandler(mgr)
        ins_out = row_handler.reconcile(1, _make_entry(1, "pure insert body"), (), True)
        assert ins_out is not None and isinstance(ins_out.tracking_record, bytes)
        row_handler._apply(ctx, [ins_out.action])

        with mgr.readonly() as conn:
            conn.set_trace_callback(sql_log.append)

        upd_out = row_handler.reconcile(
            1, _make_entry(1, "updated replacement", fill_byte=0x3D), [ins_out.tracking_record], False
        )
        assert upd_out is not None and isinstance(upd_out.tracking_record, bytes)
        row_handler._apply(ctx, [upd_out.action])
        joined_upd = "\n".join(sql_log)
        assert 'INSERT OR REPLACE INTO "chunk_fts"' in joined_upd
        assert 'DELETE FROM "chunk_fts"' not in joined_upd
        with mgr.readonly() as conn:
            assert conn.execute("SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH 'pure'").fetchall() == []
            assert conn.execute("SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH 'updated'").fetchall() == [(1,)]

        sql_log.clear()
        del_out = row_handler.reconcile(1, coco.NON_EXISTENCE, [upd_out.tracking_record], False)
        assert del_out is not None
        row_handler._apply(ctx, [del_out.action])
        joined_del = "\n".join(sql_log)
        assert 'DELETE FROM "chunks"' in joined_del and 'DELETE FROM "chunk_fts"' in joined_del
        assert "INSERT" not in joined_del
    finally:
        with mgr.readonly() as conn:
            conn.set_trace_callback(None)
        mgr.close()


def test_chunk_index_handler_respects_bind_limit_batches(tmp_path: Path) -> None:
    mgr = open_managed_db(tmp_path / "bind_batch.db")
    ctx = coco.ContextProvider()
    ctx.provide(pipeline_flow.SQLITE_DB, mgr)
    try:
        init_out = pipeline_targets._ChunkIndexTableHandler().reconcile(
            pipeline_flow.SQLITE_DB.key, CHUNK_INDEX_MODE, (), True
        )
        assert init_out is not None
        pipeline_targets._apply_chunk_index_tables(ctx, [init_out.action])

        row_handler = pipeline_targets._ChunkIndexRowHandler(mgr)
        many_outs = []
        for cid in range(105):
            out = row_handler.reconcile(cid, _make_entry(cid, f"batchtoken{cid}"), (), True)
            assert out is not None
            many_outs.append(out)
        row_handler._apply(ctx, [out.action for out in many_outs])
        with mgr.readonly() as conn:
            assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 105
            assert conn.execute("SELECT count(*) FROM chunk_fts").fetchone()[0] == 105

        del_acts = []
        for cid, out in enumerate(many_outs):
            assert isinstance(out.tracking_record, bytes)
            d_out = row_handler.reconcile(cid, coco.NON_EXISTENCE, [out.tracking_record], False)
            assert d_out is not None
            del_acts.append(d_out.action)
        row_handler._apply(ctx, del_acts)
        with mgr.readonly() as conn:
            assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 0
            assert conn.execute("SELECT count(*) FROM chunk_fts").fetchone()[0] == 0
    finally:
        mgr.close()


def test_incremental_move_delete_and_drop_pipeline(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path / "p1d_lifecycle", chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    doc_a = cfg.corpus_root / "alpha.md"
    doc_b = cfg.corpus_root / "beta.md"
    doc_a.write_text("# Alpha\nArgon propellant feed line alphaone.\n", encoding="utf-8")
    doc_b.write_text("# Beta\nXenon thruster gimbal betaone.\n", encoding="utf-8")

    sess = start_pipeline(cfg, embed_fn=lambda ts: _hash_embed(ts, dim=16), live=False)
    try:
        update_pipeline_once(sess)
        doc_a.write_text("# Alpha\nKrypton propellant feed line alphatwo.\n", encoding="utf-8")
        doc_b.rename(cfg.corpus_root / "gamma.md")
        update_pipeline_once(sess)

        with _open_ro(cfg.db_path) as conn:
            rels = [str(r[0]) for r in conn.execute("SELECT rel_path FROM chunks ORDER BY rel_path").fetchall()]
            assert rels == ["alpha.md", "gamma.md"]
            assert conn.execute("SELECT count(*) FROM chunk_fts").fetchone()[0] == 2
            assert conn.execute("SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH 'alphaone'").fetchall() == []
            assert len(conn.execute("SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH 'alphatwo'").fetchall()) == 1
            assert len(conn.execute("SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH 'xenon'").fetchall()) == 1
            assert conn.execute("SELECT doc FROM chunk_vocab WHERE term = 'alphaone'").fetchone() is None
            assert int(conn.execute("SELECT doc FROM chunk_vocab WHERE term = 'alphatwo'").fetchone()[0]) == 1

        drop_pipeline(sess)
        with _open_ro(cfg.db_path) as conn:
            assert list_user_tables(conn) == ()
        assert (
            reconcile_index_tables(
                sess.conn_mgr,
                embedding_model=cfg.embedding_model,
                task_mode=cfg.embedding_task_mode,
                corpus_root=cfg.corpus_root,
            )
            is False
        )
    finally:
        close_pipeline(sess)
    assert CHUNK_INDEX_TABLES is not None


def test_drop_pipeline_removes_all_tables_and_ivf_sidecars(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path / "drop_ivf", chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    for i in range(6):
        (cfg.corpus_root / f"doc_{i:02d}.md").write_text(
            f"# Doc {i}\nOrbital navigation telemetry segment {i}.\n", encoding="utf-8"
        )

    sess = start_pipeline(cfg, embed_fn=lambda ts: _hash_embed(ts, dim=64), live=False)
    try:
        update_pipeline_once(sess)
        assert list(cfg.db_path.parent.glob("yaw.ivf.*")) != []

        drop_pipeline(sess)
        wal_path = Path(f"{cfg.db_path}-wal")
        assert not wal_path.exists() or wal_path.stat().st_size == 0
        with _open_ro(cfg.db_path) as conn:
            assert list_user_tables(conn) == ()
            assert int(conn.execute("PRAGMA freelist_count").fetchone()[0]) == 0
        assert list(cfg.db_path.parent.glob("yaw.ivf.*")) == []
        assert (
            reconcile_index_tables(
                sess.conn_mgr,
                embedding_model=cfg.embedding_model,
                task_mode=cfg.embedding_task_mode,
                corpus_root=cfg.corpus_root,
            )
            is False
        )
    finally:
        close_pipeline(sess)


def test_wal_truncate_on_reconcile(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path / "p1c_wal", chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "alpha.md").write_text("# Alpha\nArgon propellant feed line alphaone.\n", encoding="utf-8")
    doc_b = cfg.corpus_root / "beta.md"
    doc_b.write_text("# Beta\nXenon thruster gimbal betaone.\n", encoding="utf-8")
    wal_path = Path(f"{cfg.db_path}-wal")

    sess = start_pipeline(cfg, embed_fn=lambda ts: _hash_embed(ts, dim=16), live=False)
    try:
        update_pipeline_once(sess)
        assert not wal_path.exists() or wal_path.stat().st_size == 0

        # External reader pinning WAL snapshot must not stall reconcile_index_tables for busy_timeout (30s)
        doc_b.unlink()
        with _open_ro(cfg.db_path) as pinned_ro:
            pinned_ro.execute("BEGIN DEFERRED")
            pinned_ro.execute("SELECT count(*) FROM chunks").fetchone()
            t0 = time.monotonic()
            update_pipeline_once(sess)
            elapsed = time.monotonic() - t0
            pinned_ro.execute("COMMIT")
        assert elapsed < 5.0
        with sess.conn_mgr.readonly() as conn:
            assert int(conn.execute("PRAGMA busy_timeout").fetchone()[0]) == 30000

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
        assert not wal_path.exists() or wal_path.stat().st_size == 0
    finally:
        close_pipeline(sess)


def test_auto_vacuum_new_and_existing_db(tmp_path: Path) -> None:
    db_path = tmp_path / "auto_vac" / "yaw.db"
    fresh_mgr = open_managed_db(db_path)
    try:
        with fresh_mgr.readonly() as conn:
            assert int(conn.execute("PRAGMA auto_vacuum").fetchone()[0]) == 2
    finally:
        fresh_mgr.close()

    existing_path = tmp_path / "existing_no_av.db"
    raw_conn = sqlite3.connect(existing_path)
    raw_conn.execute("CREATE TABLE dummy (id INTEGER PRIMARY KEY)")
    raw_conn.commit()
    raw_conn.close()

    reopened = open_managed_db(existing_path)
    try:
        with reopened.readonly() as conn:
            assert int(conn.execute("PRAGMA page_count").fetchone()[0]) > 0
            assert int(conn.execute("PRAGMA auto_vacuum").fetchone()[0]) == 0
    finally:
        reopened.close()


def test_incremental_vacuum_reclaims_deleted_pages(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path / "p1c_vac", chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    docs = []
    for i in range(24):
        p = cfg.corpus_root / f"vac_{i:02d}.md"
        p.write_text(f"# Doc {i}\nTelemetry payload alpha{i} beta{i} gamma{i}.\n", encoding="utf-8")
        docs.append(p)

    sess = start_pipeline(cfg, embed_fn=lambda ts: _hash_embed(ts, dim=768), live=False)
    try:
        update_pipeline_once(sess)
        with _open_ro(cfg.db_path) as conn:
            pages_before = int(conn.execute("PRAGMA page_count").fetchone()[0])
            assert pages_before > 10

        for p in docs:
            p.unlink()
        update_pipeline_once(sess)
        wal_path = Path(f"{cfg.db_path}-wal")
        assert not wal_path.exists() or wal_path.stat().st_size == 0
        with _open_ro(cfg.db_path) as conn:
            assert int(conn.execute("PRAGMA freelist_count").fetchone()[0]) == 0
            assert int(conn.execute("PRAGMA page_count").fetchone()[0]) < pages_before
    finally:
        close_pipeline(sess)


def test_reconcile_raises_when_chunks_missing_with_orphan_tables(tmp_path: Path) -> None:
    mgr = open_managed_db(tmp_path / "orphan.db")
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir(parents=True)
    try:
        with mgr.transaction() as conn:
            conn.execute(
                'CREATE VIRTUAL TABLE "chunk_fts" '
                "USING fts5(title, body, content='', contentless_delete=1, tokenize='unicode61 remove_diacritics 1')"
            )
        with pytest.raises(YawRuntimeError) as exc_info:
            reconcile_index_tables(mgr, embedding_model="m", task_mode="distinct-titled", corpus_root=corpus_dir)
        assert exc_info.value.code == "CONSISTENCY_ERROR"
    finally:
        mgr.close()


def test_pre_p1d_coco_lmdb_upgrade_rebuilds_cleanly(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path / "upgrade_pre_p1d", chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None and cfg.state_dir is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "alpha.md").write_text("# Alpha\nCobalt telemetry upgrade line.\n", encoding="utf-8")
    (cfg.corpus_root / "beta.md").write_text("# Beta\nXenon relay upgrade line.\n", encoding="utf-8")

    db_path = cfg.db_path.resolve()
    state_dir = resolve_coco_state_root(cfg.state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    app_name = f"yaw_{fingerprint_str(db_path.as_posix()).hex()[:12]}"

    async def _run_legacy_mount_table_target() -> None:
        mgr = open_managed_db(db_path)
        ctx = coco.ContextProvider()
        ctx.provide(pipeline_flow.SQLITE_DB, mgr)
        env = coco.Environment(
            settings=coco.Settings(db_path=state_dir),
            context_provider=ctx,
            event_loop=asyncio.get_running_loop(),
        )
        try:

            @coco.fn
            async def legacy_main() -> None:
                schema = await sqlite.TableSchema[ChunkRow].from_class(ChunkRow, primary_key=["chunk_id"])
                tbl = await sqlite.mount_table_target(pipeline_flow.SQLITE_DB, "chunks", schema)
                tbl.declare_row(
                    row=ChunkRow(1, b"\x00\x3c" * 4, "alpha.md", "h1", 1, 2, 0, 10, 1, 2, "Alpha"),
                )

            await coco.App(coco.AppConfig(name=app_name, environment=env), legacy_main).update(live=False).result()
        finally:
            env.close()
            mgr.close()

    asyncio.run(_run_legacy_mount_table_target())
    assert (state_dir / "mdb" / "data.mdb").is_file()
    assert not (state_dir / ".chunk_index_schema").exists()

    sess = start_pipeline(cfg, embed_fn=lambda ts: _hash_embed(ts, dim=16), live=False)
    try:
        update_pipeline_once(sess)
        assert (state_dir / ".chunk_index_schema").read_text(encoding="utf-8").strip() == CHUNK_INDEX_MODE
        with _open_ro(db_path) as conn:
            assert list_user_tables(conn) == (
                "chunk_fts",
                "chunk_vocab",
                "chunks",
                "citation_graph",
                "embedding_meta",
            )
            assert int(conn.execute("SELECT count(*) FROM chunks").fetchone()[0]) == 2
            assert int(conn.execute("SELECT count(*) FROM chunk_fts").fetchone()[0]) == 2
            assert int(conn.execute("SELECT n_chunks FROM embedding_meta WHERE id = 1").fetchone()[0]) == 2
            assert int(conn.execute("SELECT n_chunks FROM citation_graph WHERE id = 1").fetchone()[0]) == 2
    finally:
        close_pipeline(sess)


def test_pre_p1d_sqlite_tables_without_lmdb_dropped_on_init_session(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path / "upgrade_db_only", chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None and cfg.state_dir is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "alpha.md").write_text("# Alpha\nCobalt telemetry db-only upgrade.\n", encoding="utf-8")

    pre_mgr = open_managed_db(cfg.db_path)
    try:
        with pre_mgr.transaction() as conn:
            conn.execute("CREATE TABLE chunks (chunk_id INTEGER PRIMARY KEY)")
            conn.execute("CREATE TABLE rabitq_index (id INTEGER PRIMARY KEY)")
    finally:
        pre_mgr.close()

    state_dir = resolve_coco_state_root(cfg.state_dir)
    assert not (state_dir / "mdb" / "data.mdb").exists()

    sess = start_pipeline(cfg, embed_fn=lambda ts: _hash_embed(ts, dim=16), live=False)
    try:
        assert (state_dir / ".chunk_index_schema").read_text(encoding="utf-8").strip() == CHUNK_INDEX_MODE
        with _open_ro(cfg.db_path) as conn:
            assert list_user_tables(conn) == ()
        update_pipeline_once(sess)
        with _open_ro(cfg.db_path) as conn:
            assert list_user_tables(conn) == (
                "chunk_fts",
                "chunk_vocab",
                "chunks",
                "citation_graph",
                "embedding_meta",
            )
            assert int(conn.execute("SELECT count(*) FROM chunks").fetchone()[0]) == 1
    finally:
        close_pipeline(sess)


def test_coco_lmdb_does_not_duplicate_embeddings_or_raw_prose(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path / "lmdb_dedup", chunk_size=120, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    sentinels = (
        "ZYXW_ALPHA_PROSE_918273",
        "ZYXW_ALPHA_PROSE_445566",
        "ZYXW_BETA_PROSE_778899",
        "ZYXW_BETA_PROSE_332211",
    )
    (cfg.corpus_root / "alpha.md").write_text(
        f"# Alpha Section One\n{sentinels[0]} {'alpha ' * 8}\n\n# Alpha Section Two\n{sentinels[1]} {'alpha ' * 8}\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "beta.md").write_text(
        f"# Beta Section One\n{sentinels[2]} {'beta ' * 8}\n\n# Beta Section Two\n{sentinels[3]} {'beta ' * 8}\n",
        encoding="utf-8",
    )

    embed_calls = 0

    def embed_768(texts: list[str]) -> NDArray[np.float32]:
        nonlocal embed_calls
        embed_calls += len(texts)
        rows = []
        for text in texts:
            seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "little")
            vec = np.random.default_rng(seed).standard_normal(768).astype(np.float32)
            rows.append(vec / float(np.linalg.norm(vec)))
        return np.vstack(rows).astype(np.float32)

    s1 = start_pipeline(cfg, embed_fn=embed_768, live=False)
    try:
        update_pipeline_once(s1)
        state_dir = s1.state_dir
    finally:
        close_pipeline(s1)

    calls_after_first = embed_calls
    assert calls_after_first >= 4
    with _open_ro(cfg.db_path) as conn:
        blobs = [bytes(r[0]) for r in conn.execute("SELECT embedding_f16 FROM chunks ORDER BY chunk_id").fetchall()]
    assert len(blobs) >= 4
    assert all(len(blob) == 768 * 2 for blob in blobs)

    data_mdb = state_dir / "mdb" / "data.mdb"
    assert data_mdb.is_file()
    mdb_bytes = data_mdb.read_bytes()
    for blob in blobs:
        assert mdb_bytes.count(blob) == 0
    for token in sentinels:
        assert mdb_bytes.count(token.encode("utf-8")) == 0

    s2 = start_pipeline(cfg, embed_fn=embed_768, live=False)
    try:
        update_pipeline_once(s2)
    finally:
        close_pipeline(s2)
    assert embed_calls == calls_after_first
