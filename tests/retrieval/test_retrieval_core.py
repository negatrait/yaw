"""Unmocked tests for retrieval module isolation, DB readiness, RaBitQ streaming, blobs, and slip."""

from __future__ import annotations

import ast
import contextlib
import math
import sqlite3
import zlib
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

import yaw.retrieval as retrieval_mod
import yaw.retrieval.blob as retrieval_blob
import yaw.retrieval.db as retrieval_db
import yaw.retrieval.diffusion as retrieval_diffusion
import yaw.retrieval.operators as retrieval_operators
import yaw.retrieval.rabitq as retrieval_rabitq
from tests.retrieval.retrieval_helpers import (
    _EMBED_64,
    _index_corpus,
    _pack_custom_cg_blob,
    _populate_synthetic_f16_db,
)
from tests.wire_replay import make_test_config
from yaw.core import ChunkPointer, HydratedPassage, YawRuntimeError
from yaw.retrieval import (
    SearchResult,
    build_recall_payload,
    build_retrieval_index,
    compute_db_fingerprints_and_mean,
    compute_index_artifacts,
    compute_rabitq_streaming,
    empty_retrieval_index,
    eval_pos_beta_nats_lut,
    expand_citation_neighbors,
    extract_title_keys,
    fetch_chunk_pointers,
    fetch_chunk_titles,
    format_recall_text,
    hydrate_ranked_passages,
    lexical_search,
    normalize_fts_unicode61,
    open_readonly_db,
    rabitq_cosine_lut_positions,
    rabitq_dot_lut,
    search_index,
    snapshot_tx,
    transform_vectors,
)
from yaw.retrieval.rabitq import build_rabitq_lut, build_rotator, pack_rabitq_soa, rotate_vectors


def test_retrieval_module_isolation_and_unicode61_normalization() -> None:
    assert retrieval_mod.__file__ is not None
    imported_tops: set[str] = set()
    imported_full: set[str] = set()
    for py_file in sorted(Path(retrieval_mod.__file__).parent.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_tops.add(alias.name.split(".")[0])
                    imported_full.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imported_tops.add(node.module.split(".")[0])
                imported_full.add(node.module)
    assert {"sqlite_vec", "spacy", "optuna", "dspy", "fastmcp", "sentence_transformers"}.isdisjoint(imported_tops)
    assert all(
        mod == "cocoindex.connectorkits.fingerprint"
        for mod in imported_full
        if mod == "cocoindex" or mod.startswith("cocoindex.")
    )

    assert normalize_fts_unicode61("Café Straße") == "café strasse"
    assert normalize_fts_unicode61("Müller Über") == "müller über"
    assert normalize_fts_unicode61("碎叶") == "碎叶"
    assert normalize_fts_unicode61("京都市区") == "京都 都市 市区"


def test_empty_db_and_not_ready_conditions(tmp_path: Path) -> None:
    missing_db = tmp_path / "missing.db"
    with pytest.raises(YawRuntimeError) as exc_missing:
        open_readonly_db(missing_db)
    assert exc_missing.value.code == "INDEX_NOT_READY"

    empty_db = tmp_path / "empty.db"
    with contextlib.closing(sqlite3.connect(empty_db)) as rw_conn:
        rw_conn.execute(
            "CREATE TABLE chunks (chunk_id INTEGER PRIMARY KEY, embedding_f16 BLOB, rel_path TEXT, "
            "source_hash TEXT, start_line INTEGER, end_line INTEGER, char_start INTEGER, "
            "char_end INTEGER, ast_island_start INTEGER, ast_island_end INTEGER, title TEXT)"
        )
        rw_conn.execute(
            'CREATE VIRTUAL TABLE chunk_fts USING fts5(title, body, tokenize="unicode61 remove_diacritics 1")'
        )
        rw_conn.commit()

    with contextlib.closing(open_readonly_db(empty_db)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        assert idx.size == 0
        assert empty_retrieval_index().size == 0
        q_vec = _EMBED_64(["alpha"])[0]
        res = search_index(idx, q_vec, query_text="alpha", conn=ro_conn, top_k=5)
        assert res.ranked == ()
        assert res.n_candidates == 0
        assert math.isinf(res.log_bf) and res.log_bf < 0
        assert lexical_search(idx, "alpha", ro_conn, top_k=5) == []
        with pytest.raises(YawRuntimeError) as exc_unknown:
            expand_citation_neighbors(idx, 123, corpus_root=tmp_path, conn=ro_conn)
        assert exc_unknown.value.code == "INVALID_INPUT"


def test_index_not_ready_for_unmaterialized_stale_or_mismatched_metadata(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path, chunk_size=300, chunk_overlap=0, min_chunk_size=20)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "a.md").write_text("# Alpha Doc\nAlpha material science reference.\n", encoding="utf-8")
    (cfg.corpus_root / "b.md").write_text("# Beta Doc\nBeta structural engineering notes.\n", encoding="utf-8")
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx_ok = build_retrieval_index(
            ro_conn,
            expected_embedding_model=cfg.embedding_model,
            expected_task_mode=cfg.embedding_task_mode,
        )
        assert idx_ok.size >= 2

        with pytest.raises(YawRuntimeError) as exc_model:
            build_retrieval_index(ro_conn, expected_embedding_model="different-embed-model")
        assert exc_model.value.code == "INDEX_NOT_READY"

        with pytest.raises(YawRuntimeError) as exc_mode:
            build_retrieval_index(ro_conn, expected_task_mode="search")
        assert exc_mode.value.code == "INDEX_NOT_READY"

    with contextlib.closing(sqlite3.connect(cfg.db_path)) as rw_conn:
        rw_conn.execute("UPDATE rabitq_index SET vec_sha256 = 'stale_sha' WHERE id = 1")
        rw_conn.commit()
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        with pytest.raises(YawRuntimeError) as exc_stale:
            build_retrieval_index(ro_conn)
        assert exc_stale.value.code == "INDEX_NOT_READY"

    with contextlib.closing(sqlite3.connect(cfg.db_path)) as rw_conn:
        rw_conn.execute("DROP TABLE rabitq_index")
        rw_conn.commit()
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        with pytest.raises(YawRuntimeError) as exc_drop_r:
            build_retrieval_index(ro_conn)
        assert exc_drop_r.value.code == "INDEX_NOT_READY"


def test_missing_fts_vocab_corrupt_blobs_and_conn_none_raise_consistency_error(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path, chunk_size=300, chunk_overlap=0, min_chunk_size=20)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "a.md").write_text("# Alpha\nFirst sample passage.\n", encoding="utf-8")
    (cfg.corpus_root / "b.md").write_text("# Beta\nSecond sample passage.\n", encoding="utf-8")
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        q_vec = _EMBED_64(["sample"])[0]
        with pytest.raises(YawRuntimeError) as exc_s_none:
            search_index(idx, q_vec, query_text="sample", conn=None)
        assert exc_s_none.value.code == "CONSISTENCY_ERROR"
        with pytest.raises(YawRuntimeError) as exc_l_none:
            lexical_search(idx, "sample", None)
        assert exc_l_none.value.code == "CONSISTENCY_ERROR"
        with pytest.raises(YawRuntimeError) as exc_e_none:
            expand_citation_neighbors(idx, int(idx.chunk_ids[0]), corpus_root=cfg.corpus_root, conn=None)
        assert exc_e_none.value.code == "CONSISTENCY_ERROR"

    # Corrupt rabitq_index codes_blob -> CONSISTENCY_ERROR
    with contextlib.closing(sqlite3.connect(cfg.db_path)) as rw_conn:
        rw_conn.execute("UPDATE rabitq_index SET codes_blob = X'0001' WHERE id = 1")
        rw_conn.commit()
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        with pytest.raises(YawRuntimeError) as exc_blob:
            build_retrieval_index(ro_conn)
        assert exc_blob.value.code == "CONSISTENCY_ERROR"

    # Dropped chunk_fts -> CONSISTENCY_ERROR
    no_fts = tmp_path / "no_fts"
    cfg_no_fts = make_test_config(no_fts, chunk_size=300, chunk_overlap=0, min_chunk_size=20)
    assert cfg_no_fts.corpus_root is not None and cfg_no_fts.db_path is not None
    cfg_no_fts.corpus_root.mkdir(parents=True)
    (cfg_no_fts.corpus_root / "x.md").write_text("# Alpha\nSome body text here.\n", encoding="utf-8")
    (cfg_no_fts.corpus_root / "y.md").write_text("# Beta\nMore body text here.\n", encoding="utf-8")
    _index_corpus(cfg_no_fts)
    with contextlib.closing(sqlite3.connect(cfg_no_fts.db_path)) as rw_conn:
        rw_conn.execute("DROP TABLE chunk_fts")
        rw_conn.commit()
    with contextlib.closing(open_readonly_db(cfg_no_fts.db_path)) as ro_conn:
        idx_nf = build_retrieval_index(ro_conn)
        q_vec = _EMBED_64(["body"])[0]
        with pytest.raises(YawRuntimeError) as exc_fts_s:
            search_index(idx_nf, q_vec, query_text="body", conn=ro_conn)
        assert exc_fts_s.value.code == "CONSISTENCY_ERROR"
        with pytest.raises(YawRuntimeError) as exc_fts_l:
            lexical_search(idx_nf, "body", ro_conn)
        assert exc_fts_l.value.code == "CONSISTENCY_ERROR"


def test_p8_streaming_rabitq_d_eff_lut_and_columnar_index(tmp_path: Path) -> None:
    # 1. Exact streaming vs brute-force parity across N in {0, 1, 64, 2500}
    for n_rows in (0, 1, 64, 2500):
        db_p = tmp_path / f"stream_{n_rows}.db"
        raw_f32 = _populate_synthetic_f16_db(db_p, n_rows, 64, seed=100 + n_rows)
        with contextlib.closing(open_readonly_db(db_p)) as conn:
            fp_small = compute_db_fingerprints_and_mean(conn, batch_size=7, compute_mean=False)
            fp_big = compute_db_fingerprints_and_mean(conn, batch_size=16_384, compute_mean=False)
            assert fp_small[:4] == fp_big[:4]
            assert np.array_equal(fp_small[4].chunk_ids, fp_big[4].chunk_ids)

            r_small = compute_rabitq_streaming(conn, batch_size=7)
            r_big = compute_rabitq_streaming(conn, batch_size=16_384)
            assert r_small[:4] == r_big[:4]
            assert np.array_equal(r_small[6], r_big[6])
            assert np.allclose(r_small[5], r_big[5], atol=1e-6)
            assert np.allclose(r_small[7], r_big[7], atol=1e-6)
            assert math.isclose(r_small[8], r_big[8], rel_tol=1e-6, abs_tol=1e-6)

            if n_rows > 0:
                mean_ref = raw_f32.mean(axis=0).astype(np.float32) if n_rows >= 2 else np.zeros(64, dtype=np.float32)
                unit_ref = transform_vectors(raw_f32, mean_ref)
                _, svals, _ = np.linalg.svd(unit_ref.astype(np.float64), full_matrices=False)
                eig = (svals * svals) / float(n_rows)
                pos_e = eig[eig > 1e-12]
                probs = pos_e / float(pos_e.sum())
                d_eff_svd = max(2.0, math.exp(-float(np.sum(probs * np.log(probs))))) if n_rows >= 2 else 64.0
                rot = retrieval_rabitq.build_rotator(64)
                codes_ref, ip_ref = retrieval_rabitq.pack_rabitq_soa(unit_ref, rot)
                assert np.array_equal(r_small[6], codes_ref)
                assert np.allclose(r_small[5], mean_ref, atol=1e-6)
                assert np.allclose(r_small[7], ip_ref, atol=1e-5)
                assert math.isclose(r_small[8], d_eff_svd, rel_tol=1e-6, abs_tol=1e-6)

    # 2. Fail-fast consistency checks (NaN, bad byte length, missing chunk in fetch_chunk_pointers)
    nan_db = tmp_path / "stream_nan.db"
    _populate_synthetic_f16_db(nan_db, 8, 64, seed=55)
    with contextlib.closing(sqlite3.connect(nan_db)) as rw:
        rw.execute(
            "UPDATE chunks SET embedding_f16 = ? WHERE chunk_id = 3", (np.full(64, np.nan, dtype="<f2").tobytes(),)
        )
        rw.commit()
    with contextlib.closing(open_readonly_db(nan_db)) as ro:
        with pytest.raises(YawRuntimeError) as exc_nan:
            compute_rabitq_streaming(ro, batch_size=3)
        assert exc_nan.value.code == "CONSISTENCY_ERROR"

    bad_dim_db = tmp_path / "stream_dim.db"
    _populate_synthetic_f16_db(bad_dim_db, 8, 64, seed=56)
    with contextlib.closing(sqlite3.connect(bad_dim_db)) as rw:
        rw.execute("UPDATE chunks SET embedding_f16 = ? WHERE chunk_id = 6", (b"0123",))
        rw.commit()
    with contextlib.closing(open_readonly_db(bad_dim_db)) as ro:
        with pytest.raises(YawRuntimeError) as exc_dim:
            compute_rabitq_streaming(ro, batch_size=3)
        assert exc_dim.value.code == "CONSISTENCY_ERROR"

    # 3. Cached Beta LUT & L1-blocked rabitq_dot_lut parity across multi-block (N=17000) and tail cosines
    d_test = 18.5
    lut, lut_diff, scale = retrieval_rabitq.build_beta_nats_lut(d_test)
    cos_grid = np.linspace(0.0, 0.99999, 513, dtype=np.float64)
    approx_nats = eval_pos_beta_nats_lut(cos_grid, d_test, lut, lut_diff, scale)
    exact_nats = retrieval_rabitq.parametric_null_nats_vec(cos_grid, d_test)
    assert np.allclose(approx_nats, exact_nats, atol=1e-6)

    rng = np.random.default_rng(77)
    x_u = rng.standard_normal((17_000, 64)).astype(np.float32)
    x_u /= np.linalg.norm(x_u, axis=1, keepdims=True)
    rot64 = retrieval_rabitq.build_rotator(64)
    c17, _ = retrieval_rabitq.pack_rabitq_soa(x_u, rot64)
    q_rot = rng.standard_normal(64).astype(np.float32)
    dot_blk = retrieval_rabitq.rabitq_dot_lut(c17, q_rot, 64)
    b_unpacked = retrieval_diffusion.unpack_1bit_bool(c17, np.arange(17_000, dtype=np.intp), 64)
    x_sign = (b_unpacked.astype(np.float32) * np.float32(2.0) - np.float32(1.0)) * np.float32(1.0 / math.sqrt(64))
    dot_ref = (x_sign @ q_rot).astype(np.float32)
    assert np.allclose(dot_blk, dot_ref, atol=1e-5)

    # 4. Zero-copy read-only idx.codes, O(log N) pos_of boundaries, & missing-row fetch_chunk_pointers
    cfg = make_test_config(tmp_path / "col_idx", chunk_size=300, chunk_overlap=0, min_chunk_size=20)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    for k in range(4):
        (cfg.corpus_root / f"d_{k}.md").write_text(f"# D{k}\nOrbital booster sample {k}.\n", encoding="utf-8")
    _index_corpus(cfg)
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        assert idx.codes.flags.writeable is False
        assert idx.codes.base is not None
        assert idx.pos_of(int(idx.chunk_ids[0]) - 1) is None
        assert idx.pos_of(int(idx.chunk_ids[-1]) + 1) is None
        assert idx.pos_of(int(idx.chunk_ids[2])) == 2
        assert empty_retrieval_index().pos_of(1) is None

    miss_ptr_db = tmp_path / "miss_ptr.db"
    miss_ptr_db.write_bytes(cfg.db_path.read_bytes())
    with contextlib.closing(sqlite3.connect(miss_ptr_db)) as rw:
        rw.execute("DELETE FROM chunks WHERE chunk_id = ?", (int(idx.chunk_ids[1]),))
        rw.commit()
    with contextlib.closing(open_readonly_db(miss_ptr_db)) as ro_miss:
        with pytest.raises(YawRuntimeError) as exc_mp:
            fetch_chunk_pointers(ro_miss, idx, [0, 1])
        assert exc_mp.value.code == "CONSISTENCY_ERROR"
        stale_passages = hydrate_ranked_passages(idx, [(int(idx.chunk_ids[1]), 1.0)], cfg.corpus_root, conn=ro_miss)
        assert len(stale_passages) == 1
        assert stale_passages[0].stale_on_disk is True and stale_passages[0].text == ""
        assert fetch_chunk_titles(ro_miss, idx, [int(idx.chunk_ids[1])]) == {}


def test_retrieval_public_api_slip_and_db_edge_guards(tmp_path: Path) -> None:
    exported = dir(retrieval_mod)
    assert "search_index" in exported and "RetrievalIndex" in exported
    with pytest.raises(AttributeError):
        _ = retrieval_mod.nonexistent_retrieval_symbol_xyz
    assert empty_retrieval_index().num_pmi_terms == 0

    stale_ptr = ChunkPointer(chunk_id=7, rel_path="s.md", source_hash="0" * 64, start_line=1, end_line=1)
    stale_hp = HydratedPassage(stale_ptr, "", 0.25, stale_on_disk=True)
    payload = build_recall_payload((stale_hp,), next_candidates=[(9999, 0.1)], card_queued=True)
    assert payload["results"][0]["stale"] is True
    assert payload["next"][0]["label"] == "9999"
    assert payload["card_queued"] is True
    with pytest.raises(ValueError):
        build_recall_payload((), links=[("bad", 1, 2, "")])

    corrupt_db = tmp_path / "corrupt.db"
    corrupt_db.write_bytes(b"not a valid sqlite3 database payload")
    with pytest.raises(sqlite3.DatabaseError):
        open_readonly_db(corrupt_db)

    no_vocab_db = tmp_path / "no_vocab.db"
    with contextlib.closing(sqlite3.connect(no_vocab_db)) as rw:
        rw.execute('CREATE VIRTUAL TABLE chunk_fts USING fts5(title, body, tokenize="unicode61 remove_diacritics 1")')
        rw.commit()
    with contextlib.closing(open_readonly_db(no_vocab_db)) as ro:
        with pytest.raises(YawRuntimeError) as exc_nv, snapshot_tx(ro, require_fts=True):
            pass
        assert exc_nv.value.code == "CONSISTENCY_ERROR"

    assert normalize_fts_unicode61("中 a") == "中 a"
    for bad_emb in (None, b"", b"123"):
        with pytest.raises(YawRuntimeError) as exc_emb:
            retrieval_db.validate_chunk_embedding_bytes(bad_emb, 1, None)
        assert exc_emb.value.code == "CONSISTENCY_ERROR"

    with contextlib.closing(sqlite3.connect(":memory:")) as mem:
        for bad_bs in (True, 0):
            with pytest.raises(ValueError):
                compute_db_fingerprints_and_mean(mem, batch_size=bad_bs)


def test_index_and_citation_graph_blob_corruption_guards(tmp_path: Path) -> None:
    empty_db = tmp_path / "no_chunks.db"
    with contextlib.closing(sqlite3.connect(empty_db)) as rw:
        rw.execute("CREATE TABLE dummy (id INTEGER)")
        rw.commit()
    with contextlib.closing(open_readonly_db(empty_db)) as ro:
        assert build_retrieval_index(ro).size == 0

    zero_chunks_db = tmp_path / "zero_chunks.db"
    with contextlib.closing(sqlite3.connect(zero_chunks_db)) as rw:
        rw.execute(
            "CREATE TABLE chunks (chunk_id INTEGER PRIMARY KEY, embedding_f16 BLOB, rel_path TEXT, "
            "source_hash TEXT, start_line INTEGER, end_line INTEGER, char_start INTEGER, "
            "char_end INTEGER, ast_island_start INTEGER, ast_island_end INTEGER, title TEXT)"
        )
        rw.commit()
    empty_corp = tmp_path / "empty_corp"
    empty_corp.mkdir()
    with contextlib.closing(open_readonly_db(zero_chunks_db)) as ro:
        arts = compute_index_artifacts(ro, empty_corp)
        assert arts.n_chunks == 0 and arts.codes_blob == b""

    assert retrieval_operators.build_dc_csr(np.zeros(0, dtype=np.uint32), 0)[0].tolist() == [0]
    assert extract_title_keys("   ") == []
    assert extract_title_keys("京都市区") == [("京都市区",)]

    cfg = make_test_config(tmp_path / "corrupt_idx", chunk_size=300, chunk_overlap=0, min_chunk_size=20)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "alpha.md").write_text(
        "# Alpha Lattice\nAlpha Lattice cites Beta Manifold via quantumflux bridge.\n", encoding="utf-8"
    )
    (cfg.corpus_root / "beta.md").write_text(
        "# Beta Manifold\nBeta Manifold cites Alpha Lattice via quantumflux bridge.\n", encoding="utf-8"
    )
    for k in range(3):
        (cfg.corpus_root / f"geo_{k}.md").write_text(f"# Geo {k}\nBasalt limestone sample {k}.\n", encoding="utf-8")
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
    assert idx.citation_graph is not None and idx.num_pmi_terms >= 1
    cg = idx.citation_graph

    sql_mutations: list[tuple[str, tuple[Any, ...], str]] = [
        ("DROP TABLE citation_graph", (), "INDEX_NOT_READY"),
        ("DELETE FROM rabitq_index", (), "INDEX_NOT_READY"),
        ("DELETE FROM citation_graph", (), "INDEX_NOT_READY"),
        ("UPDATE rabitq_index SET n_words = 99 WHERE id = 1", (), "CONSISTENCY_ERROR"),
        ("UPDATE rabitq_index SET ip_norm_blob = X'00' WHERE id = 1", (), "CONSISTENCY_ERROR"),
        ("UPDATE rabitq_index SET mean_blob = X'00' WHERE id = 1", (), "CONSISTENCY_ERROR"),
        ("UPDATE rabitq_index SET d_eff_shannon = 1.0 WHERE id = 1", (), "CONSISTENCY_ERROR"),
        (
            "UPDATE rabitq_index SET ip_norm_blob = ? WHERE id = 1",
            (np.zeros(idx.size, dtype="<f4").tobytes(),),
            "CONSISTENCY_ERROR",
        ),
        ("UPDATE citation_graph SET vec_sha256 = 'stale_cg' WHERE id = 1", (), "INDEX_NOT_READY"),
    ]
    for i, (stmt, params, exp_code) in enumerate(sql_mutations):
        mut_db = tmp_path / f"mut_idx_{i}.db"
        mut_db.write_bytes(cfg.db_path.read_bytes())
        with contextlib.closing(sqlite3.connect(mut_db)) as rw:
            rw.execute(stmt, params)
            rw.commit()
        with contextlib.closing(open_readonly_db(mut_db)) as ro_mut:
            with pytest.raises(YawRuntimeError) as exc_mut:
                build_retrieval_index(ro_mut)
            assert exc_mut.value.code == exp_code

    n, nd = idx.size, len(idx.distinct_paths)
    bad_blobs: list[bytes] = [
        b"",
        b"not-zlib-stream",
        zlib.compress(b"YCG1"),
        _pack_custom_cg_blob(cg, magic=b"BAD!"),
        _pack_custom_cg_blob(cg, n_override=n + 1),
        zlib.compress(zlib.decompress(retrieval_blob.pack_citation_graph_blob(cg))[:-1]),
        _pack_custom_cg_blob(cg, fi_override=np.r_[1, cg.fi[1:]]),
        _pack_custom_cg_blob(cg, fx_override=np.r_[nd, cg.fx[1:]]),
        _pack_custom_cg_blob(cg, rx_override=np.r_[n, cg.rx[1:]]),
        _pack_custom_cg_blob(cg, pmi_indices_override=np.r_[n, cg.pmi_indices[1:]]),
        _pack_custom_cg_blob(cg, cpmi_indices_override=np.r_[len(cg.pmi_terms), cg.cpmi_indices[1:]]),
        _pack_custom_cg_blob(cg, meta_bytes_override=b"\xff\xfe"),
        _pack_custom_cg_blob(cg, meta_bytes_override=b"[1]"),
    ]
    for bad_blob in bad_blobs:
        with pytest.raises(YawRuntimeError) as exc_cg:
            retrieval_blob.unpack_citation_graph_blob(bad_blob, idx.path_idx, nd)
        assert exc_cg.value.code == "CONSISTENCY_ERROR"

    # Unsorted fx sorts cleanly; duplicate fx raises CONSISTENCY_ERROR; masked edge/PMI subsets hit empty guards
    unsorted_cg = replace(cg, fi=np.array([0, 2, 2, 2, 2, 2], dtype=np.int32), fx=np.array([2, 1], dtype=np.int32))
    ops_sorted = retrieval_operators.build_diffusion_operators(
        unsorted_cg, idx.path_idx, codes=idx.codes, dim=idx.dim, d_eff=idx.d_eff
    )
    assert ops_sorted.edge_f_cols is not None and ops_sorted.edge_f_cols.tolist() == [1, 2]

    dup_cg = replace(cg, fi=np.array([0, 2, 2, 2, 2, 2], dtype=np.int32), fx=np.array([1, 1], dtype=np.int32))
    with pytest.raises(YawRuntimeError) as exc_dup:
        retrieval_operators.build_diffusion_operators(
            dup_cg, idx.path_idx, codes=idx.codes, dim=idx.dim, d_eff=idx.d_eff
        )
    assert exc_dup.value.code == "CONSISTENCY_ERROR"

    # Mask all non-geo docs so fx & cpmi edges are filtered out while geo_0 remains eligible
    geo0_only = np.array([p == "geo_0.md" for p in idx.distinct_paths], dtype=bool)[idx.path_idx]
    ops_masked = retrieval_operators.build_diffusion_operators(
        cg, idx.path_idx, codes=idx.codes, dim=idx.dim, d_eff=idx.d_eff, eligible=geo0_only
    )
    assert ops_masked.d_own is None and ops_masked.p2c is None


def test_rabitq_boundary_and_non_byte_aligned_dims() -> None:
    assert retrieval_rabitq.compute_shannon_d_eff(np.zeros((1, 16), dtype=np.float32)) == 16.0
    assert retrieval_rabitq.compute_shannon_d_eff(np.zeros((4, 8), dtype=np.float32)) == 4.0

    rot10 = retrieval_rabitq.build_rotator(10)
    empty_c, empty_ip = retrieval_rabitq.pack_rabitq_soa(np.zeros((0, 10), dtype=np.float32), rot10)
    assert empty_c.shape == (8, 0) and empty_ip.shape == (0,)
    assert retrieval_rabitq.rabitq_dot_lut(empty_c, np.ones(10, dtype=np.float32), 10).size == 0
    assert retrieval_diffusion.unpack_1bit_bool(empty_c, np.zeros(0, dtype=np.intp), 10).shape == (0, 10)
    assert not hasattr(retrieval_rabitq, "unpack_1bit_signed")
    assert retrieval_rabitq.pack_doc_1bit_codes(
        empty_c, 10, np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), 0
    ).shape == (2, 0)
    assert (
        retrieval_rabitq.compute_edge_ham_cos(
            empty_c, np.zeros((2, 1), dtype=np.uint8), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), 10
        ).size
        == 0
    )

    rng = np.random.default_rng(11)
    vecs10 = rng.standard_normal((3, 10)).astype(np.float32)
    vecs10 /= np.linalg.norm(vecs10, axis=1, keepdims=True)
    codes10, _ = retrieval_rabitq.pack_rabitq_soa(vecs10, rot10)
    doc_codes10 = retrieval_rabitq.pack_doc_1bit_codes(
        codes10, 10, np.array([0, 1, 2], dtype=np.int32), np.array([0, 0, 1], dtype=np.int32), 2
    )
    edge_cos10 = retrieval_rabitq.compute_edge_ham_cos(
        codes10, doc_codes10, np.array([0, 2], dtype=np.int32), np.array([1, 0], dtype=np.int32), 10
    )
    assert edge_cos10.shape == (2,) and np.all(np.isfinite(edge_cos10))

    assert retrieval_rabitq.grouped_softmax(np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float64), 0).size == 0
    cos_g = np.array([0.0, 0.35, 0.9], dtype=np.float64)
    assert np.allclose(
        eval_pos_beta_nats_lut(cos_g, 8.0, None, None, 0.0),
        retrieval_rabitq.parametric_null_nats_vec(cos_g, 8.0),
    )
    assert retrieval_rabitq.sigmoid(35.0) == 1.0
    assert retrieval_rabitq.sigmoid(-35.0) == 0.0

    with contextlib.closing(sqlite3.connect(":memory:")) as mem:
        mem.execute(
            "CREATE TABLE chunks (chunk_id INTEGER PRIMARY KEY, embedding_f16 BLOB, rel_path TEXT, "
            "source_hash TEXT, start_line INTEGER, end_line INTEGER, char_start INTEGER, "
            "char_end INTEGER, ast_island_start INTEGER, ast_island_end INTEGER, title TEXT)"
        )
        mem.execute(
            "INSERT INTO chunks VALUES (1, ?, 'a.md', 'h', 1, 1, 0, 5, 1, 1, '')",
            (vecs10[0].astype("<f2").tobytes(),),
        )
        with pytest.raises(ValueError):
            compute_rabitq_streaming(mem, batch_size=0)
        with pytest.raises(YawRuntimeError) as exc_drift:
            compute_rabitq_streaming(mem, pass1=(2, 10, "sha_v", "sha_s", np.zeros(10, dtype=np.float32)))
        assert exc_drift.value.code == "CONSISTENCY_ERROR"


def test_format_passages_text_parity_and_readonly_uri_escaping(tmp_path: Path) -> None:

    from yaw.retrieval import build_recall_payload, format_passages_text

    ptr = ChunkPointer(
        chunk_id=42,
        rel_path="alpha.md",
        source_hash="h42",
        start_line=1,
        end_line=3,
        title="Alpha Title",
    )
    hp = HydratedPassage(pointer=ptr, text="Body content.", score=0.875)
    sr = SearchResult(
        ranked=((42, 0.875),),
        log_bf=1.5,
        max_chunk_score=0.875,
        top1_cosine=0.75,
        d_eff=8.0,
        n_candidates=1,
        coverage=0.5,
        next_candidates=((99, 0.25),),
        links=(("cite", 42, 99, ""), ("pmi", 42, 99, "cryo")),
        uncovered_terms=("zircaloy",),
        absent_terms=("quasarzx",),
    )
    next_t = {42: "Alpha Node", 99: "Beta Node"}
    payload_nt = build_recall_payload([hp], search_result=sr, next_titles=next_t, card_queued=True)
    assert payload_nt["links"][0]["src_label"] == "Alpha Node"
    assert payload_nt["links"][0]["dst_label"] == "Beta Node"
    expected = format_recall_text(payload_nt, include_title=True)
    direct = format_passages_text([hp], search_result=sr, next_titles=next_t, card_queued=True, include_title=True)
    assert direct == expected
    assert '#1 "Alpha Node" -> 99 "Beta Node"' in direct
    assert '#1 "Alpha Node" ~pmi("cryo")~ 99 "Beta Node"' in direct
    assert payload_nt["links"][0]["src"] == 42 and payload_nt["links"][0]["dst"] == 99
    assert "[chunk_id=" not in direct.split("\nnext:", 1)[1]
    assert "gaps: in corpus (not shown): zircaloy | not in corpus: quasarzx" in direct

    bad_sr = SearchResult(
        ranked=((42, 0.875),),
        log_bf=1.5,
        max_chunk_score=0.875,
        top1_cosine=0.75,
        d_eff=8.0,
        n_candidates=1,
        coverage=0.5,
        links=(cast(Any, ("bogus", 42, 99, "")),),
    )
    with pytest.raises(ValueError, match="Unsupported recall link kind"):
        format_passages_text([hp], search_result=bad_sr)

    special_dir = tmp_path / "dir with space #hash"
    special_dir.mkdir(parents=True)
    db_file = special_dir / "yaw #1.db"
    c = sqlite3.connect(db_file)
    c.execute("CREATE TABLE t(x INT)")
    c.close()
    with contextlib.closing(open_readonly_db(db_file)) as ro:
        assert ro.execute("SELECT COUNT(*) FROM t").fetchone() == (0,)


def test_rabitq_dot_lut_bit_exact_boundaries_and_positions() -> None:
    rng = np.random.default_rng(7)
    dims = (1, 7, 8, 13, 63, 64, 65, 128, 768)
    counts = (0, 1, 8191, 8192, 16384, 32768, 35000)
    max_n = counts[-1]

    for dim in dims:
        rot = build_rotator(dim)
        vecs = rng.standard_normal((max_n, dim)).astype(np.float32)
        vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), np.float32(1e-12))
        codes_full, ip_norm_full = pack_rabitq_soa(vecs, rot)
        q = rng.standard_normal(dim).astype(np.float32)
        q /= max(1e-12, float(np.linalg.norm(q)))
        q_rot = rotate_vectors(rot, q)

        active_bytes, lut = build_rabitq_lut(q_rot, dim)
        assert active_bytes == (dim + 7) // 8 and lut.shape == (active_bytes, 256) and lut.dtype == np.float32

        ref_full = np.zeros(max_n, dtype=np.float32)
        for b in range(active_bytes):
            ref_full += lut[b, codes_full[b]]

        for n in counts:
            codes_n = codes_full[:, :n]
            dots = rabitq_dot_lut(codes_n, q_rot, dim)
            assert dots.shape == (n,) and dots.dtype == np.float32
            assert np.array_equal(dots, ref_full[:n])

        expected_cos = (ref_full / np.maximum(ip_norm_full, 1e-6)).astype(np.float32)
        assert rabitq_cosine_lut_positions(codes_full, ip_norm_full, q_rot, dim, np.zeros(0, dtype=np.intp)).size == 0

        singleton_pos = np.array([16384], dtype=np.intp)
        assert np.array_equal(
            rabitq_cosine_lut_positions(codes_full, ip_norm_full, q_rot, dim, singleton_pos),
            expected_cos[singleton_pos],
        )

        subset_pos = np.array([max_n - 1, 0, 8192, 8191, 16384, 32768, 77], dtype=np.intp)
        assert np.array_equal(
            rabitq_cosine_lut_positions(codes_full, ip_norm_full, q_rot, dim, subset_pos),
            expected_cos[subset_pos],
        )
