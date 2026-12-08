"""Unmocked real-substrate tests for coarse 4-bit IVF indexing, generation cache, delta sync, and search."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import sqlite3
import struct
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from cocoindex.connectorkits.fingerprint import fingerprint_str
from numpy.typing import NDArray

import yaw.pipeline.targets as pipeline_targets
import yaw.retrieval.index as retrieval_index
import yaw.retrieval.ivf as retrieval_ivf
from tests.retrieval.retrieval_helpers import _index_corpus, _populate_synthetic_f16_db
from tests.wire_replay import make_test_config
from yaw.core import YawRuntimeError
from yaw.pipeline import open_managed_db, reconcile_index_tables
from yaw.retrieval import (
    IVF_MIN_CHUNKS,
    CoarseIvfIndex,
    build_coarse_ivf_index_from_conn,
    build_coarse_ivf_index_from_vectors,
    build_retrieval_index,
    clear_ivf_cache_for_conn,
    compute_db_fingerprints_and_mean,
    compute_exact_cosines,
    compute_stage1_cosines,
    eval_counterfactual_rerank,
    expand_citation_neighbors,
    ivf_query_cosines,
    load_or_build_coarse_ivf,
    open_readonly_db,
    prepare_counterfactual_pass1,
    search_index,
    snapshot_tx,
    sync_ivf_cache_from_conn,
    transform_vectors,
)
from yaw.retrieval.diffusion import prepare_query_vector


def _make_clustered_unit_vecs(
    n_clusters: int,
    per_cluster: int,
    dim: int,
    *,
    seed: int = 17,
    noise_scale: float = 0.12,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_clusters, dim)).astype(np.float32)
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), np.float32(1e-12))
    noise = rng.standard_normal((n_clusters * per_cluster, dim)).astype(np.float32) * np.float32(noise_scale)
    vecs = np.repeat(centers, per_cluster, axis=0) + noise
    vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), np.float32(1e-12))
    return vecs.astype(np.float32, copy=False), centers


def _populate_clustered_f16_db(
    db_path: Path,
    n_clusters: int,
    per_cluster: int,
    dim: int,
    *,
    seed: int = 41,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    vecs, centers = _make_clustered_unit_vecs(n_clusters, per_cluster, dim, seed=seed)
    f16_vecs = vecs.astype("<f2")
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE chunks (
                chunk_id INTEGER PRIMARY KEY,
                embedding_f16 BLOB NOT NULL,
                rel_path TEXT NOT NULL,
                source_hash TEXT NOT NULL,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                char_start INTEGER NOT NULL,
                char_end INTEGER NOT NULL,
                ast_island_start INTEGER NOT NULL,
                ast_island_end INTEGER NOT NULL,
                title TEXT NOT NULL
            )
            """
        )
        rows = [
            ((i + 1) * 3, f16_vecs[i].tobytes(), f"doc_{i % 5}.md", f"hash_{i}", 1, 2, 0, 20, 1, 2, f"Title {i}")
            for i in range(vecs.shape[0])
        ]
        conn.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
        conn.commit()
    return f16_vecs.astype(np.float32), centers


def _db_ivf_state(db_path: Path) -> tuple[int, int, str, NDArray[np.int64], NDArray[np.float32]]:
    with contextlib.closing(open_readonly_db(db_path)) as ro, snapshot_tx(ro, require_fts=False):
        n, dim, vec_sha, _src_sha, cols, mean_vec = compute_db_fingerprints_and_mean(ro, compute_mean=True)
        assert mean_vec is not None
        return n, dim, vec_sha, cols.chunk_ids, mean_vec


def _read_current_ivf_meta(
    db_dir: Path, stem: str
) -> tuple[str, tuple[int, int, int, int, int], str, NDArray[np.float32]]:
    gen_id = (db_dir / f"{stem}.ivf.current").read_text(encoding="utf-8").strip()
    meta_raw = (db_dir / f"{stem}.ivf.{gen_id}.meta").read_bytes()
    magic, dim, nbits, clusters, n_stored, n_tomb, sha_len = struct.unpack_from("<4s6I", meta_raw, 0)
    assert magic == b"YIV1"
    vec_sha = meta_raw[28 : 28 + sha_len].decode("utf-8")
    stored_mean = np.frombuffer(meta_raw, dtype="<f4", count=dim, offset=28 + sha_len).copy()
    return gen_id, (dim, nbits, clusters, n_stored, n_tomb), vec_sha, stored_mean


def _sync_db_ivf(
    db_path: Path, d_eff: float = 48.0, *, sha_suffix: str = ""
) -> tuple[int, int, str, NDArray[np.int64], NDArray[np.float32]]:
    n, dim, vec_sha, cids, mean_vec = _db_ivf_state(db_path)
    with contextlib.closing(open_readonly_db(db_path)) as ro:
        sync_ivf_cache_from_conn(ro, n, dim, mean_vec, vec_sha + sha_suffix, d_eff, min_chunks=64)
    return n, dim, vec_sha + sha_suffix, cids, mean_vec


def _mean_recall_at_k(
    ivf: CoarseIvfIndex,
    unit_vecs: NDArray[np.float32],
    queries: NDArray[np.float32],
    *,
    k: int = 20,
) -> float:
    recalls: list[float] = []
    for q in queries:
        exact_sims = unit_vecs @ q
        exact_top = set(np.argsort(-exact_sims)[:k].tolist())
        cos_ivf, _ = ivf_query_cosines(ivf, q)
        ivf_top = set(np.argsort(-cos_ivf)[:k].tolist())
        recalls.append(len(exact_top & ivf_top) / float(k))
    return float(np.mean(recalls))


def test_ivf_threshold_guards_and_consistency_errors(tmp_path: Path) -> None:
    assert IVF_MIN_CHUNKS == 4
    assert build_coarse_ivf_index_from_vectors(np.zeros((100,), dtype=np.float32), min_chunks=4) is None
    assert build_coarse_ivf_index_from_vectors(np.zeros((0, 64), dtype=np.float32), min_chunks=4) is None
    assert build_coarse_ivf_index_from_vectors(np.zeros((3, 64), dtype=np.float32), min_chunks=4) is None
    assert build_coarse_ivf_index_from_vectors(np.zeros((64, 64), dtype=np.float32), min_chunks=128) is None
    assert build_coarse_ivf_index_from_vectors(np.zeros((128, 32), dtype=np.float32), min_chunks=4) is None

    below_min_3_db = tmp_path / "below_min_3.db"
    _populate_synthetic_f16_db(below_min_3_db, 3, 64, seed=3)
    n3, d3, sha3, cids3, mean3 = _db_ivf_state(below_min_3_db)
    with contextlib.closing(open_readonly_db(below_min_3_db)) as ro_3:
        assert build_coarse_ivf_index_from_conn(ro_3, n3, d3, mean3) is None
        assert not sync_ivf_cache_from_conn(ro_3, n3, d3, mean3, sha3, 16.0)
        assert load_or_build_coarse_ivf(ro_3, n3, d3, mean3, cids3, sha3) is None
        assert list(tmp_path.glob("below_min_3.ivf.*")) == []

    # Small corpora (n in (4, 8, 15, 32), dim=64, including identical vectors) build and persist 4-bit IVF cleanly
    for small_n in (4, 8, 15, 32):
        small_db = tmp_path / f"small_{small_n}.db"
        _populate_synthetic_f16_db(small_db, small_n, 64, seed=10 + small_n)
        ns, ds, shas, cidss, means = _db_ivf_state(small_db)
        expected_cl = max(2, int(np.sqrt(small_n)))
        with contextlib.closing(open_readonly_db(small_db)) as ro_s:
            ivf_s = build_coarse_ivf_index_from_conn(ro_s, ns, ds, means, min_chunks=4)
            assert ivf_s is not None and ivf_s.num_clusters == expected_cl and ivf_s.n_chunks == small_n
            assert sync_ivf_cache_from_conn(ro_s, ns, ds, means, shas, 16.0, min_chunks=4) is True
            ivf_loaded = load_or_build_coarse_ivf(ro_s, ns, ds, means, cidss, shas, min_chunks=4)
            assert ivf_loaded is not None and ivf_loaded.num_clusters == expected_cl
            q_probe = np.eye(1, 64, dtype=np.float32)[0]
            cos_s, valid_s = ivf_query_cosines(ivf_loaded, q_probe)
            assert valid_s.size == small_n and np.all(np.isfinite(cos_s))

    ident_vecs = np.full((15, 64), 1.0 / 8.0, dtype=np.float32)
    ivf_ident = build_coarse_ivf_index_from_vectors(ident_vecs, min_chunks=4)
    assert ivf_ident is not None and ivf_ident.num_clusters == 3 and int(ivf_ident.index.num_points) == 15

    small_d_db = tmp_path / "small_d.db"
    _populate_synthetic_f16_db(small_d_db, 80, 32, seed=5)
    nd, dd, shad, cidsd, meand = _db_ivf_state(small_d_db)
    with contextlib.closing(open_readonly_db(small_d_db)) as ro_d:
        assert build_coarse_ivf_index_from_conn(ro_d, nd, dd, meand, min_chunks=4) is None
        assert not sync_ivf_cache_from_conn(ro_d, nd, dd, meand, shad, 16.0, min_chunks=4)
        assert load_or_build_coarse_ivf(ro_d, nd, dd, meand, cidsd, shad, min_chunks=4) is None
        assert list(tmp_path.glob("small_d.ivf.*")) == []

    below_min_db = tmp_path / "below_min.db"
    _populate_synthetic_f16_db(below_min_db, 96, 64, seed=7)
    nb, db, shab, _, meanb = _db_ivf_state(below_min_db)
    with contextlib.closing(open_readonly_db(below_min_db)) as ro_b:
        assert build_coarse_ivf_index_from_conn(ro_b, nb, db, meanb, min_chunks=128) is None
        with pytest.raises(YawRuntimeError) as exc_conn:
            build_coarse_ivf_index_from_conn(ro_b, nb + 5, db, meanb, min_chunks=4)
        assert exc_conn.value.code == "CONSISTENCY_ERROR"
        with pytest.raises(YawRuntimeError) as exc_sync:
            sync_ivf_cache_from_conn(ro_b, nb + 5, db, meanb, shab, 32.0, min_chunks=4)
        assert exc_sync.value.code == "CONSISTENCY_ERROR"


def test_ivf_deterministic_clustered_recall20_and_negative_top1() -> None:
    n_clusters, per_cluster, dim = 16, 32, 128
    n = n_clusters * per_cluster
    assert n == 512
    vecs, centers = _make_clustered_unit_vecs(n_clusters, per_cluster, dim, seed=19, noise_scale=0.10)

    ivf_a = build_coarse_ivf_index_from_vectors(vecs, min_chunks=64)
    ivf_b = build_coarse_ivf_index_from_vectors(vecs, min_chunks=64)
    assert ivf_a is not None and ivf_b is not None
    assert ivf_a.n_chunks == n and int(ivf_a.index.num_points) == n
    assert ivf_a.dim == dim and ivf_a.num_clusters == max(2, int(np.sqrt(n)))

    rng = np.random.default_rng(23)
    queries = centers + rng.standard_normal(centers.shape).astype(np.float32) * np.float32(0.05)
    queries /= np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), np.float32(1e-12))
    for q in queries:
        cos_a, ids_a = ivf_query_cosines(ivf_a, q)
        cos_b, ids_b = ivf_query_cosines(ivf_b, q)
        assert np.array_equal(cos_a, cos_b) and np.array_equal(ids_a, ids_b)

    assert _mean_recall_at_k(ivf_a, vecs, queries, k=20) >= 0.95

    pos_vecs = np.full((128, 64), 1.0 / 8.0, dtype=np.float32)
    ivf_pos = build_coarse_ivf_index_from_vectors(pos_vecs, min_chunks=64)
    assert ivf_pos is not None
    cos_neg, probed_neg = ivf_query_cosines(ivf_pos, -pos_vecs[0], k=16, nprobe=2)
    assert 0 < probed_neg.size < 128
    assert float(cos_neg[probed_neg].max()) < 0.0
    unprobed_mask = np.ones(128, dtype=bool)
    unprobed_mask[probed_neg] = False
    assert np.all(cos_neg[unprobed_mask] == 0.0)


def test_ivf_generation_cache_scoping_readonly_and_memory(tmp_path: Path) -> None:
    dim = 64
    yaw_db = tmp_path / "yaw.db"
    opt_db = tmp_path / "optimize_yaw.db"
    vecs_y = _populate_synthetic_f16_db(yaw_db, 96, dim, seed=11)
    _populate_synthetic_f16_db(opt_db, 96, dim, seed=23)
    ny, dy, shay, cidsy, meany = _db_ivf_state(yaw_db)
    no, do, shao, cidso, meano = _db_ivf_state(opt_db)

    with contextlib.closing(open_readonly_db(yaw_db)) as ro_y, contextlib.closing(open_readonly_db(opt_db)) as ro_o:
        assert sync_ivf_cache_from_conn(ro_y, ny, dy, meany, shay, 32.0, min_chunks=64) is True
        assert sync_ivf_cache_from_conn(ro_y, ny, dy, meany, shay, 32.0, min_chunks=64) is False
        assert sync_ivf_cache_from_conn(ro_o, no, do, meano, shao, 32.0, min_chunks=64) is True

        gen_y = (tmp_path / "yaw.ivf.current").read_text(encoding="utf-8").strip()
        assert (tmp_path / f"yaw.ivf.{gen_y}.rabitq").is_file()
        assert (tmp_path / f"yaw.ivf.{gen_y}.meta").is_file()
        assert (tmp_path / "optimize_yaw.ivf.current").is_file()

        ivf_y = load_or_build_coarse_ivf(ro_y, ny, dy, meany, cidsy, shay, min_chunks=64)
        assert ivf_y is not None and ivf_y.point_to_pos is None and ivf_y.n_chunks == ny
        q_y = transform_vectors(vecs_y[0:1], meany)[0]
        cos_y, valid_y = ivf_query_cosines(ivf_y, q_y, k=32, nprobe=4)
        assert 0 in valid_y and cos_y[0] > 0.7

        clear_ivf_cache_for_conn(ro_y)
        assert list(tmp_path.glob("yaw.ivf.*")) == []
        assert (tmp_path / "optimize_yaw.ivf.current").is_file()

        ivf_fallback = load_or_build_coarse_ivf(ro_y, ny, dy, meany, cidsy, shay, min_chunks=64)
        assert ivf_fallback is not None and ivf_fallback.n_chunks == ny
        assert list(tmp_path.glob("yaw.ivf.*")) == []

        ivf_o = load_or_build_coarse_ivf(ro_o, no, do, meano, cidso, shao, min_chunks=64)
        assert ivf_o is not None and ivf_o.n_chunks == no

    # :memory: DB never writes cache files and falls back cleanly on load_or_build_coarse_ivf
    mem_vecs = _make_clustered_unit_vecs(4, 16, dim, seed=31)[0].astype("<f2")
    with contextlib.closing(sqlite3.connect(":memory:")) as mem:
        mem.execute("CREATE TABLE chunks (chunk_id INTEGER PRIMARY KEY, embedding_f16 BLOB)")
        mem.executemany(
            "INSERT INTO chunks VALUES (?, ?)",
            [(i + 1, mem_vecs[i].tobytes()) for i in range(64)],
        )
        mem_cids = np.arange(1, 65, dtype=np.int64)
        mem_mean = np.zeros(dim, dtype=np.float32)
        assert not sync_ivf_cache_from_conn(mem, 64, dim, mem_mean, "mem-sha", 32.0, min_chunks=64)
        ivf_mem = load_or_build_coarse_ivf(mem, 64, dim, mem_mean, mem_cids, "mem-sha", min_chunks=64)
        assert ivf_mem is not None and ivf_mem.n_chunks == 64
        clear_ivf_cache_for_conn(mem)


def test_reconcile_index_tables_clears_stale_ivf_cache_on_clear_and_small_db(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "doc.md").write_text("# Doc\nQuartz crystal sample.\n", encoding="utf-8")
    db_path = tmp_path / "yaw.db"
    mgr = open_managed_db(db_path)
    try:
        stale_ptr = tmp_path / "yaw.ivf.current"
        stale_meta = tmp_path / "yaw.ivf.oldgen.meta"
        stale_rabitq = tmp_path / "yaw.ivf.oldgen.rabitq"
        stale_ptr.write_text("oldgen\n", encoding="utf-8")
        stale_meta.write_bytes(b"stale")
        stale_rabitq.write_bytes(b"stale")

        with mgr.transaction() as conn:
            conn.execute(
                """
                CREATE TABLE chunks (
                    chunk_id INTEGER PRIMARY KEY,
                    embedding_f16 BLOB NOT NULL,
                    rel_path TEXT NOT NULL,
                    source_hash TEXT NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    char_start INTEGER NOT NULL,
                    char_end INTEGER NOT NULL,
                    ast_island_start INTEGER NOT NULL,
                    ast_island_end INTEGER NOT NULL,
                    title TEXT NOT NULL
                )
                """
            )
            vec = np.ones(64, dtype=np.float32) / 8.0
            src_hash = fingerprint_str("# Doc\nQuartz crystal sample.").hex()
            conn.execute(
                "INSERT INTO chunks VALUES (1, ?, 'doc.md', ?, 1, 2, 0, 29, 1, 2, 'Doc')",
                (vec.astype("<f2").tobytes(), src_hash),
            )

        # n=1 (< IVF_MIN_CHUNKS=4) clears stale yaw.ivf.* sidecars
        assert reconcile_index_tables(mgr, embedding_model="test-model", task_mode="retrieval", corpus_root=corpus)
        assert list(tmp_path.glob("yaw.ivf.*")) == []

        # n=4 (dim=64) builds fresh 4-bit IVF cache with num_clusters=2
        with mgr.transaction() as conn:
            for cid in (2, 3, 4):
                conn.execute(
                    "INSERT INTO chunks VALUES (?, ?, 'doc.md', ?, 1, 2, 0, 29, 1, 2, 'Doc')",
                    (cid, vec.astype("<f2").tobytes(), src_hash),
                )
        stale_ptr.write_text("oldgen\n", encoding="utf-8")
        stale_meta.write_bytes(b"stale")
        stale_rabitq.write_bytes(b"stale")
        assert reconcile_index_tables(mgr, embedding_model="test-model", task_mode="retrieval", corpus_root=corpus)
        assert (tmp_path / "yaw.ivf.current").is_file()
        assert not (tmp_path / "yaw.ivf.oldgen.meta").exists()
        assert not (tmp_path / "yaw.ivf.oldgen.rabitq").exists()
        gen_cur, (_, _, cl_cur, s_cur, t_cur), _, _ = _read_current_ivf_meta(tmp_path, "yaw")
        assert gen_cur != "oldgen" and cl_cur == 2 and s_cur == 4 and t_cur == 0

        # Emptying chunks (n=0) clears all IVF cache files
        with mgr.transaction() as conn:
            conn.execute("DELETE FROM chunks")

        assert reconcile_index_tables(mgr, embedding_model="test-model", task_mode="retrieval", corpus_root=corpus)
        assert list(tmp_path.glob("yaw.ivf.*")) == []

        # n=4 below IVF_MIN_DIM (dim=32) clears stale IVF sidecars
        with mgr.transaction() as conn:
            for cid in (10, 11, 12, 13):
                conn.execute(
                    "INSERT INTO chunks VALUES (?, ?, 'doc.md', ?, 1, 2, 0, 29, 1, 2, 'Doc')",
                    (cid, (np.ones(32, dtype=np.float32) / 8.0).astype("<f2").tobytes(), src_hash),
                )
        stale_ptr.write_text("oldgen\n", encoding="utf-8")
        stale_meta.write_bytes(b"stale")
        assert reconcile_index_tables(mgr, embedding_model="test-model", task_mode="retrieval", corpus_root=corpus)
        assert list(tmp_path.glob("yaw.ivf.*")) == []
    finally:
        mgr.close()


def test_ivf_incremental_delta_sync_point_mapping_and_recall20(tmp_path: Path) -> None:
    n_clusters, per_cluster, dim = 16, 32, 128
    n0 = n_clusters * per_cluster
    db_path = tmp_path / "delta.db"
    raw0, centers = _populate_clustered_f16_db(db_path, n_clusters, per_cluster, dim, seed=41)
    _, _, _, cids1, mean1 = _sync_db_ivf(db_path)
    gen1, _, _, _ = _read_current_ivf_meta(tmp_path, "delta")

    rng = np.random.default_rng(99)
    del_cids = [int(cids1[2]), int(cids1[50]), int(cids1[150]), int(cids1[300])]
    mod_cids = [int(cids1[10]), int(cids1[120]), int(cids1[400])]
    ins_cids = [5, 250, 901, 2001, 2002]
    mod_vecs = np.vstack([centers[0], centers[5], centers[11]]).astype("<f2")
    ins_vecs = np.vstack([centers[2], centers[4], centers[7], centers[9], centers[13]]).astype("<f2")

    with contextlib.closing(sqlite3.connect(db_path)) as rw:
        rw.executemany("DELETE FROM chunks WHERE chunk_id = ?", [(c,) for c in del_cids])
        rw.executemany(
            "UPDATE chunks SET embedding_f16 = ? WHERE chunk_id = ?",
            [(mod_vecs[i].tobytes(), c) for i, c in enumerate(mod_cids)],
        )
        rw.executemany(
            "INSERT INTO chunks VALUES (?, ?, 'delta.md', 'h', 1, 2, 0, 10, 1, 2, 'Delta')",
            [(c, ins_vecs[i].tobytes()) for i, c in enumerate(ins_cids)],
        )
        rw.commit()

    n2, d2, sha2, cids2, mean2 = _sync_db_ivf(db_path)
    assert n2 == n0 - len(del_cids) + len(ins_cids)
    gen2, (m_dim, m_nbits, _, m_stored, m_tomb), m_sha, stored_mean = _read_current_ivf_meta(tmp_path, "delta")
    assert gen2 != gen1 and m_dim == dim and m_nbits == 4 and m_sha == sha2
    assert m_stored == n0 + len(mod_cids) + len(ins_cids)
    assert m_tomb == len(del_cids) + len(mod_cids)
    assert np.allclose(stored_mean, mean1)
    assert not (tmp_path / f"delta.ivf.{gen1}.rabitq").exists()
    assert not (tmp_path / f"delta.ivf.{gen1}.meta").exists()

    with contextlib.closing(open_readonly_db(db_path)) as ro:
        ivf2 = load_or_build_coarse_ivf(ro, n2, d2, mean2, cids2, sha2, min_chunks=64)
        assert ivf2 is not None and ivf2.n_chunks == n2
        assert int(ivf2.index.num_stored_points) == m_stored and int(ivf2.index.num_points) == n2
        assert ivf2.point_to_pos is not None and ivf2.point_to_pos.shape == (m_stored,)
        assert int(np.count_nonzero(ivf2.point_to_pos < 0)) == m_tomb
        live_mapped = ivf2.point_to_pos[ivf2.point_to_pos >= 0]
        assert set(live_mapped.tolist()) == set(range(n2))

        for cid_t, vec_raw in ((901, ins_vecs[2]), (mod_cids[0], mod_vecs[0])):
            pos = int(np.searchsorted(cids2, cid_t))
            cos, valid = ivf_query_cosines(ivf2, transform_vectors(vec_raw[None, :].astype(np.float32), stored_mean)[0])
            assert pos in valid and cos[pos] > 0.7 and bool(np.all((valid >= 0) & (valid < n2)))

        rows = ro.execute("SELECT embedding_f16 FROM chunks ORDER BY chunk_id ASC").fetchall()
        cur_raw = np.vstack([np.frombuffer(r[0], dtype="<f2").astype(np.float32) for r in rows])
        cur_unit = transform_vectors(cur_raw, stored_mean)
        assert cur_unit.shape == (n2, dim)
        queries = centers + rng.standard_normal(centers.shape).astype(np.float32) * np.float32(0.04)
        queries = transform_vectors(queries, stored_mean)
        assert _mean_recall_at_k(ivf2, cur_unit, queries, k=20) >= 0.95
        _ = raw0


def test_ivf_mean_shift_compaction_and_corrupt_cache_fallback(tmp_path: Path) -> None:
    dim = 64
    shift_db = tmp_path / "shift.db"
    _populate_synthetic_f16_db(shift_db, 160, dim, seed=43)
    n0, d0, sha0, cids0, mean0 = _sync_db_ivf(shift_db)
    gen0, _, _, _ = _read_current_ivf_meta(tmp_path, "shift")

    # Trigger 1: mean shift > 1 / sqrt(max(2, d_eff))
    shifted_mean = mean0.copy()
    shifted_mean[0] += 0.5
    with contextlib.closing(open_readonly_db(shift_db)) as ro:
        assert sync_ivf_cache_from_conn(ro, n0, d0, shifted_mean, sha0 + "-shift", 48.0, min_chunks=64) is True
        gen1, (_, _, _, m_stored, m_tomb), _, _ = _read_current_ivf_meta(tmp_path, "shift")
        assert gen1 != gen0 and m_stored == n0 and m_tomb == 0
        ivf1 = load_or_build_coarse_ivf(ro, n0, d0, shifted_mean, cids0, sha0 + "-shift", min_chunks=64)
        assert ivf1 is not None and ivf1.point_to_pos is None

        # Corrupt .rabitq falls back cleanly to in-memory read-only build
        (tmp_path / f"shift.ivf.{gen1}.rabitq").write_bytes(b"corrupt-rabitq")
        ivf_fb = load_or_build_coarse_ivf(ro, n0, d0, shifted_mean, cids0, sha0 + "-shift", min_chunks=64)
        assert ivf_fb is not None and ivf_fb.n_chunks == n0 and ivf_fb.point_to_pos is None
        assert (tmp_path / "shift.ivf.current").read_text(encoding="utf-8").strip() == gen1
        assert sync_ivf_cache_from_conn(ro, n0, d0, mean0, sha0, 48.0, min_chunks=64) is True


def test_ivf_compaction_tombstone_cluster_and_delta_triggers(tmp_path: Path) -> None:
    dim = 64
    compact_db = tmp_path / "compact.db"
    _populate_synthetic_f16_db(compact_db, 256, dim, seed=53)
    _, _, _, cids_c0, _ = _sync_db_ivf(compact_db)

    # Trigger 2: cumulative tombstones > max(64, n // 10)
    with contextlib.closing(sqlite3.connect(compact_db)) as rw:
        rw.executemany("DELETE FROM chunks WHERE chunk_id = ?", [(int(c),) for c in cids_c0[:40]])
        rw.commit()
    _, _, _, cids_c1, _ = _sync_db_ivf(compact_db, d_eff=2.0)
    _, (_, _, _, s1, t1), _, _ = _read_current_ivf_meta(tmp_path, "compact")
    assert s1 == 256 and t1 == 40

    with contextlib.closing(sqlite3.connect(compact_db)) as rw:
        rw.executemany("DELETE FROM chunks WHERE chunk_id = ?", [(int(c),) for c in cids_c1[:26]])
        rw.commit()
    n2, d2, sha2, cids_c2, mean2 = _sync_db_ivf(compact_db, d_eff=2.0)
    _, (_, _, _, s2, t2), _, _ = _read_current_ivf_meta(tmp_path, "compact")
    assert s2 == n2 and t2 == 0
    with contextlib.closing(open_readonly_db(compact_db)) as ro_c:
        ivf_tomb = load_or_build_coarse_ivf(ro_c, n2, d2, mean2, cids_c2, sha2, min_chunks=64)
        assert ivf_tomb is not None and ivf_tomb.point_to_pos is None

    # Trigger 4: large batch delta > max(64, n // 4)
    add_vecs = np.random.default_rng(71).standard_normal((65, dim)).astype(np.float32)
    add_vecs /= np.linalg.norm(add_vecs, axis=1, keepdims=True)
    max_cid = int(cids_c2[-1])
    with contextlib.closing(sqlite3.connect(compact_db)) as rw:
        rw.executemany(
            "INSERT INTO chunks VALUES (?, ?, 'add.md', 'h', 1, 2, 0, 10, 1, 2, 'Add')",
            [(max_cid + 1 + i, add_vecs[i].astype("<f2").tobytes()) for i in range(65)],
        )
        rw.commit()
    n3, d3, sha3, _, mean3 = _sync_db_ivf(compact_db, d_eff=64.0)
    gen3, (_, _, clusters3, s3, t3), _, _ = _read_current_ivf_meta(tmp_path, "compact")
    assert s3 == n3 and t3 == 0

    # Trigger 3: cluster count drift > max(4, num_clusters // 4)
    meta_path = tmp_path / f"compact.ivf.{gen3}.meta"
    raw_m = bytearray(meta_path.read_bytes())
    struct.pack_into("<I", raw_m, 12, clusters3 + 10)
    meta_path.write_bytes(bytes(raw_m))
    with contextlib.closing(open_readonly_db(compact_db)) as ro_c:
        assert sync_ivf_cache_from_conn(ro_c, n3, d3, mean3, sha3 + "-c", 64.0, min_chunks=64) is True
    _, (_, _, clusters4, s4, t4), _, _ = _read_current_ivf_meta(tmp_path, "compact")
    assert clusters4 == clusters3 and s4 == n3 and t4 == 0


def test_ivf_concurrent_read_safety_during_generation_publish(tmp_path: Path) -> None:
    dim, n0 = 64, 128
    db_path = tmp_path / "concurrent.db"
    _populate_synthetic_f16_db(db_path, n0, dim, seed=61)
    _, _, _, cids1, mean1 = _sync_db_ivf(db_path)
    gen1, _, _, _ = _read_current_ivf_meta(tmp_path, "concurrent")
    rabitq1_path = tmp_path / f"concurrent.ivf.{gen1}.rabitq"
    assert rabitq1_path.is_file()

    rng = np.random.default_rng(67)
    delta_vecs = rng.standard_normal((2, dim)).astype(np.float32)
    delta_vecs /= np.linalg.norm(delta_vecs, axis=1, keepdims=True)
    delta_f16 = delta_vecs.astype("<f2")
    mod_cid = int(cids1[5])
    ins_cid = int(cids1[-1]) + 100

    with rabitq1_path.open("rb") as fh1:
        prefix1 = fh1.read(64)
        assert len(prefix1) == 64

        with contextlib.closing(sqlite3.connect(db_path)) as rw:
            rw.execute("UPDATE chunks SET embedding_f16 = ? WHERE chunk_id = ?", (delta_f16[0].tobytes(), mod_cid))
            rw.execute(
                "INSERT INTO chunks VALUES (?, ?, 'conc.md', 'h', 1, 2, 0, 10, 1, 2, 'Conc')",
                (ins_cid, delta_f16[1].tobytes()),
            )
            rw.commit()

        n2, d2, sha2, cids2, mean2 = _sync_db_ivf(db_path)
        assert n2 == n0 + 1

        # Old open handle remains readable even while gen2 is published (and Windows keeps locked gen1 file intact)
        fh1.seek(0)
        assert fh1.read(64) == prefix1
        assert len(fh1.read()) > 0

        gen2, (_, _, _, m_stored, m_tomb), _, _ = _read_current_ivf_meta(tmp_path, "concurrent")
        assert gen2 != gen1 and m_stored == n0 + 2 and m_tomb == 1
        assert (tmp_path / f"concurrent.ivf.{gen2}.rabitq").is_file()

        with contextlib.closing(open_readonly_db(db_path)) as ro:
            ivf2 = load_or_build_coarse_ivf(ro, n2, d2, mean2, cids2, sha2, min_chunks=64)
            assert ivf2 is not None and ivf2.n_chunks == n2
            for cid_t, vec_raw in ((mod_cid, delta_f16[0]), (ins_cid, delta_f16[1])):
                pos = int(np.searchsorted(cids2, cid_t))
                cos, valid = ivf_query_cosines(
                    ivf2, transform_vectors(vec_raw[None, :].astype(np.float32), mean1)[0], k=32, nprobe=8
                )
                assert pos in valid and cos[pos] > 0.7


def _clustered_doc_embed(texts: list[str], *, dim: int = 64) -> NDArray[np.float32]:
    """Deterministic 64D orthogonal cluster + graded rank embedder for real E2E IVF tests."""
    clusters = (
        ("cobalt", "rover", "battery"),
        ("glacier", "fjord", "bergen"),
        ("quartz", "turbine", "telemetry"),
        ("basalt", "limestone", "survey"),
    )
    rows: list[NDArray[np.float32]] = []
    for text in texts:
        low = text.casefold()
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        vec = (np.frombuffer(digest * 2, dtype=np.uint8)[:dim].astype(np.float32) - 127.5) * np.float32(0.002)
        for c_idx, kws in enumerate(clusters):
            if any(kw in low for kw in kws):
                base_axis = c_idx * 15
                vec[base_axis : base_axis + 4] += np.float32(4.0)
                # Differentiate per-document rank within cluster via orthogonal spread on remaining axes
                for doc_num in range(20):
                    if f"note {doc_num:02d}" in low:
                        spread = np.float32(0.25 * doc_num)
                        vec[base_axis + 4 + (doc_num % 11)] += spread
                        break
        norm = max(1e-12, float(np.linalg.norm(vec)))
        rows.append((vec / norm).astype(np.float32, copy=False))
    return np.vstack(rows).astype(np.float32, copy=False)


def _build_clustered_e2e_corpus(tmp_path: Path):
    cluster_topics = (
        ("cobalt", "rover", "battery"),
        ("glacier", "fjord", "bergen"),
        ("quartz", "turbine", "telemetry"),
        ("basalt", "limestone", "survey"),
    )
    embed_64 = functools.partial(_clustered_doc_embed, dim=64)
    cfg = make_test_config(tmp_path, chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    for cname, kws in zip(("cluster_a", "cluster_b", "cluster_c", "cluster_d"), cluster_topics, strict=True):
        cdir = cfg.corpus_root / cname
        cdir.mkdir(parents=True)
        for i in range(20):
            extra = " zirconquasar" if (cname == "cluster_d" and i == 0) else ""
            body = f"# {cname} {i:02d}\n{kws[0]} {kws[1]} {kws[2]} note {i:02d}{extra}.\n"
            (cdir / f"doc_{i:02d}.md").write_text(body, encoding="utf-8")
    _index_corpus(cfg, embed_fn=embed_64)
    return cfg, embed_64


def _verify_e2e_lexical_backfill(
    ro: sqlite3.Connection,
    idx_exact,
    idx_small,
    q_a: NDArray[np.float32],
    q_d: NDArray[np.float32],
) -> None:
    pos_rare = next(i for i in range(idx_exact.size) if idx_exact.rel_path_at(i) == "cluster_d/doc_00.md")
    cid_rare = int(idx_exact.chunk_ids[pos_rare])
    e63 = np.zeros(64, dtype=np.float32)
    e63[63] = 1.0
    q_mix = (q_a * np.float32(0.55) + q_d * np.float32(0.45) + e63 * np.float32(2.0)).astype(np.float32)
    q_mix /= np.linalg.norm(q_mix)
    q_hat = prepare_query_vector(idx_small, q_mix)
    _, probed = compute_stage1_cosines(ro, idx_small, q_hat, {})
    assert probed is not None and pos_rare not in probed

    res_rare_exact = search_index(idx_exact, q_mix, query_text="zirconquasar", conn=ro, top_k=5)
    res_rare_ivf = search_index(idx_small, q_mix, query_text="zirconquasar", conn=ro, top_k=5)
    assert res_rare_ivf.ranked[0][0] == cid_rare == res_rare_exact.ranked[0][0]
    exact_rare_cos = compute_exact_cosines(ro, idx_small, q_hat, {}, np.array([pos_rare], dtype=np.intp))[pos_rare]
    assert res_rare_ivf.top1_cosine >= float(exact_rare_cos) - 1e-6


def _verify_e2e_predicate_filtering(
    ro: sqlite3.Connection,
    idx_exact,
    idx_small,
    q_a: NDArray[np.float32],
) -> None:
    res_glob_ivf = search_index(idx_small, q_a, query_text="glacier fjord", conn=ro, path_glob="cluster_b/*", top_k=5)
    res_glob_exact = search_index(idx_exact, q_a, query_text="glacier fjord", conn=ro, path_glob="cluster_b/*", top_k=5)
    assert len(res_glob_ivf.ranked) == 5
    assert [c for c, _ in res_glob_ivf.ranked] == [c for c, _ in res_glob_exact.ranked]
    assert all(
        (pos := idx_small.pos_of(c)) is not None and idx_small.rel_path_at(pos).startswith("cluster_b/")
        for c, _ in res_glob_ivf.ranked
    )

    masked_a = tuple(p for p in idx_exact.distinct_paths if p.startswith("cluster_a/"))
    res_mask_ivf = search_index(
        idx_small, q_a, query_text="quartz turbine", conn=ro, masked_rel_paths=masked_a, top_k=5
    )
    res_mask_exact = search_index(
        idx_exact, q_a, query_text="quartz turbine", conn=ro, masked_rel_paths=masked_a, top_k=5
    )
    assert len(res_mask_ivf.ranked) == 5
    assert [c for c, _ in res_mask_ivf.ranked] == [c for c, _ in res_mask_exact.ranked]
    assert all(
        (pos := idx_small.pos_of(c)) is not None and idx_small.rel_path_at(pos) not in masked_a
        for c, _ in res_mask_ivf.ranked
    )


def test_ivf_e2e_search_index_agreement_backfill_and_predicates(tmp_path: Path) -> None:
    cfg, embed_64 = _build_clustered_e2e_corpus(tmp_path)
    assert cfg.db_path is not None
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx_ivf = build_retrieval_index(ro)
        assert idx_ivf.size == 80 and idx_ivf.dim == 64
        assert IVF_MIN_CHUNKS == 4 and idx_ivf.ivf_index is not None and idx_ivf.ivf_index.n_chunks == 80
        ivf = idx_ivf.ivf_index
        idx_exact = replace(idx_ivf, ivf_index=None)
        idx_small = replace(idx_exact, ivf_index=replace(ivf, default_nprobe=1, default_k=10))

        q_a = embed_64(["cobalt rover battery"])[0]
        q_d = embed_64(["basalt limestone survey"])[0]
        res_exact = search_index(idx_exact, q_a, query_text="cobalt rover battery", conn=ro, top_k=5)
        res_ivf = search_index(idx_ivf, q_a, query_text="cobalt rover battery", conn=ro, top_k=5)
        assert len(res_exact.ranked) == 5 and len(res_ivf.ranked) == 5
        assert res_ivf.ranked[0][0] == res_exact.ranked[0][0]
        assert {c for c, _ in res_ivf.ranked} == {c for c, _ in res_exact.ranked}
        q_exact_hat = prepare_query_vector(idx_exact, q_a)
        all_pos = np.arange(idx_exact.size, dtype=np.intp)
        assert np.array_equal(
            compute_exact_cosines(ro, idx_exact, q_exact_hat, {}, all_pos),
            compute_exact_cosines(ro, idx_exact, q_exact_hat, {}, all_pos),
        )

        _verify_e2e_lexical_backfill(ro, idx_exact, idx_small, q_a, q_d)
        _verify_e2e_predicate_filtering(ro, idx_exact, idx_small, q_a)

        # Filtered fallback when elig_valid < min(50, n_eff) and when elig_valid >= min(50, n_eff)
        elig_sub = np.zeros(idx_exact.size, dtype=bool)
        elig_sub[:60] = True
        out_fb, probed_fb = compute_stage1_cosines(ro, idx_small, q_a, {}, elig=elig_sub, n_eff=60)
        assert probed_fb is not None and probed_fb.size == 60 and np.all(out_fb[~elig_sub] == 0.0)
        assert np.any(out_fb[elig_sub] != 0.0)

        elig_big = np.ones(idx_exact.size, dtype=bool)
        elig_big[:5] = False
        idx_wide = replace(idx_exact, ivf_index=replace(ivf, default_k=80, default_nprobe=16))
        out_ivf, probed_ivf = compute_stage1_cosines(ro, idx_wide, q_a, {}, elig=elig_big, n_eff=75)
        assert probed_ivf is not None and probed_ivf.size >= 50
        assert np.all(out_ivf[~elig_big] == 0.0) and bool(np.all(elig_big[probed_ivf]))

        # expand_citation_neighbors and prepare_counterfactual_pass1 work cleanly with ivf_index attached
        assert cfg.corpus_root is not None
        pos_rare = next(i for i in range(idx_exact.size) if idx_exact.rel_path_at(i) == "cluster_d/doc_00.md")
        cid_rare = int(idx_exact.chunk_ids[pos_rare])
        nbrs_exact = expand_citation_neighbors(idx_exact, cid_rare, corpus_root=cfg.corpus_root, conn=ro, top_k=5)
        nbrs_ivf = expand_citation_neighbors(idx_small, cid_rare, corpus_root=cfg.corpus_root, conn=ro, top_k=5)
        assert len(nbrs_ivf) == 5 and [c for c, _ in nbrs_ivf] == [c for c, _ in nbrs_exact]

        pass1_ivf = prepare_counterfactual_pass1(idx_small, ro, "zirconquasar", q_d)
        assert pass1_ivf.post_1.shape == (idx_small.size,)
        assert bool(
            eval_counterfactual_rerank(
                idx_small, ro, "zirconquasar", "Bridge Card", "zirconquasar", [cid_rare], q_d, q_d
            )
        )


def test_ivf_e2e_anti_aligned_negative_top1_cosine_and_delta_search(tmp_path: Path) -> None:
    # 1. Anti-aligned corpus with ivf_index attached yields SearchResult.top1_cosine < 0.0
    dim = 64
    anti_dir = tmp_path / "anti"
    cfg_a = make_test_config(anti_dir, chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg_a.corpus_root is not None and cfg_a.db_path is not None
    cfg_a.corpus_root.mkdir(parents=True)
    for i in range(64):
        (cfg_a.corpus_root / f"pos_{i:02d}.md").write_text(
            f"# Pos {i:02d}\nbeacon alpha sample {i:02d}.\n", encoding="utf-8"
        )

    def _all_pos_embed(texts: list[str]) -> NDArray[np.float32]:
        rows = []
        for text in texts:
            v = np.full(dim, 1.0 / 8.0, dtype=np.float32)
            v[1] += np.float32(0.01 * (sum(text.encode("utf-8")) % 13))
            v /= np.linalg.norm(v)
            rows.append(v)
        return np.vstack(rows).astype(np.float32, copy=False)

    _index_corpus(cfg_a, embed_fn=_all_pos_embed)
    with contextlib.closing(open_readonly_db(cfg_a.db_path)) as ro_a:
        idx_a = build_retrieval_index(ro_a)
        pos_vecs = np.full((idx_a.size, dim), 1.0 / 8.0, dtype=np.float32)
        ivf_pos = build_coarse_ivf_index_from_vectors(pos_vecs, min_chunks=64)
        assert ivf_pos is not None
        idx_anti = replace(
            idx_a,
            mean_vec=np.zeros(dim, dtype=np.float32),
            ivf_index=replace(ivf_pos, default_k=16, default_nprobe=2),
        )
        res_neg = search_index(idx_anti, -pos_vecs[0], query_text="unmatchedqueryterm", conn=ro_a, top_k=5)
        assert res_neg.top1_cosine < 0.0

    # 2. E2E search_index against a delta-synced persisted IVF index loaded via build_retrieval_index
    delta_dir = tmp_path / "delta_e2e"
    cfg_d, embed_64 = _build_clustered_e2e_corpus(delta_dir)
    assert cfg_d.corpus_root is not None and cfg_d.db_path is not None
    assert (cfg_d.db_path.parent / "yaw.ivf.current").is_file()
    mgr = open_managed_db(cfg_d.db_path)
    try:
        with mgr.readonly() as ro_d, snapshot_tx(ro_d, require_fts=False):
            n0, d0, sha0, _ssha0, _cols0, mean0 = compute_db_fingerprints_and_mean(ro_d, compute_mean=True)
            assert mean0 is not None
            assert sync_ivf_cache_from_conn(ro_d, n0, d0, mean0, sha0, 32.0) is False
    finally:
        mgr.close()

    # Delete 1 doc and insert 1 doc; reconcile_index_tables delta-syncs IVF with tombstones (point_to_pos != None)
    (cfg_d.corpus_root / "cluster_a" / "doc_00.md").unlink()
    (cfg_d.corpus_root / "cluster_a" / "doc_new.md").write_text(
        "# cluster_a new\ncobalt rover battery note 00 deltaomega.\n", encoding="utf-8"
    )
    _index_corpus(cfg_d, embed_fn=embed_64)

    with contextlib.closing(open_readonly_db(cfg_d.db_path)) as ro_d:
        idx_reloaded = build_retrieval_index(ro_d)
        assert idx_reloaded.ivf_index is not None and idx_reloaded.ivf_index.point_to_pos is not None
        q_a = embed_64(["cobalt rover battery"])[0]
        res_delta = search_index(idx_reloaded, q_a, query_text="deltaomega", conn=ro_d, top_k=5)
        pos_new = next(i for i in range(idx_reloaded.size) if idx_reloaded.rel_path_at(i) == "cluster_a/doc_new.md")
        assert int(idx_reloaded.chunk_ids[pos_new]) in [cid for cid, _ in res_delta.ranked]


def test_ivf_streaming_batch_size_noop_healing_and_meta_validation(tmp_path: Path) -> None:
    dim = 64
    db_path = tmp_path / "stream160.db"
    _populate_synthetic_f16_db(db_path, 160, dim, seed=79)
    n, d, sha, cids, mean_vec = _db_ivf_state(db_path)

    with contextlib.closing(open_readonly_db(db_path)) as ro:
        for bad_bs in (0, -4, True, 1.5):
            with pytest.raises(ValueError, match="batch_size"):
                build_coarse_ivf_index_from_conn(ro, n, d, mean_vec, min_chunks=64, batch_size=cast(Any, bad_bs))

        ivf_full = build_coarse_ivf_index_from_conn(ro, n, d, mean_vec, min_chunks=64)
        ivf_stream = build_coarse_ivf_index_from_conn(ro, n, d, mean_vec, min_chunks=64, batch_size=32)
        assert ivf_full is not None and ivf_stream is not None
        q_s = np.ones(dim, dtype=np.float32) / np.sqrt(dim)
        cos_f, ids_f = ivf_query_cosines(ivf_full, q_s)
        cos_s, ids_s = ivf_query_cosines(ivf_stream, q_s)
        assert np.array_equal(ids_f, ids_s) and np.allclose(cos_f, cos_s)

        assert sync_ivf_cache_from_conn(ro, n, d, mean_vec, sha, 48.0, min_chunks=64, batch_size=32) is True
        gen0, (_, _, clusters0, _, _), _, _ = _read_current_ivf_meta(tmp_path, "stream160")
        assert sync_ivf_cache_from_conn(ro, n, d, mean_vec, sha, 48.0, min_chunks=64, batch_size=32) is False

        # Corrupt .rabitq with matching vec_sha triggers self-healing rebuild
        rabitq_path = tmp_path / f"stream160.ivf.{gen0}.rabitq"
        rabitq_path.write_bytes(b"corrupted-rabitq")
        assert sync_ivf_cache_from_conn(ro, n, d, mean_vec, sha, 48.0, min_chunks=64, batch_size=32) is True
        gen1, _, _, _ = _read_current_ivf_meta(tmp_path, "stream160")
        assert gen1 != gen0

        # Cluster count mismatch in .meta rejects cached load in load_or_build_coarse_ivf
        meta_path = tmp_path / f"stream160.ivf.{gen1}.meta"
        orig_meta = meta_path.read_bytes()
        bad_cluster_meta = bytearray(orig_meta)
        struct.pack_into("<I", bad_cluster_meta, 12, clusters0 + 3)
        meta_path.write_bytes(bytes(bad_cluster_meta))
        assert retrieval_ivf._try_load_cached_ivf(db_path, n, d, cids, sha, 4) is None
        assert load_or_build_coarse_ivf(ro, n, d, mean_vec, cids, sha, min_chunks=64) is not None

        # Exercise corrupt .meta and .current guards cleanly
        assert retrieval_ivf._decode_meta_bytes(b"short") is None
        bad_magic = bytearray(orig_meta)
        bad_magic[:4] = b"XXXX"
        assert retrieval_ivf._decode_meta_bytes(bytes(bad_magic)) is None
        assert retrieval_ivf._decode_meta_bytes(orig_meta + b"\x00") is None
        bad_utf8 = bytearray(orig_meta)
        bad_utf8[28] = 0xFF
        assert retrieval_ivf._decode_meta_bytes(bytes(bad_utf8)) is None
        bad_mean = bytearray(orig_meta)
        sha_len = struct.unpack_from("<4s6I", orig_meta, 0)[6]
        struct.pack_into("<f", bad_mean, 28 + sha_len, float("nan"))
        assert retrieval_ivf._decode_meta_bytes(bytes(bad_mean)) is None
        bad_tomb = bytearray(orig_meta)
        struct.pack_into("<I", bad_tomb, 20, 1)
        assert retrieval_ivf._decode_meta_bytes(bytes(bad_tomb)) is None

        ptr_path = tmp_path / "stream160.ivf.current"
        ptr_path.write_text("../escape", encoding="utf-8")
        assert retrieval_ivf._read_published_cache(db_path) is None
        ptr_path.write_text("missing-gen", encoding="utf-8")
        assert retrieval_ivf._read_published_cache(db_path) is None

        # Exercise _build_point_to_pos, _try_load_cached_ivf, and _compute_delta_plan edge guards
        assert retrieval_ivf._build_point_to_pos(cids, cids[:-1], n) == (False, None)
        assert retrieval_ivf._build_point_to_pos(np.full(n, -1, dtype=np.int64), cids, n) == (False, None)
        assert retrieval_ivf._build_point_to_pos(cids + 1, cids, n) == (False, None)
        dup_cids = cids.copy()
        dup_cids[1] = dup_cids[0]
        assert retrieval_ivf._build_point_to_pos(dup_cids, cids, n) == (False, None)
        assert sync_ivf_cache_from_conn(ro, n, d, mean_vec, sha, 48.0, min_chunks=64) is True
        assert retrieval_ivf._try_load_cached_ivf(db_path, n, d, cids, sha + "-other", 4) is None
        assert retrieval_ivf._try_load_cached_ivf(db_path, n, d, cids + 1, sha, 4) is None
        assert sync_ivf_cache_from_conn(ro, n, d, mean_vec, sha, 48.0, min_chunks=64, nbits=2) is True
        all_tomb_meta = retrieval_ivf._IvfCacheMeta(
            dim=d,
            nbits=4,
            num_clusters=16,
            n_stored=n,
            n_tombstones=n,
            vec_sha=sha,
            mean_vec=mean_vec,
            point_chunk_ids=np.full(n, -1, dtype=np.int64),
            point_emb_crc=np.zeros(n, dtype=np.uint64),
        )
        assert (
            retrieval_ivf._compute_delta_plan(all_tomb_meta, cids, np.zeros(n, dtype=np.uint64), mean_vec, 48.0) is None
        )
        drift_meta = retrieval_ivf._IvfCacheMeta(
            dim=d,
            nbits=4,
            num_clusters=64,
            n_stored=n,
            n_tombstones=0,
            vec_sha=sha,
            mean_vec=mean_vec,
            point_chunk_ids=cids,
            point_emb_crc=np.zeros(n, dtype=np.uint64),
        )
        assert retrieval_ivf._compute_delta_plan(drift_meta, cids, np.zeros(n, dtype=np.uint64), mean_vec, 48.0) is None

    # reconcile_index_tables "noop" cleans stale cache on empty DB and heals corrupt .rabitq on active DB
    e2e_dir = tmp_path / "noop_heal"
    cfg_h, _ = _build_clustered_e2e_corpus(e2e_dir)
    assert cfg_h.corpus_root is not None and cfg_h.db_path is not None
    mgr = open_managed_db(cfg_h.db_path)
    try:
        assert (cfg_h.db_path.parent / f"{cfg_h.db_path.stem}.ivf.current").is_file()
        with mgr.readonly() as ro_h, snapshot_tx(ro_h, require_fts=False):
            nh, dh, shah, _sshah, _ch, meanh = compute_db_fingerprints_and_mean(ro_h, compute_mean=True)
            assert meanh is not None
            assert sync_ivf_cache_from_conn(ro_h, nh, dh, meanh, shah, 32.0) is False
        gen_h, _, _, _ = _read_current_ivf_meta(cfg_h.db_path.parent, cfg_h.db_path.stem)
        (cfg_h.db_path.parent / f"{cfg_h.db_path.stem}.ivf.{gen_h}.rabitq").write_bytes(b"corrupt")

        assert (
            reconcile_index_tables(
                mgr,
                embedding_model=cfg_h.embedding_model,
                task_mode=cfg_h.embedding_task_mode,
                corpus_root=cfg_h.corpus_root,
            )
            is False
        )
        gen_h2, _, _, _ = _read_current_ivf_meta(cfg_h.db_path.parent, cfg_h.db_path.stem)
        assert gen_h2 != gen_h

        # Empty DB with action == "noop" cleans stale .ivf.* sidecars
        empty_dir = tmp_path / "noop_empty"
        empty_corpus = empty_dir / "corpus"
        empty_corpus.mkdir(parents=True)
        empty_db = empty_dir / "yaw.db"
        (empty_dir / "yaw.ivf.current").write_text("stale\n", encoding="utf-8")
        (empty_dir / "yaw.ivf.stale.meta").write_bytes(b"stale")
        mgr_empty = open_managed_db(empty_db)
        try:
            assert (
                reconcile_index_tables(
                    mgr_empty, embedding_model="m", task_mode="distinct-titled", corpus_root=empty_corpus
                )
                is False
            )
            assert list(empty_dir.glob("yaw.ivf.*")) == []
        finally:
            mgr_empty.close()
    finally:
        mgr.close()


def test_ivf_publish_rollback_on_ptr_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "rollback.db"
    _populate_synthetic_f16_db(db_path, 80, 64, seed=91)
    n, d, sha, _cids, mean_vec = _db_ivf_state(db_path)

    def _fail_ptr(_path: Path, _text: str, **_kwargs: object) -> None:
        raise OSError("simulated ptr write failure")

    monkeypatch.setattr(retrieval_ivf, "write_text_atomic", _fail_ptr)
    with (
        contextlib.closing(open_readonly_db(db_path)) as ro,
        pytest.raises(OSError, match="simulated ptr write failure"),
    ):
        sync_ivf_cache_from_conn(ro, n, d, mean_vec, sha, 32.0, min_chunks=64)
    assert list(tmp_path.glob("rollback.ivf.*")) == []


def test_ivf_single_snapshot_wal_isolation_and_neighbor_self_cosine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dim = 64
    snap_dir = tmp_path / "wal_snap"
    cfg_s, _ = _build_clustered_e2e_corpus(snap_dir)
    assert cfg_s.db_path is not None and cfg_s.corpus_root is not None

    def _concurrent_writer_during_ivf_fallback(
        conn: sqlite3.Connection,
        n_chunks: int,
        dim_arg: int,
        mean_vec: np.ndarray,
        chunk_ids: np.ndarray,
        vec_sha: str,
    ) -> object:
        assert cfg_s.db_path is not None
        with contextlib.closing(sqlite3.connect(cfg_s.db_path)) as rw:
            rw.execute("DELETE FROM chunks WHERE chunk_id = ?", (int(chunk_ids[-1]),))
            rw.commit()
        return load_or_build_coarse_ivf(conn, n_chunks, dim_arg, mean_vec, chunk_ids, vec_sha, min_chunks=64)

    monkeypatch.setattr(retrieval_index, "load_or_build_coarse_ivf", _concurrent_writer_during_ivf_fallback)
    with contextlib.closing(open_readonly_db(cfg_s.db_path)) as ro:
        idx_loaded = build_retrieval_index(ro)
        assert idx_loaded.ivf_index is not None and idx_loaded.ivf_index.n_chunks == idx_loaded.size

    # Outgoing citation edge preserves neighbor expansion parity when ivf_index is attached
    edge_dir = tmp_path / "edge_parity"
    cfg_e = make_test_config(edge_dir, chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg_e.corpus_root is not None and cfg_e.db_path is not None
    cfg_e.corpus_root.mkdir(parents=True)
    for i in range(64):
        if i == 0:
            body = "# Source Topic\nPrimary bridge document referencing Target Bridge.\n"
        elif i == 1:
            body = "# Target Bridge\nUnique orbital resonance telemetry note.\n"
        else:
            body = f"# Filler {i:02d}\nUnrelated archive entry {i:02d}.\n"
        (cfg_e.corpus_root / f"doc_{i:02d}.md").write_text(body, encoding="utf-8")

    def _edge_embed(texts: list[str]) -> NDArray[np.float32]:
        rows = np.zeros((len(texts), dim), dtype=np.float32)
        for i, text in enumerate(texts):
            low = text.lower()
            if "source topic" in low or "target bridge" in low:
                rows[i, 0] = 0.95
                rows[i, 1] = 0.30 if "source" in low else 0.10
            else:
                h = sum(text.encode("utf-8")) % (dim - 4)
                rows[i, 4 + h] = 1.0
            rows[i] /= np.linalg.norm(rows[i])
        return rows

    _index_corpus(cfg_e, embed_fn=_edge_embed)
    with contextlib.closing(open_readonly_db(cfg_e.db_path)) as ro_e:
        idx_ivf = build_retrieval_index(ro_e)
        assert idx_ivf.ivf_index is not None
        idx_exact = replace(idx_ivf, ivf_index=None)
        cid0 = int(idx_exact.chunk_ids[0])
        neigh_exact = expand_citation_neighbors(idx_exact, cid0, corpus_root=cfg_e.corpus_root, conn=ro_e, top_k=5)
        neigh_ivf = expand_citation_neighbors(idx_ivf, cid0, corpus_root=cfg_e.corpus_root, conn=ro_e, top_k=5)
        assert [c for c, _ in neigh_exact] == [c for c, _ in neigh_ivf]
        assert np.allclose([s for _, s in neigh_exact], [s for _, s in neigh_ivf], atol=1e-5)

        # elig without n_eff still masks ineligible positions and falls back to exact <f2> for n_eff < IVF_MIN_CHUNKS
        elig_sub = np.zeros(idx_ivf.size, dtype=bool)
        elig_sub[[0, 1, 2]] = True
        cos_mask, probed_mask = compute_stage1_cosines(ro_e, idx_ivf, idx_ivf.mean_vec + 1.0, {}, elig=elig_sub)
        assert probed_mask is not None and probed_mask.tolist() == [0, 1, 2] and np.all(cos_mask[~elig_sub] == 0.0)


def test_ivf_r3_noop_small_db_cleanup_and_live_count_mismatch(tmp_path: Path) -> None:
    from rabitqlib import IvfIndex

    # 1. Reconcile "noop" self-heals when n >= 4 and dim >= 64, and "noop"/"optimize_only" clean stale sidecars
    #    when n < IVF_MIN_CHUNKS or dim < IVF_MIN_DIM.
    sm_dir = tmp_path / "small_noop"
    corpus = sm_dir / "corpus"
    corpus.mkdir(parents=True)
    (corpus / "a.md").write_text("# A\nQuartz alpha sample.\n", encoding="utf-8")
    db_sm = sm_dir / "yaw.db"
    mgr = open_managed_db(db_sm)
    try:
        src_hash = fingerprint_str("# A\nQuartz alpha sample.").hex()
        with mgr.transaction() as conn:
            conn.execute(
                "CREATE TABLE chunks (chunk_id INTEGER PRIMARY KEY, embedding_f16 BLOB NOT NULL, "
                "rel_path TEXT NOT NULL, source_hash TEXT NOT NULL, start_line INTEGER NOT NULL, "
                "end_line INTEGER NOT NULL, char_start INTEGER NOT NULL, char_end INTEGER NOT NULL, "
                "ast_island_start INTEGER NOT NULL, ast_island_end INTEGER NOT NULL, title TEXT NOT NULL)"
            )
            vec = np.ones(64, dtype=np.float32) / 8.0
            for cid in (1, 2, 3, 4):
                conn.execute(
                    "INSERT INTO chunks VALUES (?, ?, 'a.md', ?, 1, 2, 0, 29, 1, 2, 'A')",
                    (cid, vec.astype("<f2").tobytes(), src_hash),
                )
        reconcile_index_tables(mgr, embedding_model="m", task_mode="distinct-titled", corpus_root=corpus)
        for p in sm_dir.glob("yaw.ivf.*"):
            p.unlink()
        assert (
            reconcile_index_tables(mgr, embedding_model="m", task_mode="distinct-titled", corpus_root=corpus) is False
        )
        assert (sm_dir / "yaw.ivf.current").is_file()

        with mgr.transaction() as conn:
            conn.execute("DELETE FROM chunks WHERE chunk_id > 1")
        reconcile_index_tables(mgr, embedding_model="m", task_mode="distinct-titled", corpus_root=corpus)
        for path in ("yaw.ivf.current", "yaw.ivf.stale.meta", "yaw.ivf.stale.rabitq"):
            (sm_dir / path).write_text("stale", encoding="utf-8")
        assert (
            reconcile_index_tables(mgr, embedding_model="m", task_mode="distinct-titled", corpus_root=corpus) is False
        )
        assert list(sm_dir.glob("yaw.ivf.*")) == []

        with mgr.transaction() as conn:
            for cid in (1, 2, 3, 4):
                conn.execute(
                    "INSERT OR REPLACE INTO chunks VALUES (?, ?, 'a.md', ?, 1, 2, 0, 29, 1, 2, 'A')",
                    (cid, (np.ones(32, dtype=np.float32) / 8.0).astype("<f2").tobytes(), src_hash),
                )
        reconcile_index_tables(mgr, embedding_model="m", task_mode="distinct-titled", corpus_root=corpus)
        (sm_dir / "yaw.ivf.current").write_text("stale", encoding="utf-8")
        (sm_dir / "yaw.ivf.stale.meta").write_text("stale", encoding="utf-8")
        reconcile_index_tables(
            mgr, embedding_model="m", task_mode="distinct-titled", corpus_root=corpus, optimize_fts=True
        )
        assert list(sm_dir.glob("yaw.ivf.*")) == []
    finally:
        mgr.close()

    # 2. Corrupt .rabitq with num_points != n_stored - n_tombstones self-heals via full rebuild on delta sync
    fix_db = tmp_path / "live_mismatch.db"
    _populate_synthetic_f16_db(fix_db, 96, 64, seed=107)
    n_f, d_f, sha_f, _cids_f, mean_f = _db_ivf_state(fix_db)
    with contextlib.closing(open_readonly_db(fix_db)) as ro_f:
        assert sync_ivf_cache_from_conn(ro_f, n_f, d_f, mean_f, sha_f, 32.0, min_chunks=64) is True
        gen_f, _, rabitq_f_path = retrieval_ivf._read_published_cache(fix_db) or (None, None, None)
        assert gen_f is not None and rabitq_f_path is not None
        idx_corrupt = IvfIndex.load(str(rabitq_f_path))
        idx_corrupt.remove(np.array([0, 1], dtype=np.int64))
        idx_corrupt.save(str(rabitq_f_path))
        assert sync_ivf_cache_from_conn(ro_f, n_f, d_f, mean_f, sha_f + "-next", 32.0, min_chunks=64) is True
        gen_f2, (_, _, _, s_f2, t_f2), sha_f2, _ = _read_current_ivf_meta(tmp_path, "live_mismatch")
        assert gen_f2 != gen_f and sha_f2 == sha_f + "-next" and s_f2 == n_f and t_f2 == 0


def test_reconcile_index_tables_wal_snapshot_isolation_during_concurrent_chunk_insert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = tmp_path / "wal_race" / "corpus"
    corpus.mkdir(parents=True)
    (corpus / "doc.md").write_text("# Doc\nQuartz crystal telemetry.\n", encoding="utf-8")
    db_path = tmp_path / "wal_race" / "yaw.db"
    mgr = open_managed_db(db_path)
    try:
        src_hash = fingerprint_str("# Doc\nQuartz crystal telemetry.").hex()
        with mgr.transaction() as conn:
            conn.execute(
                "CREATE TABLE chunks (chunk_id INTEGER PRIMARY KEY, embedding_f16 BLOB NOT NULL, "
                "rel_path TEXT NOT NULL, source_hash TEXT NOT NULL, start_line INTEGER NOT NULL, "
                "end_line INTEGER NOT NULL, char_start INTEGER NOT NULL, char_end INTEGER NOT NULL, "
                "ast_island_start INTEGER NOT NULL, ast_island_end INTEGER NOT NULL, title TEXT NOT NULL)"
            )
            vec0 = (np.ones(64, dtype=np.float32) / 8.0).astype("<f2").tobytes()
            for cid in (1, 2, 3, 4):
                conn.execute(
                    "INSERT INTO chunks VALUES (?, ?, 'doc.md', ?, 1, 2, 0, 32, 1, 2, 'Doc')", (cid, vec0, src_hash)
                )

        orig_sync = pipeline_targets.sync_ivf_cache_from_conn
        writer_fired = False

        def _sync_with_concurrent_writer(*args: Any, **kwargs: Any) -> bool:
            nonlocal writer_fired
            writer_fired = True
            with contextlib.closing(sqlite3.connect(db_path, timeout=5.0)) as rw:
                rw.execute(
                    "INSERT INTO chunks VALUES (5, ?, 'doc.md', ?, 1, 2, 0, 32, 1, 2, 'Doc')",
                    (vec0, src_hash),
                )
                rw.commit()
            return orig_sync(*args, **kwargs)

        monkeypatch.setattr(pipeline_targets, "sync_ivf_cache_from_conn", _sync_with_concurrent_writer)
        assert reconcile_index_tables(mgr, embedding_model="m", task_mode="distinct-titled", corpus_root=corpus) is True
        assert writer_fired is True
        _, (_, _, _, n_stored, _), _, _ = _read_current_ivf_meta(tmp_path / "wal_race", "yaw")
        assert n_stored == 4
    finally:
        mgr.close()


def test_ivf_chunk_emb_crc_sha256_and_digest_mismatch(tmp_path: Path) -> None:
    assert retrieval_ivf.IVF_NBITS == 4
    assert retrieval_ivf._META_MAGIC == b"YIV1"

    rng = np.random.default_rng(131)
    for row in rng.standard_normal((8, 64)).astype("<f2"):
        ebytes = row.tobytes()
        expected = int.from_bytes(hashlib.sha256(ebytes).digest()[:8], "little")
        assert retrieval_ivf._chunk_emb_crc(ebytes) == expected
        flipped = bytearray(ebytes)
        flipped[-1] ^= 0x01
        assert retrieval_ivf._chunk_emb_crc(bytes(flipped)) != expected

    db_path = tmp_path / "crc_check.db"
    _populate_synthetic_f16_db(db_path, 64, 64, seed=137)
    n0, d0, sha0, _, mean0 = _db_ivf_state(db_path)
    with contextlib.closing(open_readonly_db(db_path)) as ro:
        assert sync_ivf_cache_from_conn(ro, n0, d0, mean0, sha0, 32.0, min_chunks=4) is True
        published = retrieval_ivf._read_published_cache(db_path)
        assert published is not None
        gen0, meta0, _ = published
        rows = ro.execute("SELECT embedding_f16 FROM chunks ORDER BY chunk_id ASC").fetchall()
        expected_crcs = np.array([retrieval_ivf._chunk_emb_crc(bytes(r[0])) for r in rows], dtype=np.uint64)
        assert np.array_equal(meta0.point_emb_crc, expected_crcs)

        # Single-chunk digest mismatch in .meta forces point replacement (1 tombstone)
        tampered_crcs = meta0.point_emb_crc.copy()
        tampered_crcs[3] ^= np.uint64(1)
        tampered_meta = replace(meta0, point_emb_crc=tampered_crcs)
        (tmp_path / f"crc_check.ivf.{gen0}.meta").write_bytes(retrieval_ivf._encode_meta_bytes(tampered_meta))
        assert sync_ivf_cache_from_conn(ro, n0, d0, mean0, sha0 + "-crc1", 32.0, min_chunks=4) is True
        gen1, (_, _, _, s1, t1), _, _ = _read_current_ivf_meta(tmp_path, "crc_check")
        assert gen1 != gen0
        assert s1 == n0 + 1
        assert t1 == 1


def test_ivf_rejects_corrupted_vectors_in_sqlite(tmp_path: Path) -> None:
    bad_len_db = tmp_path / "bad_len.db"
    _populate_synthetic_f16_db(bad_len_db, 8, 64, seed=139)
    with contextlib.closing(sqlite3.connect(bad_len_db)) as rw:
        rw.execute(
            "UPDATE chunks SET embedding_f16 = ? WHERE chunk_id = (SELECT MIN(chunk_id) FROM chunks)", (b"\x00\x01",)
        )
        rw.commit()
    with contextlib.closing(open_readonly_db(bad_len_db)) as ro_bad, pytest.raises(YawRuntimeError) as exc_len:
        sync_ivf_cache_from_conn(ro_bad, 8, 64, np.zeros(64, dtype=np.float32), "bad-len", 16.0, min_chunks=4)
    assert exc_len.value.code == "CONSISTENCY_ERROR"

    nan_db = tmp_path / "nan_vec.db"
    _populate_synthetic_f16_db(nan_db, 8, 64, seed=141)
    nan_vec = np.ones(64, dtype="<f2")
    nan_vec[0] = np.float16("nan")
    with contextlib.closing(sqlite3.connect(nan_db)) as rw:
        rw.execute(
            "UPDATE chunks SET embedding_f16 = ? WHERE chunk_id = (SELECT MIN(chunk_id) FROM chunks)",
            (nan_vec.tobytes(),),
        )
        rw.commit()
    with contextlib.closing(open_readonly_db(nan_db)) as ro_nan, pytest.raises(YawRuntimeError) as exc_nan:
        sync_ivf_cache_from_conn(ro_nan, 8, 64, np.zeros(64, dtype=np.float32), "nan-vec", 16.0, min_chunks=4)
    assert exc_nan.value.code == "CONSISTENCY_ERROR"


def _write_zero_mean_tiny_db(db_path: Path, chunk_ids: list[int], dim: int, *, seed: int) -> NDArray[np.float32]:
    assert len(chunk_ids) % 2 == 0
    half = len(chunk_ids) // 2
    rng = np.random.default_rng(seed)
    pos = rng.standard_normal((half, dim)).astype(np.float32)
    pos /= np.maximum(np.linalg.norm(pos, axis=1, keepdims=True), np.float32(1e-12))
    vecs = np.vstack([pos, -pos]).astype("<f2")
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS chunks ("
            "chunk_id INTEGER PRIMARY KEY, embedding_f16 BLOB NOT NULL, rel_path TEXT NOT NULL, "
            "source_hash TEXT NOT NULL, start_line INTEGER NOT NULL, end_line INTEGER NOT NULL, "
            "char_start INTEGER NOT NULL, char_end INTEGER NOT NULL, ast_island_start INTEGER NOT NULL, "
            "ast_island_end INTEGER NOT NULL, title TEXT NOT NULL)"
        )
        conn.execute("DELETE FROM chunks")
        conn.executemany(
            "INSERT INTO chunks VALUES (?, ?, 'tiny.md', 'h', 1, 2, 0, 10, 1, 2, 'Tiny')",
            [(cid, vecs[i].tobytes()) for i, cid in enumerate(chunk_ids)],
        )
        conn.commit()
    return vecs.astype(np.float32)


def _sync_and_assert_tiny_rebuild(
    db_path: Path, prev_gen: str, expected_n: int, *, sha_suffix: str = ""
) -> tuple[str, CoarseIvfIndex]:
    with contextlib.closing(open_readonly_db(db_path)) as ro:
        n, d, sha, cids, mean_vec = _db_ivf_state(db_path)
        assert n == expected_n
        assert sync_ivf_cache_from_conn(ro, n, d, mean_vec, sha + sha_suffix, 16.0, min_chunks=4) is True
        gen, (_, _, _, n_stored, n_tomb), _, _ = _read_current_ivf_meta(db_path.parent, db_path.stem)
        assert gen != prev_gen
        assert n_stored == expected_n
        assert n_tomb == 0
        ivf = load_or_build_coarse_ivf(ro, n, d, mean_vec, cids, sha + sha_suffix, min_chunks=4)
        assert ivf is not None
        assert ivf.point_to_pos is None
        assert ivf.n_chunks == expected_n
        return gen, ivf


def test_ivf_tiny_corpus_full_replacement_rebuilds_zero_tombstones(tmp_path: Path) -> None:
    dim = 64
    db_path = tmp_path / "tiny_replace.db"
    cids_a = [10, 20, 30, 40, 50, 60, 70, 80]
    _write_zero_mean_tiny_db(db_path, cids_a, dim, seed=151)
    gen0, _ = _sync_and_assert_tiny_rebuild(db_path, "", 8)
    _, _, _, _, mean0 = _db_ivf_state(db_path)

    # 1. Replace all 8 vectors in-place (same chunk_ids, near-zero mean shift) -> full rebuild, 0 tombstones
    vecs_b = _write_zero_mean_tiny_db(db_path, cids_a, dim, seed=157)
    _, _, _, _, mean1 = _db_ivf_state(db_path)
    assert float(np.linalg.norm(mean1 - mean0)) < 1e-4
    gen1, ivf1 = _sync_and_assert_tiny_rebuild(db_path, gen0, 8)
    cos1, valid1 = ivf_query_cosines(ivf1, transform_vectors(vecs_b[0:1], mean1)[0], k=8, nprobe=2)
    assert 0 in valid1
    assert cos1[0] > 0.7

    # 2. Replace all 8 chunk_ids (near-zero mean shift) -> full rebuild, 0 tombstones
    _write_zero_mean_tiny_db(db_path, [101, 102, 103, 104, 105, 106, 107, 108], dim, seed=163)
    gen2, _ = _sync_and_assert_tiny_rebuild(db_path, gen1, 8)

    # 3. Legacy blake2b digests in .meta on tiny corpus -> full rebuild, 0 tombstones with SHA-256 CRCs
    published2 = retrieval_ivf._read_published_cache(db_path)
    assert published2 is not None
    _, meta2, _ = published2
    with contextlib.closing(open_readonly_db(db_path)) as ro:
        rows2 = ro.execute("SELECT embedding_f16 FROM chunks ORDER BY chunk_id ASC").fetchall()
    legacy_crcs = np.array(
        [int.from_bytes(hashlib.blake2b(bytes(r[0]), digest_size=8).digest(), "little") for r in rows2],
        dtype=np.uint64,
    )
    (tmp_path / f"tiny_replace.ivf.{gen2}.meta").write_bytes(
        retrieval_ivf._encode_meta_bytes(replace(meta2, point_emb_crc=legacy_crcs))
    )
    _sync_and_assert_tiny_rebuild(db_path, gen2, 8, sha_suffix="-upgrade")
    published3 = retrieval_ivf._read_published_cache(db_path)
    assert published3 is not None
    expected_crcs = np.array([retrieval_ivf._chunk_emb_crc(bytes(r[0])) for r in rows2], dtype=np.uint64)
    assert np.array_equal(published3[1].point_emb_crc, expected_crcs)


def test_ivf_tiny_corpus_partial_edit_and_empty_delta_guards(tmp_path: Path) -> None:
    dim = 64
    db_path = tmp_path / "tiny_partial.db"
    cids = [10, 20, 30, 40, 50, 60, 70, 80]
    vecs0 = _write_zero_mean_tiny_db(db_path, cids, dim, seed=173)
    gen0, _ = _sync_and_assert_tiny_rebuild(db_path, "", 8)

    # 1. Replacing 1 of 8 vectors (small mean shift) syncs incrementally with 1 tombstone
    v0_edit = vecs0[0] + np.float32(0.08) * vecs0[1]
    v0_edit = (v0_edit / np.linalg.norm(v0_edit)).astype("<f2")
    with contextlib.closing(sqlite3.connect(db_path)) as rw:
        rw.execute("UPDATE chunks SET embedding_f16 = ? WHERE chunk_id = ?", (v0_edit.tobytes(), cids[0]))
        rw.commit()
    with contextlib.closing(open_readonly_db(db_path)) as ro:
        n1, d1, sha1, cids1, mean1 = _db_ivf_state(db_path)
        assert sync_ivf_cache_from_conn(ro, n1, d1, mean1, sha1, 16.0, min_chunks=4) is True
        gen1, (_, _, _, s1, t1), _, _ = _read_current_ivf_meta(tmp_path, "tiny_partial")
        assert gen1 != gen0
        assert s1 == 9
        assert t1 == 1

    # 2. Replacing 5 of 8 vectors exceeds tiny-corpus tombstone/churn cap -> full rebuild, 0 tombstones
    vecs_new = _write_zero_mean_tiny_db(db_path, cids, dim, seed=179)
    vecs_partial = vecs0.copy()
    vecs_partial[0] = v0_edit.astype(np.float32)
    vecs_partial[:5] = vecs_new[:5]
    with contextlib.closing(sqlite3.connect(db_path)) as rw:
        rw.executemany(
            "UPDATE chunks SET embedding_f16 = ? WHERE chunk_id = ?",
            [(vecs_partial[i].astype("<f2").tobytes(), cids[i]) for i in range(8)],
        )
        rw.commit()
    _sync_and_assert_tiny_rebuild(db_path, gen1, 8)

    # 3. Direct _compute_delta_plan / _diff_live_ivf_points guard: n_prev_live == 0 or n_chunks == 0 returns None
    published = retrieval_ivf._read_published_cache(db_path)
    assert published is not None
    _, meta_cur, _ = published
    no_live_meta = replace(meta_cur, point_chunk_ids=np.full(8, -1, dtype=np.int64), n_tombstones=8)
    assert (
        retrieval_ivf._compute_delta_plan(no_live_meta, cids1, meta_cur.point_emb_crc, meta_cur.mean_vec, 16.0) is None
    )
    empty_cids = np.zeros(0, dtype=np.int64)
    empty_crc = np.zeros(0, dtype=np.uint64)
    assert retrieval_ivf._compute_delta_plan(meta_cur, empty_cids, empty_crc, meta_cur.mean_vec, 16.0) is None
