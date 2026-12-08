"""Unmocked invariant tests for HRSS-BF, H_hyper dynamic hyperedges, KKT FNNLS, and LRU caches."""

from __future__ import annotations

import contextlib
import math
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

import yaw.retrieval.diffusion as retrieval_diffusion
import yaw.retrieval.forest as retrieval_forest
import yaw.retrieval.operators as retrieval_operators
import yaw.retrieval.search as retrieval_search
from tests.retrieval.retrieval_helpers import _EMBED_64, _index_corpus
from tests.wire_replay import make_test_config
from yaw.retrieval import (
    CitationGraph,
    build_retrieval_index,
    open_readonly_db,
    search_index,
)


def test_masked_rel_paths_and_depth_tempered_superspace_propagation(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path / "hrss_elig", chunk_size=300, chunk_overlap=0, min_chunk_size=20)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "secret.md").write_text(
        "# Secret\nAlpha orbital booster calibration manifold harmonic protocol.\n",
        encoding="utf-8",
    )
    for k in range(5):
        (cfg.corpus_root / f"note_{k}.md").write_text(
            f"# Note {k}\nAlpha orbital booster note {k} mentions calibration.\n",
            encoding="utf-8",
        )
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        secret_pos = next(i for i in range(idx.size) if idx.rel_path_at(i) == "secret.md")
        secret_cid = int(idx.chunk_ids[secret_pos])
        q_vec = _EMBED_64(["alpha orbital booster calibration"])[0]
        res = search_index(
            idx,
            q_vec,
            query_text="alpha orbital booster",
            conn=ro_conn,
            top_k=5,
            pool_k=20,
            masked_rel_paths=("secret.md",),
            corpus_root=cfg.corpus_root,
        )
        assert all(cid != secret_cid for cid, _ in res.ranked)
        assert all(cid != secret_cid for cid, _ in res.next_candidates)
        assert all(src != secret_cid and dst != secret_cid for _, src, dst, _ in res.links)

    # Synthetic 3-node path graph (0 -> 1 -> 2) checks multi-hop superspace transport
    vecs = np.eye(3, 64, dtype=np.float32)
    cg = CitationGraph(
        fi=np.array([0, 1, 2, 2], dtype=np.int32),
        fx=np.array([1, 2], dtype=np.int32),
        ri=np.array([0, 0, 1, 2], dtype=np.int32),
        rx=np.array([0, 1], dtype=np.int32),
        dc_indptr=np.array([0, 1, 2, 3], dtype=np.int32),
        dc_indices=np.array([0, 1, 2], dtype=np.int32),
        pmi_indptr=np.zeros(1, dtype=np.int32),
        pmi_indices=np.zeros(0, dtype=np.int32),
        cpmi_indptr=np.zeros(4, dtype=np.int32),
        cpmi_indices=np.zeros(0, dtype=np.int32),
        pmi_terms=(),
        prop_nouns=frozenset(),
        doc_titles=("A", "B", "C"),
    )
    ops = retrieval_operators.build_diffusion_operators(cg, np.array([0, 1, 2], dtype=np.uint32), unit_vecs=vecs)
    steered = retrieval_diffusion.apply_hilbert_steer_ops(ops, np.array([0.8, 0.4, 0.2], dtype=np.float32), 8.0, 3)
    psi_0 = np.array([[1.0], [0.0], [0.0]], dtype=np.float32)
    gate_mat = np.array([[2.0], [1.6], [1.2]], dtype=np.float32)
    diff = retrieval_diffusion.transport_superspace_matrix(
        steered, psi_0, gate_mat, np.ones(3, dtype=np.float32), n_eff=32
    )[:, 0]
    assert diff.shape == (3,)
    assert float(diff[1]) > 0.05 and float(diff[2]) > 0.02


def test_solve_gram_nnls_fast_parity_against_scipy_nnls() -> None:
    rng = np.random.default_rng(42)
    for k in (1, 2, 3, 5):
        a = rng.standard_normal((k + 3, k))
        g_spd = a.T @ a
        c = rng.standard_normal(k)
        w_fast = retrieval_forest.solve_gram_nnls_fast(g_spd, c)
        g_reg = g_spd.copy()
        g_reg.flat[:: k + 1] += 1e-8
        l_mat = np.linalg.cholesky(g_reg)
        w_ref, _ = nnls(l_mat.T, np.linalg.solve(l_mat, c))
        assert np.allclose(w_fast, w_ref, atol=1e-6)
        assert float(w_fast.min()) >= -1e-12


def test_h_hyper_bridge_extraction_lru_caches_and_edge_c_ud_parity(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path / "h_hyper_bridge", chunk_size=500, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    # Seed doc shares rare bridge identifier ZircaloyBeryllium99 with unlinked bridge doc
    (cfg.corpus_root / "seed.md").write_text(
        "# Telemetry Anchor\nOrbital cryo manifold uses ZircaloyBeryllium99 coolant ring.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "bridge.md").write_text(
        "# Shielding Spec\nZircaloyBeryllium99 alloy resists neutron embrittlement cleanly.\n",
        encoding="utf-8",
    )
    for k in range(5):
        (cfg.corpus_root / f"noise_{k}.md").write_text(
            f"# Weather {k}\nDaily wind velocity log {k} with calm atmosphere.\n",
            encoding="utf-8",
        )
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        assert idx.citation_graph is not None and idx.diffusion_ops is not None
        assert idx.vocab_terms and idx.anchor_postings_cache == {} and idx.hyper_postings_cache == {}

        q_vec = _EMBED_64(["Orbital cryo manifold"])[0]
        res = search_index(
            idx,
            q_vec,
            query_text="Orbital cryo manifold",
            conn=ro_conn,
            corpus_root=cfg.corpus_root,
        )
        assert res.ranked and idx.anchor_postings_cache
        assert idx.hyper_postings_cache
        bridge_cid = int(idx.chunk_ids[next(i for i in range(idx.size) if idx.rel_path_at(i) == "bridge.md")])
        assert bridge_cid in [cid for cid, _ in res.ranked]

        # Exact <f2> edge_c_ud matches unit_vecs vs SQLite conn computation
        pos_all = np.arange(idx.size, dtype=np.intp)
        vc: dict[int, np.ndarray] = {}
        retrieval_diffusion.fetch_point_vectors(ro_conn, idx, pos_all, vc, strict=True)
        u_mat = np.vstack([vc[int(p)] for p in pos_all]).astype(np.float32)
        ops_u = retrieval_operators.build_diffusion_operators(idx.citation_graph, idx.path_idx, unit_vecs=u_mat)
        if idx.diffusion_ops.edge_c_ud is not None and ops_u.edge_c_ud is not None:
            assert np.allclose(idx.diffusion_ops.edge_c_ud, ops_u.edge_c_ud, atol=1e-6)
        assert hasattr(retrieval_search, "search_index")
        assert math.isfinite(res.log_bf) and 0.0 <= res.coverage <= 1.0


def _make_steer_fixture(
    doc1_chunk_count: int,
    *,
    eligible: np.ndarray | None = None,
) -> tuple[retrieval_operators.DiffusionOperators, int]:
    """Build a 4-doc citation graph (sources 0, 3 -> targets 1, 2) with non-zero edge_c_ud."""
    # Chunks: [doc0:0, doc3:1, doc1:2..(2+k-1), doc2:(2+k)]
    k = doc1_chunk_count
    n_chunks = 3 + k
    path_idx = np.array([0, 3, *([1] * k), 2], dtype=np.uint32)
    # Unit vectors in R^64 with non-zero inner products between sources (0, 3) and targets (1, 2)
    u_src0 = np.zeros(64, dtype=np.float32)
    u_src0[0], u_src0[1], u_src0[2] = 0.8, 0.5, math.sqrt(max(0.0, 1.0 - 0.89))
    u_src3 = np.zeros(64, dtype=np.float32)
    u_src3[0], u_src3[1], u_src3[2] = 0.6, -0.3, math.sqrt(max(0.0, 1.0 - 0.45))
    u_tgt1 = np.zeros(64, dtype=np.float32)
    u_tgt1[1] = 1.0
    u_tgt2 = np.zeros(64, dtype=np.float32)
    u_tgt2[0], u_tgt2[1], u_tgt2[3] = 0.4, 0.2, math.sqrt(max(0.0, 1.0 - 0.20))

    unit_vecs = np.vstack([u_src0, u_src3, *([u_tgt1] * k), u_tgt2]).astype(np.float32)
    # Sort doc chunks in citation graph: doc0=[0], doc1=[2..2+k-1], doc2=[2+k], doc3=[1]
    dc_indices = np.array([0, *range(2, 2 + k), 2 + k, 1], dtype=np.int32)
    dc_indptr = np.array([0, 1, 1 + k, 2 + k, 3 + k], dtype=np.int32)
    # Forward citations: chunk 0 -> {doc 1, doc 2}; chunk 1 -> {doc 1, doc 2}
    fi = np.zeros(n_chunks + 1, dtype=np.int32)
    fi[1] = 2
    fi[2:] = 4
    fx = np.array([1, 2, 1, 2], dtype=np.int32)
    ri = np.array([0, 0, 2, 4, 4], dtype=np.int32)
    rx = np.array([0, 3, 0, 3], dtype=np.int32)
    cg = CitationGraph(
        fi=fi,
        fx=fx,
        ri=ri,
        rx=rx,
        dc_indptr=dc_indptr,
        dc_indices=dc_indices,
        pmi_indptr=np.zeros(1, dtype=np.int32),
        pmi_indices=np.zeros(0, dtype=np.int32),
        cpmi_indptr=np.zeros(n_chunks + 1, dtype=np.int32),
        cpmi_indices=np.zeros(0, dtype=np.int32),
        pmi_terms=(),
        prop_nouns=frozenset(),
        doc_titles=("S0", "T1", "T2", "S3"),
    )
    ops = retrieval_operators.build_diffusion_operators(cg, path_idx, unit_vecs=unit_vecs, eligible=eligible)
    return ops, n_chunks


def test_apply_hilbert_steer_ops_probed_support_no_zero_fill_dilution() -> None:
    ops_1, n_1 = _make_steer_fixture(1)
    ops_4, n_4 = _make_steer_fixture(4)

    # (a) 1 probed chunk (c=0.6) + 3 unprobed 0.0 chunks matches 1-chunk doc (no c/4 dilution)
    cos_1 = np.array([0.3, -0.2, 0.6, 0.2], dtype=np.float32)
    cos_4_sparse = np.array([0.3, -0.2, 0.6, 0.0, 0.0, 0.0, 0.2], dtype=np.float32)
    st_1 = retrieval_diffusion.apply_hilbert_steer_ops(ops_1, cos_1, 8.0, n_1)
    st_4_sparse = retrieval_diffusion.apply_hilbert_steer_ops(ops_4, cos_4_sparse, 8.0, n_4)
    assert st_1.m_fwd_t is not None and st_4_sparse.m_fwd_t is not None
    assert st_1.r_rev is not None and st_4_sparse.r_rev is not None
    # Source chunks 0, 1 and target doc 2 at index -1 match identically
    assert np.allclose(st_4_sparse.m_fwd_t.toarray()[:, :2], st_1.m_fwd_t.toarray()[:, :2], atol=1e-6)
    assert np.allclose(st_4_sparse.r_rev.toarray()[:2, :], st_1.r_rev.toarray()[:2, :], atol=1e-6)

    # (b) All chunks non-zero (mixed signs) equals exact arithmetic mean (d_own.T @ all_q_cos)
    doc1_cos = np.array([0.7, -0.3, 0.5, -0.1], dtype=np.float32)
    mean_c = float(doc1_cos.mean())
    cos_4_dense = np.array([0.3, -0.2, *doc1_cos, 0.2], dtype=np.float32)
    cos_1_mean = np.array([0.3, -0.2, mean_c, 0.2], dtype=np.float32)
    assert ops_4.d_own is not None
    assert math.isclose(float((ops_4.d_own.T @ cos_4_dense)[1]), mean_c, rel_tol=1e-6, abs_tol=1e-6)
    st_1_mean = retrieval_diffusion.apply_hilbert_steer_ops(ops_1, cos_1_mean, 8.0, n_1)
    st_4_dense = retrieval_diffusion.apply_hilbert_steer_ops(ops_4, cos_4_dense, 8.0, n_4)
    assert st_1_mean.m_fwd_t is not None and st_4_dense.m_fwd_t is not None
    assert st_1_mean.r_rev is not None and st_4_dense.r_rev is not None
    assert np.allclose(st_4_dense.m_fwd_t.toarray()[:, :2], st_1_mean.m_fwd_t.toarray()[:, :2], atol=1e-6)
    assert np.allclose(st_4_dense.r_rev.toarray()[:2, :], st_1_mean.r_rev.toarray()[:2, :], atol=1e-6)

    # (c) All-zero target doc yields finite unit-L1 CSR weights matching c_qd == 0.0
    cos_4_zero = np.array([0.3, -0.2, 0.0, 0.0, 0.0, 0.0, 0.2], dtype=np.float32)
    cos_1_zero = np.array([0.3, -0.2, 0.0, 0.2], dtype=np.float32)
    st_1_zero = retrieval_diffusion.apply_hilbert_steer_ops(ops_1, cos_1_zero, 8.0, n_1)
    st_4_zero = retrieval_diffusion.apply_hilbert_steer_ops(ops_4, cos_4_zero, 8.0, n_4)
    assert st_1_zero.m_fwd_t is not None and st_4_zero.m_fwd_t is not None
    assert st_1_zero.r_rev is not None and st_4_zero.r_rev is not None
    m_z = st_4_zero.m_fwd_t.toarray()
    r_z = st_4_zero.r_rev.toarray()
    assert np.all(np.isfinite(m_z)) and np.all(np.isfinite(r_z))
    assert np.allclose(m_z[:, :2].sum(axis=0), 1.0, atol=1e-6)
    assert np.allclose(r_z[:2, 1:3].sum(axis=0), 1.0, atol=1e-6)
    assert np.allclose(m_z[:, :2], st_1_zero.m_fwd_t.toarray()[:, :2], atol=1e-6)
    assert np.allclose(r_z[:2, :], st_1_zero.r_rev.toarray()[:2, :], atol=1e-6)


def test_apply_hilbert_steer_ops_eligible_mask_excludes_ineligible_chunks() -> None:
    elig = np.array([True, True, True, False, True, False, True], dtype=bool)
    ops_filt, n_4 = _make_steer_fixture(4, eligible=elig)
    ops_1, n_1 = _make_steer_fixture(1)

    # Ineligible chunks 3 (0.9) and 5 (-0.8) must be excluded from both numerator and denominator
    # Eligible chunks of doc 1 are chunk 2 (0.4) and chunk 4 (0.2) -> mean 0.3; chunk 3/5 ignored
    cos_4_masked = np.array([0.3, -0.2, 0.4, 0.9, 0.2, -0.8, 0.2], dtype=np.float32)
    cos_1_ref = np.array([0.3, -0.2, 0.3, 0.2], dtype=np.float32)
    st_filt = retrieval_diffusion.apply_hilbert_steer_ops(ops_filt, cos_4_masked, 8.0, n_4)
    st_ref = retrieval_diffusion.apply_hilbert_steer_ops(ops_1, cos_1_ref, 8.0, n_1)
    assert st_filt.m_fwd_t is not None and st_ref.m_fwd_t is not None
    assert st_filt.r_rev is not None and st_ref.r_rev is not None
    assert np.allclose(st_filt.m_fwd_t.toarray()[:, :2], st_ref.m_fwd_t.toarray()[:, :2], atol=1e-6)
    assert np.allclose(st_filt.r_rev.toarray()[:2, :], st_ref.r_rev.toarray()[:2, :], atol=1e-6)

    # Also check when an eligible chunk is 0.0 and an ineligible chunk is non-zero (0.9):
    # doc1 has 1 eligible non-zero (0.4), 1 eligible 0.0, 1 ineligible non-zero (0.9) -> c_qd must be 0.4!
    cos_4_zero_elig = np.array([0.3, -0.2, 0.4, 0.9, 0.0, 0.0, 0.2], dtype=np.float32)
    cos_1_04 = np.array([0.3, -0.2, 0.4, 0.2], dtype=np.float32)
    st_filt_04 = retrieval_diffusion.apply_hilbert_steer_ops(ops_filt, cos_4_zero_elig, 8.0, n_4)
    st_ref_04 = retrieval_diffusion.apply_hilbert_steer_ops(ops_1, cos_1_04, 8.0, n_1)
    assert st_filt_04.m_fwd_t is not None and st_ref_04.m_fwd_t is not None
    assert st_filt_04.r_rev is not None and st_ref_04.r_rev is not None
    assert np.allclose(st_filt_04.m_fwd_t.toarray()[:, :2], st_ref_04.m_fwd_t.toarray()[:, :2], atol=1e-6)
    assert np.allclose(st_filt_04.r_rev.toarray()[:2, :], st_ref_04.r_rev.toarray()[:2, :], atol=1e-6)
