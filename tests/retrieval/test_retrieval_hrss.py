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
