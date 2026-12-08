"""Unmocked tests for Cellular Sheaf Explanatory Forest, 2-hop Kron closure, and Conditioned E1e tail."""

from __future__ import annotations

import contextlib
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from tests.retrieval.retrieval_helpers import _index_corpus
from tests.wire_replay import make_test_config
from yaw.core import YawRuntimeError
from yaw.retrieval import (
    build_retrieval_index,
    compute_exact_cosines,
    fetch_point_vectors,
    open_readonly_db,
    prepare_query_vector,
    search_index,
)
from yaw.retrieval.diffusion import apply_tangent_steer_ops
from yaw.retrieval.operators import build_diffusion_operators
from yaw.retrieval.ranking import rerank_boolean_lattice_with_telemetry
from yaw.retrieval.sheaf_forest import (
    SheafForestResult,
    _bucket_z_sheaf,
    _compute_sheaf_coeff,
    extract_kron_pool_transitions,
    run_sheaf_forest,
)


def _bridge_embed(texts: list[str]) -> NDArray[np.float32]:
    out = np.zeros((len(texts), 64), dtype=np.float32)
    for i, text in enumerate(texts):
        tl = text.casefold()
        if "echo copy" in tl:
            out[i, 0] = 0.995
            out[i, 3] = 0.10
        elif "anchor node" in tl:
            out[i, 0] = 1.0
            out[i, 3] = 0.02
        elif "hub bridge" in tl:
            out[i, 1] = 0.70
            out[i, 2] = 0.70
        elif "bridge target" in tl:
            out[i, 2] = 0.98
            out[i, 0] = 0.18
        else:
            slot = 4 + (sum(ord(ch) for ch in tl) % 12)
            out[i, slot] = 1.0
    return out


def _make_bridge_corpus(root: Path) -> Any:
    cfg = make_test_config(root, chunk_size=400, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "anchor.md").write_text(
        "# Anchor Node\nAnchor Node references [[Hub Bridge]] in telemetry.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "anchor_sibling.md").write_text(
        "# Echo Copy\nEcho Copy standalone summary without citations.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "hub_bridge.md").write_text(
        "# Hub Bridge\nHub Bridge links forward to [[Bridge Target]].\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "bridge_target.md").write_text(
        "# Bridge Target\nBridge Target contains the final cryo-valve location in Zurich.\n",
        encoding="utf-8",
    )
    for i in range(6):
        (cfg.corpus_root / f"filler_{i}.md").write_text(
            f"# Filler Doc {i}\nUnrelated calibration log entry {i} for background matrix.\n",
            encoding="utf-8",
        )
    _index_corpus(cfg, embed_fn=_bridge_embed)
    return cfg


def test_extract_kron_pool_transitions_2hop_schur_bridge_and_empty_graph(tmp_path: Path) -> None:
    cfg = _make_bridge_corpus(tmp_path / "kron_bridge")
    assert cfg.db_path is not None
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        assert idx.citation_graph is not None
        ops = build_diffusion_operators(
            idx.citation_graph,
            idx.path_idx,
            chunk_ids=idx.chunk_ids,
            conn=ro,
            mean_vec=idx.mean_vec,
        )
        pos_by_path = {idx.rel_path_at(p): p for p in range(idx.size)}
        pos_anchor = pos_by_path["anchor.md"]
        pos_target = pos_by_path["bridge_target.md"]
        pos_sib = pos_by_path["anchor_sibling.md"]

        # Unsteered operators with d_own populated must fail fast (no silent citation drop).
        with pytest.raises(YawRuntimeError) as exc_unsteered:
            extract_kron_pool_transitions(idx, ops, [pos_anchor, pos_target, pos_sib])
        assert exc_unsteered.value.code == "CONSISTENCY_ERROR"

        q_raw = np.zeros(64, dtype=np.float32)
        q_raw[0], q_raw[1], q_raw[2] = 0.7, 0.5, 0.5
        q_hat = prepare_query_vector(idx, q_raw)
        all_pos = np.arange(idx.size, dtype=np.intp)
        cos_all = compute_exact_cosines(ro, idx, q_hat, {}, all_pos).astype(np.float32)
        steered = apply_tangent_steer_ops(ops, cos_all, idx.d_eff, idx.size, 1.0)

        # Hub Bridge is intentionally omitted from pool -> Schur/Kron must bridge 2 hops via Hub Bridge,
        # including purely over citation edges with PMI disabled.
        cite_only = replace(steered, p2c=None, c2p_t=None)
        w_cite = extract_kron_pool_transitions(idx, cite_only, [pos_anchor, pos_target, pos_sib])
        assert w_cite.shape == (3, 3)
        assert np.allclose(np.diag(w_cite), 0.0)
        assert np.all(w_cite >= 0.0)
        assert np.all(w_cite.sum(axis=1) <= 1.0 + 1e-12)
        assert float(w_cite[0, 1]) > 0.0 or float(w_cite[1, 0]) > 0.0

        # Eligibility mask el_f must zero both 1-hop and 2-hop transitions on masked pool targets.
        el_mask = np.ones(idx.size, dtype=np.float32)
        el_mask[pos_target] = 0.0
        w_masked = extract_kron_pool_transitions(idx, steered, [pos_anchor, pos_target, pos_sib], el_mask)
        assert np.allclose(w_masked[:, 1], 0.0)
        assert np.allclose(w_masked[1, :], 0.0)

        # Empty pool and graphless operators fail safely without NaN.
        assert extract_kron_pool_transitions(idx, steered, []).shape == (0, 0)
        empty_ops = replace(steered, d_own=None, m_fwd_t=None, r_rev=None, d_id_t=None, p2c=None, c2p_t=None)
        w_zero = extract_kron_pool_transitions(idx, empty_ops, [pos_anchor, pos_target])
        assert np.allclose(w_zero, 0.0)


def test_run_sheaf_forest_bridge_promotion_and_guards(tmp_path: Path) -> None:
    cfg = _make_bridge_corpus(tmp_path / "sheaf_forest")
    assert cfg.db_path is not None
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        assert idx.citation_graph is not None
        raw_ops = build_diffusion_operators(
            idx.citation_graph,
            idx.path_idx,
            chunk_ids=idx.chunk_ids,
            conn=ro,
            mean_vec=idx.mean_vec,
        )
        pos_by_path = {idx.rel_path_at(p): p for p in range(idx.size)}
        pos_anchor = pos_by_path["anchor.md"]
        pos_sib = pos_by_path["anchor_sibling.md"]
        pos_target = pos_by_path["bridge_target.md"]
        pos_f0 = pos_by_path["filler_0.md"]
        pos_f1 = pos_by_path["filler_1.md"]

        q_raw = np.zeros(64, dtype=np.float32)
        q_raw[0] = 0.90
        q_raw[2] = 0.35
        q_hat = prepare_query_vector(idx, q_raw)
        cos_all = compute_exact_cosines(ro, idx, q_hat, {}, np.arange(idx.size, dtype=np.intp)).astype(np.float32)
        ops = apply_tangent_steer_ops(raw_ops, cos_all, idx.d_eff, idx.size, 1.0)

        # Edge cases: m == 0 and m == 1
        empty_res = run_sheaf_forest(
            idx, ops, q_hat, np.ones(idx.size, dtype=np.float32), [], np.zeros((0, 64), np.float32)
        )
        assert empty_res == SheafForestResult((), (), ())
        one = run_sheaf_forest(
            idx,
            ops,
            q_hat,
            np.ones(idx.size, dtype=np.float32),
            [pos_anchor],
            np.eye(1, 64, dtype=np.float32),
        )
        assert one == SheafForestResult((pos_anchor,), (1.0,), (1.0,))

        # Realistic core pool (m=10): anchor (root), bridge_target (leaf), echo copy (near-duplicate), fillers.
        core_pool = [
            pos_anchor,
            pos_sib,
            pos_target,
            *(pos_by_path[f"filler_{k}.md"] for k in range(6)),
            pos_by_path["hub_bridge.md"],
        ]
        vec_cache: dict[int, NDArray[np.float32]] = {}
        fetch_point_vectors(ro, idx, core_pool, vec_cache)
        vecs = np.vstack([vec_cache[p] for p in core_pool]).astype(np.float32, copy=False)

        post = np.full(idx.size, 0.01, dtype=np.float32)
        post[pos_anchor] = 0.50
        post[pos_target] = 0.30
        post[pos_sib] = 0.14
        post[pos_f0] = 0.02
        post[pos_f1] = 0.02

        res = run_sheaf_forest(idx, ops, q_hat, post, core_pool, vecs)
        assert res.selected_pos[0] == pos_anchor
        assert pos_target in res.selected_pos
        assert pos_sib not in res.selected_pos
        assert len(res.weights) == len(core_pool)
        assert all(np.isfinite(w) and w >= 0.0 for w in res.weights)
        assert all(0.0 <= vf <= 1.0 for vf in res.vote_frac)

        # Missing rotator or non-finite query fails fast with CONSISTENCY_ERROR.
        with pytest.raises(YawRuntimeError) as exc_rot:
            run_sheaf_forest(replace(idx, rotator=None), ops, q_hat, post, core_pool, vecs)
        assert exc_rot.value.code == "CONSISTENCY_ERROR"

        q_nan = q_hat.copy()
        q_nan[0] = np.nan
        with pytest.raises(YawRuntimeError) as exc_nan:
            run_sheaf_forest(idx, ops, q_nan, post, core_pool, vecs)
        assert exc_nan.value.code == "CONSISTENCY_ERROR"


def test_rerank_boolean_lattice_prefix_pos_topk_and_none(tmp_path: Path) -> None:
    cfg = _make_bridge_corpus(tmp_path / "lattice_prefix")
    assert cfg.db_path is not None
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        pos_by_path = {idx.rel_path_at(p): p for p in range(idx.size)}
        pos_anchor = pos_by_path["anchor.md"]
        pos_target = pos_by_path["bridge_target.md"]
        pos_sib = pos_by_path["anchor_sibling.md"]

        q_raw = np.zeros(64, dtype=np.float32)
        q_raw[0] = 1.0
        q_hat = prepare_query_vector(idx, q_raw)

        post = np.full(idx.size, 0.02, dtype=np.float32)
        post[pos_anchor] = 0.50
        post[pos_sib] = 0.30
        post[pos_target] = 0.15
        pool = [pos_anchor, pos_sib, pos_target, pos_by_path["filler_0.md"], pos_by_path["filler_1.md"]]
        cache: dict[int, NDArray[np.float32]] = {}
        fetch_point_vectors(ro, idx, pool, cache)

        # Prefix contains [pos_anchor, pos_target], plus duplicate/out-of-range entries that must be ignored cleanly.
        prefix = [pos_anchor, pos_target, pos_anchor, 9999]
        rr_k4, _, _ = rerank_boolean_lattice_with_telemetry(
            ro,
            idx,
            post,
            pool,
            cache,
            q_hat=q_hat,
            top_k=4,
            t_path=1.0,
            prefix_pos=prefix,
        )
        assert rr_k4[:2] == [pos_anchor, pos_target]
        assert len(rr_k4) == 4
        assert len(set(rr_k4)) == 4

        rr_all, _, _ = rerank_boolean_lattice_with_telemetry(
            ro,
            idx,
            post,
            pool,
            cache,
            q_hat=q_hat,
            top_k=len(pool),
            t_path=1.0,
            prefix_pos=[pos_anchor, pos_target],
            adaptive_cutoff=True,
        )
        assert rr_all[:2] == [pos_anchor, pos_target]
        assert set(rr_all).issubset(set(pool))


def test_search_index_end_to_end_sheaf_bridge_corpus(tmp_path: Path) -> None:
    cfg = _make_bridge_corpus(tmp_path / "e2e_sheaf")
    assert cfg.db_path is not None
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        pos_by_path = {idx.rel_path_at(p): p for p in range(idx.size)}
        cid_anchor = int(idx.chunk_ids[pos_by_path["anchor.md"]])
        cid_target = int(idx.chunk_ids[pos_by_path["bridge_target.md"]])

        q_raw = np.zeros(64, dtype=np.float32)
        q_raw[0] = 0.90
        q_raw[1] = 0.30
        q_raw[2] = 0.30
        res = search_index(idx, q_raw, query_text="Anchor Node cryo-valve location Zurich", conn=ro, top_k=5)
        ranked_cids = [cid for cid, _ in res.ranked]
        assert res.n_candidates > 0
        assert all(np.isfinite(score) for _, score in res.ranked)
        assert cid_anchor in ranked_cids[:2]
        assert cid_target in ranked_cids


def test_bucket_z_sheaf_zero_query_slice_and_non_mult8_dim() -> None:
    # dim=10 (> 8, not divisible by 8) must keep all coordinates via padded FWHT without truncation,
    # and a zero query vector with active lex anchors must still span anchor subspaces via SVD.
    z_rot = np.eye(4, 10, dtype=np.float64)
    z_rot[0, 9] = 1.0  # Energy strictly on trailing coordinate dim=9 (>= 8).
    z_q = np.zeros(10, dtype=np.float64)
    lex_b = np.array([[True], [True], [False], [False]], dtype=bool)
    cos_q = np.array([1.0, 0.5, 0.0, 0.0], dtype=np.float64)
    w_bridge = np.zeros((4, 4), dtype=np.float64)
    w_bridge[0, 1] = 0.5
    w_bridge[1, 0] = 0.5
    sheaf_coeff = _compute_sheaf_coeff(w_bridge)

    gz_raw_b, gz_sheaf_b = _bucket_z_sheaf(z_rot, z_q, lex_b, cos_q, sheaf_coeff, 0.5, has_lex=True)
    # Full raw Gram diagonal norm squared across 8 buckets equals 0.5 * ||z_rot[0]||^2 = 0.5 * 2 = 1.0 (no coord lost).
    assert float(gz_raw_b.sum(axis=0)[0, 0]) == pytest.approx(1.0, abs=1e-9)
    assert np.all(np.isfinite(gz_sheaf_b))
    # Active lex anchor produces non-zero projection gp even when z_q == 0 and z_rot[0] _|_ z_rot[1].
    assert float(np.abs(gz_sheaf_b.sum(axis=0)[0, 1])) > 1e-6
