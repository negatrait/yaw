"""Unmocked tests for the HRSS-BF Sub+Superspace Random Forest & Smallest Explanatory Graph."""

from __future__ import annotations

import contextlib
import hashlib
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import yaw.retrieval as retrieval_mod
import yaw.retrieval.diffusion as retrieval_diffusion
import yaw.retrieval.forest as retrieval_forest
import yaw.retrieval.geometry as retrieval_geometry
import yaw.retrieval.operators as retrieval_operators
import yaw.retrieval.ranking as retrieval_ranking
from tests.retrieval.retrieval_helpers import _EMBED_64, _index_corpus
from tests.wire_replay import make_test_config
from yaw.core import YawRuntimeError
from yaw.retrieval import (
    build_retrieval_index,
    open_readonly_db,
    prepare_query_vector,
    search_index,
)
from yaw.retrieval.types import CitationGraph, DiffusionOperators, empty_retrieval_index


def _empty_ops(n: int) -> DiffusionOperators:
    return DiffusionOperators(
        d_own=None,
        m_fwd_t=None,
        r_rev=None,
        d_id_t=None,
        p2c=None,
        c2p_t=None,
        self_pmi=None,
        pmi_scale=None,
        inv_m=np.zeros(n, dtype=np.float32),
    )


def test_steered_pool_transition_parity_against_apply_superspace_step(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path / "parity", chunk_size=500, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    docs = {
        "a.md": "# Alpha Core\nAlpha Core introduces ZephyrusProtocol and cites Beta Relay.\n",
        "b.md": "# Beta Relay\nBeta Relay connects ZephyrusProtocol to Gamma Vault.\n",
        "c.md": "# Gamma Vault\nGamma Vault finalizes HyperionKey verification under ZephyrusProtocol.\n",
        "d.md": "# Delta Noise\nUnrelated mineral geology entry with basalt sediment notes.\n",
    }
    for name, body in docs.items():
        (cfg.corpus_root / name).write_text(body, encoding="utf-8")
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        assert idx.diffusion_ops is not None and idx.size >= 4
        q_hat = prepare_query_vector(idx, _EMBED_64(["ZephyrusProtocol HyperionKey relay"])[0])
        all_pos = np.arange(idx.size, dtype=np.intp)
        cos_all = retrieval_diffusion.compute_exact_cosines(ro, idx, q_hat, {}, all_pos)
        steered = retrieval_diffusion.apply_hilbert_steer_ops(idx.diffusion_ops, cos_all, idx.d_eff, idx.size)
        slice_pos = list(range(idx.size))
        s_arr = np.asarray(slice_pos, dtype=np.intp)
        w_cite, w_pmi, _ = retrieval_forest.extract_steered_pool_transitions(
            steered, slice_pos, idx.path_idx[s_arr].astype(np.int32)
        )
        x = np.zeros((idx.size, 1), dtype=np.float32)
        for i, u in enumerate(slice_pos):
            x.fill(0.0)
            x[u, 0] = 1.0
            y = retrieval_diffusion.apply_superspace_step(steered, x, None, idx.size)[:, 0]
            assert np.allclose(w_cite[i] + w_pmi[i], y[s_arr], atol=1e-5)

        assert idx.citation_graph is not None
        elig = np.ones(idx.size, dtype=bool)
        elig[-1] = False
        sub_ops = retrieval_operators.build_diffusion_operators(
            idx.citation_graph,
            idx.path_idx,
            chunk_ids=idx.chunk_ids,
            conn=ro,
            mean_vec=idx.mean_vec,
            eligible=elig,
            base_ops=idx.diffusion_ops,
        )
        sub_steered = retrieval_diffusion.apply_hilbert_steer_ops(sub_ops, cos_all, idx.d_eff, idx.size)
        sub_slice = [int(p) for p in np.flatnonzero(elig)]
        sub_arr = np.asarray(sub_slice, dtype=np.intp)
        wc_e, wp_e, _ = retrieval_forest.extract_steered_pool_transitions(
            sub_steered, sub_slice, idx.path_idx[sub_arr].astype(np.int32)
        )
        el_f = elig.astype(np.float32)
        for i, u in enumerate(sub_slice):
            x.fill(0.0)
            x[u, 0] = 1.0
            y_e = retrieval_diffusion.apply_superspace_step(sub_steered, x, el_f, idx.size)[:, 0]
            assert np.allclose(wc_e[i] + wp_e[i], y_e[sub_arr], atol=1e-5)


def test_forest_suppresses_near_duplicates_and_promotes_uncovered_lexical_anchors() -> None:
    dim = 64
    rot = retrieval_geometry.build_rotator(dim)
    e0 = np.zeros(dim, dtype=np.float32)
    e0[0] = 1.0
    e1 = np.zeros(dim, dtype=np.float32)
    e1[1] = 1.0
    e2 = np.zeros(dim, dtype=np.float32)
    e2[2] = 1.0
    vec_cache = {0: e0, 1: e0, 2: e1, 3: e2}
    idx = replace(
        empty_retrieval_index(),
        chunk_ids=np.array([10, 20, 30, 40], dtype=np.int64),
        path_idx=np.array([0, 1, 2, 3], dtype=np.uint32),
        distinct_paths=("a.md", "b.md", "c.md", "d.md"),
        dim=dim,
        d_eff=16.0,
        rotator=rot,
    )
    q_hat = (0.6 * e0 + 0.6 * e1 + 0.52 * e2).astype(np.float32)
    q_hat /= np.linalg.norm(q_hat)
    sup_field = np.array([0.55, 0.05, 0.25, 0.15], dtype=np.float32)
    lex_feats = ((np.array([0], dtype=np.int32), 2.0), (np.array([3], dtype=np.int32), 4.0))
    ops = _empty_ops(4)

    forest = retrieval_forest.fit_explanatory_forest(
        idx,
        [0, 1, 2, 3],
        q_hat,
        vec_cache,
        lex_feats,
        ops,
        n_eff=4,
        sup_field_norm=sup_field,
        top_k=None,
        include_wiki=True,
    )
    assert forest.selected_pos[0] == 0
    assert 1 not in forest.selected_pos
    assert 2 in forest.selected_pos and 3 in forest.selected_pos
    assert forest.explanatory_k == len(forest.selected_pos)

    forest_repeat = retrieval_forest.fit_explanatory_forest(
        idx,
        [0, 1, 2, 3],
        q_hat,
        vec_cache,
        lex_feats,
        ops,
        n_eff=4,
        sup_field_norm=sup_field,
        top_k=None,
        include_wiki=True,
    )
    assert forest_repeat == forest


def test_search_index_arbitrary_n_default_vs_explicit_cap_and_multihop_links(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path / "multihop_forest", chunk_size=600, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "hop1.md").write_text(
        "# Orbital Launchpad\nOrbital Launchpad depends on Cryogenic Manifold for countdown readiness.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "hop2.md").write_text(
        "# Cryogenic Manifold\nCryogenic Manifold regulates Helium Turbine flow to the stage valve.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "hop3.md").write_text(
        "# Helium Turbine\nHelium Turbine produces the 420-hertz acoustic resonance signature.\n",
        encoding="utf-8",
    )
    for k in range(6):
        (cfg.corpus_root / f"noise_{k}.md").write_text(
            f"# Weather Archive {k}\nDaily wind shear measurements at station {k} stayed calm.\n",
            encoding="utf-8",
        )
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        q_vec = _EMBED_64(["What acoustic resonance does Orbital Launchpad depend on through Cryogenic Manifold?"])[0]
        res_none = search_index(
            idx,
            q_vec,
            query_text="Orbital Launchpad Cryogenic Manifold Helium Turbine 420-hertz",
            conn=ro,
            corpus_root=cfg.corpus_root,
        )
        assert res_none.explanatory_k >= 2
        assert any(kind == "cite" for kind, _, _, _ in res_none.links)

        res_k1 = search_index(
            idx,
            q_vec,
            query_text="Orbital Launchpad Cryogenic Manifold Helium Turbine 420-hertz",
            conn=ro,
            corpus_root=cfg.corpus_root,
            top_k=1,
        )
        assert res_k1.explanatory_k == 1
        assert res_k1.ranked[0][0] == res_none.ranked[0][0]
        assert len(res_k1.next_candidates) == 3
        assert {res_k1.ranked[0][0]}.isdisjoint(c for c, _ in res_k1.next_candidates)
        rem_cons_cids = [cid for cid, _ in res_none.ranked[1 : min(4, res_none.explanatory_k)]]
        assert [cid for cid, _ in res_k1.next_candidates[: len(rem_cons_cids)]] == rem_cons_cids

        res_nocorpus = search_index(
            idx,
            q_vec,
            query_text="Orbital Launchpad Cryogenic Manifold Helium Turbine 420-hertz",
            conn=ro,
            corpus_root=None,
        )
        assert res_nocorpus.explanatory_k >= 2


def test_forest_degeneracies_small_dims_and_fail_fast_validation() -> None:
    for dim in (2, 4):
        rot = retrieval_geometry.build_rotator(dim)
        rng = np.random.default_rng(dim)
        vecs = rng.standard_normal((3, dim)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        vec_cache = {i: vecs[i] for i in range(3)}
        idx = replace(
            empty_retrieval_index(),
            chunk_ids=np.array([1, 2, 3], dtype=np.int64),
            path_idx=np.array([0, 1, 2], dtype=np.uint32),
            distinct_paths=("a.md", "b.md", "c.md"),
            dim=dim,
            d_eff=float(dim),
            rotator=rot,
        )
        q_hat = vecs[0]
        ops = _empty_ops(3)
        out = retrieval_forest.fit_explanatory_forest(idx, [0, 1, 2], q_hat, vec_cache, (), ops, n_eff=3)
        assert out.explanatory_k >= 1 and out.selected_pos[0] == 0

        out_empty = retrieval_forest.fit_explanatory_forest(idx, [], q_hat, vec_cache, (), ops, n_eff=3)
        assert out_empty.selected_pos == () and out_empty.explanatory_k == 0 and out_empty.saturated is True

        out_single = retrieval_forest.fit_explanatory_forest(idx, [1], q_hat, vec_cache, (), ops, n_eff=3)
        assert out_single.selected_pos == (1,) and out_single.explanatory_k == 1 and out_single.saturated is True

    bad_q = np.full(dim, np.nan, dtype=np.float32)
    with pytest.raises(YawRuntimeError) as exc_q:
        retrieval_forest.fit_explanatory_forest(idx, [0, 1], bad_q, vec_cache, (), ops, n_eff=3)
    assert exc_q.value.code == "CONSISTENCY_ERROR"

    assert not hasattr(retrieval_diffusion, "apply_tangent_steer_ops")
    assert not hasattr(retrieval_diffusion, "diffuse_citation")
    assert not hasattr(retrieval_mod, "prepare_search_rescore")
    assert not hasattr(retrieval_mod, "finalize_search_rescore")


def test_forest_ranking_guards_truncation_all_wiki_pool_and_empty_pruned_pool() -> None:
    dim = 16
    n_docs = 8
    vecs = np.eye(n_docs, dim, dtype=np.float32)
    rot = retrieval_geometry.build_rotator(dim)
    q_hat = vecs.sum(axis=0).astype(np.float32)
    q_hat /= np.linalg.norm(q_hat)
    vec_cache = {i: vecs[i] for i in range(n_docs)}

    idx_all = replace(
        empty_retrieval_index(),
        chunk_ids=np.arange(100, 100 + n_docs, dtype=np.int64),
        path_idx=np.arange(n_docs, dtype=np.uint32),
        start_line=np.ones(n_docs, dtype=np.int32),
        end_line=np.full(n_docs, 2, dtype=np.int32),
        char_start=np.zeros(n_docs, dtype=np.int32),
        char_end=np.full(n_docs, 20, dtype=np.int32),
        ast_island_start=np.ones(n_docs, dtype=np.int32),
        ast_island_end=np.full(n_docs, 2, dtype=np.int32),
        distinct_paths=tuple(f"doc_{i}.md" for i in range(n_docs)),
        dim=dim,
        d_eff=float(dim),
        rotator=rot,
    )
    sup_all = np.array([0.135, 0.133, 0.131, 0.129, 0.127, 0.125, 0.115, 0.105], dtype=np.float32)
    e_sup = (0.5 * float(dim) * np.square(np.maximum(0.0, vecs @ q_hat))).astype(np.float32)
    comb = (e_sup / max(float(e_sup.max()), 1e-8) + sup_all).astype(np.float32)
    elig_all = np.ones(n_docs, dtype=bool)
    ops = _empty_ops(n_docs)
    forest_wide = retrieval_forest.fit_explanatory_forest(
        idx_all,
        list(range(n_docs)),
        q_hat,
        vec_cache,
        (),
        ops,
        n_eff=n_docs,
        sup_field_norm=sup_all,
        comb_rank_field=comb,
        top_k=None,
        include_wiki=True,
    )
    sr_wide = retrieval_ranking.assemble_search_result(
        idx_all,
        elig_all,
        n_docs,
        e_sup,
        sup_all,
        comb,
        vecs @ q_hat,
        None,
        (),
        (),
        forest_wide,
        top_k=None,
        pool_k=2,
        include_wiki=True,
    )
    assert sr_wide.explanatory_k >= 1
    assert len(sr_wide.ranked) >= sr_wide.explanatory_k

    # Wiki-heavy pool under include_wiki=False selects only primary docs
    idx_wiki = replace(
        idx_all,
        distinct_paths=("wiki:a.md", "wiki:b.md", *[f"p_{i}.md" for i in range(n_docs - 2)]),
    )
    elig_primary = np.array([False, False, *[True] * (n_docs - 2)], dtype=bool)
    forest_primary = retrieval_forest.fit_explanatory_forest(
        idx_wiki,
        list(range(n_docs)),
        q_hat,
        vec_cache,
        (),
        ops,
        n_eff=n_docs - 2,
        sup_field_norm=sup_all,
        comb_rank_field=comb,
        top_k=4,
        include_wiki=False,
    )
    sr_primary = retrieval_ranking.assemble_search_result(
        idx_wiki,
        elig_primary,
        n_docs - 2,
        e_sup,
        sup_all,
        comb,
        vecs @ q_hat,
        None,
        (),
        (),
        forest_primary,
        top_k=4,
        pool_k=4,
        include_wiki=False,
    )
    assert sr_primary.explanatory_k > 0 and sr_primary.coverage > 0.0
    assert all(
        (pos := idx_wiki.pos_of(cid)) is not None and not idx_wiki.rel_path_at(pos).startswith("wiki:")
        for cid, _ in sr_primary.ranked
    )


def test_f5_superspace_consensus_topo_order_and_root_kron_lift(tmp_path: Path) -> None:
    assert not hasattr(retrieval_forest, "_run_c6a_pursuit")
    assert not hasattr(retrieval_forest, "_select_explanatory_count")

    cons_nodes = [0, 1, 2]
    not_dup = np.array(
        [
            [False, True, True],
            [True, False, True],
            [True, True, False],
        ],
        dtype=bool,
    )
    # Mutual cycle 1 <-> 2 in edge_votes with no edge from root 0 -> cycle-safe breaker promotes higher vote_frac
    edge_votes = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 4.0],
            [0.0, 5.0, 0.0],
        ],
        dtype=np.float64,
    )
    k_sym = np.zeros((3, 3), dtype=np.float64)
    vf = np.array([1.0, 0.8, 0.6], dtype=np.float64)
    mw = np.array([0.9, 0.5, 0.4], dtype=np.float64)
    safe_nodes, safe_parents = retrieval_forest._assemble_consensus_parents(
        cons_nodes, not_dup, edge_votes, k_sym, vf, mw, 0
    )
    assert safe_nodes[0] == 0 and set(safe_nodes) == {0, 1, 2}
    assert safe_parents[1] == -1 and safe_parents[2] == 1

    ordered = retrieval_forest._topo_weight_order(
        safe_nodes,
        safe_parents,
        {0: 0.9, 1: 0.3, 2: 0.8},
        np.array([1.0, 0.4, 0.6], dtype=np.float32),
        np.array([0, 1, 2], dtype=np.intp),
        np.array([10, 20, 30], dtype=np.int64),
        root_t=0,
    )
    assert ordered == [0, 1, 2]

    # End-to-end F5 root-Kron lift on a real 3-doc citation graph
    cfg = make_test_config(tmp_path / "kg_f5", chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "root.md").write_text("# Root Alpha\nalpha topic cites Direct Target.\n", encoding="utf-8")
    (cfg.corpus_root / "direct.md").write_text("# Direct Target\nalpha beta direct payload.\n", encoding="utf-8")
    (cfg.corpus_root / "other.md").write_text("# Other Note\nalpha gamma independent payload.\n", encoding="utf-8")
    _index_corpus(cfg, embed_fn=_EMBED_64)
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        p_root = next(i for i in range(idx.size) if idx.rel_path_at(i) == "root.md")
        p_direct = next(i for i in range(idx.size) if idx.rel_path_at(i) == "direct.md")
        sr = search_index(idx, _EMBED_64(["alpha topic"])[0], query_text="alpha topic", conn=ro, top_k=3)
        assert [idx.pos_of(cid) for cid, _ in sr.ranked[:2]] == [p_root, p_direct]


def test_f5_rooted_ag32_tree_and_rank2_competition(tmp_path: Path) -> None:
    inv_e = math.exp(-1.0)
    g_2 = np.array([[1.0, 0.2], [0.2, 1.0]], dtype=np.float64)
    q_2 = np.array([0.8, 0.5], dtype=np.float64)
    not_dup = np.array([[False, True], [True, False]], dtype=bool)
    k_sym = np.array([[0.0, 0.4], [0.4, 0.0]], dtype=np.float64)
    vc = np.zeros(2, dtype=np.float64)
    ws = np.zeros(2, dtype=np.float64)
    ev = np.zeros((2, 2), dtype=np.float64)
    bufs = (np.empty((2, 2)), np.empty((2, 2)), np.empty((2, 2)), np.empty((2, 2)), np.empty(2), np.empty(2))
    retrieval_forest._grow_rooted_ag32_tree(
        2,
        np.array([1], dtype=np.intp),
        g_2,
        q_2,
        np.eye(2, dtype=np.float64),
        q_2,
        not_dup,
        k_sym,
        1e-7,
        2,
        0,
        bufs,
        vc,
        ws,
        ev,
    )
    assert float(vc[0]) == 1.0 and float(vc[1]) == 1.0
    assert float(ws[0]) > float(ws[1]) > 0.0
    assert float(ev[0, 1]) == 1.0

    # End-to-end Rank-2 competition: Root cites weak wrong neighbors (w_0..2), while Orth Target covers uncovered facet
    cfg = make_test_config(tmp_path / "r1_rank2", chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "root.md").write_text(
        "# Root Hub\nalpha topic cites Wrong Zero, Wrong One, Wrong Two.\n", encoding="utf-8"
    )
    for k in range(3):
        (cfg.corpus_root / f"wrong_{k}.md").write_text(
            f"# Wrong {k}\nalpha filler note {k} without target entity.\n", encoding="utf-8"
        )
    (cfg.corpus_root / "orth_target.md").write_text(
        "# Orth Target\nbeta gamma zqzquniqueentity orthogonally completes second facet.\n", encoding="utf-8"
    )
    _index_corpus(cfg, embed_fn=_EMBED_64)
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        p_root = next(i for i in range(idx.size) if idx.rel_path_at(i) == "root.md")
        p_orth = next(i for i in range(idx.size) if idx.rel_path_at(i) == "orth_target.md")
        q_hat = prepare_query_vector(idx, _EMBED_64(["alpha beta gamma"])[0])
        all_pos = list(range(idx.size))
        vec_cache: dict[int, np.ndarray] = {}
        retrieval_diffusion.fetch_point_vectors(ro, idx, all_pos, vec_cache, strict=True)
        assert idx.diffusion_ops is not None
        u_all = np.vstack([vec_cache[i] for i in all_pos]).astype(np.float32)
        steered = retrieval_diffusion.apply_hilbert_steer_ops(idx.diffusion_ops, u_all @ q_hat, idx.d_eff, idx.size)
        comb_field = np.full(idx.size, 0.25 + 0.05 * inv_e, dtype=np.float32)
        comb_field[p_root] = 1.0
        comb_field[p_orth] = 0.22
        lex_feats = ((np.array([p_orth], dtype=np.int32), 2.5),)
        forest = retrieval_forest.fit_explanatory_forest(
            idx,
            all_pos,
            q_hat,
            vec_cache,
            lex_feats,
            steered,
            n_eff=50,
            comb_rank_field=comb_field,
            top_k=5,
            include_wiki=False,
        )
        ranked_order = forest.selected_pos + forest.tail_pos
        assert ranked_order[:2] == (p_root, p_orth)


def _unit_f32(v: np.ndarray) -> np.ndarray:
    return (v / max(float(np.linalg.norm(v)), 1e-12)).astype(np.float32)


def _write_stage3_multichunk_corpus(corpus_root: Path) -> None:
    corpus_root.mkdir(parents=True)
    (corpus_root / "gold1.md").write_text(
        "# Alpha Origin\n\n"
        "Primary discovery note describing alphaorigin99 core telemetry baseline and initial phase metrics.\n\n"
        "## Appendix\n\n"
        "Appendix cross-references Helios Annex for downstream verification and phase alignment.\n",
        encoding="utf-8",
    )
    (corpus_root / "gold2.md").write_text(
        "# Helios Annex\n\n"
        "Xenonflux Quantumbridge phase one calibration parameters and orbital stabilization specification.\n\n"
        "## Section Two\n\n"
        "Xenonflux Quantumbridge phase two verification constraints and resonance damping specification.\n\n"
        "## Section Three\n\n"
        "Xenonflux Quantumbridge phase three redundant telemetry verification records and archival logs.\n",
        encoding="utf-8",
    )
    (corpus_root / "pmi_anchor.md").write_text(
        "# PMI Anchor\n\nHistorical Xenonflux Quantumbridge archival log.\n",
        encoding="utf-8",
    )
    (corpus_root / "distractor.md").write_text(
        "# Distractor Summary\n\nAlphaorigin99 general overview commentary summary note.\n",
        encoding="utf-8",
    )
    for k in range(14):
        (corpus_root / f"bg_{k:02d}.md").write_text(
            f"# Background {k}\n\nNeutral weather archive record {k} with calm wind shear.\n",
            encoding="utf-8",
        )


def _stage3_multichunk_embed(texts: list[str]) -> np.ndarray:
    dim = 64
    e_q, e_g2, e_dist, e_extra = np.eye(4, dim, dtype=np.float32)
    rows: list[np.ndarray] = []
    for text in texts:
        low = text.casefold()
        if "alpha origin" in low or "alphaorigin99 core telemetry" in low:
            rows.append(_unit_f32(0.95 * e_q + 0.30 * e_g2))
        elif "appendix cross-references" in low:
            rows.append(_unit_f32(0.80 * e_q + 0.25 * e_g2))
        elif "xenonflux quantumbridge phase" in low:
            rows.append(_unit_f32(0.42 * e_q + 0.65 * e_extra + 0.63 * e_g2))
        elif "distractor summary" in low or "general overview commentary" in low:
            rows.append(_unit_f32(0.66 * e_q + 0.75 * e_dist))
        else:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            v = np.zeros(dim, dtype=np.float32)
            for b_i in range(4, dim):
                v[b_i] = float(digest[b_i % len(digest)]) - 127.5
            rows.append(_unit_f32(v))
    return np.vstack(rows).astype(np.float32)


def test_stage3_cross_doc_pmi_and_doc_basis_prevents_multichunk_nnls_split(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path / "stage3_xdoc_basis", chunk_size=120, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    _write_stage3_multichunk_corpus(cfg.corpus_root)
    _index_corpus(cfg, embed_fn=_stage3_multichunk_embed)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        g1_pos = [i for i in range(idx.size) if idx.rel_path_at(i) == "gold1.md"]
        g2_pos = [i for i in range(idx.size) if idx.rel_path_at(i) == "gold2.md"]
        dist_pos = next(i for i in range(idx.size) if idx.rel_path_at(i) == "distractor.md")
        assert len(g1_pos) >= 2 and len(g2_pos) >= 3 and len(idx.distinct_paths) >= 18

        all_pos = list(range(idx.size))
        vec_cache: dict[int, np.ndarray] = {}
        retrieval_diffusion.fetch_point_vectors(ro, idx, all_pos, vec_cache, strict=True)
        e_q, _, e_dist, e_extra = np.eye(4, 64, dtype=np.float32)
        q_hat = prepare_query_vector(idx, _unit_f32(0.75 * e_q + 0.30 * e_dist + 0.59 * e_extra))
        assert idx.diffusion_ops is not None
        u_all = np.vstack([vec_cache[i] for i in all_pos]).astype(np.float32)
        steered = retrieval_diffusion.apply_hilbert_steer_ops(idx.diffusion_ops, u_all @ q_hat, idx.d_eff, idx.size)

        doc_arr = idx.path_idx.astype(np.int32)
        _, w_pmi, _ = retrieval_forest.extract_steered_pool_transitions(steered, all_pos, doc_arr)
        same_doc_offdiag = (doc_arr[:, None] == doc_arr[None, :]) & (~np.eye(idx.size, dtype=bool))
        assert float(w_pmi[same_doc_offdiag].max()) == 0.0

        comb_field = np.full(idx.size, 0.10, dtype=np.float32)
        comb_field[g1_pos[0]] = 1.0
        comb_field[g1_pos[1]] = 0.25
        for k, p in enumerate(g2_pos):
            comb_field[p] = 0.60 - 0.02 * k
        comb_field[dist_pos] = 0.58

        forest = retrieval_forest.fit_explanatory_forest(
            idx,
            all_pos,
            q_hat,
            vec_cache,
            (),
            steered,
            n_eff=idx.size,
            comb_rank_field=comb_field,
            top_k=5,
            include_wiki=False,
        )
        ranked_docs = [idx.rel_path_at(p) for p in forest.selected_pos]
        assert ranked_docs[:2] == ["gold1.md", "gold2.md"]
        assert ranked_docs.count("gold2.md") == 1
        g1_rep_cid = int(idx.chunk_ids[g1_pos[0]])
        g2_rep_cid = int(idx.chunk_ids[forest.selected_pos[1]])
        assert any(
            kind in {"cite", "pmi"} and src == g1_rep_cid and dst == g2_rep_cid
            for kind, src, dst, _ in forest.forest_links
        )


def test_stage3_single_doc_multichunk_graceful_backfill(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path / "stage3_single_doc", chunk_size=120, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "mono.md").write_text(
        "# Monolith Specification\n\n"
        "Part one introduces alpha telemetry framing across the primary orbital booster manifold.\n\n"
        "## Part Two\n\n"
        "Part two describes cryogenic fuel transfer control and valve actuation sequencing.\n\n"
        "## Part Three\n\n"
        "Part three documents emergency acoustic damping calibration and post-burn inspection.\n\n"
        "## Part Four\n\n"
        "Part four records final launchpad structural telemetry and thermal shield signoff.\n\n"
        "## Part Five\n\n"
        "Part five verifies propellant pressure relief valve diagnostics before ignition.\n\n"
        "## Part Six\n\n"
        "Part six outlines telemetry downlink framing and checksum validation rules.\n\n"
        "## Part Seven\n\n"
        "Part seven summarizes stage separation pyrotechnic timing tolerances.\n\n"
        "## Part Eight\n\n"
        "Part eight archives ground support umbilical disconnect verification metrics.\n",
        encoding="utf-8",
    )

    dim = 64

    def _orth_embed(texts: list[str]) -> np.ndarray:
        rows: list[np.ndarray] = []
        for text in texts:
            low = text.casefold()
            v = np.zeros(dim, dtype=np.float32)
            for slot, tag in enumerate(
                ("part one", "part two", "part three", "part four", "part five", "part six", "part seven", "part eight")
            ):
                if tag in low:
                    v[slot] = 1.0
                    break
            else:
                v[0] = 1.0
            rows.append(v)
        return np.vstack(rows).astype(np.float32)

    _index_corpus(cfg, embed_fn=_orth_embed)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        assert idx.size >= 8 and len(idx.distinct_paths) == 1
        all_pos = list(range(idx.size))
        vec_cache: dict[int, np.ndarray] = {}
        retrieval_diffusion.fetch_point_vectors(ro, idx, all_pos, vec_cache, strict=True)
        q_raw = np.zeros(dim, dtype=np.float32)
        q_raw[0], q_raw[1], q_raw[2] = 0.72, 0.56, 0.40
        q_hat = prepare_query_vector(idx, q_raw)
        assert idx.diffusion_ops is not None
        u_all = np.vstack([vec_cache[i] for i in all_pos]).astype(np.float32)
        steered = retrieval_diffusion.apply_hilbert_steer_ops(idx.diffusion_ops, u_all @ q_hat, idx.d_eff, idx.size)
        comb_field = np.array([max(0.05, 1.0 - 0.12 * i) for i in range(idx.size)], dtype=np.float32)

        forest = retrieval_forest.fit_explanatory_forest(
            idx,
            all_pos,
            q_hat,
            vec_cache,
            (),
            steered,
            n_eff=idx.size,
            comb_rank_field=comb_field,
            top_k=None,
            include_wiki=False,
        )
        assert forest.explanatory_k >= 2
        assert forest.selected_pos[0] == int(np.argmax(comb_field))
        assert len(forest.selected_pos) + len(forest.tail_pos) == idx.size
        assert set(forest.selected_pos + forest.tail_pos) == set(all_pos)


def test_stage3_doc_lex_hyper_pmi_aggregation_and_mixed_backfill() -> None:
    dim = 64
    n_docs, chunks_per_doc = 3, 7
    m = n_docs * chunks_per_doc  # 21 chunks across 3 docs -> 2 <= nd_p (3) < m_tree (16)
    rot = retrieval_geometry.build_rotator(dim)
    e0, e1, e2 = np.eye(3, dim, dtype=np.float32)

    vecs = np.zeros((m, dim), dtype=np.float32)
    for d, base in enumerate((e0, e1, e2)):
        for c in range(chunks_per_doc):
            pos = d * chunks_per_doc + c
            pert = np.zeros(dim, dtype=np.float32)
            pert[10 + pos] = 0.25 if c == 0 else 0.35
            vecs[pos] = _unit_f32(base + pert)
    vec_cache = {i: vecs[i] for i in range(m)}
    q_hat = _unit_f32(0.72 * e0 + 0.54 * e1 + 0.43 * e2)

    # Global PMI terms: eid=0 (df=2, rarest) is unsanitizable; eid=1 (df=3) is valid "quantum_relay".
    # Only secondary chunks (1<->8 and 2<->9) hold PMI entries; representatives (0, 7, 14) have none.
    cg = CitationGraph(
        fi=np.zeros(m + 1, dtype=np.int32),
        fx=np.zeros(0, dtype=np.int32),
        ri=np.zeros(n_docs + 1, dtype=np.int32),
        rx=np.zeros(0, dtype=np.int32),
        dc_indptr=np.array([0, 7, 14, 21], dtype=np.int32),
        dc_indices=np.arange(m, dtype=np.int32),
        pmi_indptr=np.array([0, 2, 5], dtype=np.int32),
        pmi_indices=np.array([1, 8, 2, 9, 15], dtype=np.int32),
        cpmi_indptr=np.zeros(m + 1, dtype=np.int32),
        cpmi_indices=np.zeros(0, dtype=np.int32),
        pmi_terms=('"\n\t "', "quantum_relay"),
        prop_nouns=frozenset(),
        doc_titles=("Doc Zero", "Doc One", "Doc Two"),
    )
    p2c = sp.csr_array(
        ([1.0, 1.0, 1.0, 1.0], ([1, 8, 2, 9], [0, 0, 1, 1])),
        shape=(m, 2),
        dtype=np.float32,
    )
    c2p_t = sp.csr_array(
        ([1.0, 1.0, 1.0, 1.0], ([0, 0, 1, 1], [1, 8, 2, 9])),
        shape=(2, m),
        dtype=np.float32,
    )
    ops = DiffusionOperators(
        d_own=None,
        m_fwd_t=None,
        r_rev=None,
        d_id_t=None,
        p2c=p2c,
        c2p_t=c2p_t,
        self_pmi=None,
        pmi_scale=np.ones(m, dtype=np.float32),
        inv_m=np.ones(m, dtype=np.float32),
    )
    idx = replace(
        empty_retrieval_index(),
        chunk_ids=np.arange(100, 100 + m, dtype=np.int64),
        path_idx=np.repeat(np.arange(n_docs, dtype=np.uint32), chunks_per_doc),
        distinct_paths=("doc0.md", "doc1.md", "doc2.md"),
        dim=dim,
        d_eff=16.0,
        rotator=rot,
        citation_graph=cg,
        diffusion_ops=ops,
    )
    comb_field = np.array(
        [
            *[1.0 - 0.05 * c for c in range(chunks_per_doc)],
            *[0.70 - 0.01 * c for c in range(chunks_per_doc)],
            *[0.55 - 0.01 * c for c in range(chunks_per_doc)],
        ],
        dtype=np.float32,
    )
    # Lexical anchors and hyperedge live strictly on secondary chunks (1, 8, 15), absent from reps (0, 7, 14).
    lex_feats = (
        (np.array([8], dtype=np.int32), 4.0),
        (np.array([15], dtype=np.int32), 3.5),
    )
    hyper_edges = (("bridge_entity", np.array([1, 8], dtype=np.int32), 5.0, 0.9),)

    all_pos = list(range(m))
    ctx = retrieval_forest._build_forest_context(
        idx,
        all_pos,
        q_hat,
        vec_cache,
        lex_feats,
        n_eff=m,
        sup_field_norm=None,
        comb_rank_field=comb_field,
        include_wiki=True,
        nonwiki_mask=np.ones(m, dtype=bool),
    )
    w_cite, w_pmi, pmi_eid = retrieval_forest.extract_steered_pool_transitions(ops, all_pos, ctx.doc_arr)
    assert float(w_cite.max()) == 0.0 and float(w_pmi.max()) > 0.0
    ak, ak_cite = retrieval_forest._extract_kron_dual(
        idx, all_pos, w_cite, w_pmi, ctx.doc_arr, np.zeros(n_docs, np.int32)
    )
    hp_e, a_hp = retrieval_forest._extract_hyper_pool_edges(hyper_edges, ctx)
    uniq_docs, inv_d = np.unique(ctx.doc_arr, return_inverse=True)
    nd_p = int(uniq_docs.size)
    assert nd_p == 3
    ctx_eff, doc_to_pool_locs, tree_idx, tree_arr, *_ = retrieval_forest._build_f5_superspace(
        idx, ctx, q_hat, ak, ak_cite, hp_e, a_hp, None, True, inv_d, nd_p
    )
    assert len(tree_idx) == 16 and len(doc_to_pool_locs) == 3
    # Secondary chunk anchors [8] and [15] must project onto doc representatives 7 and 14.
    assert any(7 in hits for hits, _, _, _ in ctx_eff.active_anc)
    assert any(14 in hits for hits, _, _, _ in ctx_eff.active_anc)
    doc_to_rep = {0: 0, 1: 7, 2: 14}
    projected_hp = retrieval_forest._project_hyper_edges(ctx_eff, hp_e, nd_p, doc_to_rep)
    assert projected_hp == [("bridge_entity", [0, 7], 5.0, 0.9)]

    # Direct verification of _dedup_consensus_by_doc keeping rt + best (vf, mw, -n) per other doc.
    # tree_idx doc_arr mapping for [0, 1, 2, 3, 9, 10, 11, 15] is [0, 1, 2, 0, 1, 1, 1, 2].
    vf_case = np.zeros(len(tree_idx), dtype=np.float64)
    mw_case = np.zeros(len(tree_idx), dtype=np.float64)
    vf_case[[0, 3]] = [1.0, 0.99]
    mw_case[[0, 3]] = [0.90, 0.99]
    vf_case[[1, 9, 10, 11]] = [0.70, 0.80, 0.80, 0.80]
    mw_case[[1, 9, 10, 11]] = [0.50, 0.20, 0.60, 0.60]
    vf_case[[2, 15]] = [0.75, 0.75]
    mw_case[[2, 15]] = [0.40, 0.65]
    deduped = retrieval_forest._dedup_consensus_by_doc(
        [0, 1, 2, 3, 9, 10, 11, 15], 0, ctx.doc_arr, tree_arr, vf_case, mw_case
    )
    assert deduped == [0, 10, 15]

    forest = retrieval_forest.fit_explanatory_forest(
        idx,
        all_pos,
        q_hat,
        vec_cache,
        lex_feats,
        ops,
        n_eff=m,
        comb_rank_field=comb_field,
        hyper_edges=hyper_edges,
        top_k=None,
        include_wiki=True,
    )
    assert forest.selected_pos[0] == 0
    assert 7 in forest.selected_pos
    assert len({idx.rel_path_at(p) for p in forest.selected_pos}) == len(forest.selected_pos)
    assert ("pmi", 100, 107, "quantum_relay") in forest.forest_links
    # Direct fallback check when w_cite == 0 and rarest candidate label fails sanitization.
    pmi_payload = retrieval_forest._hrss_doc_edge_payload(
        idx, all_pos, ctx.doc_arr, doc_to_pool_locs, 0, 7, w_cite, w_pmi, pmi_eid
    )
    assert pmi_payload == ("pmi", 100, 107, "quantum_relay")


def test_stage5_explicit_top_k_backfills_distinct_docs_while_none_stays_adaptive() -> None:
    dim = 16
    n_docs = 12
    vecs = np.eye(n_docs, dim, dtype=np.float32)
    rot = retrieval_geometry.build_rotator(dim)
    # Query aligns strictly with docs 0 and 1 so consensus saturates at 2 < K=6 while tail holds 10 distinct docs.
    q_hat = (vecs[0] + 0.9 * vecs[1]).astype(np.float32)
    q_hat /= np.linalg.norm(q_hat)
    vec_cache = {i: vecs[i] for i in range(n_docs)}

    idx = replace(
        empty_retrieval_index(),
        chunk_ids=np.arange(1000, 1000 + n_docs, dtype=np.int64),
        path_idx=np.arange(n_docs, dtype=np.uint32),
        start_line=np.ones(n_docs, dtype=np.int32),
        end_line=np.full(n_docs, 2, dtype=np.int32),
        char_start=np.zeros(n_docs, dtype=np.int32),
        char_end=np.full(n_docs, 20, dtype=np.int32),
        ast_island_start=np.ones(n_docs, dtype=np.int32),
        ast_island_end=np.full(n_docs, 2, dtype=np.int32),
        distinct_paths=tuple(f"doc_{i:02d}.md" for i in range(n_docs)),
        dim=dim,
        d_eff=float(dim),
        rotator=rot,
    )
    sup = np.linspace(0.95, 0.25, n_docs, dtype=np.float32)
    e_sup = (0.5 * float(dim) * np.square(np.maximum(0.0, vecs @ q_hat))).astype(np.float32)
    comb = (e_sup / max(float(e_sup.max()), 1e-8) + sup).astype(np.float32)
    elig = np.ones(n_docs, dtype=bool)
    ops = _empty_ops(n_docs)
    all_pos = list(range(n_docs))

    forest_none = retrieval_forest.fit_explanatory_forest(
        idx,
        all_pos,
        q_hat,
        vec_cache,
        (),
        ops,
        n_eff=n_docs,
        sup_field_norm=sup,
        comb_rank_field=comb,
        top_k=None,
        include_wiki=True,
    )
    assert forest_none.saturated is True
    assert 2 <= len(forest_none.selected_pos) < 6
    assert len(forest_none.tail_pos) == n_docs - len(forest_none.selected_pos)

    sr_none = retrieval_ranking.assemble_search_result(
        idx,
        elig,
        n_docs,
        e_sup,
        sup,
        comb,
        vecs @ q_hat,
        None,
        (),
        (),
        forest_none,
        top_k=None,
        pool_k=n_docs,
        include_wiki=True,
    )
    assert sr_none.explanatory_k == len(forest_none.selected_pos)
    none_top_cids = [cid for cid, _ in sr_none.ranked[: sr_none.explanatory_k]]
    none_next_cids = [cid for cid, _ in sr_none.next_candidates]
    assert len(none_next_cids) == 3
    assert set(none_top_cids).isdisjoint(none_next_cids)

    forest_k6 = retrieval_forest.fit_explanatory_forest(
        idx,
        all_pos,
        q_hat,
        vec_cache,
        (),
        ops,
        n_eff=n_docs,
        sup_field_norm=sup,
        comb_rank_field=comb,
        top_k=6,
        include_wiki=True,
    )
    sr_k6 = retrieval_ranking.assemble_search_result(
        idx,
        elig,
        n_docs,
        e_sup,
        sup,
        comb,
        vecs @ q_hat,
        None,
        (),
        (),
        forest_k6,
        top_k=6,
        pool_k=n_docs,
        include_wiki=True,
    )
    assert sr_k6.explanatory_k == 6
    k6_top_cids = [cid for cid, _ in sr_k6.ranked[: sr_k6.explanatory_k]]
    k6_next_cids = [cid for cid, _ in sr_k6.next_candidates]
    assert k6_top_cids[: len(none_top_cids)] == none_top_cids
    assert len({idx.rel_path_at(p) for cid in k6_top_cids if (p := idx.pos_of(cid)) is not None}) == 6
    assert len(k6_next_cids) == 3
    assert set(k6_top_cids).isdisjoint(k6_next_cids)

    forest_k1 = retrieval_forest.fit_explanatory_forest(
        idx,
        all_pos,
        q_hat,
        vec_cache,
        (),
        ops,
        n_eff=n_docs,
        sup_field_norm=sup,
        comb_rank_field=comb,
        top_k=1,
        include_wiki=True,
    )
    sr_k1 = retrieval_ranking.assemble_search_result(
        idx,
        elig,
        n_docs,
        e_sup,
        sup,
        comb,
        vecs @ q_hat,
        None,
        (),
        (),
        forest_k1,
        top_k=1,
        pool_k=n_docs,
        include_wiki=True,
    )
    assert sr_k1.explanatory_k == 1
    k1_top_cids = [cid for cid, _ in sr_k1.ranked[:1]]
    k1_next_cids = [cid for cid, _ in sr_k1.next_candidates]
    assert k1_top_cids == [none_top_cids[0]]
    assert len(k1_next_cids) == 3
    assert set(k1_top_cids).isdisjoint(k1_next_cids)


def test_stage5_remaining_consensus_stays_ahead_of_tail_when_capped() -> None:
    dim = 16
    n_docs = 10
    vecs = np.eye(n_docs, dim, dtype=np.float32)
    rot = retrieval_geometry.build_rotator(dim)
    # Align strongly with 3 orthogonal docs (0, 1, 2) so adaptive consensus includes >= 3 nodes.
    q_hat = (vecs[0] + 0.9 * vecs[1] + 0.85 * vecs[2]).astype(np.float32)
    q_hat /= np.linalg.norm(q_hat)
    vec_cache = {i: vecs[i] for i in range(n_docs)}

    idx = replace(
        empty_retrieval_index(),
        chunk_ids=np.arange(2000, 2000 + n_docs, dtype=np.int64),
        path_idx=np.arange(n_docs, dtype=np.uint32),
        start_line=np.ones(n_docs, dtype=np.int32),
        end_line=np.full(n_docs, 2, dtype=np.int32),
        char_start=np.zeros(n_docs, dtype=np.int32),
        char_end=np.full(n_docs, 20, dtype=np.int32),
        ast_island_start=np.ones(n_docs, dtype=np.int32),
        ast_island_end=np.full(n_docs, 2, dtype=np.int32),
        distinct_paths=tuple(f"doc_{i:02d}.md" for i in range(n_docs)),
        dim=dim,
        d_eff=float(dim),
        rotator=rot,
    )
    sup = np.array([0.95, 0.70, 0.30, 0.88, 0.45, 0.40, 0.35, 0.25, 0.20, 0.15], dtype=np.float32)
    e_sup = (0.5 * float(dim) * np.square(np.maximum(0.0, vecs @ q_hat))).astype(np.float32)
    comb = (e_sup / max(float(e_sup.max()), 1e-8) + sup).astype(np.float32)
    elig = np.ones(n_docs, dtype=bool)
    ops = _empty_ops(n_docs)
    all_pos = list(range(n_docs))

    forest_none = retrieval_forest.fit_explanatory_forest(
        idx,
        all_pos,
        q_hat,
        vec_cache,
        (),
        ops,
        n_eff=n_docs,
        sup_field_norm=sup,
        comb_rank_field=comb,
        top_k=None,
        include_wiki=True,
    )
    assert len(forest_none.selected_pos) >= 3

    forest_k1 = retrieval_forest.fit_explanatory_forest(
        idx,
        all_pos,
        q_hat,
        vec_cache,
        (),
        ops,
        n_eff=n_docs,
        sup_field_norm=sup,
        comb_rank_field=comb,
        top_k=1,
        include_wiki=True,
    )
    assert len(forest_k1.selected_pos) == 1
    assert forest_k1.selected_pos[0] == forest_none.selected_pos[0]
    assert (*forest_k1.selected_pos, *forest_k1.tail_pos)[: len(forest_none.selected_pos)] == forest_none.selected_pos

    sr_k1 = retrieval_ranking.assemble_search_result(
        idx,
        elig,
        n_docs,
        e_sup,
        sup,
        comb,
        vecs @ q_hat,
        None,
        (),
        (),
        forest_k1,
        top_k=1,
        pool_k=None,
        include_wiki=True,
    )
    assert sr_k1.explanatory_k == 1
    rem_cons_cids = [int(idx.chunk_ids[p]) for p in forest_none.selected_pos[1 : min(4, len(forest_none.selected_pos))]]
    assert len(sr_k1.next_candidates) == 3
    assert [cid for cid, _ in sr_k1.next_candidates[: len(rem_cons_cids)]] == rem_cons_cids
    full_cons_cids = [int(idx.chunk_ids[p]) for p in forest_none.selected_pos]
    assert len(sr_k1.ranked) == 1
    assert [cid for cid, _ in sr_k1.ranked] + [cid for cid, _ in sr_k1.next_candidates][
        : len(full_cons_cids) - 1
    ] == full_cons_cids[:4]
    sr_k1_pool = retrieval_ranking.assemble_search_result(
        idx,
        elig,
        n_docs,
        e_sup,
        sup,
        comb,
        vecs @ q_hat,
        None,
        (),
        (),
        forest_k1,
        top_k=1,
        pool_k=10,
        include_wiki=True,
    )
    assert [cid for cid, _ in sr_k1_pool.ranked][: len(full_cons_cids)] == full_cons_cids


def test_stage5_top_k17_skips_duplicate_island_tail_chunks_with_pool_k_none(tmp_path: Path) -> None:
    import functools

    from tests.wire_replay import topic_embed

    topics = (("orbital", "booster", "valve"), *[(f"bg{k}",) for k in range(20)])
    cfg = make_test_config(tmp_path / "same_island_k17", chunk_size=120, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)

    for i in range(2):
        (cfg.corpus_root / f"anchor_{i}.md").write_text(
            f"# Anchor {i}\nOrbital booster valve pressure calibration {i}.\n",
            encoding="utf-8",
        )
    # 8 multi-chunk tail docs sharing a single AST island per file (3 chunks each -> 24 chunks across 8 islands).
    for k in range(8):
        (cfg.corpus_root / f"multi_{k:02d}.md").write_text(
            f"# Multi Tail {k:02d}\n"
            f"bg{k} orbital booster telemetry paragraph alpha record number {k:02d} calibration.\n\n"
            f"bg{k} orbital booster telemetry paragraph beta record number {k:02d} verification.\n\n"
            f"bg{k} orbital booster telemetry paragraph gamma record number {k:02d} archive.\n",
            encoding="utf-8",
        )
    # 12 single-chunk tail docs (12 additional distinct islands -> 22 distinct islands total).
    for k in range(8, 20):
        (cfg.corpus_root / f"single_{k:02d}.md").write_text(
            f"# Single Tail {k:02d}\nbg{k} telemetry log entry {k:02d}.\n",
            encoding="utf-8",
        )
    emb = functools.partial(topic_embed, dim=32, topics=topics, weight=4.0, noise_scale=0.002)
    _index_corpus(cfg, embed_fn=emb)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        multi_island_counts = ro.execute(
            "SELECT COUNT(*) FROM ("
            "  SELECT rel_path, ast_island_start, ast_island_end FROM chunks "
            "  GROUP BY rel_path, ast_island_start, ast_island_end HAVING COUNT(*) >= 2"
            ")"
        ).fetchone()[0]
        assert multi_island_counts >= 8

        q_vec = emb(["orbital booster valve"])[0]
        res = search_index(
            idx,
            q_vec,
            query_text="orbital booster valve",
            conn=ro,
            corpus_root=cfg.corpus_root,
            top_k=17,
            pool_k=None,
        )
        assert res.explanatory_k == 17
        assert len(res.ranked) == 17
        assert len(res.next_candidates) == 3
        top_cids = [cid for cid, _ in res.ranked]
        next_cids = [cid for cid, _ in res.next_candidates]
        assert len(top_cids) == 17
        assert set(top_cids).isdisjoint(next_cids)
        top_islands = {
            (int(idx.path_idx[p]), int(idx.ast_island_start[p]), int(idx.ast_island_end[p]))
            for cid in top_cids
            if (p := idx.pos_of(cid)) is not None
        }
        next_islands = {
            (int(idx.path_idx[p]), int(idx.ast_island_start[p]), int(idx.ast_island_end[p]))
            for cid in next_cids
            if (p := idx.pos_of(cid)) is not None
        }
        assert len(top_islands) == 17
        assert top_islands.isdisjoint(next_islands)
