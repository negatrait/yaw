"""Unmocked tests for the HRSS-BF Sub+Superspace Random Forest & Smallest Explanatory Graph."""

from __future__ import annotations

import contextlib
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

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
from yaw.retrieval.types import DiffusionOperators, empty_retrieval_index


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
