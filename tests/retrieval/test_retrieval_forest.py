"""Unmocked tests for the Sub+Superspace Random Forest & Conical NNLS Smallest Explanatory Graph."""

from __future__ import annotations

import contextlib
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import yaw.retrieval.diffusion as retrieval_diffusion
import yaw.retrieval.forest as retrieval_forest
import yaw.retrieval.operators as retrieval_operators
import yaw.retrieval.rabitq as retrieval_rabitq
import yaw.retrieval.ranking as retrieval_ranking
import yaw.retrieval.rescore as retrieval_rescore
from tests.retrieval.retrieval_helpers import _EMBED_64, _index_corpus
from tests.wire_replay import make_test_config
from yaw.core import YawRuntimeError
from yaw.retrieval import (
    SearchResult,
    build_retrieval_index,
    open_readonly_db,
    prepare_query_vector,
    prepare_search_rescore,
    search_index,
)
from yaw.retrieval.types import empty_retrieval_index


def test_steered_pool_transition_parity_against_apply_citation_step(tmp_path: Path) -> None:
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
        cos_all = retrieval_diffusion.compute_all_query_cosines(idx, q_hat)
        steered = retrieval_diffusion.apply_tangent_steer_ops(idx.diffusion_ops, cos_all, idx.d_eff, idx.size, 1.5)
        slice_pos = list(range(idx.size))
        w_cite, w_pmi, _ = retrieval_forest.extract_steered_pool_transitions(idx, steered, slice_pos)
        s_arr = np.asarray(slice_pos, dtype=np.intp)
        x = np.zeros(idx.size, dtype=np.float32)
        for i, u in enumerate(slice_pos):
            x.fill(0.0)
            x[u] = 1.0
            y = retrieval_diffusion.apply_citation_step(steered, x, None, idx.size)
            assert np.allclose(w_cite[i] + w_pmi[i], y[s_arr], atol=1e-5)

        assert idx.citation_graph is not None
        elig = np.ones(idx.size, dtype=bool)
        elig[-1] = False
        sub_ops = retrieval_operators.build_diffusion_operators(
            idx.citation_graph,
            idx.path_idx,
            codes=idx.codes,
            dim=idx.dim,
            d_eff=idx.d_eff,
            eligible=elig,
            base_ops=idx.diffusion_ops,
        )
        sub_steered = retrieval_diffusion.apply_tangent_steer_ops(sub_ops, cos_all, idx.d_eff, idx.size, 1.5)
        sub_slice = [int(p) for p in np.flatnonzero(elig)]
        wc_e, wp_e, _ = retrieval_forest.extract_steered_pool_transitions(idx, sub_steered, sub_slice)
        el_f = elig.astype(np.float32)
        sub_arr = np.asarray(sub_slice, dtype=np.intp)
        for i, u in enumerate(sub_slice):
            x.fill(0.0)
            x[u] = 1.0
            y_e = retrieval_diffusion.apply_citation_step(sub_steered, x, el_f, idx.size)
            assert np.allclose(wc_e[i] + wp_e[i], y_e[sub_arr], atol=1e-5)


def test_forest_suppresses_near_duplicates_and_promotes_uncovered_lexical_anchors() -> None:
    dim = 64
    rot = retrieval_rabitq.build_rotator(dim)
    e0 = np.zeros(dim, dtype=np.float32)
    e0[0] = 1.0
    e1 = np.zeros(dim, dtype=np.float32)
    e1[1] = 1.0
    e2 = np.zeros(dim, dtype=np.float32)
    e2[2] = 1.0
    # pos 0 (anchor), pos 1 (exact duplicate of 0), pos 2 (orthogonal orthogonal-bridge), pos 3 (lex anchor)
    v_mat = np.stack([e0, e0, e1, e2], axis=0)
    codes, _ = retrieval_rabitq.pack_rabitq_soa(v_mat, rot)
    idx = replace(
        empty_retrieval_index(),
        chunk_ids=np.array([10, 20, 30, 40], dtype=np.int64),
        path_idx=np.array([0, 1, 2, 3], dtype=np.uint32),
        distinct_paths=("a.md", "b.md", "c.md", "d.md"),
        dim=dim,
        d_eff=16.0,
        codes=codes,
        ip_norm=np.ones(4, dtype=np.float32),
        rotator=rot,
    )
    q_hat = (0.6 * e0 + 0.6 * e1 + 0.52 * e2).astype(np.float32)
    q_hat /= np.linalg.norm(q_hat)
    post = np.array([0.55, 0.05, 0.25, 0.15], dtype=np.float32)
    lex_b = np.array([[True, False], [False, False], [False, False], [False, True]], dtype=np.bool_)
    lex_w = np.array([2.0, 4.0], dtype=np.float64)
    w_zero = np.zeros((4, 4), dtype=np.float64)
    eid_none = np.full((4, 4), -1, dtype=np.int32)

    forest = retrieval_forest.fit_explanatory_forest(
        idx,
        q_hat,
        [0, 1, 2, 3],
        post,
        v_mat,
        w_zero,
        w_zero,
        eid_none,
        (lex_b, lex_w),
        top_k=None,
        include_wiki=True,
    )
    assert forest.selected_pos[0] == 0
    assert 1 not in forest.selected_pos
    assert 2 in forest.selected_pos and 3 in forest.selected_pos
    assert forest.saturated is True
    assert forest.explanatory_k == len(forest.selected_pos)

    forest_repeat = retrieval_forest.fit_explanatory_forest(
        idx,
        q_hat,
        [0, 1, 2, 3],
        post,
        v_mat,
        w_zero,
        w_zero,
        eid_none,
        (lex_b, lex_w),
        top_k=None,
        include_wiki=True,
    )
    assert forest_repeat == forest


def test_search_index_arbitrary_n_default_vs_explicit_cap_and_multihop_links(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path / "multihop_forest", chunk_size=600, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    # 3-hop citation chain A -> B -> C + unrelated distractors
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
        )
        assert res_none.explanatory_k >= 2
        assert any(kind == "cite" for kind, _, _, _ in res_none.links)

        # Explicit top_k=1 strictly caps the explanatory graph nodes.
        res_k1 = search_index(
            idx,
            q_vec,
            query_text="Orbital Launchpad Cryogenic Manifold Helium Turbine 420-hertz",
            conn=ro,
            top_k=1,
        )
        assert res_k1.explanatory_k == 1
        assert res_k1.ranked[0][0] == res_none.ranked[0][0]

        # SQLite-free plan mode also preserves arbitrary-n default cleanly.
        res_fast_none = prepare_search_rescore(
            idx,
            q_vec,
            query_text="Orbital Launchpad Cryogenic Manifold Helium Turbine 420-hertz",
            conn=ro,
            corpus_root=None,
        )
        assert isinstance(res_fast_none, SearchResult)
        assert res_fast_none.explanatory_k == res_none.explanatory_k


def test_forest_degeneracies_small_dims_and_fail_fast_validation() -> None:
    for dim in (2, 4):
        rot = retrieval_rabitq.build_rotator(dim)
        rng = np.random.default_rng(dim)
        vecs = rng.standard_normal((3, dim)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        codes, _ = retrieval_rabitq.pack_rabitq_soa(vecs, rot)
        idx = replace(
            empty_retrieval_index(),
            chunk_ids=np.array([1, 2, 3], dtype=np.int64),
            path_idx=np.array([0, 1, 2], dtype=np.uint32),
            distinct_paths=("a.md", "b.md", "c.md"),
            dim=dim,
            d_eff=float(dim),
            codes=codes,
            ip_norm=np.ones(3, dtype=np.float32),
            rotator=rot,
        )
        q_hat = vecs[0]
        post = np.array([0.6, 0.3, 0.1], dtype=np.float32)
        w0 = np.zeros((3, 3), dtype=np.float64)
        e0 = np.full((3, 3), -1, dtype=np.int32)
        out = retrieval_forest.fit_explanatory_forest(idx, q_hat, [0, 1, 2], post, vecs, w0, w0, e0, None)
        assert out.explanatory_k >= 1 and out.selected_pos[0] == 0
        assert all(math.isfinite(w) for w in out.weights)

        out_empty = retrieval_forest.fit_explanatory_forest(
            idx,
            q_hat,
            [],
            post,
            np.zeros((0, dim), dtype=np.float32),
            np.zeros((0, 0)),
            np.zeros((0, 0)),
            np.zeros((0, 0), dtype=np.int32),
        )
        assert out_empty.selected_pos == () and out_empty.explanatory_k == 0 and out_empty.saturated is True

        out_single = retrieval_forest.fit_explanatory_forest(
            idx, q_hat, [1], post, vecs[1:2], np.zeros((1, 1)), np.zeros((1, 1)), np.full((1, 1), -1, dtype=np.int32)
        )
        assert out_single.selected_pos == (1,) and out_single.explanatory_k == 1 and out_single.saturated is True

    bad_q = np.full(dim, np.nan, dtype=np.float32)
    with pytest.raises(YawRuntimeError) as exc_q:
        retrieval_forest.fit_explanatory_forest(
            idx, bad_q, [0, 1], post, vecs[:2], np.zeros((2, 2)), np.zeros((2, 2)), np.full((2, 2), -1, dtype=np.int32)
        )
    assert exc_q.value.code == "CONSISTENCY_ERROR"

    assert not hasattr(retrieval_diffusion, "rerank_boolean_lattice")
    assert not hasattr(retrieval_diffusion, "compute_lattice_bern_kl_nats")
    assert not hasattr(retrieval_rescore, "resolve_lazy_keff_embeddings")


def test_forest_ranking_guards_truncation_all_wiki_pool_and_empty_pruned_pool() -> None:
    dim = 16
    n_docs = 8
    vecs = np.eye(n_docs, dim, dtype=np.float32)
    rot = retrieval_rabitq.build_rotator(dim)
    codes, ip_norm = retrieval_rabitq.pack_rabitq_soa(vecs, rot)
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
        codes=codes,
        ip_norm=ip_norm,
        rotator=rot,
    )
    post_all = np.array([0.135, 0.133, 0.131, 0.129, 0.127, 0.125, 0.115, 0.105], dtype=np.float32)
    elig_all = np.ones(n_docs, dtype=bool)
    sr_wide = retrieval_ranking.build_search_result(
        idx_all,
        post_all,
        vecs @ q_hat,
        elig_all,
        list(range(n_docs)),
        m_pool=n_docs,
        top_k=None,
        rerank_k=2,
        n_eff=n_docs,
        log_bf=4.0,
        q_hat=q_hat,
        vec_cache=vec_cache,
    )
    assert sr_wide.explanatory_k > 2
    assert len(sr_wide.ranked) >= sr_wide.explanatory_k
    if sr_wide.explanatory_k < n_docs:
        assert len(sr_wide.next_candidates) >= 1

    # All-wiki prefix pool under include_wiki=False backfills primary docs instead of yielding explanatory_k=0
    idx_wiki = replace(
        idx_all,
        distinct_paths=("wiki:a.md", "wiki:b.md", *[f"p_{i}.md" for i in range(n_docs - 2)]),
    )
    elig_primary = np.array([False, False, *[True] * (n_docs - 2)], dtype=bool)
    sr_primary = retrieval_ranking.build_search_result(
        idx_wiki,
        post_all,
        vecs @ q_hat,
        elig_primary,
        list(range(n_docs)),
        m_pool=2,
        top_k=4,
        rerank_k=4,
        n_eff=n_docs - 2,
        log_bf=4.0,
        q_hat=q_hat,
        include_wiki=False,
        vec_cache=vec_cache,
    )
    assert sr_primary.explanatory_k > 0 and sr_primary.coverage > 0.0
    assert all(
        (pos := idx_wiki.pos_of(cid)) is not None and not idx_wiki.rel_path_at(pos).startswith("wiki:")
        for cid, _ in sr_primary.ranked
    )

    # Empty pruned pool (m_pool=0 under strict=False) exits cleanly without raising
    assert retrieval_ranking.select_ranked_positions(idx_all, post_all, [2, 3], 0, 4, q_hat=q_hat, vec_cache={}) == (
        (),
        0,
        None,
    )
