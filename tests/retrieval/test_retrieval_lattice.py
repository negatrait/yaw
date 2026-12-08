"""Unmocked invariant tests for Champion B Beta-LUT, F1a FTS5 spans, H0a64, D1, H_hyper, and E1e lattice."""

from __future__ import annotations

import contextlib
import functools
import math
import sqlite3
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy import special

import yaw.retrieval.fts_query as retrieval_fts_query
import yaw.retrieval.geometry as retrieval_geometry
import yaw.retrieval.lexical as retrieval_lexical
import yaw.retrieval.ranking as retrieval_ranking
import yaw.retrieval.search as retrieval_search
from tests.retrieval.retrieval_helpers import _EMBED_64, _index_corpus
from tests.wire_replay import make_test_config, topic_embed
from yaw.retrieval import (
    build_retrieval_index,
    open_readonly_db,
    prepare_query_vector,
    prepare_stage1_lex,
    search_index,
)
from yaw.retrieval.types import TANGENT_RHO_CLIP
from yaw.wiki import WikiCardSource, write_wiki_card


def test_beta_lut_precision_and_precomputed_index_luts(tmp_path: Path) -> None:
    for d_eff in (2.5, 8.0, 32.0, 128.0):
        lut, lut_diff, scale = retrieval_geometry.build_beta_nats_lut(d_eff)
        cos_grid = np.linspace(0.0, 0.9995, 257, dtype=np.float64)
        got = retrieval_geometry.eval_pos_beta_nats_lut(cos_grid, d_eff, lut, lut_diff, scale)
        exact = retrieval_geometry.parametric_null_nats_vec(cos_grid, d_eff)
        assert float(np.max(np.abs(got - exact))) < 1e-4

        # Check direct betainc agreement on interior positive cosines
        interior = (cos_grid > 0.05) & (cos_grid < 0.95)
        a = max(0.5, 0.5 * (d_eff - 1.0))
        ref_betainc = -np.log(special.betainc(a, 0.5, 1.0 - cos_grid[interior] ** 2))
        assert float(np.max(np.abs(got[interior] - ref_betainc))) < 1e-4

        # Signed tangent evaluation preserves odd symmetry and sign of rho
        rho_grid = np.linspace(-TANGENT_RHO_CLIP, TANGENT_RHO_CLIP, 101, dtype=np.float64)
        signed = retrieval_geometry.eval_signed_beta_nats_lut(rho_grid, lut, lut_diff, scale, 0.5)
        assert np.allclose(signed, -signed[::-1], atol=1e-12)
        assert np.all(signed[rho_grid > 0.0] > 0.0)
        assert np.all(signed[rho_grid < 0.0] < 0.0)

    # build_retrieval_index attaches precomputed sem_beta_lut & edge_beta_lut, while resolve_beta_luts handles None
    cfg = make_test_config(tmp_path / "luts", chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    for k in range(5):
        (cfg.corpus_root / f"d_{k}.md").write_text(f"# Doc {k}\nAlpha calibration sample {k}.\n", encoding="utf-8")
    _index_corpus(cfg)
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        assert idx.sem_beta_lut is not None and idx.edge_beta_lut is not None
        sem_a, edge_a = retrieval_geometry.resolve_beta_luts(idx)
        assert sem_a is idx.sem_beta_lut and edge_a is idx.edge_beta_lut
        sem_b, edge_b = retrieval_geometry.resolve_beta_luts(replace(idx, sem_beta_lut=None, edge_beta_lut=None))
        assert np.allclose(sem_b[0], sem_a[0], atol=1e-12)
        assert np.allclose(edge_b[0], edge_a[0], atol=1e-12)


def test_f1a_fts5_phrase_and_near8_conditional_excess_idf(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path / "f1a_spans", chunk_size=400, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)

    # Make "quantum" and "valve" individually common across 16 chunks, while only 2 chunks place them adjacent
    # and 2 other chunks place them within NEAR/8; 1 chunk places them > 20 tokens apart (must NOT match NEAR/8).
    for i in range(6):
        (cfg.corpus_root / f"q_only_{i}.md").write_text(f"# Q {i}\nquantum baseline telemetry {i}.\n", encoding="utf-8")
        (cfg.corpus_root / f"v_only_{i}.md").write_text(f"# V {i}\nvalve pressure manifold {i}.\n", encoding="utf-8")
    for i in range(2):
        (cfg.corpus_root / f"adj_{i}.md").write_text(
            f"# Adj {i}\nexact quantum valve protocol item {i}.\n", encoding="utf-8"
        )
        (cfg.corpus_root / f"near_{i}.md").write_text(
            f"# Near {i}\nquantum calibration stage feeds into valve line {i}.\n", encoding="utf-8"
        )
    filler_words = " ".join(f"spacer{k}" for k in range(25))
    (cfg.corpus_root / "far_apart.md").write_text(
        f"# Far\nquantum {filler_words} valve distant note.\n", encoding="utf-8"
    )
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        elig = retrieval_fts_query.eligible_mask(idx)
        d_b = max(4, math.ceil(math.sqrt(idx.size)))
        feats = retrieval_lexical.extract_query_span_features(ro, idx, elig, True, idx.size, "quantum valve", d_b)
        assert len(feats) == 2
        assert idx.span_postings_cache
        adj_pos = {p for p in range(idx.size) if idx.rel_path_at(p).startswith("adj_")}
        near_pos = {p for p in range(idx.size) if idx.rel_path_at(p).startswith("near_")}
        far_pos = next(p for p in range(idx.size) if idx.rel_path_at(p) == "far_apart.md")
        pts_sets = [set(pts.tolist()) for pts, _ in feats]
        assert adj_pos in pts_sets
        assert (adj_pos | near_pos) in pts_sets
        assert all(far_pos not in ps for ps in pts_sets)
        assert all(w_ex > 0.0 and 2 <= pts.size <= d_b for pts, w_ex in feats)

        # Verify span_feats enter Stage-I lex_n while base_lex_feats stay free of spans
        st1 = retrieval_search._run_stage1_evidence(
            ro,
            idx,
            _EMBED_64(["quantum valve"])[0],
            "quantum valve",
            elig,
            [],
            idx.size,
            elig,
            True,
            {},
            True,
        )
        base_lex_feats, e_sup_0 = st1[7], st1[9]
        assert all(int(pts.size) > 4 for pts, _ in base_lex_feats)
        p_adj0 = next(iter(adj_pos))
        assert float(e_sup_0[p_adj0]) > float(e_sup_0[far_pos])


def test_h0a64_frontier_sharpening_boosts_coherent_frontier_and_updates_qcos(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path / "h0a64", chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    for k in range(8):
        topic = "orbital booster calibration" if k < 4 else f"basalt survey {k}"
        (cfg.corpus_root / f"d_{k}.md").write_text(f"# Doc {k}\n{topic} note {k}.\n", encoding="utf-8")
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        elig = retrieval_fts_query.eligible_mask(idx)
        q_hat = prepare_query_vector(idx, _EMBED_64(["orbital booster calibration"])[0])
        a0 = np.full(idx.size, 1.0 / float(idx.size), dtype=np.float32)
        a0[0] = 0.40
        a0[1] = 0.25
        a0[2] = 0.20
        a0 /= float(a0.sum())
        sem_n = np.zeros(idx.size, dtype=np.float64)
        lex_n = np.zeros(idx.size, dtype=np.float64)
        q_cos_up = np.zeros(idx.size, dtype=np.float32)
        cache: dict[int, np.ndarray] = {}

        a0_sharp, f0_pos = retrieval_search._sharpen_hop0_frontier(
            ro, idx, a0, q_hat, lex_n, elig, idx.size, 1.5, cache, sem_n, q_cos_up, strict=True
        )
        assert len(f0_pos) == min(64, max(5, math.ceil(math.sqrt(idx.size))), idx.size)
        assert float(a0_sharp[f0_pos].sum()) == pytest.approx(float(a0[f0_pos].sum()), abs=1e-5)
        assert np.any(sem_n[f0_pos] > 0.0)
        assert np.any(q_cos_up[f0_pos] != 0.0)


def test_d1_residual_ray_and_h_hyper_non_evicting_boost(tmp_path: Path) -> None:
    topics = (("primary",), ("ortho_aspect",), ("rarebridge",), ("bg",))
    emb = functools.partial(topic_embed, dim=64, topics=topics, weight=3.0, noise_scale=0.002)
    cfg = make_test_config(tmp_path / "d1_h_hyper", chunk_size=400, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "lead.md").write_text(
        "# Lead\nprimary aspect anchor using RareBridgeToken77 coolant.\n", encoding="utf-8"
    )
    (cfg.corpus_root / "ortho.md").write_text(
        "# Ortho\northo_aspect secondary payload with RareBridgeToken77 trace.\n", encoding="utf-8"
    )
    for k in range(10):
        (cfg.corpus_root / f"bg_{k}.md").write_text(f"# Bg {k}\nbg filler archive entry {k}.\n", encoding="utf-8")
    _index_corpus(cfg, embed_fn=emb)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        p_lead = next(i for i in range(idx.size) if idx.rel_path_at(i) == "lead.md")
        p_ortho = next(i for i in range(idx.size) if idx.rel_path_at(i) == "ortho.md")
        bg_list = [i for i in range(idx.size) if idx.rel_path_at(i).startswith("bg_")]
        elig = retrieval_fts_query.eligible_mask(idx)
        q_hat = prepare_query_vector(idx, emb(["primary ortho_aspect"])[0])

        # D1: place lead at rank 0 and bg docs in initial pool, leaving ortho outside initial m_pool=2
        a0 = np.full(idx.size, 0.01, dtype=np.float32)
        a0[p_lead] = 0.70
        a0 /= float(a0.sum())
        post = np.full(idx.size, 0.01, dtype=np.float32)
        post[p_lead] = 0.25
        post[bg_list[0]] = 0.20
        post[p_ortho] = 0.19
        post /= float(post.sum())
        order_init = [p_lead, *bg_list[:3], p_ortho, *bg_list[3:]]
        lex_feats = [(np.array([p_ortho], dtype=np.int32), 6.0)]
        aug_order, aug_m = retrieval_search._augment_pool_with_step1_residual(
            ro, idx, a0, post, q_hat, elig, idx.size, order_init, 2, 1.5, {}, lex_feats
        )
        assert aug_m >= 3 and p_ortho in aug_order[:aug_m]
        assert aug_order[:2] == [p_lead, bg_list[0]]

        # H_hyper non-evicting boost: appends unseen distinct-doc hit without evicting any prefix slot
        a_hyper = np.zeros(idx.size, dtype=np.float32)
        a_hyper[p_ortho] = 5.0
        hyp_order, hyp_m = retrieval_search._apply_hyper_pool_boost(
            idx, post, order_init, 2, a_hyper, elig, idx.size, 1.5
        )
        assert hyp_m == 3
        assert hyp_order[:2] == [p_lead, bg_list[0]]
        assert hyp_order[2] == p_ortho


def test_e1e_lattice_adaptive_lat_full_cutoff_and_wiki_bridge_relay(tmp_path: Path) -> None:
    topics = (("alpha", "beta"), ("gamma", "delta"), ("topicx",), ("topicy",))
    emb = functools.partial(topic_embed, dim=64, topics=topics, weight=3.0, noise_scale=0.002)
    root = tmp_path / "e1e_wiki"
    cfg = make_test_config(
        root,
        wiki_root=root / ".yaw" / "wiki",
        chunk_size=300,
        chunk_overlap=0,
        min_chunk_size=10,
    )
    assert cfg.corpus_root is not None and cfg.db_path is not None and cfg.wiki_root is not None
    cfg.corpus_root.mkdir(parents=True)
    cfg.wiki_root.mkdir(parents=True)

    (cfg.corpus_root / "target.md").write_text(
        "# Bridge Target\ngamma delta resolution telemetry constant 99.\n", encoding="utf-8"
    )
    (cfg.corpus_root / "aspect_a.md").write_text("# Aspect Alpha\nalpha aspect calibrated value.\n", encoding="utf-8")
    (cfg.corpus_root / "aspect_b.md").write_text("# Aspect Beta\nbeta aspect secondary value.\n", encoding="utf-8")
    for k in range(14):
        (cfg.corpus_root / f"bg_{k:02d}.md").write_text(
            f"# Bg {k:02d}\ntopicx archive filler entry {k:02d}.\n", encoding="utf-8"
        )
    write_wiki_card(
        cfg.wiki_root,
        "bridge-card",
        "Alpha Beta Bridge",
        "Alpha beta summary citing Bridge Target.",
        sources=[WikiCardSource(rel_path="target.md", start_line=1, end_line=2, source_hash="0" * 64)],
    )
    _index_corpus(cfg, embed_fn=emb)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        q_text = "alpha beta"
        q_raw = emb([q_text])[0]

        # 1. include_wiki=False keeps wiki bridge active in Stage-II diffusion to lift target.md while excluding wiki:
        res_nw = search_index(
            idx,
            q_raw,
            query_text=q_text,
            conn=ro,
            top_k=None,
            corpus_root=cfg.corpus_root,
            wiki_root=cfg.wiki_root,
            include_wiki=False,
        )
        nw_paths = [idx.rel_path_at(p) for cid, _ in res_nw.ranked if (p := idx.pos_of(cid)) is not None]
        assert all(not p.startswith("wiki:") for p in nw_paths)
        assert "target.md" in nw_paths[:5]
        assert 1 <= res_nw.explanatory_k <= 20
        assert res_nw.explanatory_k <= idx.size
        assert len(res_nw.next_candidates) <= 3
        res_cids = {cid for cid, _ in res_nw.ranked[: res_nw.explanatory_k]}
        assert res_cids.isdisjoint({cid for cid, _ in res_nw.next_candidates})
        assert all(
            (pos := idx.pos_of(cid)) is not None and not idx.rel_path_at(pos).startswith("wiki:")
            for cid, _ in res_nw.next_candidates
        )

        # 2. lat_full adaptive cutoff stops strictly below 20 when all active pool 1-bit signs + lex are covered
        pool_small = [
            next(i for i in range(idx.size) if idx.rel_path_at(i) == "aspect_a.md"),
            next(i for i in range(idx.size) if idx.rel_path_at(i) == "aspect_b.md"),
        ]
        post_dummy = np.full(idx.size, 0.05, dtype=np.float32)
        post_dummy[pool_small[0]] = 0.5
        post_dummy[pool_small[1]] = 0.4
        lex_mask, lex_weights = retrieval_ranking.build_lex_incidence(
            pool_small,
            [(np.array([pool_small[0]], dtype=np.int32), 2.0), (np.array([pool_small[1]], dtype=np.int32), 2.0)],
        )
        sel_adapt, alpha_rem_sq, cov_frac = retrieval_ranking.rerank_boolean_lattice_with_telemetry(
            ro,
            idx,
            post_dummy,
            pool_small,
            {},
            q_hat=prepare_query_vector(idx, q_raw),
            top_k=20,
            t_path=1.5,
            lex_mask=lex_mask,
            lex_weights=lex_weights,
            adaptive_cutoff=True,
        )
        assert sel_adapt == pool_small
        assert alpha_rem_sq >= 0.0 and cov_frac == pytest.approx(1.0)

        # 3. prepare_stage1_lex == lex_prep=None exact parity (including F1a spans)
        prep = prepare_stage1_lex(
            ro,
            idx,
            "alpha aspect calibrated value",
            include_wiki=False,
            corpus_root=cfg.corpus_root,
            wiki_root=cfg.wiki_root,
        )
        for tk in (None, 5):
            r_no_prep = search_index(
                idx,
                q_raw,
                query_text="alpha aspect calibrated value",
                conn=ro,
                top_k=tk,
                corpus_root=cfg.corpus_root,
                wiki_root=cfg.wiki_root,
                include_wiki=False,
            )
            r_with_prep = search_index(
                idx,
                q_raw,
                query_text="alpha aspect calibrated value",
                conn=ro,
                top_k=tk,
                corpus_root=cfg.corpus_root,
                wiki_root=cfg.wiki_root,
                include_wiki=False,
                lex_prep=prep,
            )
            assert r_with_prep == r_no_prep


def test_include_wiki_false_isolates_log_bf_and_stage3_pool_while_bridging_citations(tmp_path: Path) -> None:
    topics = (("wikionlylead",), ("gamma", "delta"), ("topicx",))
    emb = functools.partial(topic_embed, dim=64, topics=topics, weight=3.0, noise_scale=0.002)
    root = tmp_path / "wiki_iso"
    cfg = make_test_config(
        root,
        wiki_root=root / ".yaw" / "wiki",
        chunk_size=300,
        chunk_overlap=0,
        min_chunk_size=10,
    )
    assert cfg.corpus_root is not None and cfg.db_path is not None and cfg.wiki_root is not None
    cfg.corpus_root.mkdir(parents=True)
    cfg.wiki_root.mkdir(parents=True)

    (cfg.corpus_root / "target.md").write_text(
        "# Bridge Target\ngamma delta resolution telemetry constant 99.\n", encoding="utf-8"
    )
    for k in range(12):
        (cfg.corpus_root / f"bg_{k:02d}.md").write_text(
            f"# Bg {k:02d}\ntopicx archive filler entry {k:02d}.\n", encoding="utf-8"
        )
    write_wiki_card(
        cfg.wiki_root,
        "bridge-card",
        "Wiki Only Lead",
        "wikionlylead summary citing Bridge Target.",
        sources=[WikiCardSource(rel_path="target.md", start_line=1, end_line=2, source_hash="0" * 64)],
    )
    _index_corpus(cfg, embed_fn=emb)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        q_text = "wikionlylead"
        q_raw = emb([q_text])[0]

        # (a1) path_glob="wiki:*" with include_wiki=False yields empty result and -inf log_bf (still validates inputs)
        res_empty_nw = search_index(
            idx,
            q_raw,
            query_text=q_text,
            conn=ro,
            top_k=5,
            path_glob="wiki:*",
            corpus_root=cfg.corpus_root,
            wiki_root=cfg.wiki_root,
            include_wiki=False,
        )
        assert res_empty_nw.ranked == ()
        assert res_empty_nw.n_candidates == 0
        assert res_empty_nw.next_candidates == ()
        assert math.isinf(res_empty_nw.log_bf) and res_empty_nw.log_bf < 0

        # (a2) Wiki card ranks #1 in Stage I/II: log_bf excludes wiki mass, wiki never enters Stage III pool/D1,
        # yet Stage II diffusion still lifts cited primary target.md.
        res_w = search_index(
            idx,
            q_raw,
            query_text=q_text,
            conn=ro,
            top_k=5,
            corpus_root=cfg.corpus_root,
            wiki_root=cfg.wiki_root,
            include_wiki=True,
        )
        res_nw = search_index(
            idx,
            q_raw,
            query_text=q_text,
            conn=ro,
            top_k=5,
            corpus_root=cfg.corpus_root,
            wiki_root=cfg.wiki_root,
            include_wiki=False,
        )
        top_w_pos = idx.pos_of(res_w.ranked[0][0])
        assert top_w_pos is not None and idx.rel_path_at(top_w_pos).startswith("wiki:")
        assert res_nw.log_bf < res_w.log_bf
        nw_paths = [idx.rel_path_at(p) for cid, _ in res_nw.ranked if (p := idx.pos_of(cid)) is not None]
        assert all(not p.startswith("wiki:") for p in nw_paths)
        assert "target.md" in nw_paths[:3]

        # Direct Stage-III pool & D1 check: even when wiki_pos is #1 in post, elig_nw keeps it out of pool & D1
        wiki_pos = next(i for i in range(idx.size) if idx.rel_path_at(i).startswith("wiki:"))
        elig_nw = retrieval_fts_query.eligible_mask(idx) & np.array(
            [not idx.rel_path_at(i).startswith("wiki:") for i in range(idx.size)], dtype=bool
        )
        n_eff_nw = int(np.count_nonzero(elig_nw))
        post_wiki_top1 = np.full(idx.size, 0.01, dtype=np.float32)
        post_wiki_top1[wiki_pos] = 0.99
        all_cos = np.zeros(idx.size, dtype=np.float32)
        order_nw, m_pool_nw = retrieval_ranking.distinct_pool(idx, post_wiki_top1, all_cos, elig_nw, 3, n_eff_nw)
        assert wiki_pos not in order_nw
        aug_order, _ = retrieval_search._augment_pool_with_step1_residual(
            ro,
            idx,
            post_wiki_top1,
            post_wiki_top1,
            prepare_query_vector(idx, q_raw),
            elig_nw,
            n_eff_nw,
            order_nw,
            m_pool_nw,
            1.5,
            {},
            (),
        )
        assert wiki_pos not in aug_order


def test_sharpen_hop0_frontier_nonstrict_partial_cache_no_keyerror(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path / "h0a64_partial", chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    for k in range(8):
        (cfg.corpus_root / f"d_{k}.md").write_text(f"# Doc {k}\norbital booster sample {k}.\n", encoding="utf-8")
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
    elig = retrieval_fts_query.eligible_mask(idx)
    q_hat = prepare_query_vector(idx, _EMBED_64(["orbital booster"])[0])
    a0 = np.array([0.40, 0.25, 0.20, 0.05, 0.04, 0.03, 0.02, 0.01], dtype=np.float32)
    a0 /= float(a0.sum())

    # Delete top frontier row (pos 0) while pre-populating vec_cache with >= m_f unrelated entries
    mut_db = tmp_path / "h0a64_mut.db"
    mut_db.write_bytes(cfg.db_path.read_bytes())
    with contextlib.closing(sqlite3.connect(mut_db)) as rw:
        rw.execute("DELETE FROM chunks WHERE chunk_id = ?", (int(idx.chunk_ids[0]),))
        rw.commit()

    dummy_unit = np.eye(1, idx.dim, dtype=np.float32)[0]
    pre_cache = {100 + k: dummy_unit for k in range(idx.size)}
    sem_n = np.zeros(idx.size, dtype=np.float64)
    q_cos_up = np.zeros(idx.size, dtype=np.float32)
    with contextlib.closing(open_readonly_db(mut_db)) as ro_mut:
        a0_sharp, f0_pos = retrieval_search._sharpen_hop0_frontier(
            ro_mut,
            idx,
            a0,
            q_hat,
            np.zeros(idx.size, dtype=np.float64),
            elig,
            idx.size,
            1.5,
            pre_cache,
            sem_n,
            q_cos_up,
            strict=False,
        )
    assert 0 not in f0_pos and len(f0_pos) >= 2
    assert float(a0_sharp.sum()) == pytest.approx(1.0, abs=1e-5)

    # Also test <= 1 surviving frontier vectors under strict=False
    with contextlib.closing(sqlite3.connect(mut_db)) as rw:
        for pos in range(1, idx.size - 1):
            rw.execute("DELETE FROM chunks WHERE chunk_id = ?", (int(idx.chunk_ids[pos]),))
        rw.commit()
    with contextlib.closing(open_readonly_db(mut_db)) as ro_tiny:
        a0_same, f0_tiny = retrieval_search._sharpen_hop0_frontier(
            ro_tiny,
            idx,
            a0,
            q_hat,
            np.zeros(idx.size, dtype=np.float64),
            elig,
            idx.size,
            1.5,
            {100 + k: dummy_unit for k in range(idx.size)},
            np.zeros(idx.size, dtype=np.float64),
            np.zeros(idx.size, dtype=np.float32),
            strict=False,
        )
    assert len(f0_tiny) <= 1 and np.array_equal(a0_same, a0)


def test_assemble_search_result_zero_post_strictly_decreasing_with_wiki_filter(tmp_path: Path) -> None:
    root = tmp_path / "zero_post_mono"
    cfg = make_test_config(root, wiki_root=root / ".yaw" / "wiki", chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None and cfg.wiki_root is not None
    cfg.corpus_root.mkdir(parents=True)
    cfg.wiki_root.mkdir(parents=True)
    for k in range(8):
        (cfg.corpus_root / f"doc_{k}.md").write_text(f"# Doc {k}\nAlpha calibration sample {k}.\n", encoding="utf-8")
    write_wiki_card(cfg.wiki_root, "card-0", "Card Zero", "Summary card.")
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
    wiki_pos = next(i for i in range(idx.size) if idx.rel_path_at(i).startswith("wiki:"))
    non_wiki = [i for i in range(idx.size) if i != wiki_pos]
    zero_post = np.zeros(idx.size, dtype=np.float32)
    elig_all = np.ones(idx.size, dtype=bool)

    sr = retrieval_ranking.assemble_search_result(
        idx,
        elig_all,
        idx.size,
        zero_post,
        [wiki_pos, *non_wiki],
        [wiki_pos, non_wiki[0]],
        zero_post,
        0.0,
        None,
        (),
        (),
        top_k=4,
        pool_k=None,
        include_wiki=False,
    )
    assert len(sr.ranked) == 4
    assert len(sr.next_candidates) == 3
    all_entries = [*sr.ranked, *sr.next_candidates]
    assert all(
        (p := idx.pos_of(cid)) is not None and not idx.rel_path_at(p).startswith("wiki:") for cid, _ in all_entries
    )
    assert all(all_entries[i][1] > all_entries[i + 1][1] for i in range(len(all_entries) - 1))


def test_f1a_query_span_features_calibrated_for_all_elig_false(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path / "f1a_filtered", chunk_size=400, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)

    # 2 eligible phrase hits + 4 eligible q_only + 4 eligible v_only + 2 eligible filler (n_eff = 12).
    # 10 ineligible docs contain BOTH "quantum" and "valve" separately so global df > n_eff.
    for i in range(2):
        (cfg.corpus_root / f"elig_adj_{i}.md").write_text(f"# Adj {i}\nquantum valve protocol {i}.\n", encoding="utf-8")
    for i in range(4):
        (cfg.corpus_root / f"elig_q_{i}.md").write_text(f"# EQ {i}\nquantum telemetry {i}.\n", encoding="utf-8")
        (cfg.corpus_root / f"elig_v_{i}.md").write_text(f"# EV {i}\nvalve pressure {i}.\n", encoding="utf-8")
    for i in range(2):
        (cfg.corpus_root / f"elig_bg_{i}.md").write_text(f"# EBG {i}\nbaseline archive {i}.\n", encoding="utf-8")
    for i in range(10):
        (cfg.corpus_root / f"masked_q_{i}.md").write_text(f"# MQ {i}\nquantum masked note {i}.\n", encoding="utf-8")
        (cfg.corpus_root / f"masked_v_{i}.md").write_text(f"# MV {i}\nvalve masked note {i}.\n", encoding="utf-8")
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        elig = retrieval_fts_query.eligible_mask(idx, path_glob="elig_*")
        n_eff = int(np.count_nonzero(elig))
        assert n_eff == 12
        d_b = max(4, math.ceil(math.sqrt(n_eff)))
        feats = retrieval_lexical.extract_query_span_features(ro, idx, elig, False, n_eff, "quantum valve", d_b)
        assert len(feats) == 1
        pts, w_ex = feats[0]
        assert int(pts.size) == 2
        expected_w = math.log((n_eff + 1.0) / 2.5) - math.log((n_eff + 1.0) / 6.5)
        assert w_ex == pytest.approx(expected_w, rel=1e-9)

        # Subset where every eligible "quantum" doc is the phrase itself -> zero excess IDF over "quantum"
        elig_tight = retrieval_fts_query.eligible_mask(idx, path_glob="elig_adj_*") | retrieval_fts_query.eligible_mask(
            idx, path_glob="elig_v_*"
        )
        n_tight = int(np.count_nonzero(elig_tight))
        assert n_tight == 6
        feats_tight = retrieval_lexical.extract_query_span_features(
            ro, idx, elig_tight, False, n_tight, "quantum valve", max(4, math.ceil(math.sqrt(n_tight)))
        )
        assert feats_tight == ()
