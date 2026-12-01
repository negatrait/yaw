"""Unmocked tests for Keff sentence rescoring, frontier sharpening, two-space orth DPP, and KF1a."""

from __future__ import annotations

import builtins
import contextlib
import math
import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import yaw.retrieval as retrieval_mod
import yaw.retrieval.diffusion as retrieval_diffusion
import yaw.retrieval.operators as retrieval_operators
import yaw.retrieval.rabitq as retrieval_rabitq
import yaw.retrieval.ranking as retrieval_ranking
import yaw.retrieval.rescore as retrieval_rescore
import yaw.retrieval.search as retrieval_search
from tests.retrieval.retrieval_helpers import (
    _EMBED_64,
    _identical_embed,
    _index_corpus,
)
from tests.wire_replay import make_test_config
from yaw.core import YawRuntimeError
from yaw.retrieval import (
    CitationGraph,
    SearchResult,
    SentenceRescorePlan,
    build_retrieval_index,
    empty_retrieval_index,
    finalize_search_rescore,
    open_readonly_db,
    prepare_search_rescore,
    search_index,
    split_chunk_sentences,
    transform_vectors,
)
from yaw.retrieval.types import CACHE_MAX_ENTRIES


def test_split_chunk_sentences_contract() -> None:
    assert split_chunk_sentences("   \n ") == [" "]
    out = split_chunk_sentences(
        "# Title Header\nShort note. This sentence is long enough to keep! "
        "第二句也是一个超过二十个字符的完整测试句子。短尾。"
    )
    assert all("Title Header" not in s for s in out)
    assert len(out) >= 2 and all(len(s) >= 20 for s in out)

    many = ". ".join(f"Long synthetic sentence number {i:02d} calibration detail" for i in range(40)) + "."
    capped = split_chunk_sentences(many)
    assert len(capped) == 32


def test_keff_rescore_skip_zero_disk_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_single = make_test_config(tmp_path / "single", chunk_size=300, chunk_overlap=0, min_chunk_size=20)
    assert cfg_single.corpus_root is not None and cfg_single.db_path is not None
    cfg_single.corpus_root.mkdir(parents=True)
    (cfg_single.corpus_root / "only.md").write_text("# Only\nOrbital booster valve note.\n", encoding="utf-8")
    _index_corpus(cfg_single)
    with contextlib.closing(open_readonly_db(cfg_single.db_path)) as ro_single:
        idx_single = build_retrieval_index(ro_single)
        q_single = _EMBED_64(["orbital booster"])[0]
        calls_single: list[list[str]] = []
        res_single = search_index(
            idx_single,
            q_single,
            query_text="orbital booster",
            conn=ro_single,
            embed_fn=lambda texts: (calls_single.append(list(texts)), _EMBED_64(texts))[1],
            corpus_root=cfg_single.corpus_root,
        )
        assert len(res_single.ranked) == 1
        assert calls_single == []

    cfg = make_test_config(tmp_path / "multi", chunk_size=1200, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    for k in range(5):
        body = (
            f"# Alpha Doc {k}\n\n"
            f"First filler paragraph discusses standard mechanical assembly line {k} diagnostics.\n\n"
            f"Second filler paragraph covers housing bolt torque tolerances number {k}.\n\n"
            f"Target sentence for alpha lattice manifold protocol verification {k}.\n\n"
            f"Closing maintenance note for alpha unit {k}.\n"
        )
        (cfg.corpus_root / f"alpha_{k}.md").write_text(body, encoding="utf-8")
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        q_vec = _EMBED_64(["alpha lattice manifold protocol"])[0]

        # embed_fn=None must perform ZERO disk reads even when corpus_root is supplied
        io_calls: list[str] = []
        orig_open, orig_rb, orig_rt = builtins.open, Path.read_bytes, Path.read_text
        monkeypatch.setattr(builtins, "open", lambda f, *a, **kw: (io_calls.append(str(f)), orig_open(f, *a, **kw))[1])
        monkeypatch.setattr(Path, "read_bytes", lambda self: (io_calls.append(self.as_posix()), orig_rb(self))[1])
        monkeypatch.setattr(
            Path, "read_text", lambda self, *a, **kw: (io_calls.append(self.as_posix()), orig_rt(self, *a, **kw))[1]
        )
        _ = search_index(
            idx,
            q_vec,
            query_text="alpha lattice manifold",
            conn=ro_conn,
            embed_fn=None,
            corpus_root=cfg.corpus_root,
        )
        assert io_calls == []
        monkeypatch.undo()

        plan = prepare_search_rescore(
            idx,
            q_vec,
            query_text="alpha lattice manifold",
            conn=ro_conn,
            top_k=5,
            pool_k=20,
            corpus_root=cfg.corpus_root,
        )
        assert isinstance(plan, SentenceRescorePlan)
        assert len(plan.sub) >= 2
        assert all(s.startswith("title: ") for s in plan.formatted_sentences)

        sent_batches: list[list[str]] = []
        res = search_index(
            idx,
            q_vec,
            query_text="alpha lattice manifold",
            conn=ro_conn,
            top_k=5,
            pool_k=20,
            embed_fn=lambda texts: (sent_batches.append(list(texts)), _EMBED_64(texts))[1],
            corpus_root=cfg.corpus_root,
        )
        assert len(sent_batches) == 1 and len(res.ranked) == 5

        with pytest.raises(YawRuntimeError) as exc_shape:
            finalize_search_rescore(idx, plan, np.zeros((1, idx.dim), dtype=np.float32))
        assert exc_shape.value.code == "MODEL_ERROR"
        with pytest.raises(YawRuntimeError) as exc_nan:
            bad_nan = np.full((len(plan.formatted_sentences), idx.dim), np.nan, dtype=np.float32)
            finalize_search_rescore(idx, plan, bad_nan)
        assert exc_nan.value.code == "MODEL_ERROR"
        with pytest.raises(YawRuntimeError) as exc_zero:
            finalize_search_rescore(idx, plan, np.zeros((len(plan.formatted_sentences), idx.dim), dtype=np.float32))
        assert exc_zero.value.code == "MODEL_ERROR"

        # Stale/missing source file during Keff hydration must degrade gracefully without crashing
        first_rel = idx.rel_path_at(plan.sub[0])
        (cfg.corpus_root / first_rel).unlink()
        stale_plan = prepare_search_rescore(
            idx,
            q_vec,
            query_text="alpha lattice manifold",
            conn=ro_conn,
            top_k=5,
            pool_k=20,
            corpus_root=cfg.corpus_root,
        )
        assert isinstance(stale_plan, (SearchResult, SentenceRescorePlan))


def test_finalize_rescore_preserves_distinct_pool_invariant(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path / "distinct_pool", chunk_size=140, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    for k in range(4):
        (cfg.corpus_root / f"doc_{k}.md").write_text(
            f"# Alpha Doc {k}\n\n"
            f"## Lead\nAlpha orbital manifold primary overview note {k}.\n\n"
            f"## Detail\nSecondary alpha orbital manifold lattice protocol detail {k}.\n",
            encoding="utf-8",
        )
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        assert idx.size >= 8 and len(idx.distinct_paths) == 4
        q_vec = _EMBED_64(["alpha orbital manifold"])[0]
        res = search_index(
            idx,
            q_vec,
            query_text="alpha orbital manifold",
            conn=ro_conn,
            top_k=6,
            pool_k=None,
            embed_fn=_EMBED_64,
            corpus_root=cfg.corpus_root,
        )
        m_pool = min(len(idx.distinct_paths), math.ceil(2.0 * math.log(float(idx.size) + 1.0)))
        assert len(res.ranked) == 6
        top_rels = [idx.rel_path_at(p) for cid, _ in res.ranked[:m_pool] if (p := idx.pos_of(cid)) is not None]
        assert len(set(top_rels)) == len(top_rels)
        all_rels = {idx.rel_path_at(p) for cid, _ in res.ranked if (p := idx.pos_of(cid)) is not None}
        assert all_rels == set(idx.distinct_paths)


def test_sharpen_hop0_frontier_breaks_argpartition_ties_by_chunk_id(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path / "frontier_ties", chunk_size=300, chunk_overlap=0, min_chunk_size=20)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    for k in range(10):
        (cfg.corpus_root / f"tie_{k}.md").write_text(
            f"# Tie {k}\nIdentical alpha manifold baseline text.\n",
            encoding="utf-8",
        )
    _index_corpus(cfg, embed_fn=_identical_embed)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        assert idx.size == 10
        eligible = np.ones(10, dtype=bool)
        elig_reversed = np.flatnonzero(eligible)[::-1]
        a0 = np.full(10, 0.1, dtype=np.float32)
        a0[9] = 0.25
        a0[0] = 0.05
        a0[5] = 0.05
        m_f = math.ceil(2.0 * math.log(11.0))  # 5 < 8 remaining ties at cut == 0.1
        chosen = retrieval_search._select_frontier_positions(idx, a0, elig_reversed, m_f, all_elig=False)
        tied_expected = sorted(
            (p for p in range(10) if float(a0[p]) == float(a0[1])),
            key=lambda p: int(idx.chunk_ids[p]),
        )[: m_f - 1]
        assert chosen == [9, *tied_expected]

        q_hat = np.zeros(idx.dim, dtype=np.float32)
        q_hat[0] = 1.0
        lex_n = np.zeros(10, dtype=np.float64)
        lex_n[tied_expected[-1]] = 3.0
        with contextlib.closing(open_readonly_db(cfg.db_path)) as ro2:
            sharp = retrieval_search._sharpen_hop0_frontier(ro2, idx, a0, q_hat, lex_n, eligible, 10, 1.0, {})
        assert math.isclose(float(sharp[chosen].sum()), float(a0[chosen].sum()), rel_tol=1e-5)
        for p in range(10):
            if p not in chosen:
                assert float(sharp[p]) == float(a0[p])


def test_rerank_twospace_orth_c6a_alpha2_corroboration_bridge_and_degeneracies() -> None:
    assert not hasattr(retrieval_diffusion, "rerank_dpp_1bit")
    assert "rerank_dpp_1bit" not in dir(retrieval_mod)

    dim = 64
    rot = retrieval_rabitq.build_rotator(dim)
    e0 = np.zeros(dim, dtype=np.float32)
    e0[0] = 1.0
    e1 = np.zeros(dim, dtype=np.float32)
    e1[1] = 1.0
    e2 = np.zeros(dim, dtype=np.float32)
    e2[2] = 1.0

    # Case A: Orthogonal bridge (pool[2]=e1) beats exact duplicate (pool[1]=e0) even with lower post
    v_bridge = np.stack([e0, e0, e1], axis=0)
    codes_bridge, _ = retrieval_rabitq.pack_rabitq_soa(v_bridge, rot)
    idx_bridge = replace(
        empty_retrieval_index(),
        chunk_ids=np.array([10, 20, 30], dtype=np.int64),
        path_idx=np.array([0, 1, 2], dtype=np.uint32),
        distinct_paths=("a.md", "b.md", "c.md"),
        dim=dim,
        d_eff=16.0,
        codes=codes_bridge,
        ip_norm=np.ones(3, dtype=np.float32),
        rotator=rot,
    )
    q_bridge = ((e0 + e1) / math.sqrt(2.0)).astype(np.float32)
    post_bridge = np.array([0.55, 0.25, 0.20], dtype=np.float32)
    sel_bridge = retrieval_diffusion.rerank_twospace_orth(
        idx_bridge,
        post_bridge,
        [0, 1, 2],
        q_hat=q_bridge,
        v_pool=v_bridge,
        top_k=2,
        t_path=1.5,
    )
    assert sel_bridge == [0, 2]

    # Case B: When alpha == 0 (q_hat already spanned by pool[0]=e0), corroborating candidate wins via d1b * I_cor
    v_corr_1 = (0.8 * e0 + 0.6 * e2).astype(np.float32)
    v_corr = np.stack([e0, v_corr_1, e1], axis=0)
    # Give pool[1] a distinct 1-bit code from pool[0] so d1b_1 > 0
    codes_corr, _ = retrieval_rabitq.pack_rabitq_soa(np.stack([e0, e2, e1], axis=0), rot)
    idx_corr = replace(idx_bridge, codes=codes_corr, d_eff=16.0)
    post_corr = np.array([0.60, 0.20, 0.20], dtype=np.float32)
    sel_corr = retrieval_diffusion.rerank_twospace_orth(
        idx_corr,
        post_corr,
        [0, 1, 2],
        q_hat=e0,
        v_pool=v_corr,
        top_k=2,
        t_path=1.5,
    )
    assert sel_corr == [0, 1]

    # Case C: Degenerate N < 8, identical 1-bit codes, identical vectors, and tie-break by smallest chunk_id
    v_dup = np.stack([e0, e0, e0], axis=0)
    codes_dup, _ = retrieval_rabitq.pack_rabitq_soa(v_dup, rot)
    idx_tie = replace(
        idx_bridge,
        chunk_ids=np.array([10, 30, 20], dtype=np.int64),
        codes=codes_dup,
        d_eff=2.0,
    )
    post_tie = np.array([0.34, 0.33, 0.33], dtype=np.float32)
    sel_tie = retrieval_diffusion.rerank_twospace_orth(
        idx_tie,
        post_tie,
        [0, 1, 2],
        q_hat=e0,
        v_pool=v_dup,
        top_k=3,
        t_path=1.0,
    )
    assert sel_tie == [0, 2, 1]
    assert retrieval_diffusion.rerank_twospace_orth(
        idx_tie, post_tie, [1], q_hat=e0, v_pool=v_dup[1:2], top_k=3, t_path=1.0
    ) == [1]


def test_sentence_rescore_plan_sqlite_free_finalize_cache_and_keff_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Single-sentence corpus -> Keff skips sentence splitting & HTTP identically
    cfg_1s = make_test_config(tmp_path / "one_sent", chunk_size=400, chunk_overlap=0, min_chunk_size=10)
    assert cfg_1s.corpus_root is not None and cfg_1s.db_path is not None
    cfg_1s.corpus_root.mkdir(parents=True)
    for k in range(4):
        (cfg_1s.corpus_root / f"s_{k}.md").write_text(
            f"# Single {k}\nSingle orbital calibration sentence entry {k}.\n",
            encoding="utf-8",
        )
    _index_corpus(cfg_1s)
    with contextlib.closing(open_readonly_db(cfg_1s.db_path)) as ro_1s:
        idx_1s = build_retrieval_index(ro_1s)
        q_1s = _EMBED_64(["orbital calibration"])[0]
        http_calls: list[list[str]] = []
        plan_or_res = prepare_search_rescore(
            idx_1s, q_1s, query_text="orbital calibration", conn=ro_1s, top_k=4, corpus_root=cfg_1s.corpus_root
        )
        assert isinstance(plan_or_res, SearchResult)
        res_with_embed = search_index(
            idx_1s,
            q_1s,
            query_text="orbital calibration",
            conn=ro_1s,
            top_k=4,
            embed_fn=lambda texts: (http_calls.append(list(texts)), _EMBED_64(texts))[1],
            corpus_root=cfg_1s.corpus_root,
        )
        assert http_calls == []
        assert res_with_embed.ranked == plan_or_res.ranked

    # 2. Multi-sentence corpus -> SentenceRescorePlan carries cand_vecs, ptr_by_pos, hydrated_files;
    #    finalize_search_rescore runs SQLite-free and populates bounded FIFO <f2> sent_vec_cache
    cfg = make_test_config(tmp_path / "multi_sent", chunk_size=1200, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    for k in range(5):
        (cfg.corpus_root / f"m_{k}.md").write_text(
            f"# Multi {k}\n\n"
            f"First paragraph covers mechanical assembly line {k} inspection notes.\n\n"
            f"Second paragraph covers orbital lattice manifold target proof {k}.\n\n"
            f"Third paragraph closes unit {k} diagnostics cleanly.\n",
            encoding="utf-8",
        )
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        q_vec = _EMBED_64(["orbital lattice manifold target proof"])[0]
        plan = prepare_search_rescore(
            idx,
            q_vec,
            query_text="orbital lattice manifold",
            conn=ro_conn,
            top_k=4,
            pool_k=10,
            corpus_root=cfg.corpus_root,
        )
        assert isinstance(plan, SentenceRescorePlan)
        assert plan.cand_vecs is not None
        assert plan.cand_vecs.shape == (len(plan.cand), idx.dim)
        assert plan.cand_vecs.dtype == np.float32
        assert set(plan.sub).issubset(set(plan.ptr_by_pos.keys()))
        assert len(plan.hydrated_files) > 0

        # Close connection and forbid any file opens during finalize_search_rescore
        ro_conn.close()
        opened_in_finalize: list[str] = []
        orig_open = builtins.open
        monkeypatch.setattr(
            builtins,
            "open",
            lambda f, *a, **kw: (opened_in_finalize.append(str(f)), orig_open(f, *a, **kw))[1],
        )
        sent_vecs = _EMBED_64(list(plan.formatted_sentences))
        res_fin = finalize_search_rescore(idx, plan, sent_vecs)
        monkeypatch.undo()
        assert opened_in_finalize == []
        assert len(res_fin.ranked) >= 1
        assert len(idx.sent_vec_cache) > 0
        for cached_mat in idx.sent_vec_cache.values():
            assert cached_mat.dtype == np.float16 and cached_mat.shape[1] == idx.dim

    # Re-open RO conn and verify second search hits sent_vec_cache with ZERO embed_fn HTTP calls
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        miss_batches: list[list[str]] = []
        res_cached = search_index(
            idx,
            q_vec,
            query_text="orbital lattice manifold",
            conn=ro_conn,
            top_k=4,
            pool_k=10,
            embed_fn=lambda texts: (miss_batches.append(list(texts)), _EMBED_64(texts))[1],
            corpus_root=cfg.corpus_root,
        )
        assert miss_batches == []
        assert [cid for cid, _ in res_cached.ranked] == [cid for cid, _ in res_fin.ranked]

        # Rebuilding index auto-clears sent_vec_cache
        idx_rebuilt = build_retrieval_index(ro_conn)
        assert idx_rebuilt.sent_vec_cache == {}

        # FIFO bound check on sent_vec_cache
        for i in range(CACHE_MAX_ENTRIES + 20):
            idx.sent_vec_cache[(i + 1, "h")] = np.zeros((2, idx.dim), dtype=np.float16)
            retrieval_rescore.trim_fifo_cache(idx.sent_vec_cache)
        assert len(idx.sent_vec_cache) == CACHE_MAX_ENTRIES

        # Exact Hop-0 mass pruning: zero-a0 / rank-inert candidate in sub is pruned before HTTP
        post_p = np.array([0.45, 0.45, 0.05, 0.05, 0.0], dtype=np.float32)[: idx.size]
        a0_p = np.array([0.45, 0.45, 1e-25, 0.0, 0.0], dtype=np.float32)[: idx.size]
        kept = retrieval_rescore.prune_inert_keff_candidates(
            idx,
            post=post_p,
            a0=a0_p,
            cand=list(range(idx.size)),
            sub=[0, 1, 2],
            i_chunk=np.ones(3, dtype=np.float64),
            t_path=2.0,
            k_win=2,
        )
        assert 2 not in kept


def test_kf1a_lex_uncov_rerank_and_keff_plan_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # (a) Uncovered RSJ nats boost rare uncovered terms at step >= 1 and cov |= lex_b[best] clears reward
    dim = 64
    rot = retrieval_rabitq.build_rotator(dim)
    e0 = np.zeros(dim, dtype=np.float32)
    e0[0] = 1.0
    v_dup = np.stack([e0, e0, e0, e0], axis=0)
    codes_dup, _ = retrieval_rabitq.pack_rabitq_soa(v_dup, rot)
    idx_lex = replace(
        empty_retrieval_index(),
        chunk_ids=np.array([10, 20, 30, 40], dtype=np.int64),
        path_idx=np.array([0, 1, 2, 3], dtype=np.uint32),
        distinct_paths=("a.md", "b.md", "c.md", "d.md"),
        dim=dim,
        d_eff=16.0,
        codes=codes_dup,
        ip_norm=np.ones(4, dtype=np.float32),
        rotator=rot,
    )
    post_lex = np.array([0.40, 0.22, 0.19, 0.18], dtype=np.float32)
    lex_mask = np.array(
        [
            [True, False],
            [True, False],
            [False, True],
            [False, True],
        ],
        dtype=bool,
    )
    lex_weights = np.array([3.0, 2.5], dtype=np.float64)
    sel_uncov = retrieval_diffusion.rerank_twospace_orth(
        idx_lex,
        post_lex,
        [0, 1, 2, 3],
        q_hat=e0,
        v_pool=v_dup,
        top_k=4,
        t_path=1.0,
        lex_mask=lex_mask,
        lex_weights=lex_weights,
    )
    # Step 0 picks 0 (covers feat 0); step 1 boosts 2 via uncovered feat 1 over higher-post 1;
    # step 2 sees feat 1 already covered by 2 so higher-post 1 beats 3.
    assert sel_uncov == [0, 2, 1, 3]

    # (c) Degenerate rerank_twospace_orth inputs remain deterministic and finite
    sel_none = retrieval_diffusion.rerank_twospace_orth(
        idx_lex, post_lex, [0, 1, 2, 3], q_hat=e0, v_pool=v_dup, top_k=4, t_path=1.0, lex_mask=None, lex_weights=None
    )
    sel_empty = retrieval_diffusion.rerank_twospace_orth(
        idx_lex,
        post_lex,
        [0, 1, 2, 3],
        q_hat=e0,
        v_pool=v_dup,
        top_k=4,
        t_path=1.0,
        lex_mask=np.zeros((4, 0), dtype=bool),
        lex_weights=np.zeros(0, dtype=np.float64),
    )
    assert sel_none == [0, 1, 2, 3]
    assert sel_empty == [0, 1, 2, 3]
    assert retrieval_diffusion.rerank_twospace_orth(
        idx_lex,
        post_lex,
        [0, 1],
        q_hat=e0,
        v_pool=v_dup[:2],
        top_k=1,
        t_path=1.0,
        lex_mask=lex_mask[:2],
        lex_weights=lex_weights,
    ) == [0]
    assert retrieval_diffusion.rerank_twospace_orth(
        idx_lex,
        post_lex,
        [2],
        q_hat=e0,
        v_pool=v_dup[2:3],
        top_k=3,
        t_path=1.0,
        lex_mask=lex_mask[2:3],
        lex_weights=lex_weights,
    ) == [2]

    # Verify extract_lexical_features preserves exact len(pt) for q_trefs while deduping sorted int32
    feats = retrieval_rescore.extract_lexical_features(
        10,
        [("rare", np.array([1, 4], dtype=np.int32))],
        [("title", (5, 2, 5), 1.0, 3)],
    )
    assert len(feats) == 2
    assert feats[0][0].tolist() == [1, 4] and math.isclose(feats[0][1], math.log(11.0 / 2.5))
    assert feats[1][0].dtype == np.int32 and feats[1][0].tolist() == [2, 5]
    assert math.isclose(feats[1][1], math.log(11.0 / 3.5))
    assert retrieval_rescore.restrict_lex_features([], feats) == ()
    empty_m, empty_w = retrieval_rescore.build_lex_incidence([], feats)
    assert empty_m.shape == (0, 0) and empty_w.shape == (0,)

    # (b) prepare_search_rescore restricts SentenceRescorePlan.lex_features to cand with corpus RSJ weights,
    #     and finalize_search_rescore applies them SQLite-free (and fast mode also passes lex_mask/weights)
    cfg = make_test_config(tmp_path / "lex_plan", chunk_size=1200, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    for k in range(10):
        # Put rare term 'zyxbridge' in 2 high-scoring docs (0, 1) and 1 low-scoring doc (9) outside cand
        rare = "zyxbridge " if k in (0, 1, 9) else f"filler{k} "
        topic = "orbital lattice manifold target proof" if k < 6 else "basalt limestone sediment geology"
        (cfg.corpus_root / f"doc_{k:02d}.md").write_text(
            f"# Doc {k:02d}\n\n"
            f"First paragraph covers {topic} module {k} calibration.\n\n"
            f"Second paragraph records {rare}verification trace {k}.\n\n"
            f"Third paragraph closes unit {k} diagnostics cleanly.\n",
            encoding="utf-8",
        )
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        q_vec = _EMBED_64(["orbital lattice manifold target proof"])[0]

        # Empty query_text degenerate check
        res_empty_q = search_index(idx, q_vec, query_text="", conn=ro_conn, top_k=3)
        assert len(res_empty_q.ranked) == 3
        assert all(math.isfinite(sc) for _, sc in res_empty_q.ranked)

        # Spy on rerank_twospace_orth_with_telemetry for fast/pre-Keff mode
        fast_lex_calls: list[tuple[tuple[int, ...], list[float]]] = []
        orig_rerank = retrieval_ranking.rerank_twospace_orth_with_telemetry

        def spy_rerank(*args: Any, **kwargs: Any) -> tuple[list[int], float, float | None]:
            lm = kwargs.get("lex_mask")
            lw = kwargs.get("lex_weights")
            if lm is not None and lw is not None:
                fast_lex_calls.append((lm.shape, lw.tolist()))
            return orig_rerank(*args, **kwargs)

        monkeypatch.setattr(retrieval_ranking, "rerank_twospace_orth_with_telemetry", spy_rerank)
        res_fast = search_index(idx, q_vec, query_text="orbital zyxbridge", conn=ro_conn, top_k=3, pool_k=4)
        assert len(res_fast.ranked) == 4
        assert len(fast_lex_calls) == 1 and len(fast_lex_calls[0][1]) >= 1

        plan = prepare_search_rescore(
            idx,
            q_vec,
            query_text="orbital zyxbridge",
            conn=ro_conn,
            top_k=3,
            pool_k=4,
            corpus_root=cfg.corpus_root,
        )
        assert isinstance(plan, SentenceRescorePlan)
        assert len(plan.lex_features) >= 1
        cand_set = set(plan.cand)
        expected_zyx_w = math.log((float(plan.n_eff) + 1.0) / (3.0 + 0.5))
        assert any(math.isclose(w, expected_zyx_w, rel_tol=1e-9) for _, w in plan.lex_features)
        for pts, weight in plan.lex_features:
            assert pts.dtype == np.int32
            assert 0 < pts.size <= len(plan.cand)
            assert set(pts.tolist()).issubset(cand_set)
            assert math.isfinite(weight) and weight > 0.0

        # Close SQLite connection before finalize_search_rescore and verify lex_mask/weights flow through
        ro_conn.close()
        fast_lex_calls.clear()
        sent_vecs = _EMBED_64(list(plan.formatted_sentences))
        res_fin = finalize_search_rescore(idx, plan, sent_vecs)
        assert len(res_fin.ranked) == 4
        assert all(math.isfinite(sc) for _, sc in res_fin.ranked)
        assert len(fast_lex_calls) == 1 and len(fast_lex_calls[0][1]) >= 1


def test_prepare_search_rescore_strict_vs_mid_reindex_deletion(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path / "mid_reindex", chunk_size=1200, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    for k in range(8):
        (cfg.corpus_root / f"doc_{k:02d}.md").write_text(
            f"# Doc {k:02d}\n\n"
            f"First sentence explains orbital booster valve stage {k}.\n\n"
            f"Second sentence verifies calibration telemetry record {k}.\n\n"
            f"Third sentence summarizes pressure margin {k}.\n",
            encoding="utf-8",
        )
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        q_vec = _EMBED_64(["orbital booster valve calibration telemetry"])[0]
        plan0 = prepare_search_rescore(
            idx,
            q_vec,
            query_text="orbital booster valve",
            conn=ro_conn,
            top_k=3,
            pool_k=4,
            corpus_root=cfg.corpus_root,
        )
        assert isinstance(plan0, SentenceRescorePlan) and len(plan0.sub) >= 2
        victim_pos = plan0.sub[0]
        victim_cid = int(idx.chunk_ids[victim_pos])

    # Simulate mid-reindex row deletion from SQLite chunks while caller holds pre-reindex RetrievalIndex.
    with contextlib.closing(sqlite3.connect(cfg.db_path)) as rw_conn, rw_conn:
        rw_conn.execute("DELETE FROM chunks WHERE chunk_id = ?", (victim_cid,))

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        with pytest.raises(YawRuntimeError) as exc_strict:
            prepare_search_rescore(
                idx,
                q_vec,
                query_text="orbital booster valve",
                conn=ro_conn,
                top_k=3,
                pool_k=4,
                corpus_root=cfg.corpus_root,
                strict=True,
            )
        assert exc_strict.value.code == "CONSISTENCY_ERROR"

        res_or_plan = prepare_search_rescore(
            idx,
            q_vec,
            query_text="orbital booster valve",
            conn=ro_conn,
            top_k=3,
            pool_k=4,
            corpus_root=cfg.corpus_root,
            strict=False,
        )
        if isinstance(res_or_plan, SentenceRescorePlan):
            assert victim_pos not in res_or_plan.sub
            sent_vecs = _EMBED_64(list(res_or_plan.formatted_sentences))
            final_res = finalize_search_rescore(idx, res_or_plan, sent_vecs)
        else:
            final_res = res_or_plan
        assert final_res.ranked
        assert all(math.isfinite(sc) for _, sc in final_res.ranked)

        full_res = search_index(
            idx,
            q_vec,
            query_text="orbital booster valve",
            conn=ro_conn,
            top_k=3,
            pool_k=4,
            embed_fn=_EMBED_64,
            corpus_root=cfg.corpus_root,
            strict=False,
        )
        assert full_res.ranked
        assert all(math.isfinite(sc) for _, sc in full_res.ranked)


def test_l4f_eligible_strict_and_l4c_depth_tempering(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path / "l4fc", chunk_size=300, chunk_overlap=0, min_chunk_size=20)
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
            embed_fn=_EMBED_64,
        )
        assert all(cid != secret_cid for cid, _ in res.ranked)
        assert all(cid != secret_cid for cid, _ in res.next_candidates)
        assert all(src != secret_cid and dst != secret_cid for _, src, dst, _ in res.links)
        plan = prepare_search_rescore(
            idx,
            q_vec,
            query_text="alpha orbital booster",
            conn=ro_conn,
            top_k=5,
            pool_k=20,
            masked_rel_paths=("secret.md",),
            corpus_root=cfg.corpus_root,
        )
        if isinstance(plan, SentenceRescorePlan):
            assert secret_pos not in plan.sub

    # Synthetic 3-node path graph (0 -> 1 -> 2) checks depth-tempered l_vec**(1/(h+1)) diffusion
    vecs = np.eye(3, 64, dtype=np.float32)
    rot = retrieval_rabitq.build_rotator(64)
    codes, _ = retrieval_rabitq.pack_rabitq_soa(vecs, rot)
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
    ops = retrieval_operators.build_diffusion_operators(
        cg, np.array([0, 1, 2], dtype=np.uint32), codes=codes, dim=64, d_eff=8.0
    )
    ops = retrieval_diffusion.apply_tangent_steer_ops(ops, np.array([0.8, 0.4, 0.2], dtype=np.float32), 8.0, 3, 1.5)
    a0 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    l_vec = np.array([1.0, 0.64, 0.04], dtype=np.float32)
    el_f = np.ones(3, dtype=np.float32)
    diff = retrieval_diffusion.diffuse_citation(ops, a0, l_vec, el_f, n_eff=32)
    assert diff.shape == (3,)
    assert math.isclose(float(diff.sum()), 1.0, rel_tol=1e-5)
    assert float(diff[2]) > 0.03


def test_apply_tangent_steer_ops_zero_t_path_and_rerank_incremental_parity_and_nan_guard() -> None:
    # (c) apply_tangent_steer_ops with t_path=0.0 guards division by zero
    dim = 64
    sym_vecs = np.eye(2, dim, dtype=np.float32)
    sym_rot = retrieval_rabitq.build_rotator(dim)
    sym_codes, _ = retrieval_rabitq.pack_rabitq_soa(sym_vecs, sym_rot)
    sym_cg = CitationGraph(
        fi=np.array([0, 1, 2], dtype=np.int32),
        fx=np.array([1, 0], dtype=np.int32),
        ri=np.array([0, 1, 2], dtype=np.int32),
        rx=np.array([1, 0], dtype=np.int32),
        dc_indptr=np.array([0, 1, 2], dtype=np.int32),
        dc_indices=np.array([0, 1], dtype=np.int32),
        pmi_indptr=np.zeros(1, dtype=np.int32),
        pmi_indices=np.zeros(0, dtype=np.int32),
        cpmi_indptr=np.zeros(3, dtype=np.int32),
        cpmi_indices=np.zeros(0, dtype=np.int32),
        pmi_terms=(),
        prop_nouns=frozenset(),
        doc_titles=("A", "B"),
    )
    sym_ops = retrieval_operators.build_diffusion_operators(
        sym_cg, np.array([0, 1], dtype=np.uint32), codes=sym_codes, dim=dim, d_eff=8.0
    )
    steered_zero = retrieval_diffusion.apply_tangent_steer_ops(
        sym_ops, np.array([0.8, 0.2], dtype=np.float32), 8.0, 2, 0.0
    )
    assert steered_zero.m_fwd_t is not None and steered_zero.r_rev is not None
    assert np.all(np.isfinite(steered_zero.m_fwd_t.data))
    assert np.all(np.isfinite(steered_zero.r_rev.data))

    # (d1) Incremental O(kmd) projection in rerank_twospace_orth matches full re-projection
    rng = np.random.default_rng(17)
    m, k_sel = 12, 6
    v_raw = rng.standard_normal((m, dim)).astype(np.float32)
    v_pool = (v_raw / np.linalg.norm(v_raw, axis=1, keepdims=True)).astype(np.float32)
    q_raw = rng.standard_normal(dim).astype(np.float32)
    q_hat = (q_raw / np.linalg.norm(q_raw)).astype(np.float32)
    codes, _ = retrieval_rabitq.pack_rabitq_soa(v_pool, sym_rot)
    pool = list(range(m))
    idx_rerank = replace(
        empty_retrieval_index(),
        chunk_ids=np.arange(100, 100 + m, dtype=np.int64),
        path_idx=np.arange(m, dtype=np.uint32),
        distinct_paths=tuple(f"doc_{i}.md" for i in range(m)),
        dim=dim,
        d_eff=16.0,
        codes=codes,
        ip_norm=np.ones(m, dtype=np.float32),
        rotator=sym_rot,
    )
    post = np.linspace(0.20, 0.02, m, dtype=np.float32)
    lex_mask = rng.random((m, 4)) > 0.65
    lex_weights = np.array([1.2, 0.8, 2.0, 0.5], dtype=np.float64)

    sel_inc = retrieval_diffusion.rerank_twospace_orth(
        idx_rerank,
        post,
        pool,
        q_hat=q_hat,
        v_pool=v_pool,
        top_k=k_sel,
        t_path=1.25,
        lex_mask=lex_mask,
        lex_weights=lex_weights,
    )

    # Full re-projection reference
    v_64 = v_pool.astype(np.float64)
    q64 = q_hat.astype(np.float64)
    x_bar = retrieval_rabitq.unpack_1bit_signed(codes, pool, dim).astype(np.float64)
    gram = x_bar @ x_bar.T
    diags = np.ones(m, dtype=np.float64)
    chol = np.zeros((m, k_sel), dtype=np.float64)
    n_cols = 0
    v_til = transform_vectors(v_pool, np.mean(v_pool, axis=0))
    d_pool = retrieval_rabitq.compute_shannon_d_eff(v_til)
    v_til64 = v_til.astype(np.float64)
    i_cor = retrieval_rabitq.parametric_null_nats_vec(np.maximum(0.0, np.clip(v_til64 @ v_til64[0], -1.0, 1.0)), d_pool)
    i_cor[0] = 0.0
    log_p = np.log(np.maximum(post.astype(np.float64), 1e-30))
    q_basis = np.zeros((dim, k_sel), dtype=np.float64)
    n_q = 0
    avail = np.ones(m, dtype=bool)
    cov = np.zeros(lex_weights.size, dtype=np.bool_)
    sel_ref: list[int] = []
    for step in range(k_sel):
        if step == 0:
            best = 0
        else:
            if n_q > 0:
                q_cur = q_basis[:, :n_q]
                q_perp = q64 - q_cur @ (q_cur.T @ q64)
                v_perp = v_64 - (v_64 @ q_cur) @ q_cur.T
            else:
                q_perp = q64
                v_perp = v_64
            r_i = np.sqrt(np.clip(np.sum(v_perp * v_perp, axis=1), 0.0, 1.0))
            alpha2 = float(q_perp @ q_perp)
            alpha = math.sqrt(max(0.0, alpha2))
            d_rem = max(2.0, float(idx_rerank.d_eff) - float(n_q))
            rho_p = np.zeros(m, dtype=np.float64)
            if alpha > 1e-8:
                valid = r_i > 1e-6
                if np.any(valid):
                    rho_p[valid] = np.clip((v_perp[valid] @ q_perp) / (np.maximum(r_i[valid], 1e-12) * alpha), 0.0, 1.0)
            i_part = alpha2 * retrieval_rabitq.parametric_null_nats_vec(rho_p, d_rem)
            if bool((uncov := ~cov).any()):
                i_part = i_part + (lex_mask[:, uncov].astype(np.float64) @ lex_weights[uncov])
            gains = np.where(avail, log_p + np.maximum(np.clip(diags, 0.0, 1.0) * i_cor, i_part) / 1.25, -np.inf)
            cands = np.flatnonzero(gains == gains.max())
            best = int(cands[0]) if cands.size == 1 else int(cands[np.argmin(idx_rerank.chunk_ids[cands])])
        avail[best] = False
        sel_ref.append(pool[best])
        if step + 1 >= k_sel:
            break
        diags, n_cols = retrieval_diffusion._update_1bit_chol(gram, chol, diags, n_cols, best)
        n_q = retrieval_diffusion._update_orth_basis(q_basis, n_q, v_64[best])
        cov |= lex_mask[best]
    assert sel_inc == sel_ref

    # (d2) Non-finite gain from NaN lex_weights fails fast with CONSISTENCY_ERROR
    bad_lex_mask = np.zeros((m, 2), dtype=bool)
    bad_lex_mask[1, 0] = True
    bad_lex_weights = np.array([np.nan, 1.0], dtype=np.float64)
    with pytest.raises(YawRuntimeError) as exc_nan:
        retrieval_diffusion.rerank_twospace_orth(
            idx_rerank,
            post,
            pool,
            q_hat=q_hat,
            v_pool=v_pool,
            top_k=3,
            t_path=1.0,
            lex_mask=bad_lex_mask,
            lex_weights=bad_lex_weights,
        )
    assert exc_nan.value.code == "CONSISTENCY_ERROR"


def _reference_double_gs_rerank(
    idx: Any,
    post: np.ndarray,
    pool: list[int],
    *,
    q_hat: np.ndarray,
    v_pool: np.ndarray,
    top_k: int,
    t_path: float,
    lex_mask: np.ndarray | None,
    lex_weights: np.ndarray | None,
) -> list[int]:
    m = len(pool)
    k_sel = min(top_k, m)
    if k_sel <= 1:
        return list(pool[:k_sel])
    pool_arr = np.asarray(pool, dtype=np.intp)
    v_64 = v_pool.astype(np.float64)
    q64 = q_hat.astype(np.float64).ravel()
    dim = idx.dim
    x_bar = retrieval_rabitq.unpack_1bit_signed(idx.codes, pool, dim).astype(np.float64)
    gram = x_bar @ x_bar.T
    diags = np.ones(m, dtype=np.float64)
    chol = np.zeros((m, k_sel), dtype=np.float64)
    n_cols = 0
    v_til = transform_vectors(v_pool, np.mean(v_pool, axis=0))
    d_pool = retrieval_rabitq.compute_shannon_d_eff(v_til)
    v_til64 = v_til.astype(np.float64)
    i_cor = retrieval_rabitq.parametric_null_nats_vec(np.maximum(0.0, np.clip(v_til64 @ v_til64[0], -1.0, 1.0)), d_pool)
    i_cor[0] = 0.0
    log_p = np.log(np.maximum(post[pool_arr].astype(np.float64), 1e-30))
    q_basis = np.zeros((dim, k_sel), dtype=np.float64)
    n_q = 0
    avail = np.ones(m, dtype=bool)
    cov = np.zeros(lex_weights.size, dtype=np.bool_) if lex_weights is not None and lex_weights.size > 0 else None
    sel_ref: list[int] = []
    for step in range(k_sel):
        if step == 0:
            best = 0
        else:
            if n_q > 0:
                q_cur = q_basis[:, :n_q]
                q_perp = q64 - q_cur @ (q_cur.T @ q64)
                v_perp = v_64 - (v_64 @ q_cur) @ q_cur.T
            else:
                q_perp, v_perp = q64, v_64
            r_i = np.sqrt(np.clip(np.sum(v_perp * v_perp, axis=1), 0.0, 1.0))
            alpha2 = float(q_perp @ q_perp)
            alpha = math.sqrt(max(0.0, alpha2))
            d_rem = max(2.0, float(idx.d_eff) - float(n_q))
            rho_p = np.zeros(m, dtype=np.float64)
            if alpha > 1e-8:
                valid = r_i > 1e-6
                if np.any(valid):
                    rho_p[valid] = np.clip((v_perp[valid] @ q_perp) / (np.maximum(r_i[valid], 1e-12) * alpha), 0.0, 1.0)
            i_part = alpha2 * retrieval_rabitq.parametric_null_nats_vec(rho_p, d_rem)
            if lex_mask is not None and lex_weights is not None and cov is not None and bool((uncov := ~cov).any()):
                i_part = i_part + (lex_mask[:, uncov].astype(np.float64) @ lex_weights[uncov])
            gains = np.where(avail, log_p + np.maximum(np.clip(diags, 0.0, 1.0) * i_cor, i_part) / t_path, -np.inf)
            cands = np.flatnonzero(gains == gains.max())
            best = int(cands[0]) if cands.size == 1 else int(cands[np.argmin(idx.chunk_ids[pool_arr[cands]])])
        avail[best] = False
        sel_ref.append(pool[best])
        if step + 1 >= k_sel:
            break
        diags, n_cols = retrieval_diffusion._update_1bit_chol(gram, chol, diags, n_cols, best)
        n_q = retrieval_diffusion._update_orth_basis(q_basis, n_q, v_64[best])
        if cov is not None and lex_mask is not None:
            cov |= lex_mask[best]
    return sel_ref


def test_schur_complement_bitmask_parity_and_saturation_telemetry() -> None:
    rng = np.random.default_rng(123)
    dim = 64
    rot = retrieval_rabitq.build_rotator(dim)
    m, k_sel = 20, 10
    for mode in ("collinear", "near_dup_1e7", "near_dup_1e4", "rank3", "zero_vecs"):
        if mode == "collinear":
            base = rng.standard_normal((3, dim)).astype(np.float32)
            v_raw = rng.standard_normal((m, 3)).astype(np.float32) @ base
            v_raw[1], v_raw[2] = v_raw[0], -v_raw[0]
        elif mode == "near_dup_1e7":
            base = rng.standard_normal((4, dim)).astype(np.float32)
            v_raw = np.repeat(base, 5, axis=0) + 1e-7 * rng.standard_normal((m, dim)).astype(np.float32)
        elif mode == "near_dup_1e4":
            base = rng.standard_normal((4, dim)).astype(np.float32)
            v_raw = np.repeat(base, 5, axis=0) + 1e-4 * rng.standard_normal((m, dim)).astype(np.float32)
        elif mode == "rank3":
            base = rng.standard_normal((3, dim)).astype(np.float32)
            v_raw = (rng.standard_normal((m, 3)) @ base).astype(np.float32)
        else:
            v_raw = rng.standard_normal((m, dim)).astype(np.float32)
            v_raw[1] = 0.0
            v_raw[4] = 0.0
        norms = np.linalg.norm(v_raw, axis=1, keepdims=True)
        v_pool = np.where(norms > 1e-12, v_raw / np.maximum(norms, 1e-12), 0.0).astype(np.float32)
        q_raw = rng.standard_normal(dim).astype(np.float32)
        q_hat = (q_raw / np.linalg.norm(q_raw)).astype(np.float32)
        codes, _ = retrieval_rabitq.pack_rabitq_soa(v_pool, rot)
        idx = replace(
            empty_retrieval_index(),
            chunk_ids=np.arange(100, 100 + m, dtype=np.int64),
            path_idx=np.arange(m, dtype=np.uint32),
            distinct_paths=tuple(f"d_{i}.md" for i in range(m)),
            dim=dim,
            d_eff=16.0,
            codes=codes,
            ip_norm=np.ones(m, dtype=np.float32),
            rotator=rot,
        )
        post = np.sort(rng.uniform(0.01, 0.3, size=m))[::-1].astype(np.float32)
        pool = list(range(m))
        for n_feat in (0, 8, 64, 72):
            lex_mask = rng.random((m, n_feat)) > 0.7 if n_feat > 0 else None
            lex_weights = rng.uniform(0.5, 4.0, size=n_feat) if n_feat > 0 else None
            ref = _reference_double_gs_rerank(
                idx,
                post,
                pool,
                q_hat=q_hat,
                v_pool=v_pool,
                top_k=k_sel,
                t_path=1.5,
                lex_mask=lex_mask,
                lex_weights=lex_weights,
            )
            got, a2, lcf = retrieval_diffusion.rerank_twospace_orth_with_telemetry(
                idx,
                post,
                pool,
                q_hat=q_hat,
                v_pool=v_pool,
                top_k=k_sel,
                t_path=1.5,
                lex_mask=lex_mask,
                lex_weights=lex_weights,
            )
            assert got == ref, f"Mismatch on mode={mode} n_feat={n_feat}"
            assert 0.0 <= a2 <= 1.0 + 1e-6
            if n_feat == 0:
                assert lcf is None
            else:
                assert lcf is not None and 0.0 <= lcf <= 1.0

    # k_sel == 1 telemetry edge cases: exact span -> alpha_rem_sq ~ 0.0, partial lex_cov_frac
    e0 = np.zeros(dim, dtype=np.float32)
    e0[0] = 1.0
    e1 = np.zeros(dim, dtype=np.float32)
    e1[1] = 1.0
    v_k1 = np.stack([e0, e1], axis=0)
    codes_k1, _ = retrieval_rabitq.pack_rabitq_soa(v_k1, rot)
    idx_k1 = replace(
        empty_retrieval_index(),
        chunk_ids=np.array([10, 20], dtype=np.int64),
        path_idx=np.array([0, 1], dtype=np.uint32),
        distinct_paths=("a.md", "b.md"),
        dim=dim,
        d_eff=8.0,
        codes=codes_k1,
        ip_norm=np.ones(2, dtype=np.float32),
        rotator=rot,
    )
    sel_k1, a2_k1, lcf_k1 = retrieval_diffusion.rerank_twospace_orth_with_telemetry(
        idx_k1,
        np.array([0.7, 0.3], dtype=np.float32),
        [0, 1],
        q_hat=e0,
        v_pool=v_k1,
        top_k=1,
        t_path=1.0,
        lex_mask=np.array([[True, False], [False, True]], dtype=bool),
        lex_weights=np.array([3.0, 1.0], dtype=np.float64),
    )
    assert sel_k1 == [0]
    assert a2_k1 == pytest.approx(0.0, abs=1e-12)
    assert lcf_k1 == pytest.approx(0.75, abs=1e-12)
    sel_k0, a2_k0, lcf_k0 = retrieval_diffusion.rerank_twospace_orth_with_telemetry(
        idx_k1, np.array([0.7, 0.3], dtype=np.float32), [], q_hat=e0, v_pool=v_k1[:0], top_k=2, t_path=1.0
    )
    assert sel_k0 == [] and a2_k0 == pytest.approx(1.0) and lcf_k0 is None

    # Non-finite q_hat or v_pool fails fast with CONSISTENCY_ERROR (never swallowed to 0.0 or raw LinAlgError)
    bad_q = e0.copy()
    bad_q[1] = np.nan
    bad_v = v_k1.copy()
    bad_v[1, 2] = np.nan
    for bad_args in (
        (bad_q, v_k1, [0, 1], 2),
        (e0, bad_v, [0, 1], 2),
        (bad_q, v_k1[:1], [0], 1),
        (e0, bad_v[1:2], [0], 1),
    ):
        q_in, v_in, p_in, tk_in = bad_args
        with pytest.raises(YawRuntimeError) as exc_nf:
            retrieval_diffusion.rerank_twospace_orth_with_telemetry(
                idx_k1, np.array([0.7, 0.3], dtype=np.float32), p_in, q_hat=q_in, v_pool=v_in, top_k=tk_in, t_path=1.0
            )
        assert exc_nf.value.code == "CONSISTENCY_ERROR"
