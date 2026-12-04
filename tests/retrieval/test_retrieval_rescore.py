"""Unmocked tests for Keff sentence rescoring, frontier sharpening, explanatory forest, and KF1a."""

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
    finalize_search_rescore,
    open_readonly_db,
    prepare_search_rescore,
    search_index,
    split_chunk_sentences,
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


def test_legacy_boolean_lattice_reranker_removed() -> None:
    assert not hasattr(retrieval_diffusion, "rerank_dpp_1bit")
    assert not hasattr(retrieval_diffusion, "rerank_twospace_orth")
    assert not hasattr(retrieval_diffusion, "rerank_boolean_lattice")
    assert not hasattr(retrieval_diffusion, "compute_lattice_bern_kl_nats")
    assert not hasattr(retrieval_diffusion, "rerank_boolean_lattice_with_telemetry")
    assert not hasattr(retrieval_rescore, "resolve_lazy_keff_embeddings")
    assert "rerank_dpp_1bit" not in dir(retrieval_mod)
    assert "rerank_boolean_lattice" not in dir(retrieval_mod)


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

    # 2. Multi-sentence corpus -> SentenceRescorePlan carries ptr_by_pos and hydrated_files;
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

        # Spy on fit_explanatory_forest for fast/pre-Keff mode
        fast_lex_calls: list[tuple[tuple[int, ...], list[float]]] = []
        orig_forest = retrieval_ranking.fit_explanatory_forest

        def spy_forest(*args: Any, **kwargs: Any) -> Any:
            lex_inc = args[8] if len(args) > 8 else kwargs.get("lex_incidence")
            if lex_inc is not None:
                lm, lw = lex_inc
                fast_lex_calls.append((lm.shape, lw.tolist()))
            return orig_forest(*args, **kwargs)

        monkeypatch.setattr(retrieval_ranking, "fit_explanatory_forest", spy_forest)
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


def test_keff_sentence_splitting_skips_wiki_sources_and_keeps_primary(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path / "wiki_keff", chunk_size=900, chunk_overlap=0, min_chunk_size=10)
    wiki_dir = tmp_path / "wiki_keff" / "wiki"
    cfg = replace(cfg, wiki_root=wiki_dir)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    wiki_dir.mkdir(parents=True)
    for k in range(3):
        (cfg.corpus_root / f"prim_{k}.md").write_text(
            f"# Alpha Primary {k}\n"
            f"First orbital booster telemetry detail line for unit {k}.\n"
            f"## Sources\nPrimary source paragraph marker that should stay indexed {k}.\n",
            encoding="utf-8",
        )
    (wiki_dir / "bridge.md").write_text(
        "---\nkind: synthesis\nstale: false\nsources: []\n---\n\n"
        "# Alpha Bridge\n\n"
        "Orbital booster calibration summary sentence long enough to rescore [1].\n"
        "Second orbital booster sentence long enough to split separately [1].\n\n"
        "## Sources\n"
        '[1]: prim_0.md#L1-L3 "WikiFootnoteToken99"\n',
        encoding="utf-8",
    )
    _index_corpus(cfg)
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        q_vec = _EMBED_64(["orbital booster calibration"])[0]
        plan = prepare_search_rescore(
            idx,
            q_vec,
            query_text="orbital booster",
            conn=ro_conn,
            top_k=4,
            pool_k=10,
            corpus_root=cfg.corpus_root,
            wiki_root=wiki_dir,
        )
        assert isinstance(plan, SentenceRescorePlan)
        wiki_pos = next(i for i in range(idx.size) if idx.rel_path_at(i) == "wiki:bridge.md")
        assert wiki_pos in plan.sub
        s_i = list(plan.sub).index(wiki_pos)
        wiki_sents = plan.formatted_sentences[plan.sent_offsets[s_i] : plan.sent_offsets[s_i + 1]]
        assert wiki_sents and all("WikiFootnoteToken99" not in s and "[1]" not in s for s in wiki_sents)
        prim_pos = next(i for i in range(idx.size) if idx.rel_path_at(i) == "prim_0.md")
        if prim_pos in plan.sub:
            p_i = list(plan.sub).index(prim_pos)
            prim_sents = plan.formatted_sentences[plan.sent_offsets[p_i] : plan.sent_offsets[p_i + 1]]
            assert any("Primary source paragraph marker" in s for s in prim_sents)
