"""Unmocked tests for cyclic diffusion, neighbor expansion, pool_k/coverage, SVD deflation, and steering."""

from __future__ import annotations

import builtins
import contextlib
import functools
import json
import math
import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from numpy.typing import NDArray

import yaw.retrieval.db as retrieval_db
import yaw.retrieval.diffusion as retrieval_diffusion
import yaw.retrieval.fts_query as retrieval_fts_query
import yaw.retrieval.lexical as retrieval_lexical
import yaw.retrieval.neighbors as retrieval_neighbors
import yaw.retrieval.operators as retrieval_operators
import yaw.retrieval.ranking as retrieval_ranking
import yaw.retrieval.search as retrieval_search
from tests.retrieval.retrieval_helpers import (
    _EMBED_64,
    _compute_exact_post,
    _identical_embed,
    _index_corpus,
)
from tests.wire_replay import make_test_config, topic_embed
from yaw.core import YawConfig, YawRuntimeError
from yaw.pipeline import (
    open_managed_db,
    reconcile_index_tables,
)
from yaw.retrieval import (
    CitationGraph,
    RetrievalIndex,
    SearchResult,
    build_coarse_ivf_index_from_vectors,
    build_recall_payload,
    build_retrieval_index,
    compute_exact_cosines,
    compute_stage1_cosines,
    dedup_ranked_positions,
    empty_retrieval_index,
    expand_citation_neighbors,
    extract_verified_tref_titles,
    fetch_point_vectors,
    format_recall_text,
    hydrate_ranked_passages,
    open_readonly_db,
    prepare_query_vector,
    search_index,
)


def _verify_duplicate_span_coverage(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path / "dup_cov", chunk_size=140, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "doc_a.md").write_text(
        "# Alpha Hub\n\n"
        "## Section One\nOrbital booster primary valve calibration protocol.\n\n"
        "## Section Two\n" + ("Geology basalt limestone secondary outcrop details. " * 3) + "\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "doc_b.md").write_text(
        "# Beta Node\nOrbital booster emergency stage check.\n",
        encoding="utf-8",
    )
    _index_corpus(cfg)

    with contextlib.closing(sqlite3.connect(cfg.db_path)) as rw_conn:
        row_top = rw_conn.execute(
            "SELECT chunk_id, embedding_f16, rel_path, source_hash, start_line, end_line, "
            "char_start, char_end, ast_island_start, ast_island_end, title "
            "FROM chunks WHERE rel_path = 'doc_a.md' ORDER BY start_line LIMIT 1"
        ).fetchone()
        assert row_top is not None
        dup_cid = int(rw_conn.execute("SELECT MAX(chunk_id) FROM chunks").fetchone()[0]) + 50
        rw_conn.execute(
            "INSERT INTO chunks (chunk_id, embedding_f16, rel_path, source_hash, start_line, end_line, "
            "char_start, char_end, ast_island_start, ast_island_end, title) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (dup_cid, *row_top[1:]),
        )
        rw_conn.execute(
            "INSERT INTO chunk_fts(rowid, title, body) VALUES (?, ?, ?)",
            (dup_cid, str(row_top[10]), "Orbital booster primary valve calibration protocol."),
        )
        rw_conn.commit()
    with contextlib.closing(open_managed_db(cfg.db_path)) as conn_mgr:
        reconcile_index_tables(
            conn_mgr,
            embedding_model=cfg.embedding_model,
            task_mode=cfg.embedding_task_mode,
            corpus_root=cfg.corpus_root,
        )

    q = "orbital booster primary valve"
    q_vec = _EMBED_64([q])[0]
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        assert idx.size >= 4
        res = search_index(idx, q_vec, query_text=q, conn=ro_conn, top_k=3, pool_k=50)
        raw_top3_cids = [cid for cid, _ in res.ranked[:3]]
        dedup3 = dedup_ranked_positions(idx, res.ranked, limit=3, include_island=True)
        dedup_top3_cids = [cid for _, cid, _ in dedup3]
        assert len(dedup_top3_cids) == 3
        assert len(raw_top3_cids) == 3 and dup_cid in raw_top3_cids
        assert dedup_top3_cids != raw_top3_cids
        post, elig = _compute_exact_post(idx, q_vec, q, ro_conn)
        dedup_eff = dedup_ranked_positions(idx, res.ranked, limit=res.explanatory_k, include_island=True)
        expected_cov = float(post[[p for p, _, _ in dedup_eff]].sum() / max(float(post[elig].sum()), 1e-12))
        naive_cov = float(
            post[[p for c in raw_top3_cids if (p := idx.pos_of(c)) is not None]].sum()
            / max(float(post[elig].sum()), 1e-12)
        )
        assert res.coverage == pytest.approx(expected_cov, abs=1e-12)
        assert res.coverage != pytest.approx(naive_cov, abs=1e-6)
        res_t1 = search_index(idx, q_vec, query_text=q, conn=ro_conn, top_k=1, pool_k=50)
        assert dup_cid not in {c for c, _ in res_t1.next_candidates}
        assert len({c for c, _ in res_t1.next_candidates}) == len(res_t1.next_candidates)


def test_multihop_cyclic_diffusion_noisyor_dpp_maxp_and_staleness(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path, chunk_size=260, chunk_overlap=0, min_chunk_size=20)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)

    (cfg.corpus_root / "doc_a.md").write_text(
        "# Alpha Lattice\nAlpha Lattice cites Beta Manifold and Delta Protocol for coordinate staging.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "doc_b.md").write_text(
        "# Beta Manifold\nBeta Manifold proves the bridge between Gamma Theorem and Alpha Lattice.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "doc_c.md").write_text(
        "# Gamma Theorem\nGamma Theorem extends Beta Manifold with harmonic XylophoneZither proof.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "doc_d.md").write_text(
        "# Delta Protocol\nDelta Protocol confirms Alpha Lattice intersection with Beta Manifold.\n",
        encoding="utf-8",
    )
    long_paras = [
        f"Booster section {k}: " + " ".join(f"Orbital booster spec calibration step {k}_{j}." for j in range(1, 16))
        for k in range(1, 6)
    ]
    (cfg.corpus_root / "long_multi.md").write_text(
        "# Booster Spec\nCross-check Booster Backup for orbital booster staging.\n\n" + "\n\n".join(long_paras) + "\n",
        encoding="utf-8",
    )
    backup_file = cfg.corpus_root / "backup.md"
    backup_file.write_text(
        "# Booster Backup\nSee Booster Spec. Orbital booster emergency valve procedure.\n",
        encoding="utf-8",
    )
    for i in range(6):
        (cfg.corpus_root / f"geology_{i}.md").write_text(
            f"# Geology Sample {i}\nBasalt limestone outcrop survey log entry {i}.\n",
            encoding="utf-8",
        )
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        assert idx.num_citation_edges > 0

        # Multi-hop cyclic citation diffusion: doc_c shares zero lexical tokens or topic axis with "alpha lattice"
        q_cyc = _EMBED_64(["alpha lattice"])[0]
        res_cyc = search_index(idx, q_cyc, query_text="Alpha Lattice", conn=ro_conn, top_k=12)
        paths_cyc = [idx.rel_path_at(p) for cid, _ in res_cyc.ranked if (p := idx.pos_of(cid)) is not None]
        assert "doc_a.md" in paths_cyc[:3]
        assert "doc_b.md" in paths_cyc[:4]
        assert "doc_c.md" in paths_cyc
        score_by_path = {idx.rel_path_at(p): sc for cid, sc in res_cyc.ranked if (p := idx.pos_of(cid)) is not None}
        assert score_by_path["doc_c.md"] > score_by_path["geology_0.md"]

        # Noisy-OR across >= 2 title references in query
        q_multi = _EMBED_64(["alpha protocol"])[0]
        res_nor = search_index(
            idx,
            q_multi,
            query_text="How do Alpha Lattice and Delta Protocol connect via Beta Manifold?",
            conn=ro_conn,
            top_k=5,
        )
        assert isinstance(res_nor, SearchResult)
        nor_paths = [idx.rel_path_at(p) for cid, _ in res_nor.ranked if (p := idx.pos_of(cid)) is not None]
        assert {"doc_a.md", "doc_d.md"}.issubset(set(nor_paths))

        # Explanatory forest + MaxP deferral: multi-chunk doc must not starve backup.md
        q_boost = _EMBED_64(["orbital booster"])[0]
        res_boost = search_index(idx, q_boost, query_text="orbital booster", conn=ro_conn, top_k=50)
        top2 = hydrate_ranked_passages(idx, res_boost.ranked, cfg.corpus_root, conn=ro_conn, top_k=2)
        assert {hp.pointer.rel_posix_path for hp in top2} == {"backup.md", "long_multi.md"}
        assert all(not hp.stale_on_disk for hp in top2)

        # Disk mutation -> stale_on_disk=True and empty text on hydration
        backup_file.write_text("# Booster Backup\nMutated after indexing.\n", encoding="utf-8")
        stale = hydrate_ranked_passages(idx, res_boost.ranked, cfg.corpus_root, conn=ro_conn, top_k=2)
        by_path = {hp.pointer.rel_posix_path: hp for hp in stale}
        assert by_path["backup.md"].stale_on_disk is True
        assert by_path["backup.md"].text == ""
        assert by_path["long_multi.md"].stale_on_disk is False


def test_expand_citation_neighbors_filters_glob_masked_and_solo(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path, chunk_size=300, chunk_overlap=0, min_chunk_size=20)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    (cfg.corpus_root / "sub").mkdir(parents=True)
    (cfg.corpus_root / "root_doc.md").write_text(
        "# Root Anchor\nRoot Anchor references Sub Alpha and Sub Beta.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "sub" / "sub_a.md").write_text(
        "# Sub Alpha\nSub Alpha expands Root Anchor measurements.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "sub" / "sub_b.md").write_text(
        "# Sub Beta\nSub Beta records distinct instrumentation from Root Anchor.\n",
        encoding="utf-8",
    )
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        cid_by_path = {idx.rel_path_at(i): int(idx.chunk_ids[i]) for i in range(idx.size)}
        root_cid = cid_by_path["root_doc.md"]

        all_nb = expand_citation_neighbors(idx, root_cid, corpus_root=cfg.corpus_root, conn=ro_conn, top_k=5)
        assert len(all_nb) == 2
        assert all(cid != root_cid for cid, _ in all_nb)

        glob_nb = expand_citation_neighbors(
            idx, root_cid, corpus_root=cfg.corpus_root, conn=ro_conn, top_k=5, path_glob="sub/*.md"
        )
        assert {cid_by_path["sub/sub_a.md"], cid_by_path["sub/sub_b.md"]} == {cid for cid, _ in glob_nb}

        masked_nb = expand_citation_neighbors(
            idx,
            root_cid,
            corpus_root=cfg.corpus_root,
            conn=ro_conn,
            top_k=5,
            masked_rel_paths=["sub/sub_a.md"],
        )
        assert [cid for cid, _ in masked_nb] == [cid_by_path["sub/sub_b.md"]]

        with pytest.raises(YawRuntimeError) as exc_bad_k:
            expand_citation_neighbors(idx, root_cid, corpus_root=cfg.corpus_root, conn=ro_conn, top_k=0)
        assert exc_bad_k.value.code == "INVALID_INPUT"

    # Solo N=1 corpus -> expand_citation_neighbors returns []
    solo_cfg = make_test_config(tmp_path / "solo", chunk_size=300, chunk_overlap=0, min_chunk_size=20)
    assert solo_cfg.corpus_root is not None and solo_cfg.db_path is not None
    solo_cfg.corpus_root.mkdir(parents=True)
    (solo_cfg.corpus_root / "solo.md").write_text("# Solo\nSingle passage corpus only.\n", encoding="utf-8")
    _index_corpus(solo_cfg)
    with contextlib.closing(open_readonly_db(solo_cfg.db_path)) as s_conn:
        s_idx = build_retrieval_index(s_conn)
        assert (
            expand_citation_neighbors(s_idx, int(s_idx.chunk_ids[0]), corpus_root=solo_cfg.corpus_root, conn=s_conn)
            == []
        )


def test_n1_and_identical_vectors_produce_zero_nan_and_finite_search_result(tmp_path: Path) -> None:
    # N=1 corpus
    n1_cfg = make_test_config(tmp_path / "n1", chunk_size=300, chunk_overlap=0, min_chunk_size=20)
    assert n1_cfg.corpus_root is not None and n1_cfg.db_path is not None
    n1_cfg.corpus_root.mkdir(parents=True)
    (n1_cfg.corpus_root / "one.md").write_text(
        "# Only Note\nSingle document geometric bound check.\n",
        encoding="utf-8",
    )
    _index_corpus(n1_cfg, embed_fn=_EMBED_64)

    with contextlib.closing(open_readonly_db(n1_cfg.db_path)) as conn1:
        idx1 = build_retrieval_index(conn1)
        assert idx1.size == 1 and idx1.d_eff >= 2.0
        assert np.all(np.isfinite(idx1.mean_vec))
        q_vec = _EMBED_64(["single document"])[0]
        res1 = search_index(idx1, q_vec, query_text="single document", conn=conn1, top_k=5)
        assert res1.n_candidates == 1
        assert len(res1.ranked) == 1
        assert math.isfinite(res1.log_bf)
        assert math.isfinite(res1.max_chunk_score)
        assert math.isfinite(res1.top1_cosine)
        assert math.isfinite(res1.d_eff) and res1.d_eff >= 2.0
        assert all(math.isfinite(sc) for _, sc in res1.ranked)

    # Identical embeddings across N=6 chunks
    id_cfg = make_test_config(tmp_path / "identical", chunk_size=300, chunk_overlap=0, min_chunk_size=20)
    assert id_cfg.corpus_root is not None and id_cfg.db_path is not None
    id_cfg.corpus_root.mkdir(parents=True)
    for i in range(6):
        (id_cfg.corpus_root / f"doc_{i}.md").write_text(
            f"# Doc {i}\nIdentical embedding vector entry number {i}.\n",
            encoding="utf-8",
        )
    _index_corpus(id_cfg, embed_fn=_identical_embed)

    with contextlib.closing(open_readonly_db(id_cfg.db_path)) as conn_id:
        idx_id = build_retrieval_index(conn_id)
        assert idx_id.size == 6 and idx_id.d_eff >= 2.0
        assert np.all(np.isfinite(idx_id.mean_vec))
        q_id = _identical_embed(["entry"])[0]
        res_id = search_index(idx_id, q_id, query_text="entry number", conn=conn_id, top_k=4)
        assert 1 <= res_id.n_candidates <= 4
        assert math.isfinite(res_id.log_bf)
        assert math.isfinite(res_id.max_chunk_score)
        assert math.isfinite(res_id.top1_cosine)
        assert all(math.isfinite(sc) for _, sc in res_id.ranked)


def test_coverage_pool_k_parity_and_duplicate_span_top_k(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path, chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    for i in range(56):
        kw = "orbital booster valve protocol" if i < 18 else f"geology basalt survey note {i}"
        (cfg.corpus_root / f"doc_{i:02d}.md").write_text(
            f"# Doc {i:02d}\nEntry {i:02d}: {kw} calibration record {i}.\n",
            encoding="utf-8",
        )
    _index_corpus(cfg)

    q = "orbital booster valve"
    q_vec = _EMBED_64([q])[0]
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        assert idx.size == 56
        res_pool50 = search_index(idx, q_vec, query_text=q, conn=ro_conn, top_k=50)
        res_u5 = search_index(idx, q_vec, query_text=q, conn=ro_conn, top_k=5, pool_k=50)
        assert res_u5.ranked[: res_u5.explanatory_k] == res_pool50.ranked[: res_u5.explanatory_k]
        assert res_u5.n_candidates == res_pool50.n_candidates

        post, eligible = _compute_exact_post(idx, q_vec, q, ro_conn)
        denom = max(float(post[eligible].sum()), 1e-12)
        covs: list[float] = []
        for k in (2, 5, 10):
            rk = search_index(idx, q_vec, query_text=q, conn=ro_conn, top_k=k, pool_k=50)
            eff_k = rk.explanatory_k
            assert 1 <= eff_k <= k
            top_pos = [p for p, _, _ in dedup_ranked_positions(idx, rk.ranked, limit=eff_k, include_island=True)]
            expected_cov = float(post[top_pos].sum() / denom)
            assert 0.0 < rk.coverage <= 1.0
            assert rk.coverage == pytest.approx(expected_cov, abs=1e-12)
            assert len(rk.next_candidates) == 3
            covs.append(rk.coverage)
        assert covs[0] <= covs[1] <= covs[2]

    _verify_duplicate_span_coverage(tmp_path)


def _setup_links_corpus(tmp_path: Path) -> Any:
    cfg = make_test_config(tmp_path, chunk_size=180, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)

    (cfg.corpus_root / "source.md").write_text(
        "# Source Hub\nSource Hub cites Beta Manifold and uses orbital quantumflux_alpha with Gamma Node.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "beta.md").write_text(
        "# Beta Manifold\n"
        "Beta Manifold primary orbital booster section with internal shared_intra_phrase note.\n\n"
        + ("Filler secondary chunk mentioning shared_intra_phrase and orbital baseline details. " * 2)
        + "\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "gamma.md").write_text(
        "# Gamma Node\nGamma Node pairs orbital quantumflux_alpha alongside common_shared_pair calibration.\n",
        encoding="utf-8",
    )
    for k in range(4):
        (cfg.corpus_root / f"common_{k}.md").write_text(
            f"# Common {k}\nCommon {k} uses common_shared_pair and orbital valve baseline {k}.\n",
            encoding="utf-8",
        )
    _index_corpus(cfg)
    return cfg


def test_search_result_links_multi_chunk_cites_and_cross_doc_pmi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _setup_links_corpus(tmp_path)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        assert idx.citation_graph is not None
        beta_chunks = [int(idx.chunk_ids[i]) for i in range(idx.size) if idx.rel_path_at(i) == "beta.md"]
        assert len(beta_chunks) >= 2
        src_cid = next(int(idx.chunk_ids[i]) for i in range(idx.size) if idx.rel_path_at(i) == "source.md")

        io_calls: list[str] = []
        orig_open = builtins.open
        orig_rb = Path.read_bytes
        orig_rt = Path.read_text
        monkeypatch.setattr(builtins, "open", lambda f, *a, **kw: (io_calls.append(str(f)), orig_open(f, *a, **kw))[1])
        monkeypatch.setattr(Path, "read_bytes", lambda self: (io_calls.append(self.as_posix()), orig_rb(self))[1])
        monkeypatch.setattr(
            Path, "read_text", lambda self, *a, **kw: (io_calls.append(self.as_posix()), orig_rt(self, *a, **kw))[1]
        )

        q = "orbital booster Beta Manifold Source Hub Gamma Node"
        q_vec = _EMBED_64([q])[0]
        res = search_index(idx, q_vec, query_text=q, conn=ro_conn, top_k=4, pool_k=50)
        assert io_calls == []

        deduped = dedup_ranked_positions(idx, res.ranked, limit=7)
        cand_cids = [int(idx.chunk_ids[p]) for p, _, _ in deduped]
        best_beta_cid = next(cid for cid in cand_cids if cid in beta_chunks)
        assert ("cite", src_cid, best_beta_cid, "") in res.links
        for other_b in beta_chunks:
            if other_b != best_beta_cid:
                assert ("cite", src_cid, other_b, "") not in res.links

        # Verify <= 1 global rarest cross-doc PMI edge on extracted link kernel
        pmi_links = [lnk for lnk in res.links if lnk[0] == "pmi"]
        assert len(pmi_links) <= 1
        assert all(
            (p_a := idx.pos_of(lnk[1])) is not None
            and (p_b := idx.pos_of(lnk[2])) is not None
            and idx.path_idx[p_a] != idx.path_idx[p_b]
            for lnk in res.links
        )


def test_extract_candidate_links_rarest_global_pmi_and_render(tmp_path: Path) -> None:
    cfg = _setup_links_corpus(tmp_path)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        assert idx.citation_graph is not None
        q = "orbital booster Beta Manifold Source Hub Gamma Node"
        q_vec = _EMBED_64([q])[0]
        res = search_index(idx, q_vec, query_text=q, conn=ro_conn, top_k=4, pool_k=50)
        deduped = dedup_ranked_positions(idx, res.ranked, limit=7)
        top_pos = [p for p, _, _ in deduped[:4]]
        next_pos = [p for p, _, _ in deduped[4:7]]

        # Confirm global rarest cross-doc PMI selection deterministically with two synthetic cross-doc terms
        cg = idx.citation_graph
        p0, p1, p2 = top_pos[0], top_pos[1], top_pos[2]
        assert len({int(idx.path_idx[p0]), int(idx.path_idx[p1]), int(idx.path_idx[p2])}) == 3
        cpmi_lists: list[list[int]] = [[0] for _ in range(idx.size)]
        cpmi_lists[p0] = [0, 1]
        cpmi_lists[p1] = [0]
        cpmi_lists[p2] = [1]
        pmi_indptr = np.array([0, idx.size - 2, idx.size], dtype=np.int32)
        pmi_indices = np.zeros(idx.size, dtype=np.int32)
        cpmi_indptr = np.zeros(idx.size + 1, dtype=np.int32)
        np.cumsum([len(lst) for lst in cpmi_lists], dtype=np.int32, out=cpmi_indptr[1:])
        cpmi_indices = np.array([x for lst in cpmi_lists for x in lst], dtype=np.int32)
        cg_pmi = CitationGraph(
            fi=cg.fi,
            fx=cg.fx,
            ri=cg.ri,
            rx=cg.rx,
            dc_indptr=cg.dc_indptr,
            dc_indices=cg.dc_indices,
            pmi_indptr=pmi_indptr,
            pmi_indices=pmi_indices,
            cpmi_indptr=cpmi_indptr,
            cpmi_indices=cpmi_indices,
            pmi_terms=("common_phrase", 'rare\n"phrase"\x07'),
            prop_nouns=cg.prop_nouns,
            doc_titles=cg.doc_titles,
        )
        idx_pmi = replace(idx, citation_graph=cg_pmi)
        links_pmi = retrieval_ranking.extract_candidate_links(idx_pmi, top_pos, next_pos)
        pmi_only = [lnk for lnk in links_pmi if lnk[0] == "pmi"]
        assert pmi_only == [("pmi", int(idx.chunk_ids[p0]), int(idx.chunk_ids[p2]), "rare phrase")]

        direct_payload = build_recall_payload((), links=links_pmi) | {
            "results": [
                {
                    "rank": 1,
                    "chunk_id": int(idx.chunk_ids[p0]),
                    "score": 1.0,
                    "text": "x",
                    "content_hash": "sha256:0",
                    "source": {"rel_posix_path": "a.md", "start_line": 1, "end_line": 1},
                }
            ]
        }
        rendered_links = format_recall_text(direct_payload)
        assert f'#1 ~pmi("rare phrase")~ {int(idx.chunk_ids[p2])}' in rendered_links
        labeled_payload = build_recall_payload((), index=idx_pmi, links=links_pmi) | {
            "results": direct_payload["results"]
        }
        assert labeled_payload["links"][0]["src_label"]
        assert labeled_payload["links"][0]["dst_label"]
        rendered_labeled = format_recall_text(labeled_payload)
        src_lbl = labeled_payload["links"][0]["src_label"]
        assert f'#1 "{src_lbl}" ~pmi("rare phrase")~ {int(idx.chunk_ids[p2])} ' in rendered_labeled


def _build_hub_corpus(base: Path) -> tuple[YawConfig, RetrievalIndex, NDArray[np.float32]]:
    cfg = make_test_config(base, chunk_size=130, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "hub.md").write_text(
        "# Alpha Hub\n\n"
        "Hub overview introducing the dual telemetry sections and calibration notes documented sequentially below.\n\n"
        "## Dual\nOrbital booster primary section one citing Beta Node telemetry details.\n\n"
        "Orbital booster secondary section two confirming Beta Node calibration tolerances.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "beta.md").write_text("# Beta Node\nBeta Node confirms Alpha Hub telemetry.\n", encoding="utf-8")
    (cfg.corpus_root / "plain.txt").write_text("Plain single-island note about basalt.\n", encoding="utf-8")
    _index_corpus(cfg)
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
    q1d = prepare_query_vector(idx, _EMBED_64(["orbital booster"]))
    return cfg, idx, q1d


def test_search_input_validation_exclusions_and_huge_masked_query(tmp_path: Path) -> None:
    cfg, idx, q1d = _build_hub_corpus(tmp_path / "search_validation")
    assert q1d.shape == (idx.dim,)
    assert cfg.db_path is not None

    for bad_q in (
        np.ones(idx.dim + 1, dtype=np.float32),
        np.zeros(idx.dim, dtype=np.float32),
        np.full(idx.dim, np.nan, dtype=np.float32),
        np.full(idx.dim, np.inf, dtype=np.float32),
    ):
        with pytest.raises(YawRuntimeError) as exc_q:
            prepare_query_vector(idx, bad_q)
        assert exc_q.value.code == "INVALID_INPUT"

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        for bad_top in (cast(Any, True), 0):
            with pytest.raises(YawRuntimeError) as exc_top:
                search_index(idx, q1d, conn=ro, top_k=bad_top)
            assert exc_top.value.code == "INVALID_INPUT"
        for bad_pool in (cast(Any, True), -1):
            with pytest.raises(YawRuntimeError) as exc_pool:
                search_index(idx, q1d, conn=ro, pool_k=bad_pool)
            assert exc_pool.value.code == "INVALID_INPUT"

        with pytest.raises(YawRuntimeError) as exc_miss_ops:
            search_index(replace(idx, citation_graph=None), q1d, conn=ro)
        assert exc_miss_ops.value.code == "CONSISTENCY_ERROR"

        all_cids = [int(c) for c in idx.chunk_ids]
        res_excl_one = search_index(idx, q1d, query_text="orbital booster", conn=ro, exclude_chunk_ids=[all_cids[0]])
        assert all_cids[0] not in {cid for cid, _ in res_excl_one.ranked}

        res_excl_all = search_index(idx, q1d, query_text="orbital booster", conn=ro, exclude_chunk_ids=all_cids)
        assert res_excl_all.ranked == () and res_excl_all.n_candidates == 0
        q_huge_masked = np.zeros(idx.dim, dtype=np.float32)
        q_huge_masked[0] = np.float32(1e20)
        res_huge_masked = search_index(
            idx,
            q_huge_masked,
            query_text="orbital",
            conn=ro,
            masked_rel_paths=idx.distinct_paths,
        )
        assert res_huge_masked.ranked == () and res_huge_masked.n_candidates == 0
        with pytest.raises(YawRuntimeError) as exc_zero_masked:
            search_index(
                idx,
                np.zeros(idx.dim, dtype=np.float32),
                query_text="orbital",
                conn=ro,
                masked_rel_paths=idx.distinct_paths,
            )
        assert exc_zero_masked.value.code == "INVALID_INPUT"


def test_expand_neighbors_ast_island_masking_and_input_guards(tmp_path: Path) -> None:
    cfg, idx, _ = _build_hub_corpus(tmp_path / "neighbor_edges")
    assert cfg.corpus_root is not None and cfg.db_path is not None
    hub_cids = sorted(
        (int(idx.chunk_ids[i]) for i in range(idx.size) if idx.rel_path_at(i) == "hub.md"),
        key=lambda c: int(idx.start_line[idx.pos_of(c) or 0]),
    )
    plain_cid = next(int(idx.chunk_ids[i]) for i in range(idx.size) if idx.rel_path_at(i) == "plain.txt")
    assert len(hub_cids) >= 3
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        nbs = expand_citation_neighbors(idx, hub_cids[1], corpus_root=cfg.corpus_root, conn=ro, top_k=5)
        assert any(cid == hub_cids[2] for cid, _ in nbs)
        assert expand_citation_neighbors(idx, plain_cid, corpus_root=cfg.corpus_root, conn=ro, top_k=5)
        assert (
            expand_citation_neighbors(
                idx,
                plain_cid,
                corpus_root=cfg.corpus_root,
                conn=ro,
                masked_rel_paths=[p for p in idx.distinct_paths if p != "plain.txt"],
            )
            == []
        )
        with pytest.raises(YawRuntimeError) as exc_nb_bool:
            expand_citation_neighbors(idx, True, corpus_root=cfg.corpus_root, conn=ro)
        assert exc_nb_bool.value.code == "INVALID_INPUT"
        with pytest.raises(YawRuntimeError) as exc_nb_ops:
            expand_citation_neighbors(replace(idx, diffusion_ops=None), plain_cid, corpus_root=cfg.corpus_root, conn=ro)
        assert exc_nb_ops.value.code == "CONSISTENCY_ERROR"


def test_diffusion_operators_hilbert_steer_and_symmetric_cycle_convergence(tmp_path: Path) -> None:
    _, idx, _ = _build_hub_corpus(tmp_path / "diff_ops")
    assert idx.diffusion_ops is not None
    steered = retrieval_diffusion.apply_hilbert_steer_ops(
        idx.diffusion_ops,
        np.zeros(idx.size, dtype=np.float32),
        idx.d_eff,
        idx.size,
    )
    assert steered.m_fwd_t is not None

    sym_vecs = np.eye(2, 64, dtype=np.float32)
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
        sym_cg, np.array([0, 1], dtype=np.uint32), unit_vecs=sym_vecs
    )
    sym_ops = retrieval_diffusion.apply_hilbert_steer_ops(sym_ops, np.zeros(2, dtype=np.float32), 8.0, 2)
    conv = retrieval_diffusion.transport_superspace_matrix(
        sym_ops,
        np.full((2, 1), 1.0 / math.sqrt(2.0), dtype=np.float32),
        np.ones((2, 1), dtype=np.float32),
        np.ones(2, dtype=np.float32),
        n_eff=16,
    )[:, 0]
    assert math.isclose(float(conv[0]), float(conv[1]), rel_tol=1e-5, abs_tol=1e-5)

    assert not hasattr(retrieval_diffusion, "rerank_dpp_1bit")
    assert not hasattr(retrieval_diffusion, "rerank_twospace_orth")
    assert not hasattr(retrieval_diffusion, "rerank_boolean_lattice")
    assert not hasattr(retrieval_diffusion, "apply_tangent_steer_ops")
    assert not hasattr(retrieval_diffusion, "diffuse_citation")


def test_blank_pmi_missing_files_and_null_blob_guard(tmp_path: Path) -> None:
    cfg, idx, q1d = _build_hub_corpus(tmp_path / "rescore_edges")
    assert cfg.corpus_root is not None and cfg.db_path is not None
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        assert idx.citation_graph is not None
        blank_pmi_cg = replace(
            idx.citation_graph,
            pmi_indptr=np.array([0, 2], dtype=np.int32),
            pmi_indices=np.array([0, 1], dtype=np.int32),
            cpmi_indptr=np.array([0, 1, 2] + [2] * (idx.size - 2), dtype=np.int32),
            cpmi_indices=np.array([0, 0], dtype=np.int32),
            pmi_terms=('" "',),
        )
        assert retrieval_ranking.find_rarest_pmi_link(blank_pmi_cg, [0, 1], {0: 1, 1: 2}, {0: 0, 1: 1}) is None

        for rel in idx.distinct_paths:
            (cfg.corpus_root / rel).unlink()
        fallback_res = search_index(
            idx, q1d, query_text="orbital booster", conn=ro, top_k=3, corpus_root=cfg.corpus_root
        )
        assert isinstance(fallback_res, SearchResult)

    with contextlib.closing(sqlite3.connect(":memory:")) as mem:
        mem.execute("CREATE TABLE chunks (chunk_id INTEGER PRIMARY KEY, embedding_f16 BLOB)")
        mem.execute("INSERT INTO chunks VALUES (?, NULL)", (int(idx.chunk_ids[0]),))
        with pytest.raises(YawRuntimeError) as exc_null_blob:
            fetch_point_vectors(mem, idx, [0], {})
        assert exc_null_blob.value.code == "CONSISTENCY_ERROR"


def test_posix_glob_py312_compat_and_expand_neighbors_max_df(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Verify fts_query.py does not import PurePosixPath and matches POSIX full_match semantics
    assert retrieval_fts_query.__file__ is not None
    lex_src = Path(retrieval_fts_query.__file__).read_text(encoding="utf-8")
    assert "PurePosixPath" not in lex_src

    paths = ("a.md", "sub/a.md", "sub/x/a.md", "sub/x/y/b.py", "sub", "wiki:card.md")
    idx_glob = replace(
        empty_retrieval_index(),
        chunk_ids=np.arange(1, len(paths) + 1, dtype=np.int64),
        path_idx=np.arange(len(paths), dtype=np.uint32),
        distinct_paths=paths,
    )
    expected_by_pat = {
        "*.md": [True, False, False, False, False, True],
        "sub/*.md": [False, True, False, False, False, False],
        "**/*.md": [True, True, True, False, False, True],
        "sub/**/a.md": [False, True, True, False, False, False],
        "sub/**": [False, True, True, True, False, False],
        "**": [True, True, True, True, True, True],
        "sub/?/*.md": [False, False, True, False, False, False],
        "wiki:*": [False, False, False, False, False, True],
        "a.[mM]d": [True, False, False, False, False, False],
    }
    for pat, exp in expected_by_pat.items():
        got = retrieval_fts_query.eligible_mask(idx_glob, path_glob=pat).tolist()
        assert got == exp, f"Mismatch for pattern {pat!r}: {got} != {exp}"

    # 2. Verify expand_citation_neighbors passes max_df_filter (pruning high-DF common terms)
    cfg = make_test_config(tmp_path / "max_df", chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    for k in range(24):
        extra = "rarequantumtoken" if k < 2 else f"filleraxis{k}"
        (cfg.corpus_root / f"d_{k:02d}.md").write_text(
            f"# Doc {k:02d}\ncommonubiquitousterm {extra} baseline record {k}.\n",
            encoding="utf-8",
        )
    _index_corpus(cfg)
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        cid0 = next(int(idx.chunk_ids[i]) for i in range(idx.size) if idx.rel_path_at(i) == "d_00.md")
        cid1 = next(int(idx.chunk_ids[i]) for i in range(idx.size) if idx.rel_path_at(i) == "d_01.md")
        seen_max_df: list[int | None] = []
        orig_ls = retrieval_neighbors.lexical_search

        def spy_lex(*args: Any, **kwargs: Any) -> list[tuple[int, float]]:
            seen_max_df.append(kwargs.get("max_df_filter"))
            return orig_ls(*args, **kwargs)

        monkeypatch.setattr(retrieval_neighbors, "lexical_search", spy_lex)
        nbs = expand_citation_neighbors(idx, cid0, corpus_root=cfg.corpus_root, conn=ro_conn, top_k=5)
        assert seen_max_df == [max(8, idx.size // 2)]
        assert nbs[0][0] == cid1


def test_cosine_overshoot_clamped_and_preserves_citation_diffusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    cfg = make_test_config(tmp_path / "overshoot", chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    for i in range(6):
        (cfg.corpus_root / f"d_{i}.md").write_text(
            f"# Decoy Topic {i}\nUnrelated background decoy paragraph {i}.\n", encoding="utf-8"
        )
    (cfg.corpus_root / "bridge.md").write_text(
        "# Bridge Entry\nSee TargetEntryDoc for exact details.\n", encoding="utf-8"
    )
    (cfg.corpus_root / "target.md").write_text(
        "# TargetEntryDoc\nCanonical orthogonal payload zeta.\n", encoding="utf-8"
    )
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        pos_decoy = next(i for i in range(idx.size) if idx.rel_path_at(i) == "d_0.md")
        pos_bridge = next(i for i in range(idx.size) if idx.rel_path_at(i) == "bridge.md")
        pos_target = next(i for i in range(idx.size) if idx.rel_path_at(i) == "target.md")
        cid_target = int(idx.chunk_ids[pos_target])

        def _overshoot_cosines(
            _conn: Any, cur_idx: Any, q_hat: Any, _vc: Any, **_kwargs: Any
        ) -> tuple[NDArray[np.float32], None]:
            _ = q_hat
            cos = np.zeros(cur_idx.size, dtype=np.float32)
            cos[pos_decoy] = 1.05
            cos[pos_bridge] = 0.85
            return cos, None

        monkeypatch.setattr(retrieval_search, "compute_stage1_cosines", _overshoot_cosines)
        res = search_index(
            idx,
            topic_embed(["Bridge Entry query"], dim=idx.dim)[0],
            query_text="Bridge Entry query",
            conn=ro,
            top_k=5,
        )
        ranked_cids = [cid for cid, _ in res.ranked]
        assert cid_target in ranked_cids[:5], f"Expected cited target in top-5, got {ranked_cids[:5]}"


def test_prepare_query_vector_svd_deflation_and_large_float32_norm() -> None:
    dim = 64
    idx = replace(empty_retrieval_index(), dim=dim, mean_vec=np.zeros(dim, dtype=np.float32))

    # (a1) Rank-deficient duplicate exclude_vecs must still deflate all distinct excluded axes
    excl_dup = np.zeros((3, dim), dtype=np.float32)
    excl_dup[0, 0] = 1.0
    excl_dup[1, 0] = 1.0
    excl_dup[2, 1] = 1.0
    q = np.zeros(dim, dtype=np.float32)
    q[0] = 1.0
    q[1] = 2.0
    q[2] = 3.0
    q_defl_dup = prepare_query_vector(idx, q, exclude_vecs=excl_dup)
    assert abs(float(q_defl_dup[0])) < 1e-6
    assert abs(float(q_defl_dup[1])) < 1e-6
    assert np.isclose(float(np.linalg.norm(q_defl_dup)), 1.0, atol=1e-6)
    assert float(q_defl_dup[2]) > 0.999

    # (a2) Leading zero row in exclude_vecs must not drop subsequent valid exclusions
    excl_zero = np.zeros((2, dim), dtype=np.float32)
    excl_zero[1, 0] = 1.0
    q2 = np.zeros(dim, dtype=np.float32)
    q2[0] = 3.0
    q2[3] = 4.0
    q_defl_zero = prepare_query_vector(idx, q2, exclude_vecs=excl_zero)
    assert abs(float(q_defl_zero[0])) < 1e-6
    assert np.isclose(float(np.linalg.norm(q_defl_zero)), 1.0, atol=1e-6)
    assert float(q_defl_zero[3]) > 0.999

    # (b) Large finite float32 query (1e20) must not overflow norm to inf and collapse to zero
    q_large = np.zeros(dim, dtype=np.float32)
    q_large[0] = np.float32(1e20)
    q_large[1] = np.float32(1e20)
    q_unit = prepare_query_vector(idx, q_large)
    assert np.all(np.isfinite(q_unit))
    assert np.isclose(float(np.linalg.norm(q_unit)), 1.0, atol=1e-6)
    expected_xy = np.full(2, 1.0 / math.sqrt(2.0), dtype=np.float32)
    assert np.allclose(q_unit[:2], expected_xy, atol=1e-6)


def test_search_result_and_slip_query_gaps(tmp_path: Path) -> None:
    import yaw.retrieval.ranking as retrieval_ranking
    from yaw.core import ChunkPointer, HydratedPassage
    from yaw.retrieval import dump_recall_json, format_passages_text
    from yaw.wiki import WikiCardSource, write_wiki_card

    gap_root = tmp_path / "query_gaps"
    cfg = make_test_config(
        gap_root,
        wiki_root=gap_root / ".yaw" / "wiki",
        chunk_size=300,
        chunk_overlap=0,
        min_chunk_size=10,
    )
    assert cfg.corpus_root is not None and cfg.db_path is not None and cfg.wiki_root is not None
    cfg.corpus_root.mkdir(parents=True)
    cfg.wiki_root.mkdir(parents=True)
    # 10 primary chunks -> d_q = max(8, n_eff // 2); "commonword" in all 10 chunks is oversized (df > d_q),
    # while "zircaloy" appears only in doc_09 (outside top_k=1) and "quasarzx" is absent everywhere.
    (cfg.corpus_root / "doc_00.md").write_text(
        "# Primary Valve\ncommonword orbital booster calibration valve holds 42 bar.\n",
        encoding="utf-8",
    )
    for k in range(1, 9):
        (cfg.corpus_root / f"doc_{k:02d}.md").write_text(
            f"# Aux {k}\ncommonword basalt limestone sample {k} without target terms.\n",
            encoding="utf-8",
        )
    (cfg.corpus_root / "doc_09.md").write_text(
        "# Zircon Node\ncommonword zircaloy cladding note.\n",
        encoding="utf-8",
    )
    write_wiki_card(
        cfg.wiki_root,
        "wiki-only-note",
        "Wiki Only Synthesis",
        "commonword wikionlytoken orbital booster calibration summary.",
        sources=[WikiCardSource(rel_path="doc_00.md", start_line=1, end_line=2, source_hash="0" * 64)],
    )
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        q1d = _EMBED_64(["orbital booster calibration valve"])[0]

        # 1. Fully covered query omits query_gaps / gaps: and never emits alpha_rem_sq/lex_cov_frac
        res_cov = search_index(idx, q1d, query_text="orbital booster", conn=ro, top_k=2)
        assert not hasattr(res_cov, "alpha_rem_sq") and not hasattr(res_cov, "lex_cov_frac")
        assert res_cov.uncovered_terms == () and res_cov.absent_terms == ()
        cov_passages = hydrate_ranked_passages(
            idx, res_cov.ranked, cfg.corpus_root, conn=ro, top_k=2, wiki_root=cfg.wiki_root
        )
        cov_payload = build_recall_payload(cov_passages, index=idx, search_result=res_cov)
        assert "query_gaps" not in cov_payload
        assert "alpha_rem_sq" not in cov_payload and "lex_cov_frac" not in cov_payload
        cov_txt = format_recall_text(cov_payload)
        assert "gaps:" not in cov_txt and "alpha_rem_sq" not in cov_txt and "lex_cov_frac" not in cov_txt
        assert format_passages_text(cov_passages, index=idx, search_result=res_cov) == cov_txt

        # 2. Uncovered corpus term + absent term + oversized stopword ("commonword" must NOT appear in not_in_corpus)
        res_gap = search_index(
            idx, q1d, query_text="commonword orbital zircaloy quasarzx", conn=ro, top_k=1, include_wiki=False
        )
        assert "zircaloy" in res_gap.uncovered_terms
        assert res_gap.absent_terms == ("quasarzx",)
        assert "commonword" not in res_gap.absent_terms

        gap_passages = hydrate_ranked_passages(idx, res_gap.ranked, cfg.corpus_root, conn=ro, top_k=1)
        gap_payload = build_recall_payload(gap_passages, index=idx, search_result=res_gap)
        assert gap_payload["query_gaps"] == {
            "in_corpus_not_shown": list(res_gap.uncovered_terms),
            "not_in_corpus": ["quasarzx"],
        }
        assert json.loads(dump_recall_json(gap_payload))["query_gaps"] == gap_payload["query_gaps"]
        gap_txt = format_recall_text(gap_payload)
        assert gap_txt.splitlines()[1] == (
            f"gaps: in corpus (not shown): {', '.join(res_gap.uncovered_terms)} | not in corpus: quasarzx"
        )
        assert format_passages_text(gap_passages, index=idx, search_result=res_gap) == gap_txt

        # 3. include_wiki=False marks a term that only hits a filtered-out wiki card as uncovered
        res_nowiki = search_index(idx, q1d, query_text="orbital wikionlytoken", conn=ro, top_k=2, include_wiki=False)
        assert "wikionlytoken" in res_nowiki.uncovered_terms
        assert "wikionlytoken" not in res_nowiki.absent_terms

    # 4. Sparse empty results stays {"results": []} even when SearchResult carries gap tuples
    ptr = ChunkPointer(chunk_id=1, rel_path="a.md", source_hash="0" * 64, start_line=1, end_line=1)
    hp = HydratedPassage(ptr, "text", 0.5)
    sr_gap = SearchResult(
        ranked=((1, 0.5),),
        log_bf=1.2,
        max_chunk_score=0.5,
        top1_cosine=0.5,
        d_eff=4.0,
        n_candidates=1,
        coverage=0.8,
        uncovered_terms=("zircaloy",),
        absent_terms=("quasarzx",),
    )
    assert format_passages_text((hp,), search_result=sr_gap) == format_recall_text(
        build_recall_payload((hp,), search_result=sr_gap)
    )
    empty_sr_fin = SearchResult((), -math.inf, 0.0, 0.0, 2.0, 0, uncovered_terms=("x",), absent_terms=("y",))
    assert build_recall_payload((), search_result=empty_sr_fin) == {"results": []}

    from yaw.retrieval.forest import ExplanatoryForest

    zeros = np.zeros(idx.size, dtype=np.float32)
    empty_sr = retrieval_ranking.assemble_search_result(
        idx,
        np.ones(idx.size, dtype=bool),
        idx.size,
        zeros,
        zeros,
        zeros,
        zeros,
        None,
        (),
        (),
        ExplanatoryForest((), 0, True, (), ()),
        top_k=3,
        pool_k=3,
        include_wiki=True,
    )
    assert empty_sr.uncovered_terms == () and empty_sr.absent_terms == ()


def test_hrss_frontier_ray_pursuit_and_eligible_mask(tmp_path: Path) -> None:
    cfg, idx, q1d = _build_hub_corpus(tmp_path / "d1_bridge")
    assert cfg.db_path is not None
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        res_full = search_index(idx, q1d, query_text="telemetry", conn=ro, top_k=4, pool_k=4)
        assert len(res_full.ranked) == 4
        assert all(math.isfinite(sc) for _, sc in res_full.ranked)

        masked = search_index(idx, q1d, query_text="telemetry", conn=ro, top_k=3, path_glob="hub*.md")
        masked_paths = {idx.rel_path_at(p) for cid, _ in masked.ranked if (p := idx.pos_of(cid)) is not None}
        assert masked_paths <= {"hub.md"}

        p_bridge = next(i for i in range(idx.size) if idx.rel_path_at(i) != idx.rel_path_at(0))
        cid_bridge = int(idx.chunk_ids[p_bridge])
        res_excl = search_index(
            idx, q1d, query_text="telemetry", conn=ro, top_k=4, masked_rel_paths=(idx.rel_path_at(p_bridge),)
        )
        assert all(cid != cid_bridge for cid, _ in res_excl.ranked)


def test_frontier_tiebreak_and_distinct_ordering() -> None:
    n_tot, dim = 80, 64
    idx_big = replace(
        empty_retrieval_index(),
        chunk_ids=np.arange(1000, 1000 + n_tot, dtype=np.int64),
        path_idx=np.arange(n_tot, dtype=np.uint32),
        distinct_paths=tuple(f"d_{i}.md" for i in range(n_tot)),
        dim=dim,
        mean_vec=np.zeros(dim, dtype=np.float32),
        d_eff=16.0,
    )
    scores = np.full(n_tot, 1.0, dtype=np.float32)
    elig_pos = np.arange(1, n_tot, dtype=np.intp)
    scores[0] = 99.0
    scores[75] = 2.5
    selected = retrieval_ranking.select_frontier_positions(idx_big, scores, elig_pos, 10, all_elig=False)
    assert selected[0] == 75 and 0 not in selected and len(selected) == 10

    ordered = retrieval_ranking.select_distinct_or_top_frontier(
        idx_big, scores, np.array([1, 2, 75], dtype=np.intp), 3, all_elig=False
    )
    assert ordered == [75, 1, 2]


def test_1b_backfill_sees_unprobed_multicluster_ivf_hop2_targets(tmp_path: Path) -> None:
    topics = (
        ("alpha",),
        ("probed",),
        ("seed_anchor",),
        ("beta", "bridge"),
        ("gamma", "delta"),
        ("hop2",),
        ("farx",),
        ("fary",),
        *((f"near{k}",) for k in range(15)),
        *((f"theta{m}",) for m in range(12)),
    )
    emb = functools.partial(topic_embed, dim=64, topics=topics, weight=3.0, noise_scale=0.002)
    cfg = make_test_config(tmp_path / "ivf_1b", chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)

    (cfg.corpus_root / "seed_a.md").write_text(
        "# Seed Alpha\nalpha probed seed_anchor referencing Bridge Beta.\n", encoding="utf-8"
    )
    (cfg.corpus_root / "bridge_b.md").write_text(
        "# Bridge Beta\nbeta bridge citing Hop Two Target.\n", encoding="utf-8"
    )
    (cfg.corpus_root / "hop2_target.md").write_text(
        "# Hop Two Target\nalpha probed gamma delta hop2 farx fary resolution payload.\n", encoding="utf-8"
    )
    for k in range(15):
        for i in range(8):
            (cfg.corpus_root / f"near_{k}_{i}.md").write_text(
                f"# Near {k} {i}\nalpha probed near{k} subtopic note {i}.\n", encoding="utf-8"
            )
    for m in range(12):
        for i in range(10):
            (cfg.corpus_root / f"theta_{m}_{i}.md").write_text(
                f"# Theta {m} {i}\ntheta{m} unrelated archive note {i}.\n", encoding="utf-8"
            )
    for i in range(15):
        (cfg.corpus_root / f"far_hop2_{i}.md").write_text(
            f"# Far {i}\nalpha probed gamma delta hop2 farx fary filler note {i}.\n", encoding="utf-8"
        )
    _index_corpus(cfg, embed_fn=emb)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        assert idx.ivf_index is not None and idx.ivf_index.default_nprobe < idx.ivf_index.num_clusters
        p_hop2 = next(i for i in range(idx.size) if idx.rel_path_at(i) == "hop2_target.md")
        q_raw = emb(["alpha probed seed_anchor"])[0]
        elig = retrieval_fts_query.eligible_mask(idx)
        q_hat = prepare_query_vector(idx, q_raw)
        q_cos_stage1, _ = retrieval_diffusion.compute_stage1_cosines(
            ro, idx, q_hat, {}, elig=elig, n_eff=idx.size, strict=True
        )
        st1 = retrieval_search._run_stage1_evidence(
            ro, idx, q_raw, "alpha probed seed_anchor", elig, [], idx.size, elig, True, True, {}, True
        )
        q_cos_steer = st1[13]
        assert float(q_cos_stage1[p_hop2]) == 0.0
        assert float(q_cos_steer[p_hop2]) > 0.0
        assert idx.diffusion_ops is not None and idx.diffusion_ops.d_own is not None
        c_qd = idx.diffusion_ops.d_own.T @ q_cos_steer
        assert float(c_qd[int(idx.path_idx[p_hop2])]) > 0.0

        res = search_index(idx, q_raw, query_text="alpha probed seed_anchor", conn=ro, top_k=10)
        assert math.isfinite(res.log_bf)
        assert any(idx.rel_path_at(p) == "seed_a.md" for cid, _ in res.ranked if (p := idx.pos_of(cid)) is not None)


def test_qtrefs_multi_entity_hilbert_diffusion_lifts_both_hop2_targets(tmp_path: Path) -> None:
    topics = (
        ("compare", "bridge"),
        ("entity", "one"),
        ("entity", "two"),
        ("omega", "one"),
        ("omega", "two"),
    )
    emb = functools.partial(topic_embed, dim=64, topics=topics, weight=3.0, noise_scale=0.002)
    cfg = make_test_config(tmp_path / "qtrefs_multi", chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)

    (cfg.corpus_root / "entity_one.md").write_text(
        "# Entity One\nEntity One overview citing Target One.\n", encoding="utf-8"
    )
    (cfg.corpus_root / "entity_two.md").write_text(
        "# Entity Two\nEntity Two overview citing Target Two.\n", encoding="utf-8"
    )
    (cfg.corpus_root / "target_one.md").write_text("# Target One\nomega one hop two payload.\n", encoding="utf-8")
    (cfg.corpus_root / "target_two.md").write_text("# Target Two\nomega two hop two payload.\n", encoding="utf-8")
    for i in range(12):
        (cfg.corpus_root / f"bg_{i}.md").write_text(
            f"# Shared Note {i}\ncompare bridge background entry {i}.\n", encoding="utf-8"
        )
    _index_corpus(cfg, embed_fn=emb)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        q_text = "Compare Entity One and Entity Two"
        q_raw = emb(["compare"])[0]
        elig = retrieval_fts_query.eligible_mask(idx)
        st1 = retrieval_search._run_stage1_evidence(
            ro, idx, q_raw, q_text, elig, [], idx.size, elig, True, True, {}, True
        )
        assert len(st1[5]) >= 2
        res = search_index(idx, q_raw, query_text=q_text, conn=ro, top_k=6, include_wiki=False)
        top6_paths = [idx.rel_path_at(p) for cid, _ in res.ranked[:6] if (p := idx.pos_of(cid)) is not None]
        assert {"entity_one.md", "entity_two.md", "target_one.md", "target_two.md"} <= set(top6_paths)


def test_hop0_rank1_root_stability_against_diffused_hub(tmp_path: Path) -> None:

    topics = (("rare", "entity"), ("broad", "hub"), ("spoke", "link"))
    emb = functools.partial(topic_embed, dim=64, topics=topics, weight=3.0, noise_scale=0.002)
    cfg = make_test_config(tmp_path / "hop0_root", chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)

    (cfg.corpus_root / "exact_entity.md").write_text(
        "# Exact Entity\nrare entity exact match specification.\n", encoding="utf-8"
    )
    spoke_refs = ", ".join(f"Spoke {i}" for i in range(6))
    (cfg.corpus_root / "broad_hub.md").write_text(
        f"# Broad Hub\nentity overview connecting {spoke_refs}.\n", encoding="utf-8"
    )
    for i in range(6):
        (cfg.corpus_root / f"spoke_{i}.md").write_text(
            f"# Spoke {i}\nspoke link note {i} referencing Broad Hub.\n", encoding="utf-8"
        )
    _index_corpus(cfg, embed_fn=emb)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        q_raw = emb(["rare entity"])[0]
        res = search_index(idx, q_raw, query_text="rare entity", conn=ro, top_k=5, include_wiki=False)
        p_top1 = idx.pos_of(res.ranked[0][0])
        assert p_top1 is not None and idx.rel_path_at(p_top1) == "exact_entity.md"

    e_sup_up = np.array([10.0, 5.0, 1.0], dtype=np.float32)
    sfn = np.array([0.05, 1.0, 0.8], dtype=np.float32)
    comb_hub = retrieval_search._compute_comb_rank_field(
        e_sup_up,
        10.0,
        sfn,
        np.array([False, False, False]),
        np.zeros(3),
        np.array([False, False, False]),
        include_wiki=False,
    )
    assert float(comb_hub[0]) > float(comb_hub[1])
    comb_wiki_top = retrieval_search._compute_comb_rank_field(
        e_sup_up,
        10.0,
        sfn,
        np.array([False, False, True]),
        np.array([0.0, 0.0, 1.0]),
        np.array([False, False, False]),
        include_wiki=False,
    )
    assert float(comb_wiki_top[2]) > float(comb_wiki_top[0])


def test_stage1_rare_lexical_unprobed_ivf_entity_backfill_wins_rank1(tmp_path: Path) -> None:
    topics = (
        ("alpha",),
        ("probed",),
        ("farx",),
        ("fary",),
        ("farz",),
        *((f"near{k}",) for k in range(15)),
        *((f"theta{m}",) for m in range(12)),
    )
    emb = functools.partial(topic_embed, dim=64, topics=topics, weight=3.0, noise_scale=0.002)
    cfg = make_test_config(tmp_path / "rare_lex_1b", chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)

    (cfg.corpus_root / "rare_gold.md").write_text(
        "# Rare Gold\nalpha probed farx fary farz zqzqrareentity zqzqraretoken2 resolution payload.\n",
        encoding="utf-8",
    )
    for k in range(15):
        for i in range(8):
            (cfg.corpus_root / f"near_{k}_{i}.md").write_text(
                f"# Near {k} {i}\nalpha probed near{k} subtopic note {i}.\n", encoding="utf-8"
            )
    for m in range(12):
        for i in range(10):
            (cfg.corpus_root / f"theta_{m}_{i}.md").write_text(
                f"# Theta {m} {i}\ntheta{m} unrelated commonword archive note {i}.\n", encoding="utf-8"
            )
    for i in range(18):
        (cfg.corpus_root / f"far_fill_{i}.md").write_text(
            f"# Far {i}\nalpha probed farx fary farz filler note {i}.\n", encoding="utf-8"
        )
    _index_corpus(cfg, embed_fn=emb)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        assert idx.ivf_index is not None and idx.ivf_index.default_nprobe < idx.ivf_index.num_clusters
        p_gold = next(i for i in range(idx.size) if idx.rel_path_at(i) == "rare_gold.md")
        p_common = next(i for i in range(idx.size) if idx.rel_path_at(i) == "theta_0_0.md")
        q_raw = emb(["alpha probed"])[0]
        q_text = "alpha probed zqzqrareentity zqzqraretoken2 commonword"
        elig = retrieval_fts_query.eligible_mask(idx)
        q_cos_stage1, probed_orig = retrieval_diffusion.compute_stage1_cosines(
            ro, idx, prepare_query_vector(idx, q_raw), {}, elig=elig, n_eff=idx.size, strict=True
        )
        assert probed_orig is not None and p_gold not in set(probed_orig.tolist())

        st1 = retrieval_search._run_stage1_evidence(
            ro, idx, q_raw, q_text, elig, [], idx.size, elig, True, True, {}, True
        )
        q_cos_up = st1[12]
        assert float(q_cos_stage1[p_gold]) == 0.0
        assert float(q_cos_up[p_gold]) > 0.0
        cap_lex = max(32, 2 * math.ceil(math.sqrt(idx.size)))
        probed_set = set(probed_orig.tolist())
        unprobed_common = [
            i for i in range(idx.size) if idx.rel_path_at(i).startswith("theta_") and i not in probed_set
        ]
        assert len(unprobed_common) > cap_lex
        backfilled_common = [i for i in unprobed_common if float(q_cos_up[i]) != 0.0]
        assert len(backfilled_common) <= cap_lex
        assert len(backfilled_common) < len(unprobed_common)
        assert float(q_cos_stage1[p_common]) == 0.0

        res = search_index(idx, q_raw, query_text=q_text, conn=ro, top_k=5, include_wiki=False)
        top1_pos = idx.pos_of(res.ranked[0][0])
        assert top1_pos == p_gold


def test_stage1_moderate_df_conjunction_unprobed_ivf_backfill_wins_rank1(tmp_path: Path) -> None:
    dim = 64
    basis = np.eye(dim, dtype=np.float32)
    rng = np.random.default_rng(2026)
    e_facet = basis[63]
    doc_vecs: dict[str, NDArray[np.float32]] = {}

    def _unit(v: NDArray[np.float32]) -> NDArray[np.float32]:
        return (v / max(float(np.linalg.norm(v)), 1e-12)).astype(np.float32, copy=False)

    gold_vec = _unit(0.66 * basis[54] + 0.75 * e_facet)

    def _embed(texts: list[str]) -> NDArray[np.float32]:
        rows: list[NDArray[np.float32]] = []
        for t in texts:
            if "exact conjunction" in t:
                rows.append(gold_vec)
            else:
                matched = next((v for key, v in doc_vecs.items() if key in t), None)
                rows.append(e_facet if matched is None else matched)
        return np.vstack(rows).astype(np.float32, copy=False)

    cfg = make_test_config(tmp_path / "mod_df_lex", chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)

    mod_tokens = ("modtoka", "modtokb", "modtokc")
    (cfg.corpus_root / "z_mod_gold.md").write_text(
        "# Gold Record\nexact conjunction modtoka modtokb modtokc resolution payload.\n",
        encoding="utf-8",
    )

    for cl in range(55):
        nd = 5 if cl < 24 else (14 if cl == 54 else 4)
        for i in range(nd):
            noise = rng.standard_normal(dim).astype(np.float32) * 0.01
            if cl < 24:
                vec = _unit(0.81 * basis[cl] + 0.59 * e_facet + noise)
                body = f"probed cluster {cl} entry {i} summary."
            else:
                vec = _unit(basis[cl] + noise)
                ta = " modtoka" if 24 <= cl < 40 else ""
                tb = " modtokb" if 32 <= cl < 48 else ""
                tc = " modtokc" if 40 <= cl < 54 else ""
                body = f"archive{ta} block {cl}{tb} entry {i}{tc}."
            (cfg.corpus_root / f"c_{cl:02d}_{i:02d}.md").write_text(f"# Cluster {cl} {i}\n{body}\n", encoding="utf-8")
            doc_vecs[body] = vec

    _index_corpus(cfg, embed_fn=_embed)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        assert idx.ivf_index is not None and idx.ivf_index.default_nprobe < idx.ivf_index.num_clusters
        p_gold = next(i for i in range(idx.size) if idx.rel_path_at(i) == "z_mod_gold.md")
        q_raw = e_facet.copy()
        q_text = " ".join(mod_tokens)
        elig = retrieval_fts_query.eligible_mask(idx)
        q_cos_stage1, probed_orig = retrieval_diffusion.compute_stage1_cosines(
            ro, idx, prepare_query_vector(idx, q_raw), {}, elig=elig, n_eff=idx.size, strict=True
        )
        assert probed_orig is not None and p_gold not in set(probed_orig.tolist())
        assert float(q_cos_stage1[p_gold]) == 0.0

        st1 = retrieval_search._run_stage1_evidence(
            ro, idx, q_raw, q_text, elig, [], idx.size, elig, True, True, {}, True
        )
        anchor_postings, q_trefs, lex_n, f0_pos, q_cos_up = st1[4], st1[5], st1[7], st1[9], st1[12]
        df_cap = max(8, math.ceil(math.sqrt(idx.size)))
        assert len(q_trefs) == 0
        assert len(anchor_postings) == len(mod_tokens)
        assert all(int(pts.size) > df_cap for _, pts in anchor_postings)
        assert float(lex_n[p_gold]) > float(np.max(np.delete(lex_n, p_gold)))
        assert float(q_cos_up[p_gold]) > 0.0
        assert p_gold in f0_pos

        res = search_index(idx, q_raw, query_text=q_text, conn=ro, top_k=5, include_wiki=False)
        assert idx.pos_of(res.ranked[0][0]) == p_gold

        cap_lex = max(32, 2 * math.ceil(math.sqrt(idx.size)))
        unprobed_elig = np.flatnonzero(elig & ~np.isin(np.arange(idx.size), probed_orig))
        assert unprobed_elig.size > cap_lex
        lex_tied = np.zeros(idx.size, dtype=np.float64)
        lex_tied[unprobed_elig] = 1.0
        lex_tied[int(unprobed_elig[-1])] = 2.0
        q_hat = prepare_query_vector(idx, q_raw)
        unit_cache = {p: np.eye(idx.dim, dtype=np.float32)[0] for p in range(idx.size)}

        cos_asc = np.full(idx.size, -9.0, dtype=np.float32)
        retrieval_search._backfill_lex_cosines(
            ro, idx, q_hat, cos_asc, probed_orig, lex_tied, elig, idx.size, True, dict(unit_cache), True
        )
        expected_asc = sorted(unprobed_elig.tolist(), key=lambda p: (-lex_tied[p], int(idx.chunk_ids[p])))[:cap_lex]
        assert set(np.flatnonzero(cos_asc > -8.0).tolist()) == set(expected_asc)

        idx_rev_cid = replace(idx, chunk_ids=idx.chunk_ids[::-1].copy())
        cos_rev = np.full(idx.size, -9.0, dtype=np.float32)
        retrieval_search._backfill_lex_cosines(
            ro, idx_rev_cid, q_hat, cos_rev, probed_orig, lex_tied, elig, idx.size, True, dict(unit_cache), True
        )
        expected_rev = sorted(unprobed_elig.tolist(), key=lambda p: (-lex_tied[p], int(idx_rev_cid.chunk_ids[p])))[
            :cap_lex
        ]
        assert set(np.flatnonzero(cos_rev > -8.0).tolist()) == set(expected_rev)
        assert set(expected_asc) != set(expected_rev)


def test_forest_root_kron_conductance_lifts_direct_hop2_bridge_above_distractor(tmp_path: Path) -> None:
    from yaw.retrieval.forest import fit_explanatory_forest

    topics = (("alpha",), ("exact",), ("dist",), ("bridge",), ("gamma",), ("delta",), ("theta",))
    emb = functools.partial(topic_embed, dim=64, topics=topics, weight=3.0, noise_scale=0.002)
    cfg = make_test_config(tmp_path / "kroot_hop2", chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)

    (cfg.corpus_root / "root.md").write_text(
        "# Root Entity\nalpha exact resolution referencing Bridge Target.\n", encoding="utf-8"
    )
    (cfg.corpus_root / "bridge.md").write_text(
        "# Bridge Target\nalpha bridge gamma delta unique payload omega.\n", encoding="utf-8"
    )
    (cfg.corpus_root / "dist.md").write_text("# Distractor\nalpha dist unrelated comment.\n", encoding="utf-8")
    for i, tag in enumerate(("gamma", "delta", "theta", "theta", "theta")):
        (cfg.corpus_root / f"bg_{i}.md").write_text(f"# Bg {i}\n{tag} background record {i}.\n", encoding="utf-8")
    _index_corpus(cfg, embed_fn=emb)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        p_root = next(i for i in range(idx.size) if idx.rel_path_at(i) == "root.md")
        p_bridge = next(i for i in range(idx.size) if idx.rel_path_at(i) == "bridge.md")
        p_dist = next(i for i in range(idx.size) if idx.rel_path_at(i) == "dist.md")
        q_raw = emb(["alpha exact"])[0]
        q_hat = prepare_query_vector(idx, q_raw)
        all_pos = list(range(idx.size))
        vec_cache: dict[int, NDArray[np.float32]] = {}
        fetch_point_vectors(ro, idx, all_pos, vec_cache, strict=True)
        assert idx.diffusion_ops is not None
        u_all = np.vstack([vec_cache[i] for i in all_pos]).astype(np.float32)
        steered = retrieval_diffusion.apply_hilbert_steer_ops(idx.diffusion_ops, u_all @ q_hat, idx.d_eff, idx.size)

        sfn = np.zeros(idx.size, dtype=np.float32)
        sfn[p_root] = 1.0
        sfn[p_bridge] = 0.8
        sfn[p_dist] = 0.05
        comb_field = np.zeros(idx.size, dtype=np.float32)
        comb_field[p_root] = 1.0
        comb_field[p_dist] = 0.20
        comb_field[p_bridge] = 0.15
        forest = fit_explanatory_forest(
            idx,
            all_pos,
            q_hat,
            vec_cache,
            (),
            steered,
            n_eff=idx.size,
            sup_field_norm=sfn,
            comb_rank_field=comb_field,
            top_k=5,
            include_wiki=False,
        )
        ranked_order = forest.selected_pos + forest.tail_pos
        assert ranked_order[:2] == (p_root, p_bridge)

        res = search_index(idx, q_raw, query_text="alpha exact", conn=ro, top_k=5, include_wiki=False)
        top2_paths = [idx.rel_path_at(p) for cid, _ in res.ranked[:2] if (p := idx.pos_of(cid)) is not None]
        assert top2_paths == ["root.md", "bridge.md"]


def test_born_transport_squared_gate_no_clamp_and_tref_dedup() -> None:
    vecs = np.eye(3, 64, dtype=np.float32)
    cg = CitationGraph(
        fi=np.array([0, 2, 2, 2], dtype=np.int32),
        fx=np.array([1, 2], dtype=np.int32),
        ri=np.array([0, 0, 1, 2], dtype=np.int32),
        rx=np.array([0, 0], dtype=np.int32),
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
    steered = retrieval_diffusion.apply_hilbert_steer_ops(ops, np.zeros(3, dtype=np.float32), 8.0, 3)

    psi_0 = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    gate_mat = np.array([[0.5, 0.5, 0.5], [0.2, 0.2, 0.2], [0.8, 0.8, 0.8]], dtype=np.float32)

    out_dedup = retrieval_diffusion.transport_superspace_matrix(steered, psi_0, gate_mat, None, 16, n_rays=1)
    out_full = retrieval_diffusion.transport_superspace_matrix(steered, psi_0, gate_mat, None, 16)
    assert np.allclose(out_dedup, out_full, atol=1e-6)
    assert float(out_dedup[2, 0]) > float(out_dedup[1, 0]) * 2.0


def test_h1b_cor_pk_full_pre_zeroing_and_f2_comb_weights() -> None:
    inv_e = math.exp(-1.0)
    rng = np.random.default_rng(7)
    u_base = np.zeros((3, 64), dtype=np.float32)
    u_base[0, 0] = 1.0
    u_base[1, 0] = 0.8
    u_base[1, 1] = 0.6
    u_base[2, 2] = 1.0
    u_f0 = u_base + np.float32(0.01) * rng.standard_normal((3, 64), dtype=np.float32)
    u_f0 /= np.linalg.norm(u_f0, axis=1, keepdims=True)
    e_sup = np.array([4.0, 2.0, 2.0], dtype=np.float32)
    elig = np.ones(3, dtype=bool)
    psi_glob, e_max = retrieval_search._build_h1b_psi_glob(
        e_sup, np.array([0, 1, 2], dtype=np.intp), u_f0, elig, elig, np.arange(3, dtype=np.intp), True, True
    )
    assert e_max == 4.0
    assert float(psi_glob[1]) > float(psi_glob[2])

    psi_acc = np.array(
        [
            [0.8, 0.9, 0.0],
            [0.2, 0.3, 0.1],
            [0.1, 0.0, 0.7],
        ],
        dtype=np.float32,
    )
    idx_small = replace(
        empty_retrieval_index(),
        chunk_ids=np.array([10, 11, 12], dtype=np.int64),
        path_idx=np.array([0, 1, 2], dtype=np.uint32),
        distinct_paths=("d0.md", "d1.md", "d2.md"),
    )
    sfn = retrieval_search._combine_ray_fields(
        idx_small,
        psi_acc,
        ray_seeds=[0],
        ray_energies=[4.0],
        tref_packets=[(np.array([2], dtype=np.intp), 4.0)],
        e_max=4.0,
        ln_n=4.0,
        q_cos_up=np.ones(3, dtype=np.float32),
        lex_n=np.zeros(3, dtype=np.float64),
        elig_nw=elig,
        all_elig_nw=True,
        wiki_bridged=np.zeros(3, dtype=bool),
    )
    p0_peak = 0.8
    exp_ray = inv_e * 1.0 * (p0_peak / 0.9) * np.array([0.0, 0.3, 0.0], dtype=np.float32)
    exp_tref = (4.0 / 8.0) * (p0_peak / 0.7) * np.array([0.0, 0.1, 0.7], dtype=np.float32)
    exp_sfn = np.sqrt(psi_acc[:, 0] ** 2 + exp_ray**2 + exp_tref**2).astype(np.float32)
    assert np.allclose(sfn, exp_sfn, atol=1e-6)

    comb = retrieval_search._compute_comb_rank_field(
        e_sup,
        4.0,
        sfn,
        np.zeros(3, dtype=bool),
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=bool),
        include_wiki=False,
    )
    expected_comb = ((np.float32(2.0) * (e_sup / 4.0) + (sfn / float(sfn.max()))) / np.float32(3.0)).astype(np.float32)
    assert np.allclose(comb, expected_comb, atol=1e-6)


def test_ranking_extract_query_gaps_vectorized_parity() -> None:
    postings = [
        ("Alpha", np.array([1, 4, 9], dtype=np.int32)),
        ("Beta", np.array([2, 6], dtype=np.int32)),
        ("Gamma", np.array([0, 8], dtype=np.int32)),
        ("Beta", np.array([12], dtype=np.int32)),
        ("Delta", np.array([3], dtype=np.int32)),
    ]
    uncov, abs_out = retrieval_ranking.extract_query_gaps(
        [9, 2],
        postings,
        ["alpha", "Omega", "Omega", "Theta"],
    )
    assert uncov == ("Gamma", "Delta")
    assert abs_out == ("Omega", "Theta")

    uncov_empty, abs_empty = retrieval_ranking.extract_query_gaps([], postings, ["Omega"])
    assert uncov_empty == ("Alpha", "Beta", "Gamma", "Delta")
    assert abs_empty == ("Omega",)


def test_f5_clean_comb_rank_field_and_retired_f0_cohort_corroboration() -> None:
    assert not hasattr(retrieval_search, "_corroborate_f0_cohort")
    assert not hasattr(retrieval_search, "_count_f0_inward_citations")

    e_sup = np.array([10.0, 9.0, 5.0, 2.0], dtype=np.float32)
    sfn = np.array([0.2, 0.4, 1.0, 0.8], dtype=np.float32)
    wiki_bridged = np.array([False, False, False, True], dtype=bool)
    e_wiki_rel = np.array([0.0, 0.0, 0.0, 0.95], dtype=np.float64)
    wiki_hit = np.array([False, False, True, False], dtype=bool)

    comb_no_wiki = retrieval_search._compute_comb_rank_field(
        e_sup,
        10.0,
        sfn,
        wiki_bridged,
        e_wiki_rel,
        wiki_hit,
        include_wiki=False,
    )
    exp_nw = np.array(
        [
            (2.0 * 1.0 + 0.2) / 3.0,
            (2.0 * 0.9 + 0.4) / 3.0,
            (2.0 * 0.5 + 1.0) / 3.0,
            (2.0 * 0.95 + 0.8) / 3.0,
        ],
        dtype=np.float32,
    )
    assert np.allclose(comb_no_wiki, exp_nw, atol=1e-6)

    comb_with_wiki = retrieval_search._compute_comb_rank_field(
        e_sup,
        10.0,
        sfn,
        wiki_bridged,
        e_wiki_rel,
        wiki_hit,
        include_wiki=True,
    )
    assert float(comb_with_wiki[3]) < float(comb_with_wiki[2])
    assert math.isclose(float(comb_with_wiki[0]), (2.0 * 1.0 + 0.2) / 3.0, rel_tol=1e-6)


def test_stage5b_prepare_stage1_lex_parity_tx_release_and_overlap2_errors(tmp_path: Path) -> None:
    from yaw.core import ChunkPointer
    from yaw.retrieval import FileCache, Stage1LexPrep, prepare_stage1_lex
    from yaw.retrieval.hydration import warm_file_cache
    from yaw.wiki import WikiCardSource, write_wiki_card

    root = tmp_path / "stage5b_search"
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
    (cfg.corpus_root / "alpha.md").write_text(
        "# Alpha Valve\nOrbital booster zircaloy valve calibration pressure limit is 42 bar.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "beta.md").write_text(
        "# Beta Nozzle\nSee Alpha Valve. Cryogenic helium purge line feeds the orbital booster.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "gamma.md").write_text(
        "# Gamma Telemetry\nBasalt thermal shield sensor log and zircaloy strut notes.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "delta.md").write_text(
        "# Delta Archive\nUnrelated mineral specimen catalog entry four.\n",
        encoding="utf-8",
    )
    write_wiki_card(
        cfg.wiki_root,
        "booster-wiki-bridge",
        "Booster Wiki Bridge",
        "Wiki bridge summary for Alpha Valve orbital booster zircaloy calibration.",
        sources=[WikiCardSource(rel_path="alpha.md", start_line=1, end_line=2, source_hash="0" * 64)],
    )
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        with pytest.raises(ValueError):
            prepare_stage1_lex(ro, empty_retrieval_index(), "orbital booster")

        idx = build_retrieval_index(ro)
        q_text = "Alpha Valve orbital booster zircaloy quasarzx"
        q1d = _EMBED_64(["orbital booster zircaloy valve"])[0]

        for include_wiki in (True, False):
            file_cache: FileCache = {}
            ptr_cache: dict[int, ChunkPointer] = {}
            prep = prepare_stage1_lex(
                ro,
                idx,
                q_text,
                include_wiki=include_wiki,
                corpus_root=cfg.corpus_root,
                wiki_root=cfg.wiki_root,
                strict=False,
                file_cache=file_cache,
                ptr_cache=ptr_cache,
            )
            assert isinstance(prep, Stage1LexPrep)
            assert prep.index_token == (id(idx), id(idx.chunk_ids), id(idx.mean_vec))
            assert ro.in_transaction is False
            assert len(ptr_cache) > 0
            assert len(file_cache) > 0

            for top_k in (None, 5):
                res_ref = search_index(
                    idx,
                    q1d,
                    query_text=q_text,
                    conn=ro,
                    top_k=top_k,
                    corpus_root=cfg.corpus_root,
                    wiki_root=cfg.wiki_root,
                    include_wiki=include_wiki,
                )
                res_prep = search_index(
                    idx,
                    q1d,
                    query_text=q_text,
                    conn=ro,
                    top_k=top_k,
                    corpus_root=cfg.corpus_root,
                    wiki_root=cfg.wiki_root,
                    include_wiki=include_wiki,
                    file_cache=file_cache,
                    ptr_cache=ptr_cache,
                    lex_prep=prep,
                )
                assert res_prep == res_ref

        # Rebuilt RetrievalIndex with matching id(idx) but distinct chunk_ids/mean_vec rejects stale Stage1LexPrep
        idx_rebuilt = build_retrieval_index(ro)
        ref_rebuilt = search_index(
            idx_rebuilt,
            q1d,
            query_text=q_text,
            conn=ro,
            top_k=5,
            corpus_root=cfg.corpus_root,
            wiki_root=cfg.wiki_root,
            include_wiki=False,
        )
        prep_nw = prepare_stage1_lex(ro, idx, q_text, include_wiki=False)
        corrupt_kwargs = {"q_trefs": (), "lex_n": np.zeros_like(prep_nw.lex_n)}
        for bad_token in (
            (id(idx_rebuilt), id(idx.chunk_ids), id(idx_rebuilt.mean_vec)),
            (id(idx_rebuilt), id(idx_rebuilt.chunk_ids), id(idx.mean_vec)),
        ):
            stale_tok_prep = replace(prep_nw, index_token=bad_token, **corrupt_kwargs)
            res_recomputed = search_index(
                idx_rebuilt,
                q1d,
                query_text=q_text,
                conn=ro,
                top_k=5,
                corpus_root=cfg.corpus_root,
                wiki_root=cfg.wiki_root,
                include_wiki=False,
                lex_prep=stale_tok_prep,
            )
            assert res_recomputed == ref_rebuilt
        matching_corrupt_prep = replace(
            prep_nw,
            index_token=(id(idx_rebuilt), id(idx_rebuilt.chunk_ids), id(idx_rebuilt.mean_vec)),
            **corrupt_kwargs,
        )
        res_corrupt = search_index(
            idx_rebuilt,
            q1d,
            query_text=q_text,
            conn=ro,
            top_k=5,
            corpus_root=cfg.corpus_root,
            wiki_root=cfg.wiki_root,
            include_wiki=False,
            lex_prep=matching_corrupt_prep,
        )
        assert res_corrupt != ref_rebuilt

        # Overlap #2 cold seed hydration populates file_cache without pre-warming
        cold_fc: FileCache = {}
        cold_pc: dict[int, ChunkPointer] = {}
        res_cold = search_index(
            idx,
            q1d,
            query_text=q_text,
            conn=ro,
            top_k=3,
            corpus_root=cfg.corpus_root,
            wiki_root=cfg.wiki_root,
            include_wiki=False,
            file_cache=cold_fc,
            ptr_cache=cold_pc,
        )
        assert len(res_cold.ranked) >= 1
        assert len(cold_pc) > 0
        assert len(cold_fc) > 0

        # warm_file_cache deduplicates, skips already-cached keys, and maps missing files to None
        sentinel_fc: FileCache = {"alpha.md": None}
        warmed = warm_file_cache(
            ["alpha.md", "beta.md", "beta.md", "missing_note.md"],
            cfg.corpus_root,
            sentinel_fc,
            path_cache=idx.resolved_path_cache,
            wiki_root=cfg.wiki_root,
        )
        assert warmed is sentinel_fc
        assert sentinel_fc["alpha.md"] is None
        assert sentinel_fc["beta.md"] is not None
        assert sentinel_fc["missing_note.md"] is None

        # Corrupt non-UTF-8 bytes in a seed file fail fast with CONSISTENCY_ERROR in Overlap #2 and warm_file_cache
        first_seed_rel = next(iter(cold_fc))
        assert not first_seed_rel.startswith("wiki:")
        (cfg.corpus_root / first_seed_rel).write_bytes(b"\xff\xfe\xfd\x80")
        with pytest.raises(YawRuntimeError) as exc_warm:
            warm_file_cache([first_seed_rel], cfg.corpus_root, {}, wiki_root=cfg.wiki_root)
        assert exc_warm.value.code == "CONSISTENCY_ERROR"

        with pytest.raises(YawRuntimeError) as exc_overlap2:
            search_index(
                idx,
                q1d,
                query_text=q_text,
                conn=ro,
                top_k=3,
                corpus_root=cfg.corpus_root,
                wiki_root=cfg.wiki_root,
                include_wiki=False,
                strict=False,
                file_cache={},
                ptr_cache={},
            )
        assert exc_overlap2.value.code == "CONSISTENCY_ERROR"


def test_stage5b_speculative_lex_seeds_capped_at_k_seed(tmp_path: Path) -> None:
    from yaw.core import ChunkPointer
    from yaw.retrieval import FileCache, prepare_stage1_lex

    n_docs = 20
    idx_syn = replace(
        empty_retrieval_index(),
        chunk_ids=np.arange(1, n_docs + 1, dtype=np.int64),
        path_idx=np.arange(n_docs, dtype=np.uint32),
        distinct_paths=tuple(f"doc_{i:02d}.md" for i in range(n_docs)),
        dim=8,
        mean_vec=np.zeros(8, dtype=np.float32),
        d_eff=4.0,
    )
    k_seed = max(4, math.ceil(math.log(n_docs + 1.0)))
    assert k_seed == 4

    # (a) Full lex_n + 12 broad q_trefs docs stays capped at k_seed
    lex_full = np.ones(n_docs, dtype=np.float64)
    broad_trefs = tuple((f"Doc {i}", (i,), 2.0, 1) for i in range(12))
    seeds_full = retrieval_search._select_speculative_lex_seeds(
        idx_syn, lex_full, broad_trefs, n_docs, include_wiki=True
    )
    assert len(seeds_full) == k_seed
    assert len({int(idx_syn.path_idx[p]) for p in seeds_full}) == k_seed

    # (b) Partial lex_n (2 docs) preserves lex_n priority and fills remaining k_seed slots with distinct q_trefs docs
    lex_partial = np.zeros(n_docs, dtype=np.float64)
    lex_partial[18] = 3.0
    lex_partial[19] = 2.0
    seeds_part = retrieval_search._select_speculative_lex_seeds(
        idx_syn, lex_partial, broad_trefs, n_docs, include_wiki=True
    )
    assert seeds_part == [18, 19, 0, 1]

    # (c) Empty lex_n + multi-chunk q_trefs prioritizes distinct docs before same-doc chunks within k_seed
    idx_multi = replace(
        empty_retrieval_index(),
        chunk_ids=np.arange(1, 21, dtype=np.int64),
        path_idx=np.array([0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], dtype=np.uint32),
        distinct_paths=tuple(f"d_{i}.md" for i in range(17)),
        dim=8,
        mean_vec=np.zeros(8, dtype=np.float32),
        d_eff=4.0,
    )
    multi_trefs = (
        ("Doc 0", (0, 1, 2, 3), 2.0, 4),
        ("Doc 1", (4,), 2.0, 1),
        ("Doc 2", (5,), 2.0, 1),
        ("Doc 3", (6,), 2.0, 1),
        ("Doc 4", (7,), 2.0, 1),
    )
    seeds_multi = retrieval_search._select_speculative_lex_seeds(
        idx_multi, np.zeros(20, dtype=np.float64), multi_trefs, 20, include_wiki=True
    )
    assert seeds_multi == [0, 4, 5, 6]

    # (d) Real indexed corpus where 12 distinct document titles match q_trefs warms <= k_seed files
    root = tmp_path / "spec_cap"
    cfg = make_test_config(root, chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    for i in range(12):
        (cfg.corpus_root / f"bridge_{i:02d}.md").write_text(
            f"# Bridge {i:02d}\nBridge {i:02d} calibration telemetry note {i:02d}.\n", encoding="utf-8"
        )
    for i in range(12, 20):
        (cfg.corpus_root / f"archive_{i:02d}.md").write_text(
            f"# Archive {i:02d}\nUnrelated mineral log {i:02d}.\n", encoding="utf-8"
        )
    _index_corpus(cfg)
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx_real = build_retrieval_index(ro)
        q_broad = " ".join(f"Bridge {i:02d}" for i in range(12))
        fc: FileCache = {}
        pc: dict[int, ChunkPointer] = {}
        prep_broad = prepare_stage1_lex(
            ro,
            idx_real,
            q_broad,
            include_wiki=True,
            corpus_root=cfg.corpus_root,
            strict=False,
            file_cache=fc,
            ptr_cache=pc,
        )
        assert len(prep_broad.q_trefs) == 12
        real_k_seed = max(4, math.ceil(math.log(idx_real.size + 1.0)))
        assert len(pc) <= real_k_seed
        assert len(fc) <= real_k_seed


def _build_ortho_stage1_corpus(root: Path) -> tuple[YawConfig, Any]:
    def _ortho_embed(texts: list[str]) -> NDArray[np.float32]:
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for i, t in enumerate(texts):
            tl = t.casefold()
            if "entity alpha" in tl:
                out[i, 0] = 1.0
            elif "entity beta" in tl:
                out[i, 1] = 1.0
            elif "filler 0" in tl:
                out[i, 2] = 1.0
            else:
                slot = 3 + (sum(ord(ch) for ch in tl) % 5)
                out[i, slot] = 1.0
        return out

    cfg = make_test_config(root, chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "entity_alpha.md").write_text(
        "# Entity Alpha\nPrimary turbine calibration record.\n", encoding="utf-8"
    )
    (cfg.corpus_root / "entity_beta.md").write_text(
        "# Entity Beta\nSubsurface thermal coupler datasheet.\n", encoding="utf-8"
    )
    (cfg.corpus_root / "entity_beta_dup.md").write_text(
        "# Entity Beta Twin\nAux thermal coupler backup datasheet.\n", encoding="utf-8"
    )
    for k in range(5):
        (cfg.corpus_root / f"filler_{k}.md").write_text(
            f"# Filler {k}\nStandard basalt baseline entry {k}.\n", encoding="utf-8"
        )
    _index_corpus(cfg, embed_fn=_ortho_embed)
    return cfg, _ortho_embed


def test_stage1_maxpool_compute_cosines_and_search_index_facet_rescue(tmp_path: Path) -> None:
    cfg, _ = _build_ortho_stage1_corpus(tmp_path / "p2c_stage1")
    assert cfg.db_path is not None
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        assert idx.ivf_index is not None
        pos_by_path = {idx.rel_path_at(p): p for p in range(idx.size)}
        pos_alpha = pos_by_path["entity_alpha.md"]
        pos_beta = pos_by_path["entity_beta.md"]
        pos_beta_dup = pos_by_path["entity_beta_dup.md"]
        cid_beta = int(idx.chunk_ids[pos_beta])
        cid_beta_dup = int(idx.chunk_ids[pos_beta_dup])

        e0, e1, e2 = (np.zeros(64, dtype=np.float32) for _ in range(3))
        e0[0], e1[1], e2[2] = 1.0, 1.0, 1.0
        q0_hat = prepare_query_vector(idx, e0)
        q1_hat = prepare_query_vector(idx, e1)
        rays = np.ascontiguousarray(np.vstack([q0_hat, q1_hat]), dtype=np.float32)

        # 1. compute_stage1_cosines 2D max-pool on IVF path + union probed IDs
        cos_0, pr_0 = compute_stage1_cosines(ro, idx, q0_hat, {})
        cos_1, pr_1 = compute_stage1_cosines(ro, idx, q1_hat, {})
        cos_2d, pr_2d = compute_stage1_cosines(ro, idx, rays, {})
        assert cos_2d.shape == (idx.size,)
        assert np.allclose(cos_2d, np.maximum(cos_0, cos_1), atol=1e-6)
        assert pr_0 is not None and pr_1 is not None and pr_2d is not None
        assert np.array_equal(pr_2d, np.unique(np.concatenate([pr_0, pr_1])))

        # 2. compute_stage1_cosines 2D max-pool on <f2> fallback + elig filtering
        elig_sub = np.zeros(idx.size, dtype=bool)
        elig_sub[pos_alpha] = True
        elig_sub[pos_beta] = True
        cos_f2, pr_f2 = compute_stage1_cosines(ro, idx, rays, {}, elig=elig_sub, n_eff=2)
        assert pr_f2 is not None and np.array_equal(pr_f2, np.flatnonzero(elig_sub))
        exact_rays = compute_exact_cosines(ro, idx, rays, {}, np.flatnonzero(elig_sub))
        assert np.allclose(cos_f2, exact_rays.max(axis=0), atol=1e-6)
        assert float(cos_f2[pos_beta_dup]) == 0.0

        # 3. search_index with facet_q_vecs rescues orthogonal Entity Beta missed by single q_hat
        res_single = search_index(idx, e0, query_text="calibration record", conn=ro, top_k=3)
        res_facet = search_index(idx, e0, query_text="calibration record", conn=ro, top_k=3, facet_q_vecs=[e1])
        cids_single = [cid for cid, _ in res_single.ranked]
        cids_facet = [cid for cid, _ in res_facet.ranked]
        assert int(idx.chunk_ids[pos_alpha]) in cids_single
        assert cid_beta not in cids_single[:2]
        assert cid_beta in cids_facet[:2]

        # 4. exclude_chunk_ids orthogonalization is applied to facet_q_vecs
        composite_facet = (e1 + 0.5 * e2).astype(np.float32)
        res_unexcluded = search_index(
            idx, e0, query_text="calibration record", conn=ro, top_k=4, facet_q_vecs=[composite_facet]
        )
        res_excluded = search_index(
            idx,
            e0,
            query_text="calibration record",
            conn=ro,
            top_k=4,
            exclude_chunk_ids=[cid_beta],
            facet_q_vecs=[composite_facet],
        )
        rank_unexcluded = [cid for cid, _ in res_unexcluded.ranked]
        rank_excluded = [cid for cid, _ in res_excluded.ranked]
        assert cid_beta_dup in rank_unexcluded[:3]
        assert cid_beta not in rank_excluded
        cid_filler0 = int(idx.chunk_ids[pos_by_path["filler_0.md"]])
        assert cid_filler0 in rank_excluded
        if cid_beta_dup in rank_excluded:
            assert rank_excluded.index(cid_filler0) < rank_excluded.index(cid_beta_dup)


def test_stage1_2d_ray_guards_and_invalid_facet_q_vecs(tmp_path: Path) -> None:
    cfg, _ = _build_ortho_stage1_corpus(tmp_path / "p2c_guards")
    assert cfg.db_path is not None
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        assert idx.ivf_index is not None
        pos_beta_dup = {idx.rel_path_at(p): p for p in range(idx.size)}["entity_beta_dup.md"]
        e0, e1 = np.zeros(64, dtype=np.float32), np.zeros(64, dtype=np.float32)
        e0[0], e1[1] = 1.0, 1.0
        q0_hat, q1_hat = prepare_query_vector(idx, e0), prepare_query_vector(idx, e1)
        rays = np.ascontiguousarray(np.vstack([q0_hat, q1_hat]), dtype=np.float32)

        cos_0, pr_0 = compute_stage1_cosines(ro, idx, q0_hat, {})
        cos_1, _ = compute_stage1_cosines(ro, idx, q1_hat, {})
        cos_1_2d, pr_1_2d = compute_stage1_cosines(ro, idx, q0_hat[None, :], {})
        assert np.allclose(cos_1_2d, cos_0, atol=1e-6)
        assert pr_0 is not None and pr_1_2d is not None and np.array_equal(pr_1_2d, pr_0)

        for bad_rays in (
            np.zeros((), dtype=np.float32),
            np.zeros((1, 1, 64), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
        ):
            with pytest.raises(YawRuntimeError) as exc_rays:
                compute_stage1_cosines(ro, idx, bad_rays, {})
            assert exc_rays.value.code == "INVALID_INPUT"

        elig_ivf = np.ones(idx.size, dtype=bool)
        elig_ivf[pos_beta_dup] = False
        n_eff_ivf = int(np.count_nonzero(elig_ivf))
        assert n_eff_ivf >= 4
        cos_ivf_filt, pr_ivf_filt = compute_stage1_cosines(ro, idx, rays, {}, elig=elig_ivf, n_eff=n_eff_ivf)
        assert float(cos_ivf_filt[pos_beta_dup]) == 0.0
        assert pr_ivf_filt is not None and pos_beta_dup not in set(pr_ivf_filt.tolist())
        assert np.allclose(cos_ivf_filt[elig_ivf], np.maximum(cos_0, cos_1)[elig_ivf], atol=1e-6)

        all_paths = [idx.rel_path_at(p) for p in range(idx.size)]
        empty_res = search_index(
            idx, e0, query_text="calibration", conn=ro, masked_rel_paths=all_paths, facet_q_vecs=[e1]
        )
        assert empty_res.ranked == () and empty_res.n_candidates == 0
        nan_vec = e0.copy()
        nan_vec[0] = np.nan
        for bad_facets in (
            "bad",
            b"bad",
            {0: e0},
            np.zeros((1, 1, 64), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            [nan_vec],
            [np.zeros(64, dtype=np.float32)],
        ):
            with pytest.raises(YawRuntimeError) as exc_f:
                search_index(idx, e0, query_text="calibration", conn=ro, facet_q_vecs=cast(Any, bad_facets))
            assert exc_f.value.code == "INVALID_INPUT"
            with pytest.raises(YawRuntimeError) as exc_f_empty:
                search_index(
                    idx,
                    e0,
                    query_text="calibration",
                    conn=ro,
                    masked_rel_paths=all_paths,
                    facet_q_vecs=cast(Any, bad_facets),
                )
            assert exc_f_empty.value.code == "INVALID_INPUT"


def test_stage1_2d_ivf_negative_cosine_not_clamped_by_unprobed_ray() -> None:
    # Build a 16-chunk (K=4 clusters) real 4-bit IVF index with nprobe=1 so ray r0 probes
    # a cluster containing a negative-cosine chunk while ray r1 probes a disjoint cluster,
    # and a third cluster remains unprobed by both rays.
    dim = 64
    c0, c1, c2, c3, u_orth = (np.zeros(dim, dtype=np.float32) for _ in range(5))
    c0[0], c1[1], c2[2], c3[3], u_orth[4] = 1.0, 1.0, 1.0, 1.0, 1.0
    v_pos = (0.6 * c0 + 0.8 * u_orth).astype(np.float32)
    v_neg = (0.6 * c0 - 0.8 * u_orth).astype(np.float32)
    vecs = np.vstack([v_pos, v_neg, c0, c0, c1, c1, c1, c1, c2, c2, c2, c2, c3, c3, c3, c3]).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    ivf = build_coarse_ivf_index_from_vectors(vecs)
    assert ivf is not None
    ivf_1p = replace(ivf, default_nprobe=1)
    idx_syn = replace(
        empty_retrieval_index(),
        chunk_ids=np.arange(1, 17, dtype=np.int64),
        path_idx=np.zeros(16, dtype=np.uint32),
        distinct_paths=("doc.md",),
        dim=dim,
        mean_vec=np.zeros(dim, dtype=np.float32),
        d_eff=4.0,
        ivf_index=ivf_1p,
    )
    r0 = (0.7 * c0 + 0.7 * u_orth).astype(np.float32)
    r0 /= np.linalg.norm(r0)
    r1 = c1.copy()
    cos_r0, pr_r0 = compute_stage1_cosines(None, idx_syn, r0, {})
    cos_r1, pr_r1 = compute_stage1_cosines(None, idx_syn, r1, {})
    assert pr_r0 is not None and pr_r1 is not None
    assert 1 in set(pr_r0.tolist())
    assert 1 not in set(pr_r1.tolist())
    assert float(cos_r0[1]) < 0.0
    assert 8 not in set(pr_r0.tolist()) and 8 not in set(pr_r1.tolist())

    cos_merged, pr_merged = compute_stage1_cosines(None, idx_syn, np.vstack([r0, r1]), {})
    assert np.isclose(float(cos_merged[1]), float(cos_r0[1]), atol=1e-6)
    assert float(cos_merged[1]) < 0.0
    assert float(cos_merged[8]) == 0.0
    assert pr_merged is not None and 8 not in set(pr_merged.tolist())


def test_extract_verified_tref_titles_ram_gate_and_ordering(tmp_path: Path) -> None:
    assert extract_verified_tref_titles(empty_retrieval_index(), "Rare Alpha Rare Beta") == ()

    cfg = make_test_config(tmp_path / "verified_trefs", chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "alpha.md").write_text("# Rare Alpha\nRare Alpha unique calibration note.\n", encoding="utf-8")
    (cfg.corpus_root / "beta.md").write_text("# Rare Beta\nRare Beta unique telemetry note.\n", encoding="utf-8")
    (cfg.corpus_root / "delta.md").write_text("# Rare Delta\nRare Delta unique actuator note.\n", encoding="utf-8")
    (cfg.corpus_root / "gamma.md").write_text(
        "# Common Gamma\nCommon Gamma shared filler baseline.\n", encoding="utf-8"
    )
    for i in range(6):
        (cfg.corpus_root / f"filler_{i}.md").write_text(
            f"# Filler {i}\nCommon Gamma shared filler engineering log {i}.\n",
            encoding="utf-8",
        )
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        sql_trace: list[str] = []
        ro.set_trace_callback(sql_trace.append)
        try:
            # Empty vocab_terms -> fails closed to () with 0 SQLite calls
            assert extract_verified_tref_titles(replace(idx, vocab_terms=()), "Rare Alpha and Rare Beta") == ()
            # Empty query -> ()
            assert extract_verified_tref_titles(idx, "   ") == ()
            # Gate strictly on len(q_trefs) >= 2: single matched title returns ()
            assert extract_verified_tref_titles(idx, "Tell me about Rare Alpha") == ()
            # Multiple matched titles -> <= max_titles deduplicated titles ordered by IDF desc
            q_multi = "Compare Common Gamma, Rare Beta, Rare Alpha, Rare Alpha, and Rare Delta"
            titles_top3 = extract_verified_tref_titles(idx, q_multi)
            assert len(titles_top3) == 3
            assert len(set(titles_top3)) == 3
            assert "common gamma" not in titles_top3
            assert titles_top3 == ("rare alpha", "rare beta", "rare delta")
            assert extract_verified_tref_titles(idx, q_multi, max_titles=2) == ("rare alpha", "rare beta")
            for bad_max in (0, -1, True, "2"):
                with pytest.raises(YawRuntimeError) as exc_mt:
                    extract_verified_tref_titles(idx, q_multi, max_titles=cast(Any, bad_max))
                assert exc_mt.value.code == "INVALID_INPUT"

            # Verify exact parity with Stage-1 extract_title_references
            d_b = max(4, int(np.ceil(np.sqrt(idx.size))))
            d_q = max(8, idx.size // 2)
            full_refs = retrieval_lexical.extract_title_references(
                retrieval_db.norm_entity_text(q_multi),
                idx,
                ro,
                retrieval_fts_query.eligible_mask(idx),
                idx.size,
                d_q,
                d_b,
                all_eligible=True,
            )
            assert titles_top3 == tuple(dict.fromkeys(r[0] for r in full_refs))[:3]
        finally:
            ro.set_trace_callback(None)
        assert sql_trace == []
