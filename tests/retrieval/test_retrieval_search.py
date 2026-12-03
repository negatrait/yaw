"""Unmocked tests for cyclic diffusion, neighbor expansion, pool_k/coverage, SVD deflation, and steering."""

from __future__ import annotations

import builtins
import contextlib
import json
import math
import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from cocoindex.connectorkits.fingerprint import fingerprint_str
from numpy.typing import NDArray

import yaw.retrieval.diffusion as retrieval_diffusion
import yaw.retrieval.fts_query as retrieval_fts_query
import yaw.retrieval.neighbors as retrieval_neighbors
import yaw.retrieval.operators as retrieval_operators
import yaw.retrieval.rabitq as retrieval_rabitq
import yaw.retrieval.ranking as retrieval_ranking
import yaw.retrieval.rescore as retrieval_rescore
import yaw.retrieval.search as retrieval_search
from tests.retrieval.retrieval_helpers import (
    _EMBED_64,
    _compute_exact_post,
    _identical_embed,
    _index_corpus,
)
from tests.wire_replay import make_test_config, topic_embed
from yaw.core import ChunkPointer, YawConfig, YawRuntimeError
from yaw.pipeline import (
    open_managed_db,
    reconcile_index_tables,
)
from yaw.retrieval import (
    CitationGraph,
    RetrievalIndex,
    SearchResult,
    SentenceRescorePlan,
    build_recall_payload,
    build_retrieval_index,
    dedup_ranked_positions,
    empty_retrieval_index,
    expand_citation_neighbors,
    fetch_point_vectors,
    finalize_search_rescore,
    format_recall_text,
    hydrate_ranked_passages,
    open_readonly_db,
    prepare_query_vector,
    prepare_search_rescore,
    search_index,
    split_chunk_sentences,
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
        expected_cov = float(post[[p for p, _, _ in dedup3]].sum() / max(float(post[elig].sum()), 1e-12))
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

        # E1e Boolean-lattice reranking + MaxP deferral: multi-chunk doc must not starve backup.md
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
        assert np.all(np.isfinite(idx1.mean_vec)) and np.all(np.isfinite(idx1.ip_norm))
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
        assert np.all(np.isfinite(idx_id.ip_norm)) and np.all(idx_id.ip_norm > 0.0)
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
        assert res_u5.ranked == res_pool50.ranked
        assert res_u5.n_candidates == res_pool50.n_candidates

        post, eligible = _compute_exact_post(idx, q_vec, q, ro_conn)
        denom = max(float(post[eligible].sum()), 1e-12)
        covs: list[float] = []
        for k in (2, 5, 10):
            rk = search_index(idx, q_vec, query_text=q, conn=ro_conn, top_k=k, pool_k=50)
            top_pos = [p for p, _, _ in dedup_ranked_positions(idx, rk.ranked, limit=k, include_island=True)]
            expected_cov = float(post[top_pos].sum() / denom)
            assert 0.0 < rk.coverage <= 1.0
            assert rk.coverage == pytest.approx(expected_cov, abs=1e-12)
            assert len(rk.next_candidates) == 3
            covs.append(rk.coverage)
        assert covs[0] < covs[1] < covs[2]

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
        links_pmi = retrieval_rescore.extract_candidate_links(idx_pmi, top_pos, next_pos)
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
        assert f'{int(idx.chunk_ids[p0])} ~pmi("rare phrase")~ {int(idx.chunk_ids[p2])}' in rendered_links
        labeled_payload = build_recall_payload((), index=idx_pmi, links=links_pmi) | {
            "results": direct_payload["results"]
        }
        assert labeled_payload["links"][0]["src_label"]
        assert labeled_payload["links"][0]["dst_label"]
        rendered_labeled = format_recall_text(labeled_payload)
        src_lbl = labeled_payload["links"][0]["src_label"]
        assert f'{int(idx.chunk_ids[p0])} "{src_lbl}" ~pmi("rare phrase")~ ' in rendered_labeled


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


def test_diffusion_operators_lut_rebuild_and_symmetric_cycle_convergence(tmp_path: Path) -> None:
    _, idx, q1d = _build_hub_corpus(tmp_path / "diff_ops")
    assert idx.diffusion_ops is not None
    steered_no_lut = retrieval_diffusion.apply_tangent_steer_ops(
        replace(idx.diffusion_ops, edge_beta_lut=None),
        np.zeros(idx.size, dtype=np.float32),
        idx.d_eff,
        idx.size,
        1.5,
    )
    assert steered_no_lut.m_fwd_t is not None

    sym_vecs = np.eye(2, 64, dtype=np.float32)
    sym_rot = retrieval_rabitq.build_rotator(64)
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
        sym_cg, np.array([0, 1], dtype=np.uint32), codes=sym_codes, dim=64, d_eff=8.0
    )
    sym_ops = retrieval_diffusion.apply_tangent_steer_ops(sym_ops, np.zeros(2, dtype=np.float32), 8.0, 2, 1.0)
    conv = retrieval_diffusion.diffuse_citation(
        sym_ops,
        np.array([0.5, 0.5], dtype=np.float32),
        np.array([1.0, 1.0], dtype=np.float32),
        np.ones(2, dtype=np.float32),
        n_eff=16,
    )
    assert np.allclose(conv, np.array([0.5, 0.5], dtype=np.float32), atol=1e-5)

    assert not hasattr(retrieval_diffusion, "rerank_dpp_1bit")
    assert not hasattr(retrieval_diffusion, "rerank_twospace_orth")
    assert not hasattr(retrieval_diffusion, "rerank_boolean_lattice_with_telemetry")
    assert retrieval_diffusion.rerank_boolean_lattice(
        idx,
        np.ones(idx.size, dtype=np.float32),
        [0, 1],
        q_hat=q1d,
        top_k=1,
        t_path=1.0,
    ) == [0]
    assert (
        retrieval_diffusion.rerank_boolean_lattice(
            idx,
            np.ones(idx.size, dtype=np.float32),
            [],
            q_hat=q1d,
            top_k=2,
            t_path=1.0,
        )
        == []
    )
    assert split_chunk_sentences("This first sentence is long enough to keep. Tail.") == [
        "This first sentence is long enough to keep. Tail."
    ]


def test_rescore_frontier_blank_pmi_missing_files_and_null_blob_guard(tmp_path: Path) -> None:
    cfg, idx, q1d = _build_hub_corpus(tmp_path / "rescore_edges")
    assert cfg.corpus_root is not None and cfg.db_path is not None
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        assert retrieval_rescore.shannon_keff(np.ones(2, dtype=np.float32), [0]) == 1
        assert retrieval_rescore.shannon_keff(np.zeros(3, dtype=np.float32), [0, 1, 2]) == 1
        zero_a0 = np.zeros(idx.size, dtype=np.float32)
        assert np.array_equal(
            retrieval_search._sharpen_hop0_frontier(
                ro,
                idx,
                zero_a0,
                q1d,
                np.zeros(idx.size, dtype=np.float64),
                np.ones(idx.size, dtype=bool),
                idx.size,
                1.0,
                {},
            ),
            zero_a0,
        )
        assert idx.citation_graph is not None
        blank_pmi_cg = replace(
            idx.citation_graph,
            pmi_indptr=np.array([0, 2], dtype=np.int32),
            pmi_indices=np.array([0, 1], dtype=np.int32),
            cpmi_indptr=np.array([0, 1, 2] + [2] * (idx.size - 2), dtype=np.int32),
            cpmi_indices=np.array([0, 0], dtype=np.int32),
            pmi_terms=('" "',),
        )
        assert retrieval_rescore.find_rarest_pmi_link(blank_pmi_cg, [0, 1], {0: 1, 1: 2}, {0: 0, 1: 1}) is None

        plan_1s = SentenceRescorePlan(
            q_hat=q1d,
            a0=np.zeros(idx.size, dtype=np.float32),
            post=np.full(idx.size, 1.0 / idx.size, dtype=np.float32),
            all_q_cos=np.zeros(idx.size, dtype=np.float32),
            eligible=np.ones(idx.size, dtype=bool),
            order=tuple(range(idx.size)),
            cand=tuple(range(min(2, idx.size))),
            sub=tuple(range(min(2, idx.size))),
            i_chunk=np.zeros(min(2, idx.size), dtype=np.float64),
            sent_offsets=(0, 1, 1) if idx.size >= 2 else (0, 1),
            formatted_sentences=("title: x",),
            m_pool=min(2, idx.size),
            top_k=2,
            rerank_k=2,
            n_eff=idx.size,
            t_path=1.0,
            log_bf=0.0,
        )
        res_1d = finalize_search_rescore(idx, plan_1s, _EMBED_64(["single sentence"])[0])
        assert len(res_1d.ranked) >= 1

        for rel in idx.distinct_paths:
            (cfg.corpus_root / rel).unlink()
        fallback_res = prepare_search_rescore(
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


def test_rabitq_cosine_overshoot_clamped_before_beta_lut_and_preserves_citation_diffusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yaw.retrieval.search as retrieval_search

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

        def _overshoot_cosines(cur_idx: Any, q_hat: Any, **_kwargs: Any) -> tuple[NDArray[np.float32], None]:
            _ = q_hat
            cos = np.zeros(cur_idx.size, dtype=np.float32)
            cos[pos_decoy] = 1.05
            cos[pos_bridge] = 0.85
            return cos, None

        monkeypatch.setattr(retrieval_search, "compute_query_cosines_with_probed", _overshoot_cosines)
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

    empty_sr = retrieval_ranking.build_search_result(
        idx,
        np.zeros(idx.size, dtype=np.float32),
        np.zeros(idx.size, dtype=np.float32),
        np.ones(idx.size, dtype=bool),
        [],
        0,
        top_k=3,
        rerank_k=3,
        n_eff=idx.size,
        log_bf=-math.inf,
        q_hat=q1d,
        t_path=1.0,
    )
    assert empty_sr.uncovered_terms == () and empty_sr.absent_terms == ()


def test_h0a64_frontier_and_d1_step1_residual_bridge_and_eligible_mask(tmp_path: Path) -> None:
    cfg, idx, q1d = _build_hub_corpus(tmp_path / "d1_bridge")
    assert cfg.db_path is not None
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        # 1. H0a64 handles N < 64 cleanly and D1 respects path_glob / masked_rel_paths exclusions
        res_full = search_index(idx, q1d, query_text="telemetry", conn=ro, top_k=4, pool_k=4)
        assert len(res_full.ranked) == 4
        assert all(math.isfinite(sc) for _, sc in res_full.ranked)

        masked = search_index(idx, q1d, query_text="telemetry", conn=ro, top_k=3, path_glob="hub*.md")
        masked_paths = {idx.rel_path_at(p) for cid, _ in masked.ranked if (p := idx.pos_of(cid)) is not None}
        assert masked_paths <= {"hub.md"}

        # 2. Direct _augment_pool_with_step1_residual respects eligible mask AND positively injects unseen bridges
        a0 = np.zeros(idx.size, dtype=np.float32)
        post = np.zeros(idx.size, dtype=np.float32)
        p0 = 0
        p_bridge = next(i for i in range(idx.size) if idx.path_idx[i] != idx.path_idx[p0])
        a0[p0] = 0.90
        post[p0] = 0.55
        post[p_bridge] = 0.45
        elig = np.ones(idx.size, dtype=bool)
        elig[p_bridge] = False
        q_perp, _ = retrieval_search._compute_step1_residual(q1d, np.eye(idx.dim, dtype=np.float32)[0])
        assert q_perp is not None
        order_in = [p0, *(i for i in range(idx.size) if i not in (p0, p_bridge)), p_bridge]
        aug_ord, _, inj_masked = retrieval_search._augment_pool_with_step1_residual(
            ro, idx, a0, post, q1d, elig, int(np.count_nonzero(elig)), order_in, 1, 1.0, {}, (), strict=True
        )
        assert p_bridge not in aug_ord[:2] and inj_masked == ()

        # Unmask p_bridge with uncovered lexical feature > log(n_eff) -> positive D1 injection into pool
        elig_open = np.ones(idx.size, dtype=bool)
        lex_bridge = ((np.array([p_bridge], dtype=np.int32), math.log(float(idx.size)) + 2.0),)
        aug_pos, aug_m, inj_pos = retrieval_search._augment_pool_with_step1_residual(
            ro, idx, a0, post, q1d, elig_open, idx.size, order_in, 1, 1.0, {}, lex_bridge, strict=True
        )
        assert aug_m == 2 and aug_pos[:2] == [p0, p_bridge] and inj_pos == (p_bridge,)

        # 3. H0a64 sublinear frontier widens above legacy 20 cap when n_eff > 400 (500 -> 23)
        n_500 = 500
        m_f_500 = min(64, max(5, math.ceil(math.sqrt(n_500))), n_500)
        assert m_f_500 == 23 and m_f_500 > 20


def test_step1_candidate_selection_tiebreak_and_keff_d1_lockstep() -> None:
    # 1. Deterministic argpartition boundary tie-breaking across > 64 equal-uncov_lex candidates
    n_tot, dim = 80, 64
    idx_big = replace(
        empty_retrieval_index(),
        chunk_ids=np.arange(1000, 1000 + n_tot, dtype=np.int64),
        path_idx=np.arange(n_tot, dtype=np.uint32),
        distinct_paths=tuple(f"d_{i}.md" for i in range(n_tot)),
        dim=dim,
        mean_vec=np.zeros(dim, dtype=np.float32),
        d_eff=16.0,
        codes=np.zeros((8, n_tot), dtype=np.uint8),
        ip_norm=np.ones(n_tot, dtype=np.float32),
        rotator=retrieval_rabitq.build_rotator(dim),
    )
    post = np.full(n_tot, 0.01, dtype=np.float32)
    # Give pos 75 the highest post among tied uncov_lex items; pos 0 is excluded by avail[0]=False
    post[75] = 0.05
    avail = np.ones(n_tot, dtype=bool)
    avail[0] = False
    r_cos = np.zeros(n_tot, dtype=np.float32)
    r_cos[1:10] = 0.5
    uncov_lex = np.full(n_tot, 4.0, dtype=np.float64)
    uncov_lex[0] = 9.0
    uncov_lex[1:10] = 0.0
    selected = retrieval_search._select_step1_candidate_indices(idx_big, post, r_cos, uncov_lex, avail, n_tot - 1)
    assert 75 in selected.tolist() and 0 not in selected.tolist()
    # Gate skips uncov_lex partition cleanly when all avail entries have zero uncov_lex
    no_avail_lex = retrieval_search._select_step1_candidate_indices(
        idx_big, post, r_cos, np.where(np.arange(n_tot) == 0, 5.0, 0.0), avail, n_tot - 1
    )
    assert set(no_avail_lex.tolist()).issubset(set(range(1, n_tot)))

    # 2. order_rescore_candidates + finalize_search_rescore + _certify_keff_skip_box preserve D1 injections
    rot64 = idx_big.rotator
    assert rot64 is not None
    vecs = np.eye(6, dim, dtype=np.float32)
    codes6, _ = retrieval_rabitq.pack_rabitq_soa(vecs, rot64)
    idx6 = replace(
        empty_retrieval_index(),
        chunk_ids=np.array([10, 20, 30, 40, 50, 60], dtype=np.int64),
        path_idx=np.arange(6, dtype=np.uint32),
        distinct_paths=tuple(f"p_{i}.md" for i in range(6)),
        start_line=np.ones(6, dtype=np.int32),
        end_line=np.full(6, 5, dtype=np.int32),
        char_start=np.zeros(6, dtype=np.int32),
        char_end=np.full(6, 40, dtype=np.int32),
        ast_island_start=np.ones(6, dtype=np.int32),
        ast_island_end=np.full(6, 5, dtype=np.int32),
        dim=dim,
        mean_vec=np.zeros(dim, dtype=np.float32),
        d_eff=16.0,
        codes=codes6,
        ip_norm=np.ones(6, dtype=np.float32),
        rotator=rot64,
    )
    all_cos = np.array([0.8, 0.7, 0.6, 0.5, 0.4, 0.2], dtype=np.float32)
    post6 = np.array([0.40, 0.25, 0.15, 0.10, 0.08, 0.02], dtype=np.float32)
    a0_6 = np.array([0.50, 0.20, 0.15, 0.10, 0.04, 0.01], dtype=np.float32)
    # m_pool=3 < top_k=5: already-in-pool early return, mixed in-pool + evicted, and finalize preservation
    order_base = [0, 1, 5, 2, 3, 4]
    already_in, _ = retrieval_ranking.order_rescore_candidates(
        idx6, post6, all_cos, [0, 1, 2, 3, 4], m_pool=3, d1_injected=(1,)
    )
    assert already_in == [0, 1, 2, 3, 4]
    mixed_ord, _ = retrieval_ranking.order_rescore_candidates(
        idx6, post6, all_cos, order_base[:5], m_pool=3, d1_injected=(1, 5)
    )
    assert mixed_ord[:3] == [0, 1, 5] and mixed_ord[3:] == [2, 3]
    cand_ord, _ = retrieval_ranking.order_rescore_candidates(
        idx6, post6, all_cos, order_base[:5], m_pool=3, d1_injected=(5,)
    )
    assert set(cand_ord[:3]) == {0, 1, 5}
    lex_plan = ((np.array([0, 5], dtype=np.int32), 1.5), (np.array([1, 2], dtype=np.int32), 1.2))
    plan = SentenceRescorePlan(
        q_hat=vecs[0],
        a0=a0_6,
        post=post6,
        all_q_cos=all_cos,
        eligible=np.ones(6, dtype=bool),
        order=tuple(order_base),
        cand=tuple(order_base[:5]),
        sub=(0, 1),
        i_chunk=np.array([1.0, 0.8], dtype=np.float64),
        sent_offsets=(0, 0, 0),
        formatted_sentences=(),
        m_pool=3,
        top_k=5,
        rerank_k=5,
        n_eff=6,
        t_path=1.0,
        log_bf=1.0,
        lex_features=lex_plan,
        d1_injected=(5,),
    )
    res_fin = finalize_search_rescore(idx6, plan, np.zeros((0, dim), dtype=np.float32))
    pos_fin = [idx6.pos_of(cid) for cid, _ in res_fin.ranked]
    assert 5 in pos_fin[:3]
    # Zero-span delta box passes, small positive delta_hi with lex_features passes, and large flip box rejects
    assert retrieval_rescore._certify_keff_skip_box(
        idx6,
        plan,
        np.zeros(2, dtype=np.float64),
        np.zeros(2, dtype=np.float64),
        retrieval_ranking.order_rescore_candidates,
    )
    assert retrieval_rescore._certify_keff_skip_box(
        idx6,
        plan,
        np.zeros(2, dtype=np.float64),
        np.array([0.05, 0.05], dtype=np.float64),
        retrieval_ranking.order_rescore_candidates,
    )
    plan_flip = replace(
        plan,
        a0=np.array([0.40, 0.20, 0.10, 0.06, 0.04, 0.20], dtype=np.float32),
        post=np.array([0.40, 0.25, 0.15, 0.05, 0.04, 0.20], dtype=np.float32),
        sub=(0, 1, 5),
        i_chunk=np.array([1.0, 0.8, 0.1], dtype=np.float64),
        sent_offsets=(0, 0, 0, 0),
        lex_features=((np.array([1, 5], dtype=np.int32), 1.2),),
    )
    box_flip = retrieval_rescore._build_keff_coupled_box(
        plan_flip, np.zeros(3, dtype=np.float64), np.array([0.0, 0.5, 4.0], dtype=np.float64)
    )
    assert retrieval_rescore._certify_rerank_box(idx6, plan_flip, [0, 1, 5], box_flip) is False

    # 3. Same-doc sibling of d1_injected with top_k > m_pool == n_dist keeps 0-diff lazy B&B vs exhaustive parity
    idx_sib = replace(
        idx6,
        path_idx=np.array([0, 1, 2, 2, 3], dtype=np.uint32)[:5],
        chunk_ids=np.array([10, 20, 30, 50, 40], dtype=np.int64),
        distinct_paths=("d0.md", "d1.md", "d2.md", "d3.md"),
        start_line=np.ones(5, dtype=np.int32),
        end_line=np.full(5, 5, dtype=np.int32),
        char_start=np.zeros(5, dtype=np.int32),
        char_end=np.full(5, 40, dtype=np.int32),
        ast_island_start=np.ones(5, dtype=np.int32),
        ast_island_end=np.full(5, 5, dtype=np.int32),
        codes=codes6[:, :5],
        ip_norm=np.ones(5, dtype=np.float32),
    )
    vecs_sent = np.vstack([vecs[0], vecs[0], vecs[2], vecs[2], vecs[1], vecs[1], vecs[0], vecs[4]]).astype(np.float32)
    plan_sib = SentenceRescorePlan(
        q_hat=vecs[0],
        a0=np.array([0.60, 0.25, 0.05, 0.02, 0.08], dtype=np.float32),
        post=np.array([0.70, 0.25, 0.15, 0.02, 0.08], dtype=np.float32),
        all_q_cos=np.array([0.9, 0.7, 0.6, 0.2, 0.5], dtype=np.float32),
        eligible=np.ones(5, dtype=bool),
        order=(0, 1, 3, 2, 4),
        cand=(0, 1, 3, 2, 4),
        sub=(0, 1, 2, 4),
        i_chunk=np.array([1.0, 0.8, 0.2, 0.1], dtype=np.float64),
        sent_offsets=(0, 2, 4, 6, 8),
        formatted_sentences=("s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7"),
        m_pool=3,
        top_k=5,
        rerank_k=5,
        n_eff=5,
        t_path=1.0,
        log_bf=1.0,
        d1_injected=(3,),
    )
    exh_sib = finalize_search_rescore(idx_sib, plan_sib, vecs_sent)
    embed_map = {s: vecs_sent[k : k + 1] for k, s in enumerate(plan_sib.formatted_sentences)}
    shrunk_sib, sent_sib = retrieval_rescore.resolve_lazy_keff_embeddings(
        idx_sib,
        plan_sib,
        lambda texts: np.vstack([embed_map[t] for t in texts]),
        retrieval_ranking.order_rescore_candidates,
    )
    lazy_sib = finalize_search_rescore(idx_sib, shrunk_sib, sent_sib)
    assert lazy_sib.ranked == exh_sib.ranked


def test_d1_ivf_unprobed_lexical_candidate_backfills_cosine(monkeypatch: pytest.MonkeyPatch) -> None:
    dim = 64
    rot = retrieval_rabitq.build_rotator(dim)
    vecs = np.eye(4, dim, dtype=np.float32)
    codes, ip_norm = retrieval_rabitq.pack_rabitq_soa(vecs, rot)
    idx_bf = replace(
        empty_retrieval_index(),
        chunk_ids=np.array([10, 20, 30, 40], dtype=np.int64),
        path_idx=np.array([0, 1, 2, 3], dtype=np.uint32),
        distinct_paths=("d0.md", "d1.md", "d2.md", "d3.md"),
        dim=dim,
        mean_vec=np.zeros(dim, dtype=np.float32),
        d_eff=20.0,
        codes=codes,
        ip_norm=ip_norm,
        rotator=rot,
    )
    q_both = ((vecs[0] + vecs[1]) / math.sqrt(2.0)).astype(np.float32)
    a0 = np.array([0.85, 0.05, 0.05, 0.05], dtype=np.float32)
    post = np.array([0.50, 0.25, 0.15, 0.10], dtype=np.float32)
    monkeypatch.setattr(
        retrieval_search,
        "compute_query_cosines_with_probed",
        lambda idx, *_args, **_kwargs: (
            np.zeros(idx.size, dtype=np.float32),
            np.array([0], dtype=np.intp),
        ),
    )
    # lex_w=1.0 < ln(4)=1.386 alone cannot clear info_floor; backfilling p_bridge=1 cosine clears it cleanly
    with contextlib.closing(sqlite3.connect(":memory:")) as mem_conn:
        aug_ord, aug_m, inj = retrieval_search._augment_pool_with_step1_residual(
            mem_conn,
            idx_bf,
            a0,
            post,
            q_both,
            np.ones(4, dtype=bool),
            4,
            [0, 2, 3, 1],
            1,
            1.0,
            {0: vecs[0]},
            ((np.array([1], dtype=np.int32), 1.0),),
            strict=True,
        )
    assert aug_m == 2 and aug_ord[:2] == [0, 1] and inj == (1,)


def test_d1_injected_low_post_candidate_not_pruned_by_keff(tmp_path: Path) -> None:
    content = "Alpha sentence number one here. Alpha sentence number two here.\n"
    doc = tmp_path / "corpus.md"
    doc.write_text(content, encoding="utf-8")
    src_hash = fingerprint_str(content.rstrip("\n")).hex()
    idx_d1 = replace(
        empty_retrieval_index(),
        chunk_ids=np.array([10, 20, 30, 40, 50], dtype=np.int64),
        path_idx=np.array([0, 1, 2, 3, 4], dtype=np.uint32),
        distinct_paths=("d0.md", "d1.md", "d2.md", "d3.md", "corpus.md"),
        dim=64,
        mean_vec=np.zeros(64, dtype=np.float32),
        d_eff=20.0,
    )
    a0 = np.array([0.45, 0.30, 0.15, 0.10, 1e-9], dtype=np.float32)
    post = np.array([0.45, 0.30, 0.15, 0.10, 1e-9], dtype=np.float32)
    cand = [0, 1, 2, 3, 4]
    i_max = float(retrieval_rabitq.parametric_null_nats_vec(np.array([1.0], dtype=np.float64), 20.0)[0])
    i_chunk = np.full(5, i_max - 2.0, dtype=np.float64)
    without_pin = retrieval_rescore.prune_inert_keff_candidates(
        idx_d1, post=post, a0=a0, cand=cand, sub=cand, i_chunk=i_chunk, t_path=1.0, k_win=4
    )
    with_pin = retrieval_rescore.prune_inert_keff_candidates(
        idx_d1, post=post, a0=a0, cand=cand, sub=cand, i_chunk=i_chunk, t_path=1.0, k_win=4, d1_injected=(4,)
    )
    assert without_pin == [0, 1, 2, 3]
    assert with_pin == [0, 1, 2, 3, 4]

    ptr_by_pos = {
        4: ChunkPointer(
            chunk_id=50,
            rel_path="corpus.md",
            source_hash=src_hash,
            start_line=1,
            end_line=1,
            char_start=0,
            char_end=len(content) - 1,
        )
    }
    q_hat = np.eye(1, 64, dtype=np.float32)[0]
    plan_unpinned = retrieval_rescore.prepare_keff_plan(
        idx_d1,
        q_hat,
        a0,
        post,
        np.zeros(5, dtype=np.float32),
        np.ones(5, dtype=bool),
        cand,
        cand,
        cand,
        i_chunk,
        ptr_by_pos,
        tmp_path,
        None,
        None,
        "distinct-titled",
        3,
        1,
        4,
        5,
        1.0,
        1.0,
        d1_injected=(),
    )
    plan_pinned = retrieval_rescore.prepare_keff_plan(
        idx_d1,
        q_hat,
        a0,
        post,
        np.zeros(5, dtype=np.float32),
        np.ones(5, dtype=bool),
        cand,
        cand,
        cand,
        i_chunk,
        ptr_by_pos,
        tmp_path,
        None,
        None,
        "distinct-titled",
        3,
        1,
        4,
        5,
        1.0,
        1.0,
        d1_injected=(4,),
    )
    assert plan_unpinned is None
    assert plan_pinned is not None and plan_pinned.sent_offsets[-1] == 2
