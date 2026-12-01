"""Unmocked tests for unicode61 FTS5, Koehn-Knight decompounding, CJK bigrams, and title matching."""

from __future__ import annotations

import contextlib
import sqlite3
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

import yaw.retrieval.db as retrieval_db
import yaw.retrieval.fts_query as retrieval_fts_query
import yaw.retrieval.lexical as retrieval_lexical
from tests.retrieval.retrieval_helpers import (
    _EMBED_64,
    _index_corpus,
)
from tests.wire_replay import make_test_config
from yaw.core import YawRuntimeError
from yaw.retrieval import (
    build_retrieval_index,
    hydrate_chunk_ids,
    lexical_search,
    match_title_keys,
    normalize_embedding_batch,
    open_readonly_db,
    recall_pool_k,
    search_index,
)


def test_unicode61_diacritics_koehn_knight_and_cjk_bigrams(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path, chunk_size=300, chunk_overlap=0, min_chunk_size=20)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)

    (cfg.corpus_root / "umlaut.md").write_text(
        "# Müller Brücke\nDr. Müller lives near Hauptstraße and Café Übertragung.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "ascii_umlaut.md").write_text(
        "# Baecker Weg\nBaecker arbeitet in der Sonnenstrasse.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "decompound_left.md").write_text(
        "# Canal Log\nNordkanal water lock maintenance schedule.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "decompound_right.md").write_text(
        "# Service Log\nDienst shift roster for canal bridge.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "cjk.md").write_text(
        "# Silk Road Notes\nAncient travelers crossed 京都市区 before reaching 碎叶\n",
        encoding="utf-8",
    )
    for i in range(4):
        (cfg.corpus_root / f"filler_{i}.md").write_text(
            f"# Filler Note {i}\nStandard baseline engineering entry {i}.\n",
            encoding="utf-8",
        )
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        by_cid = {int(idx.chunk_ids[i]): idx.rel_path_at(i) for i in range(idx.size)}

        # Umlaut / ß / diacritic equivalence under unicode61 remove_diacritics 1
        hits_ae = [by_cid[cid] for cid, _ in lexical_search(idx, "Mueller Strasse Cafe Uebertragung", ro_conn, top_k=5)]
        assert "umlaut.md" in hits_ae

        hits_rev = [by_cid[cid] for cid, _ in lexical_search(idx, "Bäcker", ro_conn, top_k=5)]
        assert "ascii_umlaut.md" in hits_rev

        # Koehn-Knight compound splitting ("Nordkanaldienst" -> "Nordkanal" + "Dienst")
        hits_kk = [by_cid[cid] for cid, _ in lexical_search(idx, "Nordkanaldienst", ro_conn, top_k=5)]
        assert "decompound_left.md" in hits_kk or "decompound_right.md" in hits_kk

        # CJK bigrams + 2-char EOF match via cjk_ngram_2
        hits_cjk_eof = [by_cid[cid] for cid, _ in lexical_search(idx, "碎叶", ro_conn, top_k=5)]
        assert "cjk.md" in hits_cjk_eof
        hits_cjk_mid = [by_cid[cid] for cid, _ in lexical_search(idx, "都市", ro_conn, top_k=5)]
        assert "cjk.md" in hits_cjk_mid


def test_fts5_title_only_match_for_continuation_chunks(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path, chunk_size=130, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "title_match.md").write_text(
        "# Quantumflux TitleOnlyHeader\n\n"
        "Paragraph one describes standard turbine mechanics cleanly.\n\n"
        "Paragraph two describes UniqueBodySecond alloy tolerances.\n",
        encoding="utf-8",
    )
    for k in range(3):
        (cfg.corpus_root / f"decoy_{k}.md").write_text(
            f"# Decoy {k}\nUnrelated basalt calibration record {k}.\n",
            encoding="utf-8",
        )
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        tm_positions = sorted(
            (i for i in range(idx.size) if idx.rel_path_at(i) == "title_match.md"),
            key=lambda i: int(idx.start_line[i]),
        )
        assert len(tm_positions) >= 2
        cont_cid = int(idx.chunk_ids[tm_positions[-1]])

        title_hits = {
            int(r[0])
            for r in ro_conn.execute("SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH 'title : titleonlyheader'")
        }
        body_hits = {
            int(r[0])
            for r in ro_conn.execute("SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH 'body : titleonlyheader'")
        }
        assert cont_cid in title_hits
        assert cont_cid not in body_hits

        lex_cids = [cid for cid, _ in lexical_search(idx, "TitleOnlyHeader", ro_conn, top_k=5)]
        assert cont_cid in lex_cids


def test_lexical_cjk_pmi_titles_vocab_pruning_and_edge_guards(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path / "lex_cjk", chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "cjk_a.md").write_text("# 京都市区\n京都市区和北京大学城以及单字龙测试。\n", encoding="utf-8")
    (cfg.corpus_root / "cjk_b.md").write_text("# 北京大学城\n北京大学城引用京都市区文献。\n", encoding="utf-8")
    (cfg.corpus_root / "umlaut.md").write_text(
        "# Baeckereien\nBaeckereien und Bäckereien mit Kaltwasserleitung und C++.\n", encoding="utf-8"
    )
    (cfg.corpus_root / "decomp.md").write_text(
        "# Wasser Pumpe\nKaltwasser und Wasserpumpe sowie commonword.\n", encoding="utf-8"
    )
    (cfg.corpus_root / "short_title.md").write_text("# Go\nGo commonword alpha.\n", encoding="utf-8")
    (cfg.corpus_root / "muller_a.md").write_text("# Muller A\nMüller bridge note.\n", encoding="utf-8")
    (cfg.corpus_root / "muller_b.md").write_text("# Mueller B\nMueller bridge note.\n", encoding="utf-8")
    for k in range(5):
        (cfg.corpus_root / f"filler_{k}.md").write_text(
            f"# Filler {k}\ncommonword wasser pumpe go bäckerei baeckerei baseline {k}.\n", encoding="utf-8"
        )
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        by_cid = {int(idx.chunk_ids[i]): idx.rel_path_at(i) for i in range(idx.size)}

        assert lexical_search(idx, "commonword", ro, top_k=True) == []
        assert lexical_search(idx, "commonword", ro, top_k=0) == []
        assert lexical_search(idx, "   ", ro) == []
        assert lexical_search(idx, "commonword", ro, masked_rel_paths=idx.distinct_paths) == []
        assert lexical_search(idx, "!!! ???", ro) == []
        assert lexical_search(idx, "unmatched_xyz_999", ro) == []

        cjk1_hits = [by_cid[cid] for cid, _ in lexical_search(idx, "龙", ro, top_k=5)]
        assert "cjk_a.md" in cjk1_hits
        cjk4_hits = [by_cid[cid] for cid, _ in lexical_search(idx, "京都市区 北京大学城", ro, top_k=5)]
        assert {"cjk_a.md", "cjk_b.md"}.issubset(set(cjk4_hits))

        elig = retrieval_fts_query.eligible_mask(idx)
        assert retrieval_lexical.extract_multilingual_anchors(ro, idx, np.zeros(idx.size, dtype=bool), "alpha") == []

        # Exercise CJK 3/4-char PMI anchors + missing CJK span bigrams + vocab/decomp/umlaut/PMI pruning
        cjk_anchors = dict(
            retrieval_lexical.extract_multilingual_anchors(
                ro, idx, elig, "京都市区 北京大学城 龙 龟 京都市区不存在", max_df_filter=1
            )
        )
        assert isinstance(cjk_anchors, dict)
        cjk4_anchors = dict(
            retrieval_lexical.extract_multilingual_anchors(
                ro, idx, elig, "京都市区 北京大学城 龙 龟 京都市区不存在", max_df_filter=4
            )
        )
        assert "cjk_pmi:京都市区" in cjk4_anchors or "cjk_pmi:京都" in str(cjk4_anchors)
        pruned_anchors = retrieval_lexical.extract_multilingual_anchors(
            ro,
            idx,
            elig,
            "commonword wasser pumpe müller baeckerei bäckerei baeckeroffen kaltwasserpumpe c++ alpha commonword",
            max_df_filter=1,
        )
        assert isinstance(pruned_anchors, list)
        # Non-co-occurring adjacent pair + cached umlaut primary/reverse hit
        _ = retrieval_lexical.extract_multilingual_anchors(
            ro, idx, elig, "bäckerei baeckerei bäckereien baeckereien commonword wasser c++", max_df_filter=1
        )
        _ = retrieval_lexical.extract_multilingual_anchors(
            ro, idx, elig, "alpha dragon_missing_tok müller commonword", max_df_filter=2
        )

        # CJK title extraction, short 2-char title pruning, d_bridge filtering, and empty guards
        trefs_cjk = retrieval_lexical.extract_title_references(
            "京都市区 Go", idx, ro, elig, idx.size, 2, 2, all_eligible=True
        )
        assert any(tr[0] == "京都市区" for tr in trefs_cjk)
        assert all(tr[0] != "go" for tr in trefs_cjk)
        assert (
            retrieval_lexical.extract_title_references("京都市区", idx, ro, elig, idx.size, 0, 0, all_eligible=True)
            == []
        )
        assert retrieval_lexical.extract_title_references("   ", idx, ro, elig, idx.size, 4, 4, all_eligible=True) == []

        out_empty, trunc_empty = retrieval_fts_query.match_postings(ro, idx, elig, "")
        assert out_empty.dtype == np.int32 and out_empty.size == 0 and trunc_empty is False
        out_lim, trunc_lim = retrieval_fts_query.match_postings(ro, idx, elig, '"commonword"', row_limit=1)
        assert out_lim.dtype == np.int32 and out_lim.size == 0 and trunc_lim is True
        with pytest.raises(sqlite3.OperationalError):
            retrieval_fts_query.match_postings(ro, idx, elig, '"unclosed')

        p_cache: dict[tuple[str, bool, bool], NDArray[np.int32]] = {}
        oversized: set[tuple[str, bool, bool]] = set()
        assert (
            retrieval_fts_query.lookup_u61_postings(
                ro, idx, elig, "", postings_cache=p_cache, oversized_keys=oversized, all_eligible=True
            ).size
            == 0
        )
        assert (
            retrieval_fts_query.lookup_u61_postings(
                ro,
                idx,
                elig,
                "commonword",
                postings_cache=p_cache,
                row_limit=1,
                oversized_keys=oversized,
                all_eligible=True,
            ).size
            == 0
        )
        assert ("commonword", False, False) in oversized
        assert (
            retrieval_fts_query.lookup_u61_postings(
                ro,
                idx,
                elig,
                "commonword",
                postings_cache=p_cache,
                row_limit=1,
                oversized_keys=oversized,
                all_eligible=True,
            ).size
            == 0
        )
        single_vocab: dict[str, int] = {}
        retrieval_fts_query.fetch_vocab_docs(ro, ["single_unseen_vocab_term"], single_vocab)
        assert single_vocab == {"single_unseen_vocab_term": 0}


def test_retrieval_ssot_helpers_and_title_matcher_parity(tmp_path: Path) -> None:
    from yaw.retrieval.lexical import extract_title_references

    # recall_pool_k floors at RECALL_POOL_MIN (50) and expands linearly past top_k * 4
    assert recall_pool_k(1) == 50
    assert recall_pool_k(10) == 50
    assert recall_pool_k(15) == 60

    # normalize_embedding_batch: 1D promotion, expected_rows/expected_dim checks, nan/zero rejections
    assert np.allclose(normalize_embedding_batch([3.0, 4.0]), [[0.6, 0.8]], atol=1e-6)
    with pytest.raises(YawRuntimeError) as exc_rows:
        normalize_embedding_batch([[1.0, 0.0]], expected_rows=2, label="Probe")
    assert exc_rows.value.code == "MODEL_ERROR"
    with pytest.raises(YawRuntimeError) as exc_dim:
        normalize_embedding_batch([[1.0, 0.0]], expected_dim=3, label="Probe")
    assert exc_dim.value.code == "MODEL_ERROR"
    with pytest.raises(YawRuntimeError) as exc_zero:
        normalize_embedding_batch([[0.0, 0.0]], label="Probe")
    assert exc_zero.value.code == "MODEL_ERROR"

    # hydrate_chunk_ids happy + missing chunk_id strict failure
    cfg = make_test_config(tmp_path, chunk_size=200, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "doc.md").write_text("# Booster Alpha\nNominal thruster calibration.\n", encoding="utf-8")
    _index_corpus(cfg)
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        cid = int(idx.chunk_ids[0])
        hydrated = hydrate_chunk_ids(idx, [(cid, 0.75)], cfg.corpus_root, conn=ro, strict=True)
        assert len(hydrated) == 1 and hydrated[0].pointer.chunk_id == cid
        assert hydrate_chunk_ids(idx, [(999_999, 0.5)], cfg.corpus_root, conn=ro, strict=False) == ()

        # Drift on disk causes stale_on_disk=True when strict=False and CONSISTENCY_ERROR when strict=True
        (cfg.corpus_root / "doc.md").write_text("# Booster Alpha\nDrifted body.\n", encoding="utf-8")
        assert hydrate_chunk_ids(idx, [(cid, 0.75)], cfg.corpus_root, conn=ro, strict=False)[0].stale_on_disk is True
        with pytest.raises(YawRuntimeError) as exc_drifted_cid:
            hydrate_chunk_ids(idx, [(cid, 0.75)], cfg.corpus_root, conn=ro, strict=True)
        assert exc_drifted_cid.value.code == "CONSISTENCY_ERROR"

        # match_title_keys SSOT shared identically by graph & lexical title-reference matching
        title_tbl: dict[str, tuple[int, dict[tuple[str, ...], tuple[int, ...]]]] = {
            "booster": (2, {("booster", "alpha"): (0,)}),
            "booster alpha": (2, {("booster", "alpha"): (0,)}),
        }
        assert match_title_keys("inspect booster alpha valve", title_tbl) == [("booster", "alpha")]
        if idx.title_by_first_word:
            elig = np.ones(idx.size, dtype=bool)
            refs = extract_title_references(
                "Booster Alpha check",
                idx,
                ro,
                elig,
                idx.size,
                1,
                1,
                all_eligible=True,
            )
            assert any(item[0] == "booster alpha" for item in refs)


def test_locked_connection_no_leak_nested_snapshot_tx_and_filtered_title_refs(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path / "snap_perf", chunk_size=300, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "alpha.md").write_text("# Alpha Lattice\nAlpha Lattice telemetry reference.\n", encoding="utf-8")
    (cfg.corpus_root / "beta.md").write_text("# Beta Node\nBeta Node references Alpha Lattice.\n", encoding="utf-8")
    _index_corpus(cfg)

    # 1. Repeated open_readonly_db + snapshot_tx must carry per-instance locks with zero global dict leak
    for _ in range(25):
        with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
            assert isinstance(ro, retrieval_db._LockedConnection)
            with retrieval_db.snapshot_tx(ro, require_fts=True):
                assert ro.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 2
    assert retrieval_db._FALLBACK_STATES == {}

    # 2. Plain sqlite3.Connection fallback cleans up active-scope entries cleanly
    with contextlib.closing(sqlite3.connect(":memory:")) as mem:
        mem.execute("CREATE TABLE chunks (chunk_id INTEGER PRIMARY KEY)")
        with retrieval_db.snapshot_tx(mem, require_fts=False):
            assert len(retrieval_db._FALLBACK_STATES) == 1
            with retrieval_db.snapshot_tx(mem, require_fts=False):
                assert mem.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
        assert retrieval_db._FALLBACK_STATES == {}

        # Outer require_fts=False -> inner require_fts=True still catches missing chunk_fts and rolls back cleanly
        with (
            pytest.raises(YawRuntimeError) as exc_nf,
            retrieval_db.snapshot_tx(mem, require_fts=False),
            retrieval_db.snapshot_tx(mem, require_fts=True),
        ):
            pass
        assert exc_nf.value.code == "CONSISTENCY_ERROR"
        assert not mem.in_transaction
        assert retrieval_db._FALLBACK_STATES == {}

    # 3. Nested snapshot_tx(..., require_fts=True) scans sqlite_master at most once per outer snapshot
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        q_vec = _EMBED_64(["alpha lattice"])[0]
        sql_trace: list[str] = []
        ro.set_trace_callback(sql_trace.append)
        try:
            with retrieval_db.snapshot_tx(ro, require_fts=True), retrieval_db.snapshot_tx(ro, require_fts=True):
                _ = search_index(idx, q_vec, query_text="Alpha Lattice", conn=ro, top_k=2)
        finally:
            ro.set_trace_callback(None)
        master_scans = [s for s in sql_trace if "sqlite_master" in s]
        assert len(master_scans) == 1

        # 4. Filtered extract_title_references (all_eligible=False) restricts positions via eligible mask
        masked = retrieval_fts_query.eligible_mask(idx, masked_rel_paths=("alpha.md",))
        refs_all = retrieval_lexical.extract_title_references(
            "Alpha Lattice Beta Node",
            idx,
            ro,
            retrieval_fts_query.eligible_mask(idx),
            idx.size,
            2,
            2,
            all_eligible=True,
        )
        refs_masked = retrieval_lexical.extract_title_references(
            "Alpha Lattice Beta Node",
            idx,
            ro,
            masked,
            int(np.count_nonzero(masked)),
            2,
            2,
            all_eligible=False,
        )
        assert any(r[0] == "alpha lattice" for r in refs_all)
        assert all(r[0] != "alpha lattice" for r in refs_masked)
        assert any(r[0] == "beta node" for r in refs_masked)
