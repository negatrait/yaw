"""Unmocked real-substrate tests for M_FINAL_1B 1-bit RaBitQ, cyclic diffusion, unicode61 FTS5, and hydration."""

from __future__ import annotations

import ast
import builtins
import contextlib
import functools
import hashlib
import json
import math
import sqlite3
import struct
import tempfile
import threading
import tracemalloc
import zlib
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from cocoindex.connectorkits.fingerprint import fingerprint_str
from numpy.typing import NDArray

import yaw.retrieval as retrieval_mod
import yaw.retrieval.db as retrieval_db
import yaw.retrieval.diffusion as retrieval_diffusion
import yaw.retrieval.graph as retrieval_graph
import yaw.retrieval.hydration as retrieval_hydration
import yaw.retrieval.lexical as retrieval_lexical
import yaw.retrieval.rabitq as retrieval_rabitq
import yaw.retrieval.rescore as retrieval_rescore
import yaw.retrieval.search as retrieval_search
from tests.wire_replay import make_test_config, topic_embed
from yaw.core import ChunkPointer, HydratedPassage, YawConfig, YawRuntimeError, split_lf_lines
from yaw.pipeline import (
    chunk_file_content,
    close_pipeline,
    open_managed_db,
    reconcile_index_tables,
    start_pipeline,
    update_pipeline_once,
)
from yaw.retrieval import (
    NO_MATCHES_TEXT,
    SearchResult,
    SentenceRescorePlan,
    build_recall_payload,
    build_retrieval_index,
    compute_db_fingerprints_and_mean,
    compute_index_artifacts,
    dedup_ranked_positions,
    dump_recall_json,
    empty_retrieval_index,
    expand_citation_neighbors,
    fetch_chunk_pointers,
    fetch_chunk_titles,
    finalize_search_rescore,
    format_recall_text,
    hydrate_chunk_ids,
    hydrate_passage,
    hydrate_ranked_passages,
    lexical_search,
    normalize_embedding_batch,
    normalize_fts_unicode61,
    open_readonly_db,
    prepare_search_rescore,
    recall_pool_k,
    sanitize_slip_label,
    search_index,
    split_chunk_sentences,
)
from yaw.retrieval.graph import build_citation_graph
from yaw.retrieval.types import CACHE_MAX_ENTRIES, empty_chunk_columns

_EMBED_64 = functools.partial(topic_embed, dim=64, noise_scale=0.001)


def _identical_embed(texts: list[str], *, dim: int = 64) -> NDArray[np.float32]:
    out = np.zeros((len(texts), dim), dtype=np.float32)
    out[:, 0] = 1.0
    return out


def _index_corpus(
    cfg: YawConfig,
    *,
    embed_fn=_EMBED_64,
) -> None:
    session = start_pipeline(cfg, embed_fn=embed_fn, live=False)
    try:
        update_pipeline_once(session)
    finally:
        close_pipeline(session)


def test_retrieval_module_isolation_and_unicode61_normalization() -> None:
    assert retrieval_mod.__file__ is not None
    imported_tops: set[str] = set()
    imported_full: set[str] = set()
    for py_file in sorted(Path(retrieval_mod.__file__).parent.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_tops.add(alias.name.split(".")[0])
                    imported_full.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imported_tops.add(node.module.split(".")[0])
                imported_full.add(node.module)
    assert {"sqlite_vec", "spacy", "optuna", "dspy", "fastmcp", "sentence_transformers"}.isdisjoint(imported_tops)
    assert all(
        mod == "cocoindex.connectorkits.fingerprint"
        for mod in imported_full
        if mod == "cocoindex" or mod.startswith("cocoindex.")
    )

    assert normalize_fts_unicode61("Café Straße") == "café strasse"
    assert normalize_fts_unicode61("Müller Über") == "müller über"
    assert normalize_fts_unicode61("碎叶") == "碎叶"
    assert normalize_fts_unicode61("京都市区") == "京都 都市 市区"


def test_empty_db_and_not_ready_conditions(tmp_path: Path) -> None:
    missing_db = tmp_path / "missing.db"
    with pytest.raises(YawRuntimeError) as exc_missing:
        open_readonly_db(missing_db)
    assert exc_missing.value.code == "INDEX_NOT_READY"

    empty_db = tmp_path / "empty.db"
    with contextlib.closing(sqlite3.connect(empty_db)) as rw_conn:
        rw_conn.execute(
            "CREATE TABLE chunks (chunk_id INTEGER PRIMARY KEY, embedding_f16 BLOB, rel_path TEXT, "
            "source_hash TEXT, start_line INTEGER, end_line INTEGER, char_start INTEGER, "
            "char_end INTEGER, ast_island_start INTEGER, ast_island_end INTEGER, title TEXT)"
        )
        rw_conn.execute(
            'CREATE VIRTUAL TABLE chunk_fts USING fts5(title, body, tokenize="unicode61 remove_diacritics 1")'
        )
        rw_conn.commit()

    with contextlib.closing(open_readonly_db(empty_db)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        assert idx.size == 0
        assert empty_retrieval_index().size == 0
        q_vec = _EMBED_64(["alpha"])[0]
        res = search_index(idx, q_vec, query_text="alpha", conn=ro_conn, top_k=5)
        assert res.ranked == ()
        assert res.n_candidates == 0
        assert math.isinf(res.log_bf) and res.log_bf < 0
        assert lexical_search(idx, "alpha", ro_conn, top_k=5) == []
        with pytest.raises(YawRuntimeError) as exc_unknown:
            expand_citation_neighbors(idx, 123, corpus_root=tmp_path, conn=ro_conn)
        assert exc_unknown.value.code == "INVALID_INPUT"


def test_index_not_ready_for_unmaterialized_stale_or_mismatched_metadata(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path, chunk_size=300, chunk_overlap=0, min_chunk_size=20)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "a.md").write_text("# Alpha Doc\nAlpha material science reference.\n", encoding="utf-8")
    (cfg.corpus_root / "b.md").write_text("# Beta Doc\nBeta structural engineering notes.\n", encoding="utf-8")
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx_ok = build_retrieval_index(
            ro_conn,
            expected_embedding_model=cfg.embedding_model,
            expected_task_mode=cfg.embedding_task_mode,
        )
        assert idx_ok.size >= 2

        with pytest.raises(YawRuntimeError) as exc_model:
            build_retrieval_index(ro_conn, expected_embedding_model="different-embed-model")
        assert exc_model.value.code == "INDEX_NOT_READY"

        with pytest.raises(YawRuntimeError) as exc_mode:
            build_retrieval_index(ro_conn, expected_task_mode="search")
        assert exc_mode.value.code == "INDEX_NOT_READY"

    with contextlib.closing(sqlite3.connect(cfg.db_path)) as rw_conn:
        rw_conn.execute("UPDATE rabitq_index SET vec_sha256 = 'stale_sha' WHERE id = 1")
        rw_conn.commit()
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        with pytest.raises(YawRuntimeError) as exc_stale:
            build_retrieval_index(ro_conn)
        assert exc_stale.value.code == "INDEX_NOT_READY"

    with contextlib.closing(sqlite3.connect(cfg.db_path)) as rw_conn:
        rw_conn.execute("DROP TABLE rabitq_index")
        rw_conn.commit()
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        with pytest.raises(YawRuntimeError) as exc_drop_r:
            build_retrieval_index(ro_conn)
        assert exc_drop_r.value.code == "INDEX_NOT_READY"


def test_missing_fts_vocab_corrupt_blobs_and_conn_none_raise_consistency_error(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path, chunk_size=300, chunk_overlap=0, min_chunk_size=20)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "a.md").write_text("# Alpha\nFirst sample passage.\n", encoding="utf-8")
    (cfg.corpus_root / "b.md").write_text("# Beta\nSecond sample passage.\n", encoding="utf-8")
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        q_vec = _EMBED_64(["sample"])[0]
        with pytest.raises(YawRuntimeError) as exc_s_none:
            search_index(idx, q_vec, query_text="sample", conn=None)
        assert exc_s_none.value.code == "CONSISTENCY_ERROR"
        with pytest.raises(YawRuntimeError) as exc_l_none:
            lexical_search(idx, "sample", None)
        assert exc_l_none.value.code == "CONSISTENCY_ERROR"
        with pytest.raises(YawRuntimeError) as exc_e_none:
            expand_citation_neighbors(idx, int(idx.chunk_ids[0]), corpus_root=cfg.corpus_root, conn=None)
        assert exc_e_none.value.code == "CONSISTENCY_ERROR"

    # Corrupt rabitq_index codes_blob -> CONSISTENCY_ERROR
    with contextlib.closing(sqlite3.connect(cfg.db_path)) as rw_conn:
        rw_conn.execute("UPDATE rabitq_index SET codes_blob = X'0001' WHERE id = 1")
        rw_conn.commit()
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        with pytest.raises(YawRuntimeError) as exc_blob:
            build_retrieval_index(ro_conn)
        assert exc_blob.value.code == "CONSISTENCY_ERROR"

    # Dropped chunk_fts -> CONSISTENCY_ERROR
    no_fts = tmp_path / "no_fts"
    cfg_no_fts = make_test_config(no_fts, chunk_size=300, chunk_overlap=0, min_chunk_size=20)
    assert cfg_no_fts.corpus_root is not None and cfg_no_fts.db_path is not None
    cfg_no_fts.corpus_root.mkdir(parents=True)
    (cfg_no_fts.corpus_root / "x.md").write_text("# Alpha\nSome body text here.\n", encoding="utf-8")
    (cfg_no_fts.corpus_root / "y.md").write_text("# Beta\nMore body text here.\n", encoding="utf-8")
    _index_corpus(cfg_no_fts)
    with contextlib.closing(sqlite3.connect(cfg_no_fts.db_path)) as rw_conn:
        rw_conn.execute("DROP TABLE chunk_fts")
        rw_conn.commit()
    with contextlib.closing(open_readonly_db(cfg_no_fts.db_path)) as ro_conn:
        idx_nf = build_retrieval_index(ro_conn)
        q_vec = _EMBED_64(["body"])[0]
        with pytest.raises(YawRuntimeError) as exc_fts_s:
            search_index(idx_nf, q_vec, query_text="body", conn=ro_conn)
        assert exc_fts_s.value.code == "CONSISTENCY_ERROR"
        with pytest.raises(YawRuntimeError) as exc_fts_l:
            lexical_search(idx_nf, "body", ro_conn)
        assert exc_fts_l.value.code == "CONSISTENCY_ERROR"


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

        # Rank-1 Cholesky DPP + MaxP deferral: multi-chunk doc must not starve backup.md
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


def test_uncropped_hydration_corrupt_utf8_and_unbounded_routes(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path, chunk_size=2000, chunk_overlap=0, min_chunk_size=20)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    long_line = "Detailed orbital specification line with unique marker TailTokenZ99. " * 20
    (cfg.corpus_root / "long.md").write_text(f"# Long Passage\n{long_line}\n", encoding="utf-8")
    (cfg.corpus_root / "other.md").write_text("# Other\nCompact passage body.\n", encoding="utf-8")
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        long_pos = next(i for i in range(idx.size) if idx.rel_path_at(i) == "long.md")
        long_ptr = retrieval_mod.fetch_chunk_pointers(ro_conn, idx, [long_pos])[long_pos]

        uncropped = hydrate_passage(long_ptr, cfg.corpus_root, score=0.9)
        assert not uncropped.stale_on_disk
        assert len(uncropped.text) > 1000
        assert "TailTokenZ99" in uncropped.text
        assert "[... cropped ...]" not in uncropped.text

        cropped = hydrate_passage(long_ptr, cfg.corpus_root, score=0.9, max_chars=220)
        assert len(cropped.text) <= 220

        slip = format_recall_text({**build_recall_payload([uncropped]), "card_queued": True})
        assert "TailTokenZ99" in slip
        assert "scout: queued" in slip

        # Corrupt UTF-8 bytes on disk must fail loudly with CONSISTENCY_ERROR rather than masking replacement chars
        bad_file = cfg.corpus_root / "bad_utf8.md"
        bad_file.write_bytes(b"\xff\xfe\xfd invalid utf8")
        bad_ptr = ChunkPointer(
            chunk_id=999,
            rel_path="bad_utf8.md",
            source_hash="0" * 64,
            start_line=1,
            end_line=1,
            char_start=0,
            char_end=4,
            ast_island_start=1,
            ast_island_end=1,
            title="",
        )
        with pytest.raises(YawRuntimeError) as exc_utf8:
            hydrate_passage(bad_ptr, cfg.corpus_root, score=0.5)
        assert exc_utf8.value.code == "CONSISTENCY_ERROR"


def test_single_pass_title_hydration_and_lazy_diffusion_operators(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = make_test_config(tmp_path, chunk_size=220, chunk_overlap=0, min_chunk_size=20)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)

    multi_body = (
        "\n\n# Alpha \u2014 Bridge\n"
        "Alpha Bridge references Target Doc for telemetry calibration.\n\n"
        + "Detailed manifold lattice section one with orbital booster notes.\n\n"
        + "Detailed manifold lattice section two referencing Target Doc again.\n"
    )
    (cfg.corpus_root / "multi.md").write_text(multi_body, encoding="utf-8")
    (cfg.corpus_root / "target.md").write_text(
        "# Target Doc\nTarget Doc records unique XylophoneZither harmonic proof.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "plain.txt").write_text(
        "Plain unheaded note mentioning unrelated basalt sample.\n",
        encoding="utf-8",
    )
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        assert idx.doc_titles == {"multi.md": "Alpha - Bridge", "target.md": "Target Doc"}
        assert idx.diffusion_ops is not None
        assert idx.diffusion_ops.m_fwd_t is None
        assert idx.diffusion_ops.r_rev is None

        # target.md has 0 outgoing citations and 1 incoming citation -> has_rev must populate inv_m > 0
        target_pos = next(i for i in range(idx.size) if idx.rel_path_at(i) == "target.md")
        assert float(idx.diffusion_ops.inv_m[target_pos]) > 0.0

        # Query for Alpha Bridge diffuses across tangent-steered citation edge to Target Doc
        q_vec = _EMBED_64(["alpha bridge"])[0]
        res = search_index(idx, q_vec, query_text="Alpha Bridge", conn=ro_conn, top_k=5)
        res_paths = [idx.rel_path_at(p) for cid, _ in res.ranked if (p := idx.pos_of(cid)) is not None]
        assert "multi.md" in res_paths and "target.md" in res_paths

        multi_cid = next(int(idx.chunk_ids[i]) for i in range(idx.size) if idx.rel_path_at(i) == "multi.md")
        nbs = expand_citation_neighbors(idx, multi_cid, corpus_root=cfg.corpus_root, conn=ro_conn, top_k=5)
        assert any(idx.rel_path_at(p) == "target.md" for cid, _ in nbs if (p := idx.pos_of(cid)) is not None)

        n_fp, _, _, _, cols, _ = compute_db_fingerprints_and_mean(ro_conn)

        # Confirm streaming compute_index_artifacts opens each corpus file once per streaming pass (Pass 1 + Pass 2 = 2)
        corpus_resolved = cfg.corpus_root.resolve()
        opens_by_name: dict[str, int] = {}
        opens_lock = threading.Lock()
        orig_open = Path.open

        def counted_open(self: Path, *args: Any, **kwargs: Any) -> Any:
            if self.resolve().parent == corpus_resolved:
                with opens_lock:
                    opens_by_name[self.name] = opens_by_name.get(self.name, 0) + 1
            return orig_open(self, *args, **kwargs)

        monkeypatch.setattr(Path, "open", counted_open)

        artifacts = compute_index_artifacts(ro_conn, cfg.corpus_root)
        assert opens_by_name == {"multi.md": 2, "plain.txt": 2, "target.md": 2}
        assert artifacts.n_chunks == n_fp == int(cols.chunk_ids.size)

        # Missing or non-directory corpus_root fails fast with CONSISTENCY_ERROR across builders
        missing_root = tmp_path / "missing_corpus_root"
        missing_any: Any = None
        for invalid_root in (missing_root, missing_any):
            with pytest.raises(YawRuntimeError) as exc_art:
                compute_index_artifacts(ro_conn, invalid_root)
            assert exc_art.value.code == "CONSISTENCY_ERROR"
    with contextlib.closing(open_managed_db(cfg.db_path)) as bad_mgr:
        with pytest.raises(YawRuntimeError) as exc_rec:
            reconcile_index_tables(
                bad_mgr,
                embedding_model=cfg.embedding_model,
                task_mode=cfg.embedding_task_mode,
                corpus_root=missing_root,
            )
        assert exc_rec.value.code == "CONSISTENCY_ERROR"

    # Empty doc_titles_blob fails cleanly with CONSISTENCY_ERROR
    with contextlib.closing(sqlite3.connect(cfg.db_path)) as rw_conn:
        rw_conn.execute("UPDATE citation_graph SET doc_titles_blob = X'' WHERE id = 1")
        rw_conn.commit()
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        with pytest.raises(YawRuntimeError) as exc_dt:
            build_retrieval_index(ro_conn)
        assert exc_dt.value.code == "CONSISTENCY_ERROR"


def _compute_exact_post(
    idx: retrieval_mod.RetrievalIndex,
    q_vec: NDArray[np.float32],
    query_text: str,
    conn: sqlite3.Connection,
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    eligible = retrieval_lexical.eligible_mask(idx)
    n_eff = int(np.sum(eligible))
    t_path = math.sqrt(max(1.0, idx.d_eff) / max(1.0, math.log(float(n_eff) + 1.0)))
    assert idx.diffusion_ops is not None
    _, _, post, _, _, _, _, _ = retrieval_search._score_query_evidence(
        idx, q_vec, query_text, conn, eligible, [], n_eff, t_path, idx.diffusion_ops
    )
    return post, eligible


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


def test_dedup_next_labels_zero_tail_opens_and_cache_caps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = make_test_config(tmp_path, chunk_size=260, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    for i in range(12):
        if i == 3:
            body = 'Plain note "quoted"\twith   orbital booster notes\n'
        else:
            body = f'# Orbital "Title" {i:02d} {"X" * 70}\nOrbital booster calibration item {i:02d}.\n'
        (cfg.corpus_root / f"item_{i:02d}.md").write_text(body, encoding="utf-8")
    _index_corpus(cfg)

    q = "orbital booster calibration"
    q_vec = _EMBED_64([q])[0]
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        res = search_index(idx, q_vec, query_text=q, conn=ro_conn, top_k=2, pool_k=50)
        assert len(res.next_candidates) == 3

        # Delete ALL 3 tail files on disk before hydration + payload formatting
        tail_paths = {idx.rel_path_at(p) for cid, _ in res.next_candidates if (p := idx.pos_of(cid)) is not None}
        for rel_tail in tail_paths:
            (cfg.corpus_root / rel_tail).unlink()

        opened_paths: list[str] = []
        hydrate_calls: list[int] = []
        orig_open = builtins.open
        orig_read_bytes = Path.read_bytes
        orig_read_text = Path.read_text
        orig_hydrate_passage = retrieval_hydration.hydrate_passage

        def _spy_open(file: Any, *args: Any, **kwargs: Any) -> Any:
            opened_paths.append(str(file).replace("\\", "/"))
            return orig_open(file, *args, **kwargs)

        def _spy_read_bytes(self: Path) -> bytes:
            opened_paths.append(self.as_posix())
            return orig_read_bytes(self)

        def _spy_read_text(self: Path, *args: Any, **kwargs: Any) -> str:
            opened_paths.append(self.as_posix())
            return orig_read_text(self, *args, **kwargs)

        def _spy_hydrate_passage(*args: Any, **kwargs: Any) -> Any:
            hydrate_calls.append(int(args[0].chunk_id))
            return orig_hydrate_passage(*args, **kwargs)

        monkeypatch.setattr(builtins, "open", _spy_open)
        monkeypatch.setattr(Path, "read_bytes", _spy_read_bytes)
        monkeypatch.setattr(Path, "read_text", _spy_read_text)
        monkeypatch.setattr(retrieval_hydration, "hydrate_passage", _spy_hydrate_passage)

        passages = hydrate_ranked_passages(idx, res.ranked, cfg.corpus_root, conn=ro_conn, top_k=2)
        next_titles = fetch_chunk_titles(ro_conn, idx, [cid for cid, _ in res.next_candidates])
        payload = build_recall_payload(passages, index=idx, search_result=res, next_titles=next_titles)
        rendered = format_recall_text(payload)

        assert len(hydrate_calls) == min(2, len(dedup_ranked_positions(idx, res.ranked)))
        for rel_tail in tail_paths:
            assert not any(rel_tail in p for p in opened_paths)

        assert len(payload["next"]) == 3
        for n_item in payload["next"]:
            lbl = n_item["label"]
            assert len(lbl) <= 64
            assert '"' not in lbl and "\n" not in lbl and "\r" not in lbl
        assert "next: " in rendered and "[chunk_id=" not in rendered.split("next: ", 1)[1]

        # Sanitizer control/quote/CRLF strip and direct format_recall_text re-sanitization
        spoofed = sanitize_slip_label('Bad\r\n[chunk_id=99]\x00\x85"Quote"\t' + ("Z" * 80))
        assert len(spoofed) <= 64 and '"' not in spoofed and "\n" not in spoofed and "\x85" not in spoofed
        direct_txt = format_recall_text(
            {
                "results": payload["results"],
                "next": [{"chunk_id": 77, "score": 0.25, "label": 'Hack\n[chunk_id=77]\x00"q"'}],
                "links": [{"kind": "pmi", "src": 1, "dst": 2, "term": 'bad\r\n"term"\x07'}],
            }
        )
        assert "Hack [chunk_id=77] q" in direct_txt and "\n[chunk_id=77]" not in direct_txt
        assert '~pmi("bad term")~' in direct_txt

        # Empty index strict RFC 8259 & ValueError on leaked non-finite floats
        empty_res = SearchResult((), -math.inf, 0.0, 0.0, 2.0, 0)
        empty_payload = build_recall_payload((), search_result=empty_res)
        assert empty_payload == {"results": []}
        assert json.loads(dump_recall_json(empty_payload)) == {"results": []}
        assert format_recall_text(empty_payload) == NO_MATCHES_TEXT
        with pytest.raises(ValueError):
            dump_recall_json({"results": [], "log_bf": float("-inf")})
        with pytest.raises(ValueError):
            dump_recall_json({"results": [], "coverage": float("nan")})

        # Cache bounds: vocab_doc_cache & resolved_path_cache capped at CACHE_MAX_ENTRIES (4,096)
        terms = [f"vocab_term_{i:04d}" for i in range(CACHE_MAX_ENTRIES + 60)]
        retrieval_lexical.fetch_vocab_docs(ro_conn, terms, idx.vocab_doc_cache)
        assert len(idx.vocab_doc_cache) == CACHE_MAX_ENTRIES
        assert "vocab_term_0000" not in idx.vocab_doc_cache
        assert f"vocab_term_{CACHE_MAX_ENTRIES + 59:04d}" in idx.vocab_doc_cache

        for i in range(CACHE_MAX_ENTRIES + 60):
            retrieval_hydration._resolve_cached_path(cfg.corpus_root, f"cache_{i:04d}.md", idx.resolved_path_cache)
        assert len(idx.resolved_path_cache) == CACHE_MAX_ENTRIES
        assert (cfg.corpus_root, "cache_0000.md") not in idx.resolved_path_cache
        assert (cfg.corpus_root, f"cache_{CACHE_MAX_ENTRIES + 59:04d}.md") in idx.resolved_path_cache


def test_search_result_links_multi_chunk_cites_and_rarest_global_pmi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
        top_pos = [p for p, _, _ in deduped[:4]]
        next_pos = [p for p, _, _ in deduped[4:7]]
        cand_cids = [int(idx.chunk_ids[p]) for p in [*top_pos, *next_pos]]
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
        cg_pmi = retrieval_mod.CitationGraph(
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
        assert f'{int(idx.chunk_ids[p0])}~pmi("rare phrase")~{int(idx.chunk_ids[p2])}' in rendered_links


def test_resolve_hydrated_line_span_contract() -> None:
    from yaw.retrieval.hydration import resolve_hydrated_line_span

    ptr = ChunkPointer(
        chunk_id=10,
        rel_path="doc.md",
        source_hash="0" * 64,
        start_line=5,
        end_line=7,
        ast_island_start=3,
        ast_island_end=12,
        title="Sec",
    )
    assert resolve_hydrated_line_span(ptr, include_island=False) == (5, 7)
    assert resolve_hydrated_line_span(ptr, include_island=False, total_lines=20) == (5, 7)
    assert resolve_hydrated_line_span(ptr, include_island=True) == (3, 12)
    assert resolve_hydrated_line_span(ptr, include_island=True, total_lines=20) == (3, 12)
    assert resolve_hydrated_line_span(ptr, include_island=True, total_lines=10) == (3, 10)

    # (1, 1) sentinel on multi-line file must NEVER widen (5, 7) to (1, 7)
    sentinel_ptr = ChunkPointer(
        chunk_id=11,
        rel_path="legacy.md",
        source_hash="0" * 64,
        start_line=5,
        end_line=7,
        ast_island_start=1,
        ast_island_end=1,
        title="",
    )
    assert resolve_hydrated_line_span(sentinel_ptr, include_island=True, total_lines=20) == (5, 7)

    # Cap below _MAX_HYDRATE_SPAN (10_000) while preserving [start_line, end_line]
    huge_ptr = ChunkPointer(
        chunk_id=12,
        rel_path="huge.md",
        source_hash="0" * 64,
        start_line=5,
        end_line=7,
        ast_island_start=1,
        ast_island_end=25_000,
        title="Huge",
    )
    es, ee = resolve_hydrated_line_span(huge_ptr, include_island=True, total_lines=30_000)
    assert es <= 5 <= 7 <= ee
    assert ee - es + 1 <= 10_000


def test_hydrate_passage_exact_and_ranked_maxp_island_expansion_and_drift(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path, chunk_size=140, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    alpha_doc = cfg.corpus_root / "guide.md"
    alpha_doc.write_text(
        "# Doc Root\n\n"
        "## Alpha Section\n\n"
        "Alpha line 1 explains orbital booster valve telemetry clearly.\n\n"
        "Alpha line 2 expands secondary manifold pressure calibration data.\n\n"
        "Alpha line 3 closes alpha section diagnostics cleanly.\n\n"
        "## Beta Section\n\n"
        "Beta independent basalt survey summary.\n",
        encoding="utf-8",
    )
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        ptr_map = fetch_chunk_pointers(ro_conn, idx, list(range(idx.size)))
        alpha_ptrs = sorted(
            (p for p in ptr_map.values() if p.title == "Alpha Section"),
            key=lambda p: p.start_line,
        )
        beta_ptr = next(p for p in ptr_map.values() if p.title == "Beta Section")
        assert len(alpha_ptrs) >= 2
        p1, p2 = alpha_ptrs[0], alpha_ptrs[1]
        assert (p1.ast_island_start, p1.ast_island_end) == (p2.ast_island_start, p2.ast_island_end)
        es, ee = p1.ast_island_start, p1.ast_island_end
        assert es <= p1.start_line and ee > p1.end_line

        # hydrate_passage defaults to include_island=False -> exact [sl, el]
        exact = hydrate_passage(p2, cfg.corpus_root, score=0.8)
        assert not exact.stale_on_disk
        assert exact.resolved_start_line == p2.start_line
        assert exact.resolved_end_line == p2.end_line
        assert exact.hydrated_start_line == p2.start_line
        assert exact.hydrated_end_line == p2.end_line

        exp_from_p2 = hydrate_passage(p2, cfg.corpus_root, score=0.8, include_island=True)
        assert exp_from_p2.resolved_start_line == es and exp_from_p2.resolved_end_line == ee
        assert exp_from_p2.text.startswith("## Alpha Section\n")
        assert not exp_from_p2.text.startswith("Alpha Section\n## Alpha Section")

        # Non-hydrating dedup coalesces same island iff include_island=True
        ranked = [(p1.chunk_id, 0.9), (p2.chunk_id, 0.8), (beta_ptr.chunk_id, 0.7)]
        assert len(dedup_ranked_positions(idx, ranked, include_island=False)) == 3
        dedup_island = dedup_ranked_positions(idx, ranked, include_island=True)
        assert [cid for _, cid, _ in dedup_island] == [p1.chunk_id, beta_ptr.chunk_id]

        # hydrate_ranked_passages defaults to include_island=True -> MaxP island coalescing + (es-ee)
        passages = hydrate_ranked_passages(idx, ranked, cfg.corpus_root, conn=ro_conn, top_k=5)
        assert len(passages) == 2
        hp_alpha, hp_beta = passages
        assert hp_alpha.pointer.chunk_id == p1.chunk_id
        assert hp_alpha.resolved_start_line == es
        assert hp_alpha.resolved_end_line == ee
        assert hp_alpha.text.startswith("## Alpha Section\n")
        assert not hp_alpha.text.startswith("Alpha Section\n## Alpha Section")
        assert "Alpha line 1" in hp_alpha.text and "Alpha line 3" in hp_alpha.text
        assert "Beta independent" not in hp_alpha.text

        payload = build_recall_payload(passages)
        src0 = payload["results"][0]["source"]
        assert src0["start_line"] == es and src0["end_line"] == ee and src0["title"] == "Alpha Section"
        txt = format_recall_text(payload)
        assert f"(guide.md:{es}-{ee})" in txt
        assert "scout: queued" not in txt
        assert f"guide.md:{p1.start_line}-{p1.end_line}" not in txt

        # source_hash verification uses fingerprint_str (NOT sha256) on exact [sl, el] slice
        lines = alpha_doc.read_text(encoding="utf-8").splitlines()
        raw_p2 = "\n".join(lines[p2.start_line - 1 : p2.end_line])
        assert p2.source_hash == fingerprint_str(raw_p2).hex()
        sha_ptr = ChunkPointer(
            chunk_id=p2.chunk_id,
            rel_path=p2.rel_path,
            source_hash=hashlib.sha256(raw_p2.encode("utf-8")).hexdigest(),
            start_line=p2.start_line,
            end_line=p2.end_line,
            char_start=p2.char_start,
            char_end=p2.char_end,
            ast_island_start=p2.ast_island_start,
            ast_island_end=p2.ast_island_end,
            title=p2.title,
        )
        assert hydrate_passage(sha_ptr, cfg.corpus_root).stale_on_disk is True

        # Mutate a line inside p1's [sl, el] -> p1 flags stale while beta remains clean; strict=True raises
        mutated = list(lines)
        mutated[p1.start_line - 1] = "## Alpha Section MUTATED"
        alpha_doc.write_text("\n".join(mutated) + "\n", encoding="utf-8")
        stale_passages = hydrate_ranked_passages(idx, ranked, cfg.corpus_root, conn=ro_conn, top_k=5)
        assert stale_passages[0].stale_on_disk is True and stale_passages[0].text == ""
        assert (
            stale_passages[1].stale_on_disk is False and hp_beta.pointer.chunk_id == stale_passages[1].pointer.chunk_id
        )
        with pytest.raises(YawRuntimeError) as exc_drift:
            hydrate_passage(p1, cfg.corpus_root, score=0.9, include_island=True, prepend_title=False, strict=True)
        assert exc_drift.value.code == "CONSISTENCY_ERROR"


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


def test_opening_header_hydration_doc_titles_and_lf_line_alignment(tmp_path: Path) -> None:
    doc_md = "# Main Doc\n\n## Section One\nFirst body.\n\n## Section Two\nSecond body.\n"
    (tmp_path / "main.md").write_text(doc_md, encoding="utf-8")
    md_pieces = chunk_file_content("main.md", doc_md, chunk_size=400, chunk_overlap=0, min_chunk_size=10)
    assert len(md_pieces) == 1 and md_pieces[0].title == "Main Doc"
    md_cols = retrieval_mod.ChunkColumns(
        chunk_ids=np.array([md_pieces[0].chunk_id], dtype=np.int64),
        path_idx=np.array([0], dtype=np.uint32),
        distinct_paths=("main.md",),
        start_line=np.array([md_pieces[0].start_line], dtype=np.int32),
        end_line=np.array([md_pieces[0].end_line], dtype=np.int32),
        char_start=np.array([md_pieces[0].char_start], dtype=np.int32),
        char_end=np.array([md_pieces[0].char_end], dtype=np.int32),
        ast_island_start=np.array([md_pieces[0].ast_island_start], dtype=np.int32),
        ast_island_end=np.array([md_pieces[0].ast_island_end], dtype=np.int32),
    )
    with contextlib.closing(sqlite3.connect(":memory:")) as mem_conn:
        mem_conn.execute("CREATE TABLE chunks (chunk_id INTEGER PRIMARY KEY, source_hash TEXT, title TEXT)")
        mem_conn.execute(
            "INSERT INTO chunks (chunk_id, source_hash, title) VALUES (?, ?, ?)",
            (md_pieces[0].chunk_id, md_pieces[0].source_hash, md_pieces[0].title),
        )
        cg = build_citation_graph(mem_conn, md_cols, tmp_path)
    assert cg.doc_titles == ("Main Doc",)

    py_text = (
        "@dataclass(frozen=True, slots=True)\n"
        "class ChunkPointer:\n"
        "    chunk_id: int\n\n"
        "    @property\n"
        "    def span_label(self) -> str:\n"
        '        return f"{self.chunk_id}"\n'
    )
    (tmp_path / "ptr.py").write_text(py_text, encoding="utf-8")
    py_pieces = chunk_file_content("ptr.py", py_text, chunk_size=400, chunk_overlap=0, min_chunk_size=10)
    assert len(py_pieces) == 1 and py_pieces[0].title == "class ChunkPointer"
    py_ptr = ChunkPointer(
        chunk_id=py_pieces[0].chunk_id,
        rel_path="ptr.py",
        source_hash=py_pieces[0].source_hash,
        start_line=py_pieces[0].start_line,
        end_line=py_pieces[0].end_line,
        char_start=py_pieces[0].char_start,
        char_end=py_pieces[0].char_end,
        ast_island_start=py_pieces[0].ast_island_start,
        ast_island_end=py_pieces[0].ast_island_end,
        title=py_pieces[0].title,
    )
    hp_py = hydrate_passage(py_ptr, tmp_path)
    assert not hp_py.stale_on_disk
    assert hp_py.text == py_pieces[0].body
    assert not hp_py.text.startswith("class ChunkPointer\n@dataclass")

    ff_text = "Alpha\x0cFormFeed\u2028LineSep.\n\n## Heading Below\n\nBody.\n"
    (tmp_path / "ff.md").write_text(ff_text, encoding="utf-8")
    ff_pieces = chunk_file_content("ff.md", ff_text, chunk_size=40, chunk_overlap=0, min_chunk_size=10)
    assert len(ff_pieces) == 2
    assert ff_pieces[1].start_line == 3 and ff_pieces[1].end_line == 5 and ff_pieces[1].title == "Heading Below"
    lf_lines = split_lf_lines(ff_text)
    for piece in ff_pieces:
        assert piece.source_hash == fingerprint_str("\n".join(lf_lines[piece.start_line - 1 : piece.end_line])).hex()
        hp_ff = hydrate_passage(
            ChunkPointer(
                chunk_id=piece.chunk_id,
                rel_path="ff.md",
                source_hash=piece.source_hash,
                start_line=piece.start_line,
                end_line=piece.end_line,
                char_start=piece.char_start,
                char_end=piece.char_end,
                ast_island_start=piece.ast_island_start,
                ast_island_end=piece.ast_island_end,
                title=piece.title,
            ),
            tmp_path,
        )
        assert not hp_ff.stale_on_disk and hp_ff.text == piece.body


def test_citation_graph_h1_isolation_no_synthetic_title_dup_and_single_line_dedup(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path, chunk_size=110, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)

    canonical_md = (
        "# Canonical Document Title\n\n"
        "Primary overview paragraph establishing canonical system baseline.\n\n"
        "## Appendix Zebra\n\n"
        "Appendix Zebra supplementary calibration table 1 details.\n\n"
        "## Notes Omega\n\n"
        "Notes Omega detailed operating notes record 1 summary.\n"
    )
    (cfg.corpus_root / "canonical.md").write_text(canonical_md, encoding="utf-8")
    (cfg.corpus_root / "alpha.md").write_text(
        "# Alpha Manifold\n\n"
        "## Methods\n\nAlpha methods orbital calibration telemetry.\n\n"
        "## Results\n\nAlpha results orbital convergence metric.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "beta.md").write_text(
        "# Beta System\n\nBeta system discusses results and omega behavior independently.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "worker.py").write_text(
        "def run(items):\n    for item in items:\n        yield item + 1\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "one.txt").write_text("Singleline token orbital calibration " * 12, encoding="utf-8")
    fenced_md = (
        "# Enclosing Section\n\n"
        "Introductory context paragraph.\n\n"
        "```python\n"
        "first_var = 'padding string inside fenced block to trigger split before comment'\n\n"
        "# fake comment\n"
        "def inner():\n"
        "    return 'payload'\n"
        "```\n"
    )
    (cfg.corpus_root / "fenced.md").write_text(fenced_md, encoding="utf-8")

    # Confirm hash ordering puts a later subsection before chunk 1 in canonical.md
    can_chunks = chunk_file_content("canonical.md", canonical_md, chunk_size=110, chunk_overlap=0, min_chunk_size=10)
    assert len(can_chunks) >= 3 and can_chunks[-1].chunk_id < can_chunks[0].chunk_id

    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        assert idx.citation_graph is not None
        assert idx.doc_titles == {
            "alpha.md": "Alpha Manifold",
            "beta.md": "Beta System",
            "canonical.md": "Canonical Document Title",
            "fenced.md": "Enclosing Section",
        }
        assert "worker.py" not in idx.doc_titles
        for bad_first in ("methods", "results", "appendix", "notes", "def"):
            assert bad_first not in idx.title_by_first_word

        # Canonical document title resolves from earliest line coordinate even when hash-sorted chunks invert order
        can_di = idx.distinct_paths.index("canonical.md")
        assert idx.citation_graph.doc_titles[can_di] == "Canonical Document Title"
        _, _, _, _, can_cols, _ = compute_db_fingerprints_and_mean(ro_conn)
        with pytest.raises(YawRuntimeError) as exc_bad_cg:
            build_citation_graph(ro_conn, can_cols, tmp_path / "missing_cg_root")
        assert exc_bad_cg.value.code == "CONSISTENCY_ERROR"

        # Beta mentioning "results" and "omega" must create zero outgoing citation edges
        beta_positions = [i for i in range(idx.size) if idx.rel_path_at(i) == "beta.md"]
        assert beta_positions
        for bp in beta_positions:
            assert idx.citation_graph.fi[bp + 1] == idx.citation_graph.fi[bp]

        # hydrate_doc_chunks_iter returns strictly raw disk slices with zero synthetic ptr.title prepending
        raw_texts = [""] * idx.size
        disk_titles: dict[str, str] = {}
        for doc_pos, rel_p, doc_title, chunk_texts in retrieval_hydration.hydrate_doc_chunks_iter(
            ro_conn,
            can_cols,
            idx.citation_graph.dc_indptr,
            idx.citation_graph.dc_indices,
            cfg.corpus_root,
            extract_titles_for=list(range(len(can_cols.distinct_paths))),
        ):
            _ = doc_pos
            if doc_title:
                disk_titles[rel_p] = doc_title
            for c_pos, txt in chunk_texts:
                raw_texts[c_pos] = txt
        assert disk_titles == idx.doc_titles
        can_positions = sorted(
            (i for i in range(idx.size) if idx.rel_path_at(i) == "canonical.md"),
            key=lambda i: int(idx.start_line[i]),
        )
        assert not raw_texts[can_positions[-1]].startswith("Notes Omega\n")
        assert raw_texts[can_positions[-1]].startswith("## Notes Omega")

        # Single-line multi-chunk dedup retains all sub-line spans when include_island=True
        one_positions = [i for i in range(idx.size) if idx.rel_path_at(i) == "one.txt"]
        assert len(one_positions) >= 3
        assert all(int(idx.start_line[i]) == 1 and int(idx.end_line[i]) == 1 for i in one_positions)
        one_ranked = [(int(idx.chunk_ids[i]), 1.0 - 0.05 * k) for k, i in enumerate(one_positions)]
        assert len(dedup_ranked_positions(idx, one_ranked, include_island=True)) == len(one_positions)

        # Fenced # fake comment continuation chunk still prepends enclosing title on exact read,
        # while hydrate_doc_chunks_iter keeps strictly raw disk text without synthetic title duplication.
        fenced_ptrs = fetch_chunk_pointers(
            ro_conn, idx, [i for i in range(idx.size) if idx.rel_path_at(i) == "fenced.md"]
        )
        fence_pos = next(
            i
            for i, p in fenced_ptrs.items()
            if hydrate_passage(p, cfg.corpus_root).text.lstrip().startswith("Enclosing Section\n# fake comment")
        )
        fence_ptr = fenced_ptrs[fence_pos]
        hp_fence = hydrate_passage(fence_ptr, cfg.corpus_root, include_island=False)
        assert not hp_fence.stale_on_disk
        assert hp_fence.text.startswith("Enclosing Section\n# fake comment")
        assert raw_texts[fence_pos].startswith("# fake comment")


def test_frontmatter_citation_graph_and_symmetric_island_dedup(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path, chunk_size=500, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)

    (cfg.corpus_root / "alpha.md").write_text(
        "# Alpha Manifold\n\nAlpha Manifold baseline documentation.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "card.md").write_text(
        "---\nsources: [alpha.md]\ntags: [manifold]\n---\n\n"
        "# Card Heading\n\nCard summary referencing Alpha Manifold orbital calibration.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "setext.md").write_text(
        "Setext Root\n===========\n\nSetext root section body.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "unclosed_hr.md").write_text(
        "---\n\n# Heading After HR\n\nUnclosed leading horizontal rule body.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "two_hr.md").write_text(
        "---\nkey: val\n---\n\nPlain body without any heading.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "canonical.md").write_text(
        "# Canonical Document Title\n\nBody.\n\n## Notes Omega\n\nNotes.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "notes_h2.md").write_text(
        "## Sub Only\n\nSubsection without H1 heading.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "worker.py").write_text(
        "def run(items):\n    for item in items:\n        yield item + 1\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "one.txt").write_text("Singleline token orbital calibration " * 12, encoding="utf-8")

    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        assert idx.citation_graph is not None
        assert idx.doc_titles == {
            "alpha.md": "Alpha Manifold",
            "canonical.md": "Canonical Document Title",
            "card.md": "Card Heading",
            "setext.md": "Setext Root",
            "unclosed_hr.md": "Heading After HR",
        }
        assert "two_hr.md" not in idx.doc_titles
        assert "notes_h2.md" not in idx.doc_titles
        assert "worker.py" not in idx.doc_titles

        card_pos = next(i for i in range(idx.size) if idx.rel_path_at(i) == "card.md")
        alpha_di = idx.distinct_paths.index("alpha.md")
        cg = idx.citation_graph
        cited_dis = set(cg.fx[int(cg.fi[card_pos]) : int(cg.fi[card_pos + 1])].tolist())
        assert alpha_di in cited_dis

        # Hydrating YAML frontmatter ATX & Setext cards (heading line >= 6) never duplicates title above frontmatter
        unclosed_pos = next(i for i in range(idx.size) if idx.rel_path_at(i) == "unclosed_hr.md")
        ptrs_fm = fetch_chunk_pointers(ro_conn, idx, [card_pos, unclosed_pos])
        assert hydrate_passage(ptrs_fm[card_pos], cfg.corpus_root, include_island=True).text.startswith("---\n")
        assert hydrate_passage(ptrs_fm[unclosed_pos], cfg.corpus_root, include_island=True).text.startswith("---\n")

        _, _, _, _, fm_cols, _ = compute_db_fingerprints_and_mean(ro_conn)
        disk_cg = build_citation_graph(ro_conn, fm_cols, cfg.corpus_root)
        assert disk_cg.doc_titles == cg.doc_titles

    fm_cfg = make_test_config(tmp_path / "fm_hydration", chunk_size=500, chunk_overlap=0, min_chunk_size=10)
    assert fm_cfg.corpus_root is not None and fm_cfg.db_path is not None
    fm_cfg.corpus_root.mkdir(parents=True)
    (fm_cfg.corpus_root / "multi_atx.md").write_text(
        "---\nsources:\n  - alpha.md\n  - beta.md\n  - gamma.md\n---\n\n"
        "# Multiline Card Heading\n\nBody summary referencing orbital calibration.\n",
        encoding="utf-8",
    )
    (fm_cfg.corpus_root / "multi_setext.md").write_text(
        "---\nsources:\n  - alpha.md\n  - beta.md\n  - gamma.md\n---\n\n"
        "Setext Card\n===========\n\nSetext summary referencing orbital calibration.\n",
        encoding="utf-8",
    )
    (fm_cfg.corpus_root / "fenced_sub.md").write_text(
        "## Fake H1\n\n```md\n# Fake H1\n```\n\nBody text inside section.\n",
        encoding="utf-8",
    )
    (fm_cfg.corpus_root / "deco_route.py").write_text(
        '@route("/v1(beta")\ndef ep():\n    return 1\n',
        encoding="utf-8",
    )
    _index_corpus(fm_cfg)
    with contextlib.closing(open_readonly_db(fm_cfg.db_path)) as fm_conn:
        fm_idx = build_retrieval_index(fm_conn)
        assert fm_idx.doc_titles == {
            "multi_atx.md": "Multiline Card Heading",
            "multi_setext.md": "Setext Card",
        }
        assert "fenced_sub.md" not in fm_idx.doc_titles
        assert "deco_route.py" not in fm_idx.doc_titles
        deco_pos = next(i for i in range(fm_idx.size) if fm_idx.rel_path_at(i) == "deco_route.py")
        atx_pos = next(i for i in range(fm_idx.size) if fm_idx.rel_path_at(i) == "multi_atx.md")
        setext_pos = next(i for i in range(fm_idx.size) if fm_idx.rel_path_at(i) == "multi_setext.md")
        fm_ptrs = fetch_chunk_pointers(fm_conn, fm_idx, [deco_pos, atx_pos, setext_pos])
        deco_ptr, atx_ptr, setext_ptr = fm_ptrs[deco_pos], fm_ptrs[atx_pos], fm_ptrs[setext_pos]
        assert deco_ptr.title == "def ep()"
        assert hydrate_passage(deco_ptr, fm_cfg.corpus_root, include_island=False).text.startswith(
            '@route("/v1(beta")\n'
        )
        assert hydrate_passage(deco_ptr, fm_cfg.corpus_root, include_island=True).text.startswith(
            '@route("/v1(beta")\n'
        )
        hp_atx = hydrate_passage(atx_ptr, fm_cfg.corpus_root, include_island=True)
        hp_setext = hydrate_passage(setext_ptr, fm_cfg.corpus_root, include_island=True)
        assert hp_atx.text.startswith("---\nsources:\n")
        assert not hp_atx.text.startswith("Multiline Card Heading\n")
        assert hp_setext.text.startswith("---\nsources:\n")
        assert not hp_setext.text.startswith("Setext Card\n")
        ranked_hps = hydrate_ranked_passages(
            fm_idx,
            [(atx_ptr.chunk_id, 0.9), (setext_ptr.chunk_id, 0.8)],
            fm_cfg.corpus_root,
            conn=fm_conn,
            top_k=2,
            include_island=True,
        )
        assert len(ranked_hps) == 2
        assert all(hp.text.startswith("---\nsources:\n") for hp in ranked_hps)

    # Full-island chunk [3, 5] and sub-chunk [4, 5] share island (3, 5) and coalesce symmetrically
    island_doc = tmp_path / "island_doc"
    island_doc.mkdir()
    doc_txt = "# Root\n\n## Sec\nLine 4 detail.\nLine 5 detail.\n"
    (island_doc / "doc.md").write_text(doc_txt, encoding="utf-8")
    (island_doc / "one.txt").write_text("One line repeated token " * 20, encoding="utf-8")
    doc_lines = split_lf_lines(doc_txt)
    one_lines = split_lf_lines((island_doc / "one.txt").read_text(encoding="utf-8"))
    sym_idx = replace(
        empty_retrieval_index(),
        chunk_ids=np.array([101, 102, 201, 202], dtype=np.int64),
        path_idx=np.array([0, 0, 1, 1], dtype=np.uint32),
        distinct_paths=("doc.md", "one.txt"),
        start_line=np.array([3, 4, 1, 1], dtype=np.int32),
        end_line=np.array([5, 5, 1, 1], dtype=np.int32),
        char_start=np.array([8, 15, 0, 120], dtype=np.int32),
        char_end=np.array([len(doc_txt) - 1, len(doc_txt) - 1, 119, 239], dtype=np.int32),
        ast_island_start=np.array([3, 3, 1, 1], dtype=np.int32),
        ast_island_end=np.array([5, 5, 1, 1], dtype=np.int32),
    )
    sym_ranked = [(101, 0.9), (102, 0.8), (201, 0.7), (202, 0.6)]
    assert [cid for _, cid, _ in dedup_ranked_positions(sym_idx, sym_ranked, include_island=True)] == [101, 201, 202]
    with contextlib.closing(sqlite3.connect(":memory:")) as sym_conn:
        sym_conn.execute("CREATE TABLE chunks (chunk_id INTEGER PRIMARY KEY, source_hash TEXT, title TEXT)")
        sym_conn.executemany(
            "INSERT INTO chunks (chunk_id, source_hash, title) VALUES (?, ?, ?)",
            [
                (101, fingerprint_str("\n".join(doc_lines[2:5])).hex(), "Sec"),
                (102, fingerprint_str("\n".join(doc_lines[3:5])).hex(), "Sec"),
                (201, fingerprint_str(one_lines[0]).hex(), ""),
                (202, fingerprint_str(one_lines[0]).hex(), ""),
            ],
        )
        hps = hydrate_ranked_passages(sym_idx, sym_ranked, island_doc, conn=sym_conn, top_k=5)
    assert [hp.pointer.chunk_id for hp in hps] == [101, 201, 202]
    assert hps[0].resolved_start_line == 3 and hps[0].resolved_end_line == 5

    # H1 behind ## Preface still populates doc_titles and cross-doc citation edges cleanly
    pref_cfg = make_test_config(tmp_path / "pref_h1", chunk_size=40, chunk_overlap=0, min_chunk_size=10)
    assert pref_cfg.corpus_root is not None and pref_cfg.db_path is not None
    pref_cfg.corpus_root.mkdir(parents=True)
    (pref_cfg.corpus_root / "pref.md").write_text(
        "## Preface\n\nIntro notes before main heading.\n\n# Main Document Title\n\nBody text.\n",
        encoding="utf-8",
    )
    (pref_cfg.corpus_root / "citing_pref.md").write_text(
        "# Referrer Note\n\nSummary citing Main Document Title calibration details.\n",
        encoding="utf-8",
    )
    _index_corpus(pref_cfg)
    with contextlib.closing(open_readonly_db(pref_cfg.db_path)) as pref_conn:
        pref_idx = build_retrieval_index(pref_conn)
        assert pref_idx.doc_titles == {
            "pref.md": "Main Document Title",
            "citing_pref.md": "Referrer Note",
        }
        assert pref_idx.citation_graph is not None
        pref_di = pref_idx.distinct_paths.index("pref.md")
        cite_positions = [i for i in range(pref_idx.size) if pref_idx.rel_path_at(i) == "citing_pref.md"]
        cited = {
            int(dst)
            for pos in cite_positions
            for dst in pref_idx.citation_graph.fx[
                int(pref_idx.citation_graph.fi[pos]) : int(pref_idx.citation_graph.fi[pos + 1])
            ].tolist()
        }
        assert pref_di in cited

    # Tagged headers (# [RFC-12] Tagged Header) and YAML frontmatter comments resolve cleanly without corruption
    tag_cfg = make_test_config(tmp_path / "tagged_yaml", chunk_size=45, chunk_overlap=0, min_chunk_size=10)
    assert tag_cfg.corpus_root is not None and tag_cfg.db_path is not None
    tag_cfg.corpus_root.mkdir(parents=True)
    (tag_cfg.corpus_root / "tagged.md").write_text(
        "# [RFC-12] Tagged Header\n\nBody details referencing calibration.\n",
        encoding="utf-8",
    )
    (tag_cfg.corpus_root / "card_yaml_comment.md").write_text(
        "---\n# yaml comment\nsources:\n  - a.md\n---\n\n# Real Heading\n\nBody text.\n",
        encoding="utf-8",
    )
    _index_corpus(tag_cfg)
    with contextlib.closing(open_readonly_db(tag_cfg.db_path)) as tag_conn:
        tag_idx = build_retrieval_index(tag_conn)
        assert tag_idx.doc_titles == {
            "tagged.md": "Tagged Header",
            "card_yaml_comment.md": "Real Heading",
        }
        _, _, _, _, tag_cols, _ = compute_db_fingerprints_and_mean(tag_conn)
        tag_cg = build_citation_graph(tag_conn, tag_cols, tag_cfg.corpus_root)
        assert dict(zip(tag_idx.distinct_paths, tag_cg.doc_titles, strict=True)) == {
            "tagged.md": "Tagged Header",
            "card_yaml_comment.md": "Real Heading",
        }
        tag_pos = next(
            i for i in range(tag_idx.size) if tag_idx.rel_path_at(i) == "tagged.md" and int(tag_idx.start_line[i]) == 1
        )
        tag_ptr = fetch_chunk_pointers(tag_conn, tag_idx, [tag_pos])[tag_pos]
        assert tag_ptr.title == "Tagged Header"
        hp_tag = hydrate_passage(tag_ptr, tag_cfg.corpus_root, include_island=True)
        assert hp_tag.text.startswith("# [RFC-12] Tagged Header\n")
        assert not hp_tag.text.startswith("Tagged Header\n")


def test_fetch_point_vectors_batched_and_consistency_errors(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path / "f16_batch", chunk_size=300, chunk_overlap=0, min_chunk_size=20)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    for k in range(6):
        (cfg.corpus_root / f"doc_{k}.md").write_text(
            f"# Doc {k}\nAlpha lattice manifold calibration record {k}.\n",
            encoding="utf-8",
        )
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        cache: dict[int, NDArray[np.float32]] = {}
        retrieval_diffusion.fetch_point_vectors(ro_conn, idx, [0, 2, 0, 4, 5], cache)
        assert set(cache) == {0, 2, 4, 5}
        for vec in cache.values():
            assert vec.shape == (idx.dim,)
            assert math.isclose(float(np.linalg.norm(vec)), 1.0, rel_tol=1e-4)

    bad_len_db = tmp_path / "bad_len.db"
    bad_len_db.write_bytes(cfg.db_path.read_bytes())
    with contextlib.closing(sqlite3.connect(bad_len_db)) as rw_conn:
        rw_conn.execute("UPDATE chunks SET embedding_f16 = ? WHERE chunk_id = ?", (b"1234", int(idx.chunk_ids[0])))
        rw_conn.commit()
    with contextlib.closing(open_readonly_db(bad_len_db)) as ro_bad:
        with pytest.raises(YawRuntimeError) as exc_len:
            retrieval_diffusion.fetch_point_vectors(ro_bad, idx, [0], {})
        assert exc_len.value.code == "CONSISTENCY_ERROR"

    missing_db = tmp_path / "missing_row.db"
    missing_db.write_bytes(cfg.db_path.read_bytes())
    with contextlib.closing(sqlite3.connect(missing_db)) as rw_conn:
        rw_conn.execute("DELETE FROM chunks WHERE chunk_id = ?", (int(idx.chunk_ids[1]),))
        rw_conn.commit()
    with contextlib.closing(open_readonly_db(missing_db)) as ro_miss:
        with pytest.raises(YawRuntimeError) as exc_miss:
            retrieval_diffusion.fetch_point_vectors(ro_miss, idx, [0, 1], {})
        assert exc_miss.value.code == "CONSISTENCY_ERROR"

    nan_db = tmp_path / "nan_row.db"
    nan_db.write_bytes(cfg.db_path.read_bytes())
    bad_f16 = np.full(idx.dim, np.nan, dtype="<f2").tobytes()
    with contextlib.closing(sqlite3.connect(nan_db)) as rw_conn:
        rw_conn.execute("UPDATE chunks SET embedding_f16 = ? WHERE chunk_id = ?", (bad_f16, int(idx.chunk_ids[0])))
        rw_conn.commit()
    with contextlib.closing(open_readonly_db(nan_db)) as ro_nan:
        with pytest.raises(YawRuntimeError) as exc_nan:
            retrieval_diffusion.fetch_point_vectors(ro_nan, idx, [0], {})
        assert exc_nan.value.code == "CONSISTENCY_ERROR"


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
    cg = retrieval_mod.CitationGraph(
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
    ops = retrieval_graph.build_diffusion_operators(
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
        chosen = retrieval_search._select_frontier_positions(idx, a0, elig_reversed, m_f)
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


def _populate_synthetic_f16_db(db_path: Path, n_rows: int, dim: int, *, seed: int = 7) -> NDArray[np.float32]:
    rng = np.random.default_rng(seed)
    vecs = rng.standard_normal((n_rows, dim)).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = (vecs / np.maximum(norms, 1e-12)).astype(np.float32)
    f16_vecs = vecs.astype("<f2")
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE chunks (
                chunk_id INTEGER PRIMARY KEY,
                embedding_f16 BLOB NOT NULL,
                rel_path TEXT NOT NULL,
                source_hash TEXT NOT NULL,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                char_start INTEGER NOT NULL,
                char_end INTEGER NOT NULL,
                ast_island_start INTEGER NOT NULL,
                ast_island_end INTEGER NOT NULL,
                title TEXT NOT NULL
            )
            """
        )
        rows = [
            (
                (i + 1) * 3,
                f16_vecs[i].tobytes(),
                f"doc_{i % 5}.md",
                f"hash_{i}",
                1,
                2,
                0,
                20,
                1,
                2,
                f"Title {i}",
            )
            for i in range(n_rows)
        ]
        conn.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
        conn.commit()
    return f16_vecs.astype(np.float32)


def test_p8_streaming_rabitq_d_eff_lut_and_columnar_index(tmp_path: Path) -> None:
    # 1. Exact streaming vs brute-force parity across N in {0, 1, 64, 2500}
    for n_rows in (0, 1, 64, 2500):
        db_p = tmp_path / f"stream_{n_rows}.db"
        raw_f32 = _populate_synthetic_f16_db(db_p, n_rows, 64, seed=100 + n_rows)
        with contextlib.closing(open_readonly_db(db_p)) as conn:
            fp_small = compute_db_fingerprints_and_mean(conn, batch_size=7, compute_mean=False)
            fp_big = compute_db_fingerprints_and_mean(conn, batch_size=16_384, compute_mean=False)
            assert fp_small[:4] == fp_big[:4]
            assert np.array_equal(fp_small[4].chunk_ids, fp_big[4].chunk_ids)

            r_small = retrieval_mod.compute_rabitq_streaming(conn, batch_size=7)
            r_big = retrieval_mod.compute_rabitq_streaming(conn, batch_size=16_384)
            assert r_small[:4] == r_big[:4]
            assert np.array_equal(r_small[6], r_big[6])
            assert np.allclose(r_small[5], r_big[5], atol=1e-6)
            assert np.allclose(r_small[7], r_big[7], atol=1e-6)
            assert math.isclose(r_small[8], r_big[8], rel_tol=1e-6, abs_tol=1e-6)

            if n_rows > 0:
                mean_ref = raw_f32.mean(axis=0).astype(np.float32) if n_rows >= 2 else np.zeros(64, dtype=np.float32)
                unit_ref = retrieval_rabitq.transform_vectors(raw_f32, mean_ref)
                _, svals, _ = np.linalg.svd(unit_ref.astype(np.float64), full_matrices=False)
                eig = (svals * svals) / float(n_rows)
                pos_e = eig[eig > 1e-12]
                probs = pos_e / float(pos_e.sum())
                d_eff_svd = max(2.0, math.exp(-float(np.sum(probs * np.log(probs))))) if n_rows >= 2 else 64.0
                rot = retrieval_rabitq.build_rotator(64)
                codes_ref, ip_ref = retrieval_rabitq.pack_rabitq_soa(unit_ref, rot)
                assert np.array_equal(r_small[6], codes_ref)
                assert np.allclose(r_small[5], mean_ref, atol=1e-6)
                assert np.allclose(r_small[7], ip_ref, atol=1e-5)
                assert math.isclose(r_small[8], d_eff_svd, rel_tol=1e-6, abs_tol=1e-6)

    # 2. Fail-fast consistency checks (NaN, bad byte length, missing chunk in fetch_chunk_pointers)
    nan_db = tmp_path / "stream_nan.db"
    _populate_synthetic_f16_db(nan_db, 8, 64, seed=55)
    with contextlib.closing(sqlite3.connect(nan_db)) as rw:
        rw.execute(
            "UPDATE chunks SET embedding_f16 = ? WHERE chunk_id = 3", (np.full(64, np.nan, dtype="<f2").tobytes(),)
        )
        rw.commit()
    with contextlib.closing(open_readonly_db(nan_db)) as ro:
        with pytest.raises(YawRuntimeError) as exc_nan:
            retrieval_mod.compute_rabitq_streaming(ro, batch_size=3)
        assert exc_nan.value.code == "CONSISTENCY_ERROR"

    bad_dim_db = tmp_path / "stream_dim.db"
    _populate_synthetic_f16_db(bad_dim_db, 8, 64, seed=56)
    with contextlib.closing(sqlite3.connect(bad_dim_db)) as rw:
        rw.execute("UPDATE chunks SET embedding_f16 = ? WHERE chunk_id = 6", (b"0123",))
        rw.commit()
    with contextlib.closing(open_readonly_db(bad_dim_db)) as ro:
        with pytest.raises(YawRuntimeError) as exc_dim:
            retrieval_mod.compute_rabitq_streaming(ro, batch_size=3)
        assert exc_dim.value.code == "CONSISTENCY_ERROR"

    # 3. Cached Beta LUT & L1-blocked rabitq_dot_lut parity across multi-block (N=17000) and tail cosines
    d_test = 18.5
    lut, lut_diff, scale = retrieval_rabitq.build_beta_nats_lut(d_test)
    cos_grid = np.linspace(0.0, 0.99999, 513, dtype=np.float64)
    approx_nats = retrieval_rabitq.eval_pos_beta_nats_lut(cos_grid, d_test, lut, lut_diff, scale)
    exact_nats = retrieval_rabitq.parametric_null_nats_vec(cos_grid, d_test)
    assert np.allclose(approx_nats, exact_nats, atol=1e-6)

    rng = np.random.default_rng(77)
    x_u = rng.standard_normal((17_000, 64)).astype(np.float32)
    x_u /= np.linalg.norm(x_u, axis=1, keepdims=True)
    rot64 = retrieval_rabitq.build_rotator(64)
    c17, _ = retrieval_rabitq.pack_rabitq_soa(x_u, rot64)
    q_rot = rng.standard_normal(64).astype(np.float32)
    dot_blk = retrieval_rabitq.rabitq_dot_lut(c17, q_rot, 64)
    x_sign = retrieval_rabitq.unpack_1bit_signed(c17, range(17_000), 64)
    dot_ref = (x_sign @ q_rot).astype(np.float32)
    assert np.allclose(dot_blk, dot_ref, atol=1e-5)

    # 4. Zero-copy read-only idx.codes, O(log N) pos_of boundaries, & missing-row fetch_chunk_pointers
    cfg = make_test_config(tmp_path / "col_idx", chunk_size=300, chunk_overlap=0, min_chunk_size=20)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    for k in range(4):
        (cfg.corpus_root / f"d_{k}.md").write_text(f"# D{k}\nOrbital booster sample {k}.\n", encoding="utf-8")
    _index_corpus(cfg)
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        assert idx.codes.flags.writeable is False
        assert idx.codes.base is not None
        assert idx.pos_of(int(idx.chunk_ids[0]) - 1) is None
        assert idx.pos_of(int(idx.chunk_ids[-1]) + 1) is None
        assert idx.pos_of(int(idx.chunk_ids[2])) == 2
        assert empty_retrieval_index().pos_of(1) is None

    miss_ptr_db = tmp_path / "miss_ptr.db"
    miss_ptr_db.write_bytes(cfg.db_path.read_bytes())
    with contextlib.closing(sqlite3.connect(miss_ptr_db)) as rw:
        rw.execute("DELETE FROM chunks WHERE chunk_id = ?", (int(idx.chunk_ids[1]),))
        rw.commit()
    with contextlib.closing(open_readonly_db(miss_ptr_db)) as ro_miss:
        with pytest.raises(YawRuntimeError) as exc_mp:
            fetch_chunk_pointers(ro_miss, idx, [0, 1])
        assert exc_mp.value.code == "CONSISTENCY_ERROR"
        stale_passages = hydrate_ranked_passages(idx, [(int(idx.chunk_ids[1]), 1.0)], cfg.corpus_root, conn=ro_miss)
        assert len(stale_passages) == 1
        assert stale_passages[0].stale_on_disk is True and stale_passages[0].text == ""
        assert retrieval_mod.fetch_chunk_titles(ro_miss, idx, [int(idx.chunk_ids[1])]) == {}


def test_p8_streaming_citation_graph_interleaved_overflow_temp_cleanup_and_blob_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Interleaved chunk-doc ordering (`u=0:A, u=1:B, u=2:A, u=3:B`) produces strictly valid sorted CSR
    corp = tmp_path / "interleaved_corp"
    corp.mkdir()
    a0 = "Alpha Doc cites Beta System (Beta) with rarephrasealpha quantumflux.\n"
    a1 = "Second Alpha chunk mentions rarephrasealpha and 碎叶城.\n"
    b0 = "Beta System discusses rarephrasebeta calibration alongside Alpha Doc.\n"
    b1 = "Second Beta chunk connects rarephrasebeta with 碎叶城 notes.\n"
    doc_a = f"# Alpha Doc\n{a0}{a1}"
    doc_b = f"# Beta System (Beta)\n{b0}{b1}"
    (corp / "doc_a.md").write_text(doc_a, encoding="utf-8")
    (corp / "doc_b.md").write_text(doc_b, encoding="utf-8")

    cols = retrieval_mod.ChunkColumns(
        chunk_ids=np.array([10, 20, 30, 40], dtype=np.int64),
        path_idx=np.array([0, 1, 0, 1], dtype=np.uint32),
        distinct_paths=("doc_a.md", "doc_b.md"),
        start_line=np.array([1, 1, 3, 3], dtype=np.int32),
        end_line=np.array([2, 2, 3, 3], dtype=np.int32),
        char_start=np.array([0, 0, 0, 0], dtype=np.int32),
        char_end=np.array([0, 0, 0, 0], dtype=np.int32),
        ast_island_start=np.array([1, 1, 1, 1], dtype=np.int32),
        ast_island_end=np.array([3, 3, 3, 3], dtype=np.int32),
    )
    meta_rows = [
        (10, fingerprint_str(f"# Alpha Doc\n{a0.rstrip(chr(10))}").hex(), "Alpha Doc"),
        (20, fingerprint_str(f"# Beta System (Beta)\n{b0.rstrip(chr(10))}").hex(), "Beta System (Beta)"),
        (30, fingerprint_str(a1.rstrip("\n")).hex(), "Alpha Doc"),
        (40, fingerprint_str(b1.rstrip("\n")).hex(), "Beta System (Beta)"),
    ]
    with contextlib.closing(sqlite3.connect(":memory:")) as mem_conn:
        mem_conn.execute("CREATE TABLE chunks (chunk_id INTEGER PRIMARY KEY, source_hash TEXT, title TEXT)")
        mem_conn.executemany("INSERT INTO chunks VALUES (?, ?, ?)", meta_rows)

        spill_dir = tmp_path / "spill_ok"
        spill_dir.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(spill_dir))
        cg = build_citation_graph(mem_conn, cols, corp)
        assert list(spill_dir.iterdir()) == []

        assert cg.doc_titles == ("Alpha Doc", "Beta System (Beta)")
        # Chunk 0 (doc_a) cites doc_b (1); Chunk 1 (doc_b) cites doc_a (0)
        assert set(cg.fx[int(cg.fi[0]) : int(cg.fi[1])].tolist()) == {1}
        assert set(cg.fx[int(cg.fi[1]) : int(cg.fi[2])].tolist()) == {0}
        # Reverse CSR for doc_a (0) contains chunk 1; doc_b (1) contains chunk 0, both sorted ascending
        assert cg.rx[int(cg.ri[0]) : int(cg.ri[1])].tolist() == [1]
        assert cg.rx[int(cg.ri[1]) : int(cg.ri[2])].tolist() == [0]

        # 2. Mid-stream error cleans up ALL temporary spill files (0 leaked files)
        spill_err = tmp_path / "spill_err"
        spill_err.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(spill_err))
        (corp / "doc_b.md").unlink()
        with pytest.raises(YawRuntimeError) as exc_err:
            build_citation_graph(mem_conn, cols, corp)
        assert exc_err.value.code == "CONSISTENCY_ERROR"
        assert list(spill_err.iterdir()) == []

    # 3. int64 uint32-overflow boundary inside _aggregate_pmi_bucket (w_df_a * w_df_b > 2^32)
    bpath = tmp_path / "overflow.bin"
    records = np.array([(0, 1, 0), (0, 1, 1)], dtype=retrieval_graph._REC_DTYPE)
    records.tofile(bpath)
    surviving: list[tuple[int, str, NDArray[np.int32]]] = []
    # 100_000 * 85_899 = 8_589_900_000 > 2^32; in uint32 2 * prod mod 2^32 is tiny, so only int64 rejects counts=100!
    # With counts=2 and n=100, 2 * 100 < 2 * 100_000 * 85_899; and with w_df=(65536, 65536), prod = 2^32 exactly:
    # uint32(2^32) == 0, which would falsely pass 2*n >= 0 if cast to uint32! int64 strictly rejects!
    overflow_w_df = np.array([65_536, 65_536], dtype=np.int64)
    retrieval_graph._aggregate_pmi_bucket(
        bpath,
        ("alpha", "beta"),
        overflow_w_df,
        np.array([0, 1], dtype=np.uint32),
        np.int64(100),
        10,
        surviving,
    )
    assert surviving == []
    assert not bpath.exists()

    # 4. Pre-flight >512 MiB SQLite BLOB guard
    monkeypatch.setattr(retrieval_graph, "_MAX_SQLITE_BLOB_BYTES", 32)
    with pytest.raises(YawRuntimeError) as exc_blob_lim:
        retrieval_graph.pack_citation_graph_blob(cg)
    assert exc_blob_lim.value.code == "CONSISTENCY_ERROR"
    monkeypatch.undo()

    # 5. Bounded tracemalloc peak memory check on scaled synthetic SQLite fixture (N=1500, D=128)
    scale_root = tmp_path / "scale_mem"
    scale_corp = scale_root / "corpus"
    scale_corp.mkdir(parents=True)
    for d_i in range(5):
        (scale_corp / f"doc_{d_i}.md").write_text(
            f"# Doc {d_i}\nSample orbital calibration body {d_i}.\n", encoding="utf-8"
        )
    src_hashes = [fingerprint_str(f"Sample orbital calibration body {d_i}.").hex() for d_i in range(5)]
    scale_db = scale_root / "scale.db"
    _populate_synthetic_f16_db(scale_db, 1500, 128, seed=99)
    with contextlib.closing(sqlite3.connect(scale_db)) as rw:
        for i in range(1500):
            d_i = i % 5
            rw.execute(
                "UPDATE chunks SET source_hash = ?, start_line = 2, end_line = 2 WHERE chunk_id = ?",
                (src_hashes[d_i], (i + 1) * 3),
            )
        rw.commit()
    with contextlib.closing(open_managed_db(scale_db)) as conn_mgr:
        tracemalloc.start()
        try:
            reconcile_index_tables(
                conn_mgr,
                embedding_model="embeddinggemma-2",
                task_mode="distinct-titled",
                corpus_root=scale_corp,
            )
            _, peak_build = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    assert peak_build < 64 * 1024 * 1024

    with contextlib.closing(open_readonly_db(scale_db)) as ro:
        tracemalloc.start()
        try:
            scale_idx = build_retrieval_index(ro)
            _, peak_load = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    assert scale_idx.size == 1500 and peak_load < 32 * 1024 * 1024

    # 6. Multi-doc hydrate_doc_chunks_iter batches pointer SQL queries up to 500 chunks across docs
    batch_db = tmp_path / "batch_hydrate.db"
    batch_corp = tmp_path / "batch_corp"
    batch_corp.mkdir()
    batch_rows: list[tuple[int, str, str, int, int, str]] = []
    batch_docs: list[str] = []
    for d_i in range(12):
        rel = f"batch_{d_i:02d}.md"
        batch_docs.append(rel)
        (batch_corp / rel).write_text(f"# Title {d_i}\nLine 2 doc {d_i}\nLine 3 doc {d_i}\n", encoding="utf-8")
        for c_j, ln in enumerate((2, 3)):
            cid = d_i * 2 + c_j + 1
            text_ln = f"Line {ln} doc {d_i}"
            batch_rows.append((cid, rel, text_ln, ln, ln, fingerprint_str(text_ln).hex()))
    _populate_synthetic_f16_db(batch_db, len(batch_rows), 8, seed=123)
    with contextlib.closing(sqlite3.connect(batch_db)) as rw:
        for idx_r, (_, rel, _, sl, el, sh) in enumerate(batch_rows):
            rw.execute(
                "UPDATE chunks SET rel_path = ?, start_line = ?, end_line = ?, source_hash = ?, title = '' "
                "WHERE chunk_id = ?",
                (rel, sl, el, sh, (idx_r + 1) * 3),
            )
        rw.commit()
    seen_sql: list[str] = []
    with contextlib.closing(open_readonly_db(batch_db)) as ro:
        _, _, _, _, batch_cols, _ = compute_db_fingerprints_and_mean(ro)
        dc_indptr = np.arange(0, 25, 2, dtype=np.int32)
        dc_indices = np.arange(24, dtype=np.int32)
        ro.set_trace_callback(seen_sql.append)
        hydrated_docs = list(
            retrieval_hydration.hydrate_doc_chunks_iter(
                ro,
                batch_cols,
                dc_indptr,
                dc_indices,
                batch_corp,
                extract_titles_for=set(range(len(batch_docs))),
            )
        )
    chunk_selects = [s for s in seen_sql if "FROM chunks" in s]
    assert len(hydrated_docs) == 12
    assert len(chunk_selects) == 1

    # 7. Clean reconcile_index_tables skips compute_index_artifacts and initial dirty build skips pre-hash scan
    reconcile_sql: list[str] = []
    with contextlib.closing(open_managed_db(batch_db)) as bm:
        with bm.readonly() as ro_probe:
            ro_probe.set_trace_callback(reconcile_sql.append)
        dirty_built = reconcile_index_tables(
            bm, embedding_model="embeddinggemma-2", task_mode="distinct-titled", corpus_root=batch_corp
        )
        reconcile_sql.clear()
        clean_rerun = reconcile_index_tables(
            bm, embedding_model="embeddinggemma-2", task_mode="distinct-titled", corpus_root=batch_corp
        )
    assert dirty_built is True
    assert clean_rerun is False
    # Clean rerun performs 1 chunks COUNT(*) + 1 streaming fingerprint scan (<= 3 SQLite statements on chunks)
    clean_chunk_scans = [s for s in reconcile_sql if "FROM chunks" in s]
    assert len(clean_chunk_scans) <= 2

    # 8. In-place edit keeping identical chunk count skips 3rd embedding_f16 scan via pass1 reuse
    with contextlib.closing(sqlite3.connect(batch_db)) as rw:
        new_hash = fingerprint_str("Edited line 2 doc 0").hex()
        (batch_corp / "batch_00.md").write_text("# Title 0\nEdited line 2 doc 0\nLine 3 doc 0\n", encoding="utf-8")
        rw.execute("UPDATE chunks SET source_hash = ? WHERE chunk_id = 3", (new_hash,))
        rw.commit()
    reconcile_sql.clear()
    with contextlib.closing(open_managed_db(batch_db)) as bm:
        with bm.readonly() as ro_probe:
            ro_probe.set_trace_callback(reconcile_sql.append)
        edited_rebuilt = reconcile_index_tables(
            bm, embedding_model="embeddinggemma-2", task_mode="distinct-titled", corpus_root=batch_corp
        )
    assert edited_rebuilt is True
    vec_scans = [s for s in reconcile_sql if "embedding_f16" in s]
    assert len(vec_scans) == 2

    # 9. compute_shannon_d_eff n < d branch parity against dense (X^T @ X) & conn=None guards
    low_n = np.random.default_rng(9).standard_normal((5, 64)).astype(np.float32)
    low_n -= low_n.mean(axis=0, keepdims=True)
    low_n /= np.linalg.norm(low_n, axis=1, keepdims=True)
    x64 = low_n.astype(np.float64)
    assert math.isclose(
        retrieval_rabitq.compute_shannon_d_eff(low_n),
        retrieval_rabitq.compute_shannon_d_eff_from_gram(x64.T @ x64, 5, 64),
        rel_tol=1e-9,
        abs_tol=1e-9,
    )
    with pytest.raises(YawRuntimeError) as exc_null_conn:
        retrieval_hydration.fetch_chunk_pointers(cast(Any, None), scale_idx, [0])
    assert exc_null_conn.value.code == "CONSISTENCY_ERROR"


def test_retrieval_public_api_slip_and_db_edge_guards(tmp_path: Path) -> None:
    exported = dir(retrieval_mod)
    assert "search_index" in exported and "RetrievalIndex" in exported
    with pytest.raises(AttributeError):
        _ = retrieval_mod.nonexistent_retrieval_symbol_xyz
    assert empty_retrieval_index().num_pmi_terms == 0

    stale_ptr = ChunkPointer(chunk_id=7, rel_path="s.md", source_hash="0" * 64, start_line=1, end_line=1)
    stale_hp = HydratedPassage(stale_ptr, "", 0.25, stale_on_disk=True)
    payload = build_recall_payload((stale_hp,), next_candidates=[(9999, 0.1)], card_queued=True)
    assert payload["results"][0]["stale"] is True
    assert payload["next"][0]["label"] == "9999"
    assert payload["card_queued"] is True
    with pytest.raises(ValueError):
        build_recall_payload((), links=[("bad", 1, 2, "")])

    corrupt_db = tmp_path / "corrupt.db"
    corrupt_db.write_bytes(b"not a valid sqlite3 database payload")
    with pytest.raises(sqlite3.DatabaseError):
        open_readonly_db(corrupt_db)

    no_vocab_db = tmp_path / "no_vocab.db"
    with contextlib.closing(sqlite3.connect(no_vocab_db)) as rw:
        rw.execute('CREATE VIRTUAL TABLE chunk_fts USING fts5(title, body, tokenize="unicode61 remove_diacritics 1")')
        rw.commit()
    with contextlib.closing(open_readonly_db(no_vocab_db)) as ro:
        with pytest.raises(YawRuntimeError) as exc_nv, retrieval_mod.snapshot_tx(ro, require_fts=True):
            pass
        assert exc_nv.value.code == "CONSISTENCY_ERROR"

    assert normalize_fts_unicode61("中 a") == "中 a"
    for bad_emb in (None, b"", b"123"):
        with pytest.raises(YawRuntimeError) as exc_emb:
            retrieval_db.validate_chunk_embedding_bytes(bad_emb, 1, None)
        assert exc_emb.value.code == "CONSISTENCY_ERROR"

    with contextlib.closing(sqlite3.connect(":memory:")) as mem:
        for bad_bs in (True, 0):
            with pytest.raises(ValueError):
                retrieval_db.compute_db_fingerprints_and_mean(mem, batch_size=bad_bs)


def _pack_custom_cg_blob(
    cg: retrieval_mod.CitationGraph,
    *,
    magic: bytes = b"YCG1",
    n_override: int | None = None,
    nd_override: int | None = None,
    meta_bytes_override: bytes | None = None,
    fi_override: NDArray[np.int32] | None = None,
    fx_override: NDArray[np.int32] | None = None,
    rx_override: NDArray[np.int32] | None = None,
    pmi_indices_override: NDArray[np.int32] | None = None,
    cpmi_indices_override: NDArray[np.int32] | None = None,
) -> bytes:
    n = (int(cg.fi.size) - 1) if n_override is None else n_override
    nd = (int(cg.ri.size) - 1) if nd_override is None else nd_override
    fi = cg.fi if fi_override is None else fi_override
    fx = cg.fx if fx_override is None else fx_override
    rx = cg.rx if rx_override is None else rx_override
    pmi_ind = cg.pmi_indices if pmi_indices_override is None else pmi_indices_override
    cpmi_ind = cg.cpmi_indices if cpmi_indices_override is None else cpmi_indices_override
    meta_bytes = (
        json.dumps(
            [list(cg.pmi_terms), sorted(cg.prop_nouns)],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        if meta_bytes_override is None
        else meta_bytes_override
    )
    hdr = struct.pack(
        "<4s11I",
        magic,
        n,
        nd,
        int(fx.size),
        int(rx.size),
        len(cg.pmi_terms),
        int(pmi_ind.size),
        len(meta_bytes),
        0,
        0,
        0,
        0,
    )
    arrays = (fi, fx, cg.ri, rx, cg.pmi_indptr, pmi_ind, cg.cpmi_indptr, cpmi_ind)
    payload = b"".join([hdr, *(np.ascontiguousarray(a, dtype="<i4").tobytes() for a in arrays), meta_bytes])
    return zlib.compress(payload, level=6)


def test_index_and_citation_graph_blob_corruption_guards(tmp_path: Path) -> None:
    empty_db = tmp_path / "no_chunks.db"
    with contextlib.closing(sqlite3.connect(empty_db)) as rw:
        rw.execute("CREATE TABLE dummy (id INTEGER)")
        rw.commit()
    with contextlib.closing(open_readonly_db(empty_db)) as ro:
        assert build_retrieval_index(ro).size == 0

    zero_chunks_db = tmp_path / "zero_chunks.db"
    with contextlib.closing(sqlite3.connect(zero_chunks_db)) as rw:
        rw.execute(
            "CREATE TABLE chunks (chunk_id INTEGER PRIMARY KEY, embedding_f16 BLOB, rel_path TEXT, "
            "source_hash TEXT, start_line INTEGER, end_line INTEGER, char_start INTEGER, "
            "char_end INTEGER, ast_island_start INTEGER, ast_island_end INTEGER, title TEXT)"
        )
        rw.commit()
    empty_corp = tmp_path / "empty_corp"
    empty_corp.mkdir()
    with contextlib.closing(open_readonly_db(zero_chunks_db)) as ro:
        arts = compute_index_artifacts(ro, empty_corp)
        assert arts.n_chunks == 0 and arts.codes_blob == b""

    assert retrieval_graph.build_dc_csr(np.zeros(0, dtype=np.uint32), 0)[0].tolist() == [0]
    assert retrieval_graph.extract_title_keys("   ") == []
    assert retrieval_graph.extract_title_keys("京都市区") == [("京都市区",)]

    cfg = make_test_config(tmp_path / "corrupt_idx", chunk_size=300, chunk_overlap=0, min_chunk_size=20)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "alpha.md").write_text(
        "# Alpha Lattice\nAlpha Lattice cites Beta Manifold via quantumflux bridge.\n", encoding="utf-8"
    )
    (cfg.corpus_root / "beta.md").write_text(
        "# Beta Manifold\nBeta Manifold cites Alpha Lattice via quantumflux bridge.\n", encoding="utf-8"
    )
    for k in range(3):
        (cfg.corpus_root / f"geo_{k}.md").write_text(f"# Geo {k}\nBasalt limestone sample {k}.\n", encoding="utf-8")
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
    assert idx.citation_graph is not None and idx.num_pmi_terms >= 1
    cg = idx.citation_graph

    sql_mutations: list[tuple[str, tuple[Any, ...], str]] = [
        ("DROP TABLE citation_graph", (), "INDEX_NOT_READY"),
        ("DELETE FROM rabitq_index", (), "INDEX_NOT_READY"),
        ("DELETE FROM citation_graph", (), "INDEX_NOT_READY"),
        ("UPDATE rabitq_index SET n_words = 99 WHERE id = 1", (), "CONSISTENCY_ERROR"),
        ("UPDATE rabitq_index SET ip_norm_blob = X'00' WHERE id = 1", (), "CONSISTENCY_ERROR"),
        ("UPDATE rabitq_index SET mean_blob = X'00' WHERE id = 1", (), "CONSISTENCY_ERROR"),
        ("UPDATE rabitq_index SET d_eff_shannon = 1.0 WHERE id = 1", (), "CONSISTENCY_ERROR"),
        (
            "UPDATE rabitq_index SET ip_norm_blob = ? WHERE id = 1",
            (np.zeros(idx.size, dtype="<f4").tobytes(),),
            "CONSISTENCY_ERROR",
        ),
        ("UPDATE citation_graph SET vec_sha256 = 'stale_cg' WHERE id = 1", (), "INDEX_NOT_READY"),
    ]
    for i, (stmt, params, exp_code) in enumerate(sql_mutations):
        mut_db = tmp_path / f"mut_idx_{i}.db"
        mut_db.write_bytes(cfg.db_path.read_bytes())
        with contextlib.closing(sqlite3.connect(mut_db)) as rw:
            rw.execute(stmt, params)
            rw.commit()
        with contextlib.closing(open_readonly_db(mut_db)) as ro_mut:
            with pytest.raises(YawRuntimeError) as exc_mut:
                build_retrieval_index(ro_mut)
            assert exc_mut.value.code == exp_code

    n, nd = idx.size, len(idx.distinct_paths)
    bad_blobs: list[bytes] = [
        b"",
        b"not-zlib-stream",
        zlib.compress(b"YCG1"),
        _pack_custom_cg_blob(cg, magic=b"BAD!"),
        _pack_custom_cg_blob(cg, n_override=n + 1),
        zlib.compress(zlib.decompress(retrieval_graph.pack_citation_graph_blob(cg))[:-1]),
        _pack_custom_cg_blob(cg, fi_override=np.r_[1, cg.fi[1:]]),
        _pack_custom_cg_blob(cg, fx_override=np.r_[nd, cg.fx[1:]]),
        _pack_custom_cg_blob(cg, rx_override=np.r_[n, cg.rx[1:]]),
        _pack_custom_cg_blob(cg, pmi_indices_override=np.r_[n, cg.pmi_indices[1:]]),
        _pack_custom_cg_blob(cg, cpmi_indices_override=np.r_[len(cg.pmi_terms), cg.cpmi_indices[1:]]),
        _pack_custom_cg_blob(cg, meta_bytes_override=b"\xff\xfe"),
        _pack_custom_cg_blob(cg, meta_bytes_override=b"[1]"),
    ]
    for bad_blob in bad_blobs:
        with pytest.raises(YawRuntimeError) as exc_cg:
            retrieval_graph.unpack_citation_graph_blob(bad_blob, idx.path_idx, nd)
        assert exc_cg.value.code == "CONSISTENCY_ERROR"

    # Unsorted fx sorts cleanly; duplicate fx raises CONSISTENCY_ERROR; masked edge/PMI subsets hit empty guards
    unsorted_cg = replace(cg, fi=np.array([0, 2, 2, 2, 2, 2], dtype=np.int32), fx=np.array([2, 1], dtype=np.int32))
    ops_sorted = retrieval_graph.build_diffusion_operators(
        unsorted_cg, idx.path_idx, codes=idx.codes, dim=idx.dim, d_eff=idx.d_eff
    )
    assert ops_sorted.edge_f_cols is not None and ops_sorted.edge_f_cols.tolist() == [1, 2]

    dup_cg = replace(cg, fi=np.array([0, 2, 2, 2, 2, 2], dtype=np.int32), fx=np.array([1, 1], dtype=np.int32))
    with pytest.raises(YawRuntimeError) as exc_dup:
        retrieval_graph.build_diffusion_operators(dup_cg, idx.path_idx, codes=idx.codes, dim=idx.dim, d_eff=idx.d_eff)
    assert exc_dup.value.code == "CONSISTENCY_ERROR"

    # Mask all non-geo docs so fx & cpmi edges are filtered out while geo_0 remains eligible
    geo0_only = np.array([p == "geo_0.md" for p in idx.distinct_paths], dtype=bool)[idx.path_idx]
    ops_masked = retrieval_graph.build_diffusion_operators(
        cg, idx.path_idx, codes=idx.codes, dim=idx.dim, d_eff=idx.d_eff, eligible=geo0_only
    )
    assert ops_masked.d_own is None and ops_masked.p2c is None


def test_rabitq_boundary_and_non_byte_aligned_dims() -> None:
    assert retrieval_rabitq.compute_shannon_d_eff(np.zeros((1, 16), dtype=np.float32)) == 16.0
    assert retrieval_rabitq.compute_shannon_d_eff(np.zeros((4, 8), dtype=np.float32)) == 4.0

    rot10 = retrieval_rabitq.build_rotator(10)
    empty_c, empty_ip = retrieval_rabitq.pack_rabitq_soa(np.zeros((0, 10), dtype=np.float32), rot10)
    assert empty_c.shape == (8, 0) and empty_ip.shape == (0,)
    assert retrieval_rabitq.rabitq_dot_lut(empty_c, np.ones(10, dtype=np.float32), 10).size == 0
    assert retrieval_rabitq.unpack_1bit_signed(empty_c, [], 10).shape == (0, 10)
    assert retrieval_rabitq.pack_doc_1bit_codes(
        empty_c, 10, np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), 0
    ).shape == (2, 0)
    assert (
        retrieval_rabitq.compute_edge_ham_cos(
            empty_c, np.zeros((2, 1), dtype=np.uint8), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), 10
        ).size
        == 0
    )

    rng = np.random.default_rng(11)
    vecs10 = rng.standard_normal((3, 10)).astype(np.float32)
    vecs10 /= np.linalg.norm(vecs10, axis=1, keepdims=True)
    codes10, _ = retrieval_rabitq.pack_rabitq_soa(vecs10, rot10)
    doc_codes10 = retrieval_rabitq.pack_doc_1bit_codes(
        codes10, 10, np.array([0, 1, 2], dtype=np.int32), np.array([0, 0, 1], dtype=np.int32), 2
    )
    edge_cos10 = retrieval_rabitq.compute_edge_ham_cos(
        codes10, doc_codes10, np.array([0, 2], dtype=np.int32), np.array([1, 0], dtype=np.int32), 10
    )
    assert edge_cos10.shape == (2,) and np.all(np.isfinite(edge_cos10))

    assert retrieval_rabitq.grouped_softmax(np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float64), 0).size == 0
    cos_g = np.array([0.0, 0.35, 0.9], dtype=np.float64)
    assert np.allclose(
        retrieval_rabitq.eval_pos_beta_nats_lut(cos_g, 8.0, None, None, 0.0),
        retrieval_rabitq.parametric_null_nats_vec(cos_g, 8.0),
    )
    assert retrieval_rabitq.sigmoid(35.0) == 1.0
    assert retrieval_rabitq.sigmoid(-35.0) == 0.0

    with contextlib.closing(sqlite3.connect(":memory:")) as mem:
        mem.execute(
            "CREATE TABLE chunks (chunk_id INTEGER PRIMARY KEY, embedding_f16 BLOB, rel_path TEXT, "
            "source_hash TEXT, start_line INTEGER, end_line INTEGER, char_start INTEGER, "
            "char_end INTEGER, ast_island_start INTEGER, ast_island_end INTEGER, title TEXT)"
        )
        mem.execute(
            "INSERT INTO chunks VALUES (1, ?, 'a.md', 'h', 1, 1, 0, 5, 1, 1, '')",
            (vecs10[0].astype("<f2").tobytes(),),
        )
        with pytest.raises(ValueError):
            retrieval_mod.compute_rabitq_streaming(mem, batch_size=0)
        with pytest.raises(YawRuntimeError) as exc_drift:
            retrieval_mod.compute_rabitq_streaming(mem, pass1=(2, 10, "sha_v", "sha_s", np.zeros(10, dtype=np.float32)))
        assert exc_drift.value.code == "CONSISTENCY_ERROR"


def test_hydration_cropping_fingerprints_and_edge_guards(tmp_path: Path) -> None:
    es, ee = retrieval_hydration._resolve_island_bounds(
        15_000, 15_005, 1, 25_000, include_island=True, total_lines=25_000
    )
    assert ee == 15_005 and es == 5007

    assert retrieval_hydration._crop_text("short", 50) == "short"
    multiline = "\n".join(f"Line {k:02d} orbital calibration detail" for k in range(12))
    cropped_lines = retrieval_hydration._crop_text(multiline, 150)
    assert len(cropped_lines) <= 150 and "[... lines " in cropped_lines
    assert retrieval_hydration._crop_text("X" * 100, 12) == "X" * 12
    cropped_mid = retrieval_hydration._crop_text("Y" * 100, 60)
    assert len(cropped_mid) == 60 and "[... AST section cropped ...]" in cropped_mid

    corp = tmp_path / "corp"
    wiki = tmp_path / "wiki"
    corp.mkdir()
    wiki.mkdir()
    (corp / "v.md").write_text("line1\nline2\n", encoding="utf-8")
    (wiki / "w.md").write_text("wiki line\n", encoding="utf-8")
    (corp / "bad.md").write_bytes(b"\xff\xfe")

    digest_v = fingerprint_str("line1\nline2").hex()
    digest_w = fingerprint_str("wiki line").hex()
    ptr_v = ChunkPointer(chunk_id=1, rel_path="v.md", source_hash=digest_v, start_line=1, end_line=2)
    for bad_max in (True, -1):
        with pytest.raises(ValueError):
            hydrate_passage(ptr_v, corp, max_chars=bad_max)
    for bad_ptr in (replace(ptr_v, start_line=0), replace(ptr_v, start_line=3, end_line=2)):
        with pytest.raises(ValueError):
            hydrate_passage(bad_ptr, corp)

    with pytest.raises(YawRuntimeError) as exc_miss_s:
        hydrate_passage(
            replace(ptr_v, rel_path="missing.md"),
            corp,
            score=1.0,
            include_island=False,
            prepend_title=False,
            strict=True,
        )
    assert exc_miss_s.value.code == "CONSISTENCY_ERROR"

    oob_ptr = replace(ptr_v, end_line=5)
    assert hydrate_passage(oob_ptr, corp).stale_on_disk is True
    with pytest.raises(YawRuntimeError) as exc_oob_s:
        hydrate_passage(oob_ptr, corp, score=1.0, include_island=False, prepend_title=False, strict=True)
    assert exc_oob_s.value.code == "CONSISTENCY_ERROR"

    assert retrieval_mod.verify_source_fingerprint(corp, "v.md", 1, 2, digest_v) == (True, digest_v)
    assert retrieval_mod.verify_source_fingerprint(corp, "v.md", 1, 2, "0" * 64) == (False, digest_v)
    assert retrieval_mod.verify_source_fingerprint(corp, "v.md", 1, 5, digest_v) == (False, "")
    assert retrieval_mod.verify_source_fingerprint(corp, "missing.md", 1, 1, digest_v) == (False, "")
    assert retrieval_mod.verify_source_fingerprint(corp, "wiki:w.md", 1, 1, digest_w, wiki_root=wiki) == (
        True,
        digest_w,
    )
    with pytest.raises(YawRuntimeError) as exc_vf_utf8:
        retrieval_mod.verify_source_fingerprint(corp, "bad.md", 1, 1, digest_v)
    assert exc_vf_utf8.value.code == "CONSISTENCY_ERROR"
    with pytest.raises(YawRuntimeError) as exc_vf_wiki:
        retrieval_mod.verify_source_fingerprint(corp, "wiki:w.md", 1, 1, digest_w)
    assert exc_vf_wiki.value.code == "CONSISTENCY_ERROR"
    for bad_sl, bad_el in ((True, 1), (1, True), (0, 1), (3, 1)):
        with pytest.raises(ValueError):
            retrieval_mod.verify_source_fingerprint(corp, "v.md", bad_sl, bad_el, digest_v)

    idx_empty = empty_retrieval_index()
    with contextlib.closing(sqlite3.connect(":memory:")) as mem:
        with pytest.raises(YawRuntimeError) as exc_mc:
            retrieval_hydration._fetch_meta_by_chunk_ids(cast(Any, None), [1])
        assert exc_mc.value.code == "CONSISTENCY_ERROR"
        assert retrieval_hydration._fetch_meta_by_chunk_ids(mem, []) == {}
        assert fetch_chunk_pointers(mem, idx_empty, []) == {}
        with pytest.raises(YawRuntimeError) as exc_tc:
            fetch_chunk_titles(cast(Any, None), idx_empty, [1])
        assert exc_tc.value.code == "CONSISTENCY_ERROR"
        assert fetch_chunk_titles(mem, idx_empty, [999_999]) == {}

        assert dedup_ranked_positions(idx_empty, []) == ()
        idx_one = replace(
            idx_empty,
            chunk_ids=np.array([1], dtype=np.int64),
            path_idx=np.array([0], dtype=np.uint32),
            distinct_paths=("v.md",),
            start_line=np.array([1], dtype=np.int32),
            end_line=np.array([2], dtype=np.int32),
            char_start=np.array([0], dtype=np.int32),
            char_end=np.array([11], dtype=np.int32),
            ast_island_start=np.array([1], dtype=np.int32),
            ast_island_end=np.array([2], dtype=np.int32),
        )
        assert dedup_ranked_positions(idx_one, [(999_999, 1.0)]) == ()
        assert hydrate_ranked_passages(idx_one, [], corp, conn=mem) == ()
        with pytest.raises(YawRuntimeError) as exc_hr_none:
            hydrate_ranked_passages(idx_one, [(1, 1.0)], corp, conn=cast(Any, None))
        assert exc_hr_none.value.code == "CONSISTENCY_ERROR"

        stale_slip = format_recall_text(build_recall_payload([HydratedPassage(ptr_v, "", 0.5, stale_on_disk=True)]))
        assert "[STALE ON DISK]" in stale_slip
        assert retrieval_hydration._resolve_chunk_doc_h1([], []) == ""
        empty_cols = empty_chunk_columns()
        assert list(retrieval_hydration._flush_doc_batch(mem, empty_cols, [], corp, None, set())) == []
        assert (
            list(
                retrieval_hydration.hydrate_doc_chunks_iter(
                    mem, empty_cols, np.zeros(1, dtype=np.int32), np.zeros(0, dtype=np.int32), corp
                )
            )
            == []
        )
        mem.execute("CREATE TABLE chunks (chunk_id INTEGER PRIMARY KEY, source_hash TEXT, title TEXT)")
        mem.execute("INSERT INTO chunks VALUES (1, ?, '')", (digest_v,))
        two_doc_cols = retrieval_mod.ChunkColumns(
            chunk_ids=np.array([1], dtype=np.int64),
            path_idx=np.array([1], dtype=np.uint32),
            distinct_paths=("empty_doc.md", "v.md"),
            start_line=np.array([1], dtype=np.int32),
            end_line=np.array([2], dtype=np.int32),
            char_start=np.array([0], dtype=np.int32),
            char_end=np.array([11], dtype=np.int32),
            ast_island_start=np.array([1], dtype=np.int32),
            ast_island_end=np.array([2], dtype=np.int32),
        )
        streamed = list(
            retrieval_hydration.hydrate_doc_chunks_iter(
                mem,
                two_doc_cols,
                np.array([0, 0, 1], dtype=np.int32),
                np.array([0], dtype=np.int32),
                corp,
            )
        )
        assert len(streamed) == 1 and streamed[0][1] == "v.md"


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

        elig = retrieval_lexical.eligible_mask(idx)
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

        out_empty, trunc_empty = retrieval_lexical.match_postings(ro, idx, elig, "")
        assert out_empty.dtype == np.int32 and out_empty.size == 0 and trunc_empty is False
        out_lim, trunc_lim = retrieval_lexical.match_postings(ro, idx, elig, '"commonword"', row_limit=1)
        assert out_lim.dtype == np.int32 and out_lim.size == 0 and trunc_lim is True
        with pytest.raises(sqlite3.OperationalError):
            retrieval_lexical.match_postings(ro, idx, elig, '"unclosed')

        p_cache: dict[tuple[str, bool, bool], NDArray[np.int32]] = {}
        oversized: set[tuple[str, bool, bool]] = set()
        assert (
            retrieval_lexical.lookup_u61_postings(
                ro, idx, elig, "", postings_cache=p_cache, oversized_keys=oversized, all_eligible=True
            ).size
            == 0
        )
        assert (
            retrieval_lexical.lookup_u61_postings(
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
            retrieval_lexical.lookup_u61_postings(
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
        retrieval_lexical.fetch_vocab_docs(ro, ["single_unseen_vocab_term"], single_vocab)
        assert single_vocab == {"single_unseen_vocab_term": 0}


def test_search_validation_diffusion_rescore_and_neighbor_edges(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path / "search_edges", chunk_size=130, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "hub.md").write_text(
        "# Alpha Hub\n\n## Dual\nOrbital booster primary section one citing Beta Node telemetry details.\n\n"
        "Orbital booster secondary section two confirming Beta Node calibration tolerances.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "beta.md").write_text("# Beta Node\nBeta Node confirms Alpha Hub telemetry.\n", encoding="utf-8")
    (cfg.corpus_root / "plain.txt").write_text("Plain single-island note about basalt.\n", encoding="utf-8")
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        q2d = _EMBED_64(["orbital booster"])
        q1d = retrieval_diffusion.prepare_query_vector(idx, q2d)
        assert q1d.shape == (idx.dim,)

        for bad_q in (
            np.ones(idx.dim + 1, dtype=np.float32),
            np.zeros(idx.dim, dtype=np.float32),
            np.full(idx.dim, np.nan, dtype=np.float32),
            np.full(idx.dim, np.inf, dtype=np.float32),
        ):
            with pytest.raises(YawRuntimeError) as exc_q:
                retrieval_diffusion.prepare_query_vector(idx, bad_q)
            assert exc_q.value.code == "INVALID_INPUT"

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
        with pytest.raises(YawRuntimeError) as exc_zero_masked:
            search_index(
                idx,
                np.zeros(idx.dim, dtype=np.float32),
                query_text="orbital",
                conn=ro,
                masked_rel_paths=idx.distinct_paths,
            )
        assert exc_zero_masked.value.code == "INVALID_INPUT"

        # Expand neighbors across same AST island + (1,1) island + all-masked -> [] + bad inputs
        hub_cids = sorted(
            (int(idx.chunk_ids[i]) for i in range(idx.size) if idx.rel_path_at(i) == "hub.md"),
            key=lambda c: int(idx.start_line[idx.pos_of(c) or 0]),
        )
        plain_cid = next(int(idx.chunk_ids[i]) for i in range(idx.size) if idx.rel_path_at(i) == "plain.txt")
        assert len(hub_cids) >= 3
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

        # Operator edges: early diffusion convergence, LUT rebuild, DPP k<=1, keff, short carry
        assert idx.diffusion_ops is not None
        steered_no_lut = retrieval_diffusion.apply_tangent_steer_ops(
            replace(idx.diffusion_ops, edge_beta_lut=None),
            np.zeros(idx.size, dtype=np.float32),
            idx.d_eff,
            idx.size,
            1.5,
        )
        assert steered_no_lut.m_fwd_t is not None

        # Symmetric 2-node 1-cycle where a_next == a_cur converges immediately (L240-241)
        sym_vecs = np.eye(2, 64, dtype=np.float32)
        sym_rot = retrieval_rabitq.build_rotator(64)
        sym_codes, _ = retrieval_rabitq.pack_rabitq_soa(sym_vecs, sym_rot)
        sym_cg = retrieval_mod.CitationGraph(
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
        sym_ops = retrieval_graph.build_diffusion_operators(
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
        assert retrieval_diffusion.rerank_twospace_orth(
            idx,
            np.ones(idx.size, dtype=np.float32),
            [0, 1],
            q_hat=q1d,
            v_pool=np.ones((2, idx.dim), dtype=np.float32),
            top_k=1,
            t_path=1.0,
        ) == [0]
        assert (
            retrieval_diffusion.rerank_twospace_orth(
                idx,
                np.ones(idx.size, dtype=np.float32),
                [],
                q_hat=q1d,
                v_pool=np.zeros((0, idx.dim), dtype=np.float32),
                top_k=2,
                t_path=1.0,
            )
            == []
        )
        assert split_chunk_sentences("This first sentence is long enough to keep. Tail.") == [
            "This first sentence is long enough to keep. Tail."
        ]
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

        # 1D sentence embedding reshape, zero s1<=s0 slice, and m_a0<=1e-12 in finalize_search_rescore
        plan_1s = retrieval_mod.SentenceRescorePlan(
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
            dpp_k=2,
            n_eff=idx.size,
            t_path=1.0,
            log_bf=0.0,
        )
        res_1d = finalize_search_rescore(idx, plan_1s, _EMBED_64(["single sentence"])[0])
        assert len(res_1d.ranked) >= 1

        # prepare_search_rescore when all files on disk are missing -> empty formatted_sentences fallback
        for rel in idx.distinct_paths:
            (cfg.corpus_root / rel).unlink()
        fallback_res = prepare_search_rescore(
            idx, q1d, query_text="orbital booster", conn=ro, top_k=3, corpus_root=cfg.corpus_root
        )
        assert isinstance(fallback_res, SearchResult)

    # NULL embedding_f16 in chunks -> fetch_point_vectors raises CONSISTENCY_ERROR
    with contextlib.closing(sqlite3.connect(":memory:")) as mem:
        mem.execute("CREATE TABLE chunks (chunk_id INTEGER PRIMARY KEY, embedding_f16 BLOB)")
        mem.execute("INSERT INTO chunks VALUES (?, NULL)", (int(idx.chunk_ids[0]),))
        with pytest.raises(YawRuntimeError) as exc_null_blob:
            retrieval_diffusion.fetch_point_vectors(mem, idx, [0], {})
        assert exc_null_blob.value.code == "CONSISTENCY_ERROR"


def test_retrieval_ssot_helpers_and_title_matcher_parity(tmp_path: Path) -> None:
    from yaw.retrieval.graph import match_title_keys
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
        masked = retrieval_lexical.eligible_mask(idx, masked_rel_paths=("alpha.md",))
        refs_all = retrieval_lexical.extract_title_references(
            "Alpha Lattice Beta Node",
            idx,
            ro,
            retrieval_lexical.eligible_mask(idx),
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


def test_raw_root_hydration_sha256_verification_and_search(tmp_path: Path) -> None:
    raw_dir = tmp_path / ".yaw" / "raw"
    wiki_dir = tmp_path / ".yaw" / "wiki"
    cfg = make_test_config(
        tmp_path / "raw_hyd",
        wiki_root=wiki_dir,
        raw_root=raw_dir,
        chunk_size=300,
        chunk_overlap=0,
        min_chunk_size=10,
    )
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    raw_dir.mkdir(parents=True)
    raw_file = raw_dir / "session.md"
    raw_body = "Raw obsidian telemetry bridge."
    raw_file.write_text(f"# Raw Session\n{raw_body}\n", encoding="utf-8")
    (cfg.corpus_root / "anchor.md").write_text("# Anchor Doc\nSee Raw Session for bridge.\n", encoding="utf-8")
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        idx = build_retrieval_index(ro)
        raw_cid = next(int(idx.chunk_ids[i]) for i in range(idx.size) if idx.rel_path_at(i) == "raw:session.md")
        anchor_cid = next(int(idx.chunk_ids[i]) for i in range(idx.size) if idx.rel_path_at(i) == "anchor.md")

        # Hydrate via hydrate_chunk_ids & hydrate_ranked_passages with raw_root
        by_cid = hydrate_chunk_ids(idx, [(raw_cid, 1.0)], cfg.corpus_root, conn=ro, raw_root=raw_dir, strict=True)
        assert len(by_cid) == 1
        assert by_cid[0].pointer.provenance == "raw"
        assert "Raw obsidian telemetry bridge." in by_cid[0].text
        assert not by_cid[0].stale_on_disk

        # Missing raw_root raises CONSISTENCY_ERROR cleanly
        with pytest.raises(YawRuntimeError) as exc_no_raw:
            hydrate_chunk_ids(idx, [(raw_cid, 1.0)], cfg.corpus_root, conn=ro, raw_root=None, strict=True)
        assert exc_no_raw.value.code == "CONSISTENCY_ERROR"

        # SHA-256 verification on raw: rel_path
        expected_sha = by_cid[0].pointer.source_hash
        assert retrieval_mod.verify_source_fingerprint(
            cfg.corpus_root, "raw:session.md", 1, 2, expected_sha, raw_root=raw_dir
        ) == (True, expected_sha)
        with pytest.raises(YawRuntimeError) as exc_vf_raw:
            retrieval_mod.verify_source_fingerprint(cfg.corpus_root, "raw:session.md", 1, 2, expected_sha)
        assert exc_vf_raw.value.code == "CONSISTENCY_ERROR"

        # Search + Keff + neighbor expansion with raw_root
        q_vec = _EMBED_64(["obsidian telemetry bridge"])[0]
        sr = search_index(
            idx,
            q_vec,
            query_text="obsidian telemetry bridge",
            conn=ro,
            top_k=5,
            embed_fn=_EMBED_64,
            corpus_root=cfg.corpus_root,
            wiki_root=wiki_dir,
            raw_root=raw_dir,
        )
        ranked = hydrate_ranked_passages(
            idx, sr.ranked, cfg.corpus_root, conn=ro, wiki_root=wiki_dir, raw_root=raw_dir, top_k=5
        )
        assert any(hp.pointer.rel_posix_path == "raw:session.md" and not hp.stale_on_disk for hp in ranked)
        nbs = expand_citation_neighbors(
            idx, raw_cid, corpus_root=cfg.corpus_root, wiki_root=wiki_dir, raw_root=raw_dir, conn=ro, top_k=5
        )
        assert any(cid == anchor_cid for cid, _ in nbs)

        # Mutate raw file on disk -> stale_on_disk=True and verify_source_fingerprint returns False
        raw_file.write_text("# Raw Session\nMutated after indexing.\n", encoding="utf-8")
        stale_hp = hydrate_ranked_passages(idx, [(raw_cid, 1.0)], cfg.corpus_root, conn=ro, raw_root=raw_dir, top_k=1)[
            0
        ]
        assert stale_hp.stale_on_disk is True and stale_hp.text == ""
        matched, actual_sha = retrieval_mod.verify_source_fingerprint(
            cfg.corpus_root, "raw:session.md", 1, 2, expected_sha, raw_root=raw_dir
        )
        assert matched is False and actual_sha != expected_sha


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


def test_gate1_wiki_sources_citation_edges_forbids_loops_and_no_dup_doc_titles(tmp_path: Path) -> None:
    from yaw.wiki import WikiCardSource, write_wiki_card

    wiki_dir = tmp_path / ".yaw" / "wiki"
    cfg = make_test_config(
        tmp_path / "gate1",
        wiki_root=wiki_dir,
        chunk_size=300,
        chunk_overlap=0,
        min_chunk_size=10,
    )
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    wiki_dir.mkdir(parents=True)

    p_a = cfg.corpus_root / "primary_a.md"
    p_b = cfg.corpus_root / "primary_b.py"
    p_d = cfg.corpus_root / "decoy.md"
    p_a.write_text("# Primary Alpha\nAlpha baseline physics line.\n", encoding="utf-8")
    p_b.write_text("def compute_orbit(x):\n    return x * 2\n", encoding="utf-8")
    p_d.write_text("# Decoy Doc\nUnrelated geology sample.\n", encoding="utf-8")

    # Verified sources pointing to primary_a.md and primary_b.py (note primary_b.py has no H1 title!)
    src_a = WikiCardSource(
        "primary_a.md",
        1,
        2,
        fingerprint_str("# Primary Alpha\nAlpha baseline physics line.").hex(),
    )
    src_b = WikiCardSource("primary_b.py", 1, 2, fingerprint_str("def compute_orbit(x):\n    return x * 2").hex())
    write_wiki_card(
        wiki_dir,
        "card_a",
        "Card Alpha",
        "Bridge synthesis without naming primary_b.py in prose.",
        sources=[src_a, src_b],
    )
    # card_b mentions Card Alpha in prose AND attempts a wiki-to-wiki source edge (must be strictly forbidden!)
    card_a_text = (wiki_dir / "card_a.md").read_text(encoding="utf-8").splitlines()
    write_wiki_card(
        wiki_dir,
        "card_b",
        "Card Beta",
        "References Card Alpha in prose.",
        sources=[
            WikiCardSource("wiki:card_a.md", 1, len(card_a_text), fingerprint_str("\n".join(card_a_text)).hex()),
            src_a,
        ],
    )
    # card_stale has drifted source_hash -> must NOT emit verified sources edge
    write_wiki_card(
        wiki_dir,
        "card_stale",
        "Card Stale",
        "Drifted summary without prose title matches.",
        sources=[WikiCardSource("primary_b.py", 1, 2, "0" * 64)],
    )
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        assert idx.citation_graph is not None
        cg = idx.citation_graph
        di_a = idx.distinct_paths.index("primary_a.md")
        di_b = idx.distinct_paths.index("primary_b.py")
        di_wa = idx.distinct_paths.index("wiki:card_a.md")
        di_wb = idx.distinct_paths.index("wiki:card_b.md")
        di_ws = idx.distinct_paths.index("wiki:card_stale.md")

        def _targets_for_doc(doc_i: int) -> set[int]:
            out: set[int] = set()
            for u in cg.dc_indices[int(cg.dc_indptr[doc_i]) : int(cg.dc_indptr[doc_i + 1])].tolist():
                out.update(cg.fx[int(cg.fi[u]) : int(cg.fi[u + 1])].tolist())
            return out

        assert {di_a, di_b}.issubset(_targets_for_doc(di_wa))
        assert di_a in _targets_for_doc(di_wb)
        assert di_wa not in _targets_for_doc(di_wb)
        assert di_wb not in _targets_for_doc(di_wb)
        assert di_b not in _targets_for_doc(di_ws)

        # Verify graph_blob metadata omits duplicate doc_titles (2 elements: [pmi_terms, prop_nouns])
        row = ro_conn.execute("SELECT doc_titles_blob, graph_blob FROM citation_graph WHERE id = 1").fetchone()
        assert row is not None
        assert retrieval_hydration.unpack_doc_titles_blob(bytes(row[0])) == idx.doc_titles
        raw_g = zlib.decompress(bytes(row[1]))
        hdr_sz = struct.calcsize(retrieval_graph._CITATION_GRAPH_HDR_FMT)
        _, n, nd, n_fx, n_rx, n_pmi, n_pmi_idx, meta_len, *_ = struct.unpack(
            retrieval_graph._CITATION_GRAPH_HDR_FMT, raw_g[:hdr_sz]
        )
        meta_json = json.loads(raw_g[len(raw_g) - meta_len :].decode("utf-8"))
        assert isinstance(meta_json, list) and len(meta_json) == 2

        # Strict 2-element [pmi_terms, prop_nouns] metadata unpacks cleanly;
        # any legacy 3-element or mismatched metadata raises CONSISTENCY_ERROR
        blob_2el = _pack_custom_cg_blob(cg)
        cg_2el = retrieval_graph.unpack_citation_graph_blob(blob_2el, idx.path_idx, nd, doc_titles=cg.doc_titles)
        assert cg_2el.pmi_terms == cg.pmi_terms and cg_2el.doc_titles == cg.doc_titles
        for bad_meta in (
            [list(cg.pmi_terms)],
            [list(cg.pmi_terms), sorted(cg.prop_nouns), list(cg.doc_titles)],
            [list(cg.pmi_terms) + ["extra"], sorted(cg.prop_nouns)],
            [list(cg.pmi_terms), sorted(cg.prop_nouns), list(cg.doc_titles), ["extra_4th"]],
        ):
            bad_blob = _pack_custom_cg_blob(
                cg,
                meta_bytes_override=json.dumps(bad_meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
            )
            with pytest.raises(YawRuntimeError) as exc_bad_meta:
                retrieval_graph.unpack_citation_graph_blob(bad_blob, idx.path_idx, nd, doc_titles=cg.doc_titles)
            assert exc_bad_meta.value.code == "CONSISTENCY_ERROR"

    # Corrupt doc_titles_blob raises CONSISTENCY_ERROR
    bad_dt_db = tmp_path / "bad_dt.db"
    bad_dt_db.write_bytes(cfg.db_path.read_bytes())
    with contextlib.closing(sqlite3.connect(bad_dt_db)) as rw:
        rw.execute("UPDATE citation_graph SET doc_titles_blob = ? WHERE id = 1", (zlib.compress(b"[1,2]"),))
        rw.commit()
    with contextlib.closing(open_readonly_db(bad_dt_db)) as ro_bad:
        with pytest.raises(YawRuntimeError) as exc_bad_dt:
            build_retrieval_index(ro_bad)
        assert exc_bad_dt.value.code == "CONSISTENCY_ERROR"


def test_posix_glob_py312_compat_and_expand_neighbors_max_df(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Verify lexical.py does not import PurePosixPath and matches POSIX full_match semantics
    assert retrieval_lexical.__file__ is not None
    lex_src = Path(retrieval_lexical.__file__).read_text(encoding="utf-8")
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
        got = retrieval_lexical.eligible_mask(idx_glob, path_glob=pat).tolist()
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
        orig_ls = retrieval_search.lexical_search

        def spy_lex(*args: Any, **kwargs: Any) -> list[tuple[int, float]]:
            seen_max_df.append(kwargs.get("max_df_filter"))
            return orig_ls(*args, **kwargs)

        monkeypatch.setattr(retrieval_search, "lexical_search", spy_lex)
        nbs = expand_citation_neighbors(idx, cid0, corpus_root=cfg.corpus_root, conn=ro_conn, top_k=5)
        assert seen_max_df == [max(8, idx.size // 2)]
        assert nbs[0][0] == cid1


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

    # Verify _extract_lexical_features preserves exact len(pt) for q_trefs while deduping sorted int32
    feats = retrieval_search._extract_lexical_features(
        10,
        [("rare", np.array([1, 4], dtype=np.int32))],
        [("title", (5, 2, 5), 1.0, 3)],
    )
    assert len(feats) == 2
    assert feats[0][0].tolist() == [1, 4] and math.isclose(feats[0][1], math.log(11.0 / 2.5))
    assert feats[1][0].dtype == np.int32 and feats[1][0].tolist() == [2, 5]
    assert math.isclose(feats[1][1], math.log(11.0 / 3.5))
    assert retrieval_search._restrict_lex_features([], feats) == ()
    empty_m, empty_w = retrieval_search._build_lex_incidence([], feats)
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

        # Spy on rerank_twospace_orth for fast/pre-Keff mode
        fast_lex_calls: list[tuple[tuple[int, ...], list[float]]] = []
        orig_rerank = retrieval_search.rerank_twospace_orth

        def spy_rerank(*args: Any, **kwargs: Any) -> list[int]:
            lm = kwargs.get("lex_mask")
            lw = kwargs.get("lex_weights")
            if lm is not None and lw is not None:
                fast_lex_calls.append((lm.shape, lw.tolist()))
            return orig_rerank(*args, **kwargs)

        monkeypatch.setattr(retrieval_search, "rerank_twospace_orth", spy_rerank)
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


def test_citation_graph_emits_verified_relations_and_skips_drifted(tmp_path: Path) -> None:
    cfg = make_test_config(
        tmp_path / "wiki_rel_cg",
        wiki_root=tmp_path / "wiki_rel_cg" / "wiki",
        chunk_size=600,
        chunk_overlap=0,
        min_chunk_size=10,
    )
    assert cfg.corpus_root is not None and cfg.wiki_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    cfg.wiki_root.mkdir(parents=True)

    target_text = "# Primary Target\nPrimary Target defines the telemetry protocol.\n"
    drifted_text = "# Drifted Target\nDrifted Target original line.\n"
    (cfg.corpus_root / "target.md").write_text(target_text, encoding="utf-8")
    (cfg.corpus_root / "drifted.md").write_text(drifted_text, encoding="utf-8")
    (cfg.wiki_root / "other-card.md").write_text(
        "---\nkind: note\nsources: []\n---\n\n# Other Card\nOther.\n", encoding="utf-8"
    )
    target_hash = fingerprint_str(target_text.rstrip("\n")).hex()

    card_md = (
        "---\n"
        "kind: concept\n"
        "stale: false\n"
        "sources: []\n"
        "relations:\n"
        "  - relation: implements\n"
        "    rel_path: target.md\n"
        "    start_line: 1\n"
        "    end_line: 2\n"
        f"    source_hash: {target_hash}\n"
        "  - relation: contradicts\n"
        "    rel_path: drifted.md\n"
        "    start_line: 1\n"
        "    end_line: 2\n"
        "    source_hash: deadbeef0000\n"
        "  - relation: supersedes\n"
        "    rel_path: wiki:other-card.md\n"
        "    start_line: 1\n"
        "    end_line: 2\n"
        f"    source_hash: {target_hash}\n"
        "---\n\n"
        "# Relation Card\n\nSummarizes verified relation only.\n"
    )
    (cfg.wiki_root / "rel-card.md").write_text(card_md, encoding="utf-8")
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        assert idx.citation_graph is not None
        cg = idx.citation_graph
        card_pos = next(i for i in range(idx.size) if idx.rel_path_at(i) == "wiki:rel-card.md")
        target_di = idx.distinct_paths.index("target.md")
        drifted_di = idx.distinct_paths.index("drifted.md")
        other_di = idx.distinct_paths.index("wiki:other-card.md")
        out_docs = set(cg.fx[int(cg.fi[card_pos]) : int(cg.fi[card_pos + 1])].tolist())
        assert target_di in out_docs
        assert drifted_di not in out_docs
        assert other_di not in out_docs


def test_format_passages_text_parity_and_readonly_uri_escaping(tmp_path: Path) -> None:
    from typing import cast

    from yaw.retrieval import build_recall_payload, format_passages_text, format_recall_text

    ptr = ChunkPointer(
        chunk_id=42,
        rel_path="alpha.md",
        source_hash="h42",
        start_line=1,
        end_line=3,
        title="Alpha Title",
    )
    hp = HydratedPassage(pointer=ptr, text="Body content.", score=0.875)
    sr = SearchResult(
        ranked=((42, 0.875),),
        log_bf=1.5,
        max_chunk_score=0.875,
        top1_cosine=0.75,
        d_eff=8.0,
        n_candidates=1,
        coverage=0.5,
        next_candidates=((99, 0.25),),
        links=(("cite", 42, 99, ""), ("pmi", 42, 99, "cryo")),
    )
    expected = format_recall_text(build_recall_payload([hp], search_result=sr, card_queued=True), include_title=True)
    direct = format_passages_text([hp], search_result=sr, card_queued=True, include_title=True)
    assert direct == expected

    bad_sr = SearchResult(
        ranked=((42, 0.875),),
        log_bf=1.5,
        max_chunk_score=0.875,
        top1_cosine=0.75,
        d_eff=8.0,
        n_candidates=1,
        coverage=0.5,
        links=(cast(Any, ("bogus", 42, 99, "")),),
    )
    with pytest.raises(ValueError, match="Unsupported recall link kind"):
        format_passages_text([hp], search_result=bad_sr)

    special_dir = tmp_path / "dir with space #hash"
    special_dir.mkdir(parents=True)
    db_file = special_dir / "yaw #1.db"
    c = sqlite3.connect(db_file)
    c.execute("CREATE TABLE t(x INT)")
    c.close()
    with contextlib.closing(open_readonly_db(db_file)) as ro:
        assert ro.execute("SELECT COUNT(*) FROM t").fetchone() == (0,)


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

        def _overshoot_cosines(cur_idx: Any, q_hat: Any) -> NDArray[np.float32]:
            _ = q_hat
            cos = np.zeros(cur_idx.size, dtype=np.float32)
            cos[pos_decoy] = 1.05
            cos[pos_bridge] = 0.85
            return cos

        monkeypatch.setattr(retrieval_search, "compute_all_query_cosines", _overshoot_cosines)
        res = search_index(
            idx,
            topic_embed(["Bridge Entry query"], dim=idx.dim)[0],
            query_text="Bridge Entry query",
            conn=ro,
            top_k=5,
        )
        ranked_cids = [cid for cid, _ in res.ranked]
        assert cid_target in ranked_cids[:5], f"Expected cited target in top-5, got {ranked_cids[:5]}"
