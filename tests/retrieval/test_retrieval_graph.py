"""Unmocked tests for CitationGraph, 64-way radix PMI, title matching, FTS5, and wiki citations."""

from __future__ import annotations

import contextlib
import json
import math
import sqlite3
import struct
import tempfile
import tracemalloc
import zlib
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import yaml
from cocoindex.connectorkits.fingerprint import fingerprint_str
from numpy.typing import NDArray

import yaw.pipeline.targets as pipeline_targets
import yaw.retrieval.blob as retrieval_blob
import yaw.retrieval.geometry as retrieval_geometry
import yaw.retrieval.graph as retrieval_graph
import yaw.retrieval.pointers as retrieval_pointers
import yaw.retrieval.titles as retrieval_titles
from tests.retrieval.retrieval_helpers import (
    _index_corpus,
    _pack_custom_cg_blob,
    _populate_synthetic_f16_db,
)
from tests.wire_replay import make_test_config
from yaw.core import YawRuntimeError, split_lf_lines
from yaw.pipeline import (
    chunk_file_content,
    open_managed_db,
    reconcile_index_tables,
)
from yaw.retrieval import (
    ChunkColumns,
    build_retrieval_index,
    compute_db_fingerprints_and_mean,
    dedup_ranked_positions,
    empty_retrieval_index,
    fetch_chunk_pointers,
    hydrate_passage,
    hydrate_ranked_passages,
    open_readonly_db,
    parse_yaml_frontmatter,
)
from yaw.retrieval.graph import build_citation_graph


def _setup_h1_isolation_corpus(tmp_path: Path) -> tuple[Any, str, str]:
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
    _index_corpus(cfg)
    return cfg, canonical_md, fenced_md


def test_citation_graph_h1_isolation_and_missing_root_error(tmp_path: Path) -> None:
    cfg, canonical_md, _ = _setup_h1_isolation_corpus(tmp_path)

    # Confirm hash ordering puts a later subsection before chunk 1 in canonical.md
    can_chunks = chunk_file_content("canonical.md", canonical_md, chunk_size=110, chunk_overlap=0, min_chunk_size=10)
    assert len(can_chunks) >= 3 and can_chunks[-1].chunk_id < can_chunks[0].chunk_id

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


def test_hydrate_doc_chunks_iter_raw_disk_slices_and_fenced_titles(tmp_path: Path) -> None:
    cfg, _, _ = _setup_h1_isolation_corpus(tmp_path)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        assert idx.citation_graph is not None
        _, _, _, _, can_cols, _ = compute_db_fingerprints_and_mean(ro_conn)

        # hydrate_doc_chunks_iter returns strictly raw disk slices with zero synthetic ptr.title prepending
        raw_texts = [""] * idx.size
        disk_titles: dict[str, str] = {}
        for _doc_pos, rel_p, doc_title, chunk_texts in retrieval_titles.hydrate_doc_chunks_iter(
            ro_conn,
            can_cols,
            idx.citation_graph.dc_indptr,
            idx.citation_graph.dc_indices,
            cfg.corpus_root,
            extract_titles_for=list(range(len(can_cols.distinct_paths))),
        ):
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


def test_single_line_multi_chunk_dedup_retains_subline_spans(tmp_path: Path) -> None:
    cfg, _, _ = _setup_h1_isolation_corpus(tmp_path)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        one_positions = [i for i in range(idx.size) if idx.rel_path_at(i) == "one.txt"]
        assert len(one_positions) >= 3
        assert all(int(idx.start_line[i]) == 1 and int(idx.end_line[i]) == 1 for i in one_positions)
        one_ranked = [(int(idx.chunk_ids[i]), 1.0 - 0.05 * k) for k, i in enumerate(one_positions)]
        assert len(dedup_ranked_positions(idx, one_ranked, include_island=True)) == len(one_positions)


def test_frontmatter_card_doc_titles_and_citation_edges(tmp_path: Path) -> None:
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


def test_multiline_frontmatter_and_fenced_headings_hydration(tmp_path: Path) -> None:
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


def test_symmetric_island_dedup_coalesces_subchunks(tmp_path: Path) -> None:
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


def test_h1_behind_preface_populates_doc_titles_and_citations(tmp_path: Path) -> None:
    pref_cfg = make_test_config(tmp_path / "pref_h1", chunk_size=75, chunk_overlap=0, min_chunk_size=10)
    assert pref_cfg.corpus_root is not None and pref_cfg.db_path is not None
    pref_cfg.corpus_root.mkdir(parents=True)
    (pref_cfg.corpus_root / "pref.md").write_text(
        "## Preface\n\nIntroductory preface notes placed ahead of the main heading.\n\n"
        "# Main Document Title\n\nBody text.\n",
        encoding="utf-8",
    )
    (pref_cfg.corpus_root / "citing_pref.md").write_text(
        "# Referrer Note\n\nSummary citing Main Document Title calibration details.\n",
        encoding="utf-8",
    )
    _index_corpus(pref_cfg)
    with contextlib.closing(open_readonly_db(pref_cfg.db_path)) as pref_conn:
        pref_idx = build_retrieval_index(pref_conn)
        pref_ptrs = sorted(
            fetch_chunk_pointers(
                pref_conn,
                pref_idx,
                [i for i in range(pref_idx.size) if pref_idx.rel_path_at(i) == "pref.md"],
            ).values(),
            key=lambda p: p.start_line,
        )
        assert len(pref_ptrs) >= 2
        assert pref_ptrs[0].title == "Preface"
        assert any(p.title == "Main Document Title" and p.start_line > pref_ptrs[0].start_line for p in pref_ptrs[1:])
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


def test_tagged_headers_and_yaml_comments_resolve_cleanly(tmp_path: Path) -> None:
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


def test_streaming_citation_graph_interleaved_csr_and_spill_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Interleaved chunk-doc ordering (`u=0:A, u=1:B, u=2:A, u=3:B`) produces strictly valid sorted CSR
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

    cols = ChunkColumns(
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
        assert set(cg.fx[int(cg.fi[0]) : int(cg.fi[1])].tolist()) == {1}
        assert set(cg.fx[int(cg.fi[1]) : int(cg.fi[2])].tolist()) == {0}
        assert cg.rx[int(cg.ri[0]) : int(cg.ri[1])].tolist() == [1]
        assert cg.rx[int(cg.ri[1]) : int(cg.ri[2])].tolist() == [0]

        # Mid-stream error cleans up ALL temporary spill files (0 leaked files)
        spill_err = tmp_path / "spill_err"
        spill_err.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(spill_err))
        (corp / "doc_b.md").unlink()
        with pytest.raises(YawRuntimeError) as exc_err:
            build_citation_graph(mem_conn, cols, corp)
        assert exc_err.value.code == "CONSISTENCY_ERROR"
        assert list(spill_err.iterdir()) == []


def test_pmi_bucket_int64_overflow_and_blob_size_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bpath = tmp_path / "overflow.bin"
    records = np.array([(0, 1, 0), (0, 1, 1)], dtype=retrieval_graph._REC_DTYPE)
    records.tofile(bpath)
    surviving: list[tuple[int, str, NDArray[np.int32]]] = []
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

    corp = tmp_path / "blob_corp"
    corp.mkdir()
    (corp / "doc_a.md").write_text("# Alpha Doc\nAlpha Doc cites Beta System.\n", encoding="utf-8")
    (corp / "doc_b.md").write_text("# Beta System\nBeta System body.\n", encoding="utf-8")
    cols = ChunkColumns(
        chunk_ids=np.array([10, 20], dtype=np.int64),
        path_idx=np.array([0, 1], dtype=np.uint32),
        distinct_paths=("doc_a.md", "doc_b.md"),
        start_line=np.array([1, 1], dtype=np.int32),
        end_line=np.array([2, 2], dtype=np.int32),
        char_start=np.array([0, 0], dtype=np.int32),
        char_end=np.array([0, 0], dtype=np.int32),
        ast_island_start=np.array([1, 1], dtype=np.int32),
        ast_island_end=np.array([2, 2], dtype=np.int32),
    )
    with contextlib.closing(sqlite3.connect(":memory:")) as mem_conn:
        mem_conn.execute("CREATE TABLE chunks (chunk_id INTEGER PRIMARY KEY, source_hash TEXT, title TEXT)")
        mem_conn.executemany(
            "INSERT INTO chunks VALUES (?, ?, ?)",
            [
                (10, fingerprint_str("# Alpha Doc\nAlpha Doc cites Beta System.").hex(), "Alpha Doc"),
                (20, fingerprint_str("# Beta System\nBeta System body.").hex(), "Beta System"),
            ],
        )
        cg = build_citation_graph(mem_conn, cols, corp)
    monkeypatch.setattr(retrieval_blob, "_MAX_SQLITE_BLOB_BYTES", 32)
    with pytest.raises(YawRuntimeError) as exc_blob_lim:
        retrieval_blob.pack_citation_graph_blob(cg)
    assert exc_blob_lim.value.code == "CONSISTENCY_ERROR"


def test_scaled_reconcile_and_index_load_tracemalloc_budget(tmp_path: Path) -> None:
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


def test_hydrate_doc_chunks_iter_sql_batching_and_reconcile_pass1_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
            retrieval_titles.hydrate_doc_chunks_iter(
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

    reconcile_sql: list[str] = []
    orig_open_ro = pipeline_targets.open_readonly_db

    def _traced_open_ro(path: Path | str) -> sqlite3.Connection:
        conn = orig_open_ro(path)
        conn.set_trace_callback(reconcile_sql.append)
        return conn

    monkeypatch.setattr(pipeline_targets, "open_readonly_db", _traced_open_ro)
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
    clean_chunk_scans = [s for s in reconcile_sql if "FROM chunks" in s]
    assert 1 <= len(clean_chunk_scans) <= 2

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


def test_shannon_d_eff_low_n_parity_and_null_conn_pointer_guard() -> None:
    low_n = np.random.default_rng(9).standard_normal((5, 64)).astype(np.float32)
    low_n -= low_n.mean(axis=0, keepdims=True)
    low_n /= np.linalg.norm(low_n, axis=1, keepdims=True)
    x64 = low_n.astype(np.float64)
    assert math.isclose(
        retrieval_geometry.compute_shannon_d_eff(low_n),
        retrieval_geometry.compute_shannon_d_eff_from_gram(x64.T @ x64, 5, 64),
        rel_tol=1e-9,
        abs_tol=1e-9,
    )
    small_idx = replace(
        empty_retrieval_index(),
        chunk_ids=np.array([1], dtype=np.int64),
        path_idx=np.array([0], dtype=np.uint32),
        distinct_paths=("a.md",),
    )
    with pytest.raises(YawRuntimeError) as exc_null_conn:
        fetch_chunk_pointers(cast(Any, None), small_idx, [0])
    assert exc_null_conn.value.code == "CONSISTENCY_ERROR"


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
        assert retrieval_pointers.unpack_doc_titles_blob(bytes(row[0])) == idx.doc_titles
        raw_g = zlib.decompress(bytes(row[1]))
        hdr_sz = struct.calcsize(retrieval_blob._CITATION_GRAPH_HDR_FMT)
        _, n, nd, n_fx, n_rx, n_pmi, n_pmi_idx, meta_len, *_ = struct.unpack(
            retrieval_blob._CITATION_GRAPH_HDR_FMT, raw_g[:hdr_sz]
        )
        meta_json = json.loads(raw_g[len(raw_g) - meta_len :].decode("utf-8"))
        assert isinstance(meta_json, list) and len(meta_json) == 2

        # Strict 2-element [pmi_terms, prop_nouns] metadata unpacks cleanly;
        # any legacy 3-element or mismatched metadata raises CONSISTENCY_ERROR
        blob_2el = _pack_custom_cg_blob(cg)
        cg_2el = retrieval_blob.unpack_citation_graph_blob(blob_2el, idx.path_idx, nd, doc_titles=cg.doc_titles)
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
                retrieval_blob.unpack_citation_graph_blob(bad_blob, idx.path_idx, nd, doc_titles=cg.doc_titles)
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


def test_wiki_cards_excluded_from_pmi_graph_no_frontmatter_clique(tmp_path: Path) -> None:
    cfg = make_test_config(
        tmp_path / "wiki_pmi_clique",
        wiki_root=tmp_path / "wiki_pmi_clique" / "wiki",
        chunk_size=600,
        chunk_overlap=0,
        min_chunk_size=10,
    )
    assert cfg.corpus_root is not None and cfg.wiki_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    cfg.wiki_root.mkdir(parents=True)

    primary_docs = {
        "alpha.md": "# Alpha Core\nAlpha Core couples the cryogenic manifold directly.\n",
        "beta.md": "# Beta Valve\nBeta Valve regulates the cryogenic manifold pressure.\n",
        "gamma.md": "# Gamma Sensor\nGamma Sensor logs thermal telemetry.\n",
        "delta.md": "# Delta Conduit\nDelta Conduit isolates turbine vibration.\n",
        "epsilon.md": "# Epsilon Relay\nEpsilon Relay monitors grid frequency.\n",
        "zeta.md": "# Zeta Baffle\nZeta Baffle damps acoustic resonance.\n",
    }
    hashes: dict[str, str] = {}
    for name, body in primary_docs.items():
        (cfg.corpus_root / name).write_text(body, encoding="utf-8")
        hashes[name] = fingerprint_str(body.rstrip("\n")).hex()

    cards = (
        ("card-alpha.md", "Card Alpha", "alpha.md", "Alpha Core"),
        ("card-beta.md", "Card Beta", "beta.md", "Beta Valve"),
        ("card-gamma.md", "Card Gamma", "gamma.md", "Gamma Sensor"),
    )
    for slug_file, title, src_name, src_title in cards:
        md = (
            "---\n"
            "kind: synthesis\n"
            "stale: false\n"
            "updated_at: '2026-12-01T20:00:00Z'\n"
            "sources:\n"
            f"- rel_path: {src_name}\n"
            "  start_line: 1\n"
            "  end_line: 2\n"
            f"  source_hash: {hashes[src_name]}\n"
            "---\n\n"
            f"# {title}\n\n"
            f"Grounded synthesis for {src_title} [1].\n\n"
            "## Facts\n"
            f"- {src_title} grounded synthesis verified [1].\n\n"
            "## Aliases\n"
            "none\n\n"
            "## Sources\n"
            f'[1]: {src_name}#L1-L2 "{src_title}"\n'
        )
        (cfg.wiki_root / slug_file).write_text(md, encoding="utf-8")

    (cfg.corpus_root / "eta.md").write_text("# Eta Null\nDummy none none marker text.\n", encoding="utf-8")
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        assert idx.citation_graph is not None
        cg = idx.citation_graph

        assert "cryogenic manifold" in cg.pmi_terms
        for bad_term in (
            "sources rel_path",
            "skos altlabel",
            "skos related",
            "stale false",
            "start_line 1",
            "end_line 2",
            "kind synthesis",
            "none none",
            "alpha md",
            "l1 l2",
        ):
            assert bad_term not in cg.pmi_terms

        for tid in range(len(cg.pmi_terms)):
            s, e = int(cg.pmi_indptr[tid]), int(cg.pmi_indptr[tid + 1])
            pos_slice = cg.pmi_indices[s:e].tolist()
            assert any(not idx.rel_path_at(int(p)).startswith("wiki:") for p in pos_slice)

        for slug_file, title, src_name, _ in cards:
            assert idx.doc_titles.get(f"wiki:{slug_file}") == title
            card_pos = next(i for i in range(idx.size) if idx.rel_path_at(i) == f"wiki:{slug_file}")
            out_docs = set(cg.fx[int(cg.fi[card_pos]) : int(cg.fi[card_pos + 1])].tolist())
            assert idx.distinct_paths.index(src_name) in out_docs
            assert all(not idx.distinct_paths[d].startswith("wiki:") for d in out_docs)


def test_flow_yaml_comma_path_preserves_wiki_corpus_edge(tmp_path: Path) -> None:
    from yaw.wiki import WikiCardSource, write_wiki_card

    cfg = make_test_config(tmp_path / "comma_edge", chunk_size=900, chunk_overlap=0, min_chunk_size=10)
    wiki_dir = tmp_path / "comma_edge" / "wiki"
    cfg = replace(cfg, wiki_root=wiki_dir)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    sub_dir = cfg.corpus_root / "docs"
    sub_dir.mkdir(parents=True)
    wiki_dir.mkdir(parents=True)
    comma_rel = "docs/smith, jones.md"
    src_text = "# Smith & Jones Spec\nCryogenic turbopump flow test.\n"
    (cfg.corpus_root / comma_rel).write_text(src_text, encoding="utf-8")
    src_hash = fingerprint_str(src_text.rstrip("\n")).hex()

    write_wiki_card(
        wiki_dir,
        "smith-jones-bridge",
        "Smith Jones Bridge",
        "Turbopump flow test bridge [1].",
        sources=(WikiCardSource(comma_rel, 1, 2, src_hash),),
        kind="concept",
    )
    _index_corpus(cfg)
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        assert idx.citation_graph is not None
        cg = idx.citation_graph
        card_pos = next(i for i in range(idx.size) if idx.rel_path_at(i) == "wiki:smith-jones-bridge.md")
        out_docs = set(cg.fx[int(cg.fi[card_pos]) : int(cg.fi[card_pos + 1])].tolist())
        assert idx.distinct_paths.index(comma_rel) in out_docs


def test_parse_yaml_frontmatter_and_wiki_sources_edge_cases(tmp_path: Path) -> None:
    from tests.core.arch_checks import _parse_yaml_frontmatter

    assert parse_yaml_frontmatter("# Plain\nBody.\n") == ({}, "# Plain\nBody.\n")
    assert parse_yaml_frontmatter("# Plain\r\nBody.\r\n") == ({}, "# Plain\r\nBody.\r\n")
    assert parse_yaml_frontmatter("---\n---\n# After Empty\n") == ({}, "# After Empty\n")
    assert parse_yaml_frontmatter("---\n---\n") == ({}, "")
    assert parse_yaml_frontmatter("---\n\n---\nBody.\n") == ({}, "Body.\n")
    assert parse_yaml_frontmatter("---\nkind: note\n---") == ({"kind": "note"}, "")
    assert parse_yaml_frontmatter("---\r\nkind: note\r\n---\r\n# Title\r\n") == ({"kind": "note"}, "# Title\n")
    assert parse_yaml_frontmatter("---\nkind: note\n---\n# Title\n\n---\n") == (
        {"kind": "note"},
        "# Title\n\n---\n",
    )

    quoted_doc = (
        "---\n"
        "kind: concept\n"
        "sources:\n"
        '  - {rel_path: "docs/a: b, c.md", start_line: 1, end_line: 3, source_hash: abc123}\n'
        "relations:\n"
        "  - {relation: implements, rel_path: docs/spec.md, start_line: 3, end_line: 5, source_hash: def456}\n"
        "---\n\n"
        "# Quoted Path\n"
    )
    meta, md_body = parse_yaml_frontmatter(quoted_doc, context="Test card")
    assert meta["kind"] == "concept"
    assert meta["sources"] == [{"rel_path": "docs/a: b, c.md", "start_line": 1, "end_line": 3, "source_hash": "abc123"}]
    assert md_body == "\n# Quoted Path\n"

    with pytest.raises(ValueError, match="Test card YAML frontmatter must be a mapping"):
        parse_yaml_frontmatter("---\n- one\n- two\n---\n# H\n", context="Test card")
    with pytest.raises(ValueError, match="Test card is missing closing YAML frontmatter"):
        parse_yaml_frontmatter("---\nkind: note\n# H\n", context="Test card")
    with pytest.raises(ValueError, match="Test card YAML frontmatter key 1 must be a string"):
        parse_yaml_frontmatter("---\n1: val\n---\n# H\n", context="Test card")
    with pytest.raises(ValueError, match="Test card YAML frontmatter key True must be a string"):
        parse_yaml_frontmatter("---\non: true\n---\n# H\n", context="Test card")
    with pytest.raises(yaml.YAMLError):
        parse_yaml_frontmatter("---\nkind: [unterminated\n---\n# H\n", context="Test card")

    bad_key_md = tmp_path / "bad_key.md"
    bad_key_md.write_text("---\n1: val\n---\n# H\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="must be a string"):
        _parse_yaml_frontmatter(bad_key_md)

    assert retrieval_titles._parse_wiki_frontmatter_sources(split_lf_lines(quoted_doc)) == (
        ("docs/a: b, c.md", 1, 3, "abc123"),
        ("docs/spec.md", 3, 5, "def456"),
    )
    bool_start_doc = (
        "---\n"
        "sources:\n"
        "  - rel_path: docs/a.md\n"
        "    start_line: true\n"
        "    end_line: 2\n"
        "    source_hash: abc123\n"
        "---\n# H\n"
    )
    assert retrieval_titles._parse_wiki_frontmatter_sources(split_lf_lines(bool_start_doc)) == ()
    stale_bool_doc = (
        "---\n"
        "stale: true\n"
        "sources:\n"
        "  - {rel_path: docs/a.md, start_line: 1, end_line: 2, source_hash: abc123}\n"
        "---\n# H\n"
    )
    assert retrieval_titles._parse_wiki_frontmatter_sources(split_lf_lines(stale_bool_doc)) == ()
    stale_yes_doc = (
        "---\n"
        'stale: "yes"\n'
        "sources:\n"
        "  - {rel_path: docs/a.md, start_line: 1, end_line: 2, source_hash: abc123}\n"
        "---\n# H\n"
    )
    assert retrieval_titles._parse_wiki_frontmatter_sources(split_lf_lines(stale_yes_doc)) == ()
    bad_yaml_doc = "---\nkind: [unterminated\n---\n# H\n"
    assert retrieval_titles._parse_wiki_frontmatter_sources(split_lf_lines(bad_yaml_doc)) == ()
