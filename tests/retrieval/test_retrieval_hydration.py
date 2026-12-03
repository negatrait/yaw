"""Unmocked tests for chunk pointers, AST-island span resolution, disk hydration, and raw_root."""

from __future__ import annotations

import builtins
import contextlib
import hashlib
import http.server
import json
import math
import sqlite3
import threading
import urllib.request
from collections.abc import Generator
from dataclasses import replace
from pathlib import Path
from typing import Any, cast, override

import numpy as np
import pytest
from cocoindex.connectorkits.fingerprint import fingerprint_str
from numpy.typing import NDArray

import yaw.retrieval.hydration as retrieval_hydration
import yaw.retrieval.pointers as retrieval_pointers
import yaw.retrieval.titles as retrieval_titles
from tests.retrieval.retrieval_helpers import (
    _EMBED_64,
    _index_corpus,
)
from tests.wire_replay import make_test_config
from yaw.core import ChunkPointer, HydratedPassage, YawRuntimeError, split_lf_lines
from yaw.pipeline import (
    chunk_file_content,
    open_managed_db,
    reconcile_index_tables,
)
from yaw.retrieval import (
    NO_MATCHES_TEXT,
    ChunkColumns,
    SearchResult,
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
    fetch_point_vectors,
    fetch_vocab_docs,
    finalize_search_rescore,
    format_passages_text,
    format_recall_text,
    hydrate_chunk_ids,
    hydrate_passage,
    hydrate_ranked_passages,
    is_source_drift_error,
    open_readonly_db,
    prepare_search_rescore,
    resolve_hydrated_line_span,
    sanitize_slip_label,
    search_index,
    verify_source_fingerprint,
)
from yaw.retrieval.graph import build_citation_graph
from yaw.retrieval.types import CACHE_MAX_ENTRIES, empty_chunk_columns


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
        long_ptr = fetch_chunk_pointers(ro_conn, idx, [long_pos])[long_pos]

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


def _setup_multi_target_corpus(tmp_path: Path) -> Any:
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
    return cfg


def test_lazy_diffusion_operators_and_citation_neighbor_expansion(tmp_path: Path) -> None:
    cfg = _setup_multi_target_corpus(tmp_path)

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


def test_single_pass_artifact_opens_and_missing_root_consistency_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _setup_multi_target_corpus(tmp_path)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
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


def test_next_labels_zero_tail_opens_and_sanitizer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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

        monkeypatch.setattr(
            builtins,
            "open",
            lambda f, *a, **kw: (opened_paths.append(str(f).replace("\\", "/")), orig_open(f, *a, **kw))[1],
        )
        monkeypatch.setattr(
            Path, "read_bytes", lambda self: (opened_paths.append(self.as_posix()), orig_read_bytes(self))[1]
        )
        monkeypatch.setattr(
            Path,
            "read_text",
            lambda self, *a, **kw: (opened_paths.append(self.as_posix()), orig_read_text(self, *a, **kw))[1],
        )
        monkeypatch.setattr(
            retrieval_hydration,
            "hydrate_passage",
            lambda *a, **kw: (hydrate_calls.append(int(a[0].chunk_id)), orig_hydrate_passage(*a, **kw))[1],
        )

        passages = hydrate_ranked_passages(idx, res.ranked, cfg.corpus_root, conn=ro_conn, top_k=2)
        next_titles = fetch_chunk_titles(ro_conn, idx, [cid for cid, _ in res.next_candidates])
        payload = build_recall_payload(passages, index=idx, search_result=res, next_titles=next_titles)
        rendered = format_recall_text(payload)
        assert format_passages_text(passages, index=idx, search_result=res, next_titles=next_titles) == rendered

        assert len(hydrate_calls) == min(2, len(dedup_ranked_positions(idx, res.ranked)))
        for rel_tail in tail_paths:
            assert not any(rel_tail in p for p in opened_paths)

        assert len(payload["next"]) == 3
        for n_item in payload["next"]:
            lbl = n_item["label"]
            assert len(lbl) <= 64
            assert '"' not in lbl and "\n" not in lbl and "\r" not in lbl
        assert "next: " in rendered and "[chunk_id=" not in rendered.split("next: ", 1)[1]
        if payload.get("links"):
            for lnk in payload["links"]:
                assert lnk.get("src_label") and lnk.get("dst_label")
            assert "links: " in rendered and "[chunk_id=" not in rendered.split("links: ", 1)[1]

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


def test_empty_recall_json_and_cache_caps(tmp_path: Path) -> None:
    empty_res = SearchResult((), -math.inf, 0.0, 0.0, 2.0, 0)
    empty_payload = build_recall_payload((), search_result=empty_res)
    assert empty_payload == {"results": []}
    assert json.loads(dump_recall_json(empty_payload)) == {"results": []}
    assert format_recall_text(empty_payload) == NO_MATCHES_TEXT
    with pytest.raises(ValueError):
        dump_recall_json({"results": [], "log_bf": float("-inf")})
    with pytest.raises(ValueError):
        dump_recall_json({"results": [], "coverage": float("nan")})

    cfg = make_test_config(tmp_path, chunk_size=260, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "seed.md").write_text("# Seed\nOrbital booster calibration item.\n", encoding="utf-8")
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        # Cache bounds: vocab_doc_cache & resolved_path_cache capped at CACHE_MAX_ENTRIES (4,096)
        terms = [f"vocab_term_{i:04d}" for i in range(CACHE_MAX_ENTRIES + 60)]
        fetch_vocab_docs(ro_conn, terms, idx.vocab_doc_cache)
        assert len(idx.vocab_doc_cache) == CACHE_MAX_ENTRIES
        assert "vocab_term_0000" not in idx.vocab_doc_cache
        assert f"vocab_term_{CACHE_MAX_ENTRIES + 59:04d}" in idx.vocab_doc_cache

        for i in range(CACHE_MAX_ENTRIES + 60):
            retrieval_hydration._resolve_cached_path(cfg.corpus_root, f"cache_{i:04d}.md", idx.resolved_path_cache)
        assert len(idx.resolved_path_cache) == CACHE_MAX_ENTRIES
        assert (cfg.corpus_root, "cache_0000.md") not in idx.resolved_path_cache
        assert (cfg.corpus_root, f"cache_{CACHE_MAX_ENTRIES + 59:04d}.md") in idx.resolved_path_cache


def test_resolve_hydrated_line_span_contract() -> None:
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
        "Lead overview paragraph padding so the root chunk closes cleanly well before the alpha section "
        "heading begins.\n\n"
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


def test_opening_header_hydration_doc_titles_and_lf_line_alignment(tmp_path: Path) -> None:
    doc_md = "# Main Doc\n\n## Section One\nFirst body.\n\n## Section Two\nSecond body.\n"
    (tmp_path / "main.md").write_text(doc_md, encoding="utf-8")
    md_pieces = chunk_file_content("main.md", doc_md, chunk_size=400, chunk_overlap=0, min_chunk_size=10)
    assert len(md_pieces) == 1 and md_pieces[0].title == "Main Doc"
    md_cols = ChunkColumns(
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
        fetch_point_vectors(ro_conn, idx, [0, 2, 0, 4, 5], cache)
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
            fetch_point_vectors(ro_bad, idx, [0], {})
        assert exc_len.value.code == "CONSISTENCY_ERROR"

    missing_db = tmp_path / "missing_row.db"
    missing_db.write_bytes(cfg.db_path.read_bytes())
    with contextlib.closing(sqlite3.connect(missing_db)) as rw_conn:
        rw_conn.execute("DELETE FROM chunks WHERE chunk_id = ?", (int(idx.chunk_ids[1]),))
        rw_conn.commit()
    with contextlib.closing(open_readonly_db(missing_db)) as ro_miss:
        with pytest.raises(YawRuntimeError) as exc_miss:
            fetch_point_vectors(ro_miss, idx, [0, 1], {})
        assert exc_miss.value.code == "CONSISTENCY_ERROR"

    nan_db = tmp_path / "nan_row.db"
    nan_db.write_bytes(cfg.db_path.read_bytes())
    bad_f16 = np.full(idx.dim, np.nan, dtype="<f2").tobytes()
    with contextlib.closing(sqlite3.connect(nan_db)) as rw_conn:
        rw_conn.execute("UPDATE chunks SET embedding_f16 = ? WHERE chunk_id = ?", (bad_f16, int(idx.chunk_ids[0])))
        rw_conn.commit()
    with contextlib.closing(open_readonly_db(nan_db)) as ro_nan:
        with pytest.raises(YawRuntimeError) as exc_nan:
            fetch_point_vectors(ro_nan, idx, [0], {})
        assert exc_nan.value.code == "CONSISTENCY_ERROR"


def test_hydration_cropping_fingerprints_and_edge_guards(tmp_path: Path) -> None:
    es, ee = retrieval_pointers.resolve_island_bounds(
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

    assert verify_source_fingerprint(corp, "v.md", 1, 2, digest_v) == (True, digest_v)
    assert verify_source_fingerprint(corp, "v.md", 1, 2, "0" * 64) == (False, digest_v)
    assert verify_source_fingerprint(corp, "v.md", 1, 5, digest_v) == (False, "")
    assert verify_source_fingerprint(corp, "missing.md", 1, 1, digest_v) == (False, "")
    assert verify_source_fingerprint(corp, "wiki:w.md", 1, 1, digest_w, wiki_root=wiki) == (
        True,
        digest_w,
    )
    with pytest.raises(YawRuntimeError) as exc_vf_utf8:
        verify_source_fingerprint(corp, "bad.md", 1, 1, digest_v)
    assert exc_vf_utf8.value.code == "CONSISTENCY_ERROR"
    with pytest.raises(YawRuntimeError) as exc_vf_wiki:
        verify_source_fingerprint(corp, "wiki:w.md", 1, 1, digest_w)
    assert exc_vf_wiki.value.code == "CONSISTENCY_ERROR"
    for bad_sl, bad_el in ((True, 1), (1, True), (0, 1), (3, 1)):
        with pytest.raises(ValueError):
            verify_source_fingerprint(corp, "v.md", bad_sl, bad_el, digest_v)

    idx_empty = empty_retrieval_index()
    with contextlib.closing(sqlite3.connect(":memory:")) as mem:
        with pytest.raises(YawRuntimeError) as exc_mc:
            retrieval_pointers._fetch_meta_by_chunk_ids(cast(Any, None), [1])
        assert exc_mc.value.code == "CONSISTENCY_ERROR"
        assert retrieval_pointers._fetch_meta_by_chunk_ids(mem, []) == {}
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
        assert retrieval_titles._resolve_chunk_doc_h1([], []) == ""
        empty_cols = empty_chunk_columns()
        assert list(retrieval_titles._flush_doc_batch(mem, empty_cols, [], corp, None, set())) == []
        assert (
            list(
                retrieval_titles.hydrate_doc_chunks_iter(
                    mem, empty_cols, np.zeros(1, dtype=np.int32), np.zeros(0, dtype=np.int32), corp
                )
            )
            == []
        )
        mem.execute("CREATE TABLE chunks (chunk_id INTEGER PRIMARY KEY, source_hash TEXT, title TEXT)")
        mem.execute("INSERT INTO chunks VALUES (1, ?, '')", (digest_v,))
        two_doc_cols = ChunkColumns(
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
            retrieval_titles.hydrate_doc_chunks_iter(
                mem,
                two_doc_cols,
                np.array([0, 0, 1], dtype=np.int32),
                np.array([0], dtype=np.int32),
                corp,
            )
        )
        assert len(streamed) == 1 and streamed[0][1] == "v.md"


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
        assert verify_source_fingerprint(cfg.corpus_root, "raw:session.md", 1, 2, expected_sha, raw_root=raw_dir) == (
            True,
            expected_sha,
        )
        with pytest.raises(YawRuntimeError) as exc_vf_raw:
            verify_source_fingerprint(cfg.corpus_root, "raw:session.md", 1, 2, expected_sha)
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
        matched, actual_sha = verify_source_fingerprint(
            cfg.corpus_root, "raw:session.md", 1, 2, expected_sha, raw_root=raw_dir
        )
        assert matched is False and actual_sha != expected_sha


@contextlib.contextmanager
def _loopback_embedding_server() -> Generator[tuple[Any, dict[str, Any]]]:
    stats: dict[str, Any] = {"requests": 0, "sentences": 0, "batches": []}
    lock = threading.Lock()

    class _EmbedHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            inputs = list(req["input"])
            vecs = _EMBED_64(inputs)
            with lock:
                stats["requests"] += 1
                stats["sentences"] += len(inputs)
                stats["batches"].append(len(inputs))
            body = json.dumps(
                {"data": [{"index": i, "embedding": vecs[i].astype(float).tolist()} for i in range(len(inputs))]}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        @override
        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _EmbedHandler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/v1/embeddings"

    def _http_embed(texts: list[str]) -> NDArray[np.float32]:
        payload = json.dumps({"input": list(texts)}).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))["data"]
        rows = [row["embedding"] for row in sorted(data, key=lambda r: int(r["index"]))]
        return np.asarray(rows, dtype=np.float32)

    try:
        yield _http_embed, stats
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)


def _assert_zero_diff_parity(lazy_res: SearchResult, exh_res: SearchResult, *, check_scores: bool = True) -> None:
    assert [cid for cid, _ in lazy_res.ranked] == [cid for cid, _ in exh_res.ranked]
    if check_scores:
        for (_, s_lazy), (_, s_exh) in zip(lazy_res.ranked, exh_res.ranked, strict=True):
            assert math.isclose(s_lazy, s_exh, rel_tol=0.0, abs_tol=1e-6)
    assert [cid for cid, _ in lazy_res.next_candidates] == [cid for cid, _ in exh_res.next_candidates]
    assert lazy_res.links == exh_res.links
    assert lazy_res.uncovered_terms == exh_res.uncovered_terms
    assert lazy_res.absent_terms == exh_res.absent_terms


def test_keff_branch_and_bound_pruning_http_savings_and_zero_diff_parity(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path / "bnb_parity", chunk_size=900, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)

    for i in range(4):
        anchor = " OBV-420" if i == 0 else ""
        (cfg.corpus_root / f"candidate_{i:02d}.md").write_text(
            f"# Orbital Booster Spec {i}\n"
            f"The orbital booster calibration valve{anchor} module {i} holds nominal 42 bar telemetry.\n"
            f"Backup generator {i} completes weekly load bank diagnostics.\n"
            f"Acoustic microphones record launch mount vibration spectra.\n"
            f"Redundant pressure manifold {i} holds inert nitrogen purge.\n",
            encoding="utf-8",
        )
    for i in range(22):
        (cfg.corpus_root / f"other_{i:02d}.md").write_text(
            f"# Ground Station Log {i}\n"
            f"Ground orbital booster calibration valve check {i} cites Orbital Booster Spec 0.\n",
            encoding="utf-8",
        )
    _index_corpus(cfg)

    with (
        contextlib.closing(open_readonly_db(cfg.db_path)) as ro,
        _loopback_embedding_server() as (http_embed, stats),
    ):
        idx_exh = build_retrieval_index(ro)
        idx_lazy = build_retrieval_index(ro)
        assert not idx_exh.sent_vec_cache and not idx_lazy.sent_vec_cache
        q_text = "orbital booster OBV-420 calibration valve"
        q_vec = _EMBED_64([q_text])[0]

        plan = prepare_search_rescore(
            idx_exh, q_vec, query_text=q_text, conn=ro, top_k=1, pool_k=1, corpus_root=cfg.corpus_root
        )
        assert not isinstance(plan, SearchResult)
        assert plan.lex_features
        exh_sentences = len(plan.formatted_sentences)
        assert exh_sentences >= 8
        exh_vecs = http_embed(list(plan.formatted_sentences))
        exh_res = finalize_search_rescore(idx_exh, plan, exh_vecs)
        exh_sent_total = int(stats["sentences"])
        assert int(stats["requests"]) == 1 and exh_sent_total == exh_sentences

        stats["requests"] = 0
        stats["sentences"] = 0
        stats["batches"].clear()
        lazy_res = search_index(
            idx_lazy,
            q_vec,
            query_text=q_text,
            conn=ro,
            top_k=1,
            pool_k=1,
            embed_fn=http_embed,
            corpus_root=cfg.corpus_root,
        )
        _assert_zero_diff_parity(lazy_res, exh_res, check_scores=False)
        saved_msg = (
            f"COLD_HTTP_SAVINGS: lazy={stats['sentences']}/{exh_sent_total} "
            f"reqs={stats['requests']} batches={stats['batches']}"
        )
        assert int(stats["sentences"]) < exh_sent_total, saved_msg
        assert len(lazy_res.ranked) == 1


def test_keff_branch_and_bound_omp_suppressor_no_false_prune(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path / "bnb_suppressor", chunk_size=900, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)

    (cfg.corpus_root / "anchor_a.md").write_text(
        "# Saturn Guidance\n"
        "Saturn guidance computer tracks orbital booster calibration valve telemetry.\n"
        "Stage inertial platform aligns roll gyroscopes before launch.\n"
        "Redundant triple modular telemetry checks voter parity.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "suppressed_b.md").write_text(
        "# Lunar Valve Bridge\n"
        "Lunar descent valve throttles orbital propulsion with helium pressurant.\n"
        "Cryogenic helium manifold sustains tank ullage pressure.\n"
        "Ablative nozzle skirt radiates heat across vacuum descent.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "suppressor_c.md").write_text(
        "# Quantum Cryo Cooler\n"
        "Quantum superfluid cryo cooler holds helium valve near 1.9 Kelvin.\n"
        "Superconducting magnetometer tracks flux stability inside shield.\n"
        "Liquid neon thermal guard intercepts conductive heat leak.\n",
        encoding="utf-8",
    )
    for i in range(6):
        (cfg.corpus_root / f"noise_{i}.md").write_text(
            f"# Calibration Log {i}\n"
            f"Routine calibration entry {i} lists orbital guidance valve check.\n"
            f"Technicians verified connector torque on panel {i}.\n"
            f"Environmental chamber humidity remained within tolerance.\n",
            encoding="utf-8",
        )
    _index_corpus(cfg)

    with (
        contextlib.closing(open_readonly_db(cfg.db_path)) as ro,
        _loopback_embedding_server() as (http_embed, stats),
    ):
        idx_exh = build_retrieval_index(ro)
        idx_lazy = build_retrieval_index(ro)
        assert not idx_exh.sent_vec_cache and not idx_lazy.sent_vec_cache
        q_text = "orbital booster helium quantum valve"
        q_vec = _EMBED_64([q_text])[0]
        plan = prepare_search_rescore(
            idx_exh, q_vec, query_text=q_text, conn=ro, top_k=3, pool_k=6, corpus_root=cfg.corpus_root
        )
        assert not isinstance(plan, SearchResult)
        exh_res = finalize_search_rescore(idx_exh, plan, http_embed(list(plan.formatted_sentences)))
        exh_sent_total = int(stats["sentences"])
        stats["requests"] = 0
        stats["sentences"] = 0
        stats["batches"].clear()
        lazy_res = search_index(
            idx_lazy,
            q_vec,
            query_text=q_text,
            conn=ro,
            top_k=3,
            pool_k=6,
            embed_fn=http_embed,
            corpus_root=cfg.corpus_root,
        )
        _assert_zero_diff_parity(lazy_res, exh_res, check_scores=False)
        assert int(stats["sentences"]) <= exh_sent_total


def test_keff_order_lock_checks_secondary_chunks_of_loser_docs() -> None:
    from yaw.retrieval.rescore import is_cand_order_locked
    from yaw.retrieval.types import SentenceRescorePlan

    idx = replace(
        empty_retrieval_index(),
        path_idx=np.array([0, 1, 2, 2], dtype=np.uint32),
    )
    plan = SentenceRescorePlan(
        cand=(0, 1, 2, 3),
        sub=(0, 1, 2, 3),
        order=(0, 1, 2, 3),
        post=np.array([0.50, 0.21, 0.19, 0.10], dtype=np.float32),
        a0=np.array([0.40, 0.21, 0.19, 0.20], dtype=np.float32),
        all_q_cos=np.array([0.9, 0.8, 0.7, 0.6], dtype=np.float32),
        eligible=np.ones(4, dtype=bool),
        i_chunk=np.zeros(4, dtype=np.float64),
        sent_offsets=(0, 1, 2, 3, 4),
        formatted_sentences=("s0", "s1", "s2", "s3"),
        q_hat=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        m_pool=2,
        top_k=2,
        rerank_k=2,
        n_eff=4,
        t_path=1.0,
        log_bf=0.0,
    )
    # Candidate order distinct-first: [0, 1, 2 | 3] with n_dist=3, k_check=2.
    # Doc 2 primary chunk 2 has ub=0.20 < lb[1]=0.21, while Doc 2 secondary chunk 3 has ub=0.225 > lb[1]=0.21.
    lb = {0: 0.45, 1: 0.21, 2: 0.18, 3: 0.05}
    ub = {0: 0.55, 1: 0.215, 2: 0.20, 3: 0.225}
    assert is_cand_order_locked(idx, plan, [0, 1, 2, 3], 3, lb, ub) is False
    ub_locked = {0: 0.55, 1: 0.215, 2: 0.20, 3: 0.205}
    assert is_cand_order_locked(idx, plan, [0, 1, 2, 3], 3, lb, ub_locked) is True


def test_keff_coupled_box_no_underflow_at_high_d_eff() -> None:
    from yaw.retrieval.rescore import _build_keff_coupled_box, _min_post_diff
    from yaw.retrieval.types import SentenceRescorePlan

    plan = SentenceRescorePlan(
        cand=(0, 1, 2),
        sub=(0, 1, 2),
        order=(0, 1, 2),
        post=np.array([0.85, 0.1499999, 1e-7], dtype=np.float32),
        a0=np.array([0.50, 0.4999999, 1e-10], dtype=np.float32),
        all_q_cos=np.array([0.9, 0.5, 0.1], dtype=np.float32),
        eligible=np.ones(3, dtype=bool),
        i_chunk=np.zeros(3, dtype=np.float64),
        sent_offsets=(0, 1, 2, 3),
        formatted_sentences=("s0", "s1", "s2"),
        q_hat=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        m_pool=2,
        top_k=1,
        rerank_k=1,
        n_eff=3,
        t_path=1.0,
        log_bf=0.0,
    )
    # Candidate 2 has unembedded delta_hi=1200 nats, which shifts exp(l_lo - l_hi.max()) to 0.0 under decoupled
    # bounds, yet d_all[0]=0.60 > 0.50 keeps candidate 0 strictly locked above candidates 1 and 2 in coupled space.
    d_lo = np.array([100.0, 0.0, 0.0], dtype=np.float64)
    d_hi = np.array([100.0, 5.0, 1200.0], dtype=np.float64)
    box = _build_keff_coupled_box(plan, d_lo, d_hi)
    assert _min_post_diff(box, 0, 1) > 1e-6
    assert _min_post_diff(box, 0, 2) > 1e-6


def test_hydrate_passage_preserves_matched_chunk_when_island_exceeds_max_chars(tmp_path: Path) -> None:
    cfg = make_test_config(tmp_path, chunk_size=180, chunk_overlap=0, min_chunk_size=10)
    assert cfg.corpus_root is not None and cfg.db_path is not None
    cfg.corpus_root.mkdir(parents=True)
    doc = cfg.corpus_root / "guide.md"
    doc.write_text(
        "## Large Roadmap Section\n\n"
        + "\n\n".join(
            (
                f"Paragraph {i}: Avenue G FTS5 token binding ratio details."
                if i == 6
                else f"Paragraph {i}: Background preamble block {i} with distinct filler prose."
            )
            for i in range(1, 10)
        )
        + "\n",
        encoding="utf-8",
    )
    _index_corpus(cfg)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro_conn:
        idx = build_retrieval_index(ro_conn)
        ptrs = fetch_chunk_pointers(ro_conn, idx, list(range(idx.size)))
        doc_lines = doc.read_text(encoding="utf-8").splitlines()
        mid_ptr = next(
            p
            for p in ptrs.values()
            if "Avenue G FTS5 token binding" in "\n".join(doc_lines[p.start_line - 1 : p.end_line])
        )
        assert (mid_ptr.ast_island_start, mid_ptr.ast_island_end) != (mid_ptr.start_line, mid_ptr.end_line)

        bounded = hydrate_passage(mid_ptr, cfg.corpus_root, include_island=True, max_chars=260)
        assert not bounded.stale_on_disk
        assert len(bounded.text) <= 260
        assert "Avenue G FTS5 token binding" in bounded.text
        assert bounded.resolved_start_line == mid_ptr.start_line
        assert bounded.resolved_end_line == mid_ptr.end_line


def test_is_source_drift_error_matches_only_strict_disk_drift_errors(tmp_path: Path) -> None:
    src = tmp_path / "note.md"
    src.write_text("# Note\nOriginal line.\n", encoding="utf-8")
    ptr = ChunkPointer(
        chunk_id=1,
        rel_path="note.md",
        start_line=1,
        end_line=2,
        char_start=0,
        char_end=21,
        ast_island_start=1,
        ast_island_end=2,
        source_hash=fingerprint_str("# Note\nOriginal line.").hex(),
    )
    src.write_text("# Note\nDrifted line on disk.\n", encoding="utf-8")
    with pytest.raises(YawRuntimeError) as exc_drift:
        hydrate_passage(ptr, tmp_path, strict=True)
    assert is_source_drift_error(exc_drift.value) is True

    src.unlink()
    with pytest.raises(YawRuntimeError) as exc_missing:
        hydrate_passage(ptr, tmp_path, strict=True)
    assert is_source_drift_error(exc_missing.value) is True

    assert is_source_drift_error(YawRuntimeError("CONSISTENCY_ERROR", "Stale line range [1, 9] in x.md")) is True
    assert is_source_drift_error(YawRuntimeError("CONSISTENCY_ERROR", "Corrupt graph_blob")) is False
    bad_utf8 = YawRuntimeError("CONSISTENCY_ERROR", "Invalid UTF-8 or unreadable source file x")
    wrong_code = YawRuntimeError("NOT_READY", "Source fingerprint drift detected on disk for x")
    assert is_source_drift_error(bad_utf8) is False
    assert is_source_drift_error(wrong_code) is False
    assert is_source_drift_error(RuntimeError("Source fingerprint drift detected on disk for x")) is False


def test_recall_slip_rank_links_and_next_dedup() -> None:
    from yaw.qa import PASSAGE_HEAD_RE

    hp1 = HydratedPassage(
        pointer=ChunkPointer(chunk_id=101, rel_path="a.md", source_hash="h1", start_line=1, end_line=4, title="Alpha"),
        text="Alpha body.",
        score=0.95,
    )
    hp2 = HydratedPassage(
        pointer=ChunkPointer(chunk_id=202, rel_path="b.md", source_hash="h2", start_line=2, end_line=6, title="Beta"),
        text="Beta body.",
        score=0.80,
    )
    next_titles = {101: "Alpha Node", 202: "Beta Node", 303: "Gamma Node"}

    # Mixed next_candidates (one shown, one unfetched) and links (both shown, one shown, neither shown)
    sr_mixed = SearchResult(
        ranked=((101, 0.95), (202, 0.80)),
        log_bf=2.0,
        max_chunk_score=0.95,
        top1_cosine=0.85,
        d_eff=4.0,
        n_candidates=3,
        coverage=1.0,
        next_candidates=((101, 0.70), (303, 0.60), (202, 0.50)),
        links=(
            ("cite", 101, 202, ""),
            ("pmi", 202, 101, "thrust"),
            ("cite", 101, 303, ""),
            ("pmi", 303, 404, "nozzle"),
        ),
    )
    payload_mixed = build_recall_payload((hp1, hp2), search_result=sr_mixed, next_titles=next_titles)
    assert [n["chunk_id"] for n in payload_mixed["next"]] == [303]
    assert [(lnk["kind"], lnk["src"], lnk["dst"]) for lnk in payload_mixed["links"]] == [
        ("cite", 101, 202),
        ("pmi", 202, 101),
        ("cite", 101, 303),
        ("pmi", 303, 404),
    ]
    assert all(isinstance(lnk["src"], int) and isinstance(lnk["dst"], int) for lnk in payload_mixed["links"])

    rendered_from_payload = format_recall_text(payload_mixed)
    rendered_direct = format_passages_text((hp1, hp2), search_result=sr_mixed, next_titles=next_titles)
    assert rendered_direct == rendered_from_payload
    assert [(int(cid), float(sc)) for cid, sc in PASSAGE_HEAD_RE.findall(rendered_direct)] == [
        (101, 0.95),
        (202, 0.8),
    ]
    assert 'next: 303 "Gamma Node" (0.600)\n' in rendered_direct
    assert '101 "Alpha Node" (0.700)' not in rendered_direct
    assert '202 "Beta Node" (0.500)' not in rendered_direct
    assert (
        'links: #1 "Alpha Node" -> #2 "Beta Node", '
        '#2 "Beta Node" ~pmi("thrust")~ #1 "Alpha Node", '
        '#1 "Alpha Node" -> 303 "Gamma Node", '
        '303 "Gamma Node" ~pmi("nozzle")~ 404'
    ) in rendered_direct

    # When all next_candidates are already shown, omit "next" / "next:" cleanly
    sr_all_shown_next = SearchResult(
        ranked=((101, 0.95), (202, 0.80)),
        log_bf=2.0,
        max_chunk_score=0.95,
        top1_cosine=0.85,
        d_eff=4.0,
        n_candidates=2,
        coverage=1.0,
        next_candidates=((101, 0.70), (202, 0.50)),
        links=(("cite", 101, 202, ""),),
    )
    payload_no_next = build_recall_payload((hp1, hp2), search_result=sr_all_shown_next, next_titles=next_titles)
    assert "next" not in payload_no_next
    txt_no_next = format_recall_text(payload_no_next)
    assert format_passages_text((hp1, hp2), search_result=sr_all_shown_next, next_titles=next_titles) == txt_no_next
    assert "\nnext:" not in txt_no_next
    assert 'links: #1 "Alpha Node" -> #2 "Beta Node"' in txt_no_next

    # Direct format_recall_text on hand-built payload also deduplicates next against results
    manual_txt = format_recall_text(
        {
            "results": payload_no_next["results"],
            "next": [{"chunk_id": 101, "score": 0.9, "label": "Alpha Node"}],
            "links": [{"kind": "pmi", "src": 101, "dst": 202, "term": "alloy"}],
        }
    )
    assert "\nnext:" not in manual_txt
    assert 'links: #1 ~pmi("alloy")~ #2' in manual_txt

    # Duplicate chunk_id in passages pins first rank (#1) and preserves parity
    hp1_dup = HydratedPassage(
        pointer=ChunkPointer(chunk_id=101, rel_path="a.md", source_hash="h1", start_line=1, end_line=4, title="Alpha"),
        text="Alpha duplicate.",
        score=0.90,
    )
    sr_dup = SearchResult(
        ranked=((101, 0.95), (101, 0.90), (202, 0.80)),
        log_bf=2.0,
        max_chunk_score=0.95,
        top1_cosine=0.85,
        d_eff=4.0,
        n_candidates=3,
        coverage=1.0,
        next_candidates=((101, 0.70), (303, 0.60)),
        links=(("cite", 101, 202, ""),),
    )
    dup_payload = build_recall_payload((hp1, hp1_dup, hp2), search_result=sr_dup, next_titles=next_titles)
    dup_txt = format_recall_text(dup_payload)
    assert format_passages_text((hp1, hp1_dup, hp2), search_result=sr_dup, next_titles=next_titles) == dup_txt
    assert 'links: #1 "Alpha Node" -> #3 "Beta Node"' in dup_txt
    assert 'next: 303 "Gamma Node" (0.600)' in dup_txt

    # Hand-built payload with arbitrary "rank" values still uses 1-based position (#1, #2) and handles label=None
    ranked_override_payload = {
        "results": [
            {**payload_no_next["results"][0], "rank": 3},
            {**payload_no_next["results"][1], "rank": 7},
        ],
        "next": [{"chunk_id": 999, "score": 0.4, "label": None}],
        "links": [{"kind": "cite", "src": 101, "dst": 202}],
    }
    override_txt = format_recall_text(ranked_override_payload)
    assert "links: #1 -> #2" in override_txt
    assert 'next: 999 "" (0.400)' in override_txt
    assert '"None"' not in override_txt

    # PMI link whose term sanitizes to empty string omits "links" in payload and "links:" in text
    sr_empty_pmi = SearchResult(
        ranked=((101, 0.95), (202, 0.80)),
        log_bf=2.0,
        max_chunk_score=0.95,
        top1_cosine=0.85,
        d_eff=4.0,
        n_candidates=2,
        coverage=1.0,
        links=(("pmi", 101, 202, '""'),),
    )
    empty_pmi_payload = build_recall_payload((hp1, hp2), search_result=sr_empty_pmi, next_titles=next_titles)
    assert "links" not in empty_pmi_payload
    empty_pmi_txt = format_recall_text(empty_pmi_payload)
    assert format_passages_text((hp1, hp2), search_result=sr_empty_pmi, next_titles=next_titles) == empty_pmi_txt
    assert "\nlinks:" not in empty_pmi_txt
