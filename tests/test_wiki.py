"""Unmocked real-substrate tests for L2 yaw/wiki cards, dual-root CocoIndex indexing, linting, and scouting."""

from __future__ import annotations

import contextlib
import json
import math
import os
from collections.abc import Generator
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import dspy
import numpy as np
import pytest
import yaml
from cocoindex.connectorkits.fingerprint import fingerprint_str
from numpy.typing import NDArray

import yaw.wiki as yaw_wiki
from tests.wire_replay import make_test_config, start_wire_replay_server, tool_reply, topic_embed
from yaw.core import (
    ChunkPointer,
    HydratedPassage,
    YawRuntimeError,
    format_query_for_embedding,
)
from yaw.pipeline import build_wiki_path_matcher, close_pipeline, start_pipeline, update_pipeline_once
from yaw.retrieval import (
    SearchResult,
    build_retrieval_index,
    expand_citation_neighbors,
    hydrate_ranked_passages,
    open_readonly_db,
    search_index,
    verify_source_fingerprint,
)
from yaw.wiki import (
    WikiCard,
    WikiCardRelation,
    WikiCardSource,
    build_scout_predictor,
    create_lm,
    evaluate_scout_prediction,
    find_stale_card_sources,
    format_scout_passages,
    is_fresh_passage,
    is_ignored_wiki_rel,
    lint_wiki,
    list_wiki_cards,
    load_compiled_scout,
    parse_wiki_card,
    passes_scout_novelty_gate,
    read_wiki_card,
    render_wiki_card,
    should_queue_scout,
    synthesize_scout_card,
    validate_wiki_card,
    validate_wiki_slug,
    verify_wiki_passages_freshness,
    write_raw_note,
    write_wiki_card,
)


def _topic_embed(texts: list[str]) -> NDArray[np.float32]:
    return topic_embed(texts, dim=32)


@contextlib.contextmanager
def _wire_server(**kwargs: Any) -> Generator[tuple[ThreadingHTTPServer, dict[str, Any]]]:
    srv, state = start_wire_replay_server(**kwargs)
    try:
        yield srv, state
    finally:
        srv.shutdown()
        srv.server_close()


def test_wiki_card_render_parse_fenced_immunity_and_slug_validation(tmp_path: Path) -> None:
    wiki_dir = tmp_path / "wiki"
    src_hash = fingerprint_str("Cobalt rovers use solid-state cells.").hex()
    src = WikiCardSource(rel_path="guide.md", start_line=2, end_line=2, source_hash=src_hash)

    card_path, wrote = write_wiki_card(
        wiki_dir,
        "topic/rover-notes.md",
        "Rover Synthesis",
        "```bash\n# Fake Fenced Heading\necho ok\n```\n\nCobalt rovers use solid-state cells.\n",
        sources=[src],
        kind="synthesis",
    )
    assert wrote is True
    assert card_path == (wiki_dir / "topic" / "rover-notes.md").resolve()

    raw_text = read_wiki_card(wiki_dir, "topic/rover-notes")
    assert "\ntitle:" not in raw_text
    assert raw_text.startswith("---\n")
    end_idx = raw_text.index("\n---\n", 4)
    meta = yaml.safe_load(raw_text[4:end_idx])
    assert "title" not in meta
    assert meta["kind"] == "synthesis"
    assert meta["stale"] is False
    assert meta["sources"][0]["source_hash"] == src_hash

    parsed = parse_wiki_card(card_path, wiki_dir)
    assert parsed.slug == "topic/rover-notes"
    assert parsed.rel_path == "topic/rover-notes.md"
    assert parsed.title == "Rover Synthesis"
    assert parsed.kind == "synthesis"
    assert parsed.stale is False
    assert parsed.sources == (src,)
    assert "# Fake Fenced Heading" in parsed.body

    # Idempotent write preserves updated_at and reports wrote=False.
    _, wrote_again = write_wiki_card(
        wiki_dir,
        "topic/rover-notes",
        "# Rover Synthesis",
        "# Rover Synthesis\n\n```bash\n# Fake Fenced Heading\necho ok\n```\n\nCobalt rovers use solid-state cells.",
        sources=[src],
        kind="synthesis",
    )
    assert wrote_again is False
    assert parse_wiki_card(card_path, wiki_dir).updated_at == parsed.updated_at

    # Fenced heading before real H1 is ignored by parser.
    fenced_first = wiki_dir / "fenced.md"
    fenced_first.write_text(
        "---\nkind: note\nstale: false\nsources: []\n---\n\n"
        "```md\n# Comment Inside Fence\n```\n\n# Real Heading\n\nBody.\n",
        encoding="utf-8",
    )
    parsed_fenced = parse_wiki_card(fenced_first, wiki_dir)
    assert parsed_fenced.title == "Real Heading"
    assert "Body." in parsed_fenced.body
    assert "# Comment Inside Fence" in parsed_fenced.body

    listed = list_wiki_cards(wiki_dir)
    assert [item["slug"] for item in listed] == ["fenced", "topic/rover-notes"]

    for bad_slug in (
        "",
        "   ",
        "../escape",
        "sub/../escape",
        "/leading-slash",
        "C:drive-letter",
        ".hidden",
        "dir/.hidden",
        "draft.tmp",
        "draft.tmp.md",
        "bad\nline",
    ):
        with pytest.raises(ValueError):
            validate_wiki_slug(bad_slug)

    rendered = render_wiki_card("Clean Title", "Body paragraph.", updated_at="2026-11-25T00:00:00Z")
    assert "# Clean Title\n\nBody paragraph.\n" in rendered
    with pytest.raises(YawRuntimeError) as exc_info:
        read_wiki_card(wiki_dir, "does-not-exist")
    assert exc_info.value.code == "INVALID_INPUT"


def test_dual_root_indexing_colliding_names_and_corpus_memo_isolation(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    wiki_dir = tmp_path / "wiki"
    corpus_dir.mkdir(parents=True)
    wiki_dir.mkdir(parents=True)

    (corpus_dir / "notes.md").write_text(
        "# Corpus Notes\nCobalt lunar rover battery telemetry remains nominal on Mare Tranquillitatis.\n",
        encoding="utf-8",
    )
    (corpus_dir / "arctic.md").write_text(
        "# Arctic Station\nQuartz turbine telemetry verifies subzero generator stability.\n",
        encoding="utf-8",
    )

    embed_calls: list[str] = []

    def tracked_embed(texts: list[str]) -> NDArray[np.float32]:
        embed_calls.extend(texts)
        return _topic_embed(texts)

    cfg = make_test_config(tmp_path, wiki_root=wiki_dir, chunk_size=400, chunk_overlap=40, min_chunk_size=20)
    session = start_pipeline(cfg, embed_fn=tracked_embed, live=False)
    try:
        update_pipeline_once(session)
        initial_calls = len(embed_calls)
        assert initial_calls == 2
        embed_calls.clear()

        # Add colliding wiki_root/notes.md after initial corpus index.
        write_wiki_card(
            wiki_dir,
            "notes",
            "Wiki Notes",
            "Obsidian synthesis notes link Corpus Notes and Arctic Station telemetry bridges.",
        )
        update_pipeline_once(session)

        # Unchanged corpus_root files must NOT re-embed when a wiki_root card is added.
        assert len(embed_calls) == 1
        assert "Obsidian synthesis" in embed_calls[0]
        embed_calls.clear()

        # Editing the wiki card embeds ONLY the edited wiki card, zero corpus re-embeds.
        write_wiki_card(
            wiki_dir,
            "notes",
            "Wiki Notes",
            "Obsidian synthesis notes link Corpus Notes and Arctic Station with updated bridge evidence.",
        )
        update_pipeline_once(session)
        assert len(embed_calls) == 1
        assert "updated bridge evidence" in embed_calls[0]
    finally:
        close_pipeline(session)

    assert cfg.db_path is not None
    with contextlib.closing(open_readonly_db(cfg.db_path)) as conn:
        rows = conn.execute("SELECT chunk_id, rel_path, title FROM chunks ORDER BY rel_path").fetchall()
        assert len(rows) == 3
        rel_paths = [str(r[1]) for r in rows]
        chunk_ids = [int(r[0]) for r in rows]
        assert rel_paths == ["arctic.md", "notes.md", "wiki:notes.md"]
        assert len(set(chunk_ids)) == 3

        idx = build_retrieval_index(
            conn,
            expected_embedding_model=cfg.embedding_model,
            expected_task_mode=cfg.embedding_task_mode,
        )
        assert idx.doc_titles.get("notes.md") == "Corpus Notes"
        assert idx.doc_titles.get("wiki:notes.md") == "Wiki Notes"

        q_emb = _topic_embed([format_query_for_embedding("obsidian synthesis notes bridge", cfg.embedding_task_mode)])[
            0
        ]
        res = search_index(idx, q_emb, query_text="obsidian synthesis notes bridge", conn=conn, top_k=5)
        passages = hydrate_ranked_passages(idx, res.ranked, corpus_dir, conn=conn, wiki_root=wiki_dir, top_k=5)
        by_rel = {hp.pointer.rel_posix_path: hp for hp in passages}
        assert "notes.md" in by_rel
        assert "wiki:notes.md" in by_rel
        assert by_rel["notes.md"].pointer.provenance == "corpus"
        assert by_rel["wiki:notes.md"].pointer.provenance == "wiki"
        assert "Cobalt lunar rover" in by_rel["notes.md"].text
        assert "Obsidian synthesis notes" in by_rel["wiki:notes.md"].text
        assert not by_rel["notes.md"].stale_on_disk
        assert not by_rel["wiki:notes.md"].stale_on_disk

        wiki_cid = by_rel["wiki:notes.md"].pointer.chunk_id
        neighbors = expand_citation_neighbors(
            idx,
            wiki_cid,
            corpus_root=corpus_dir,
            wiki_root=wiki_dir,
            conn=conn,
            top_k=5,
        )
        assert neighbors


def test_lint_wiki_detects_preserved_mtime_drift_post_reindex_drift_and_collisions(tmp_path: Path) -> None:
    # Unconfigured wiki_root -> ok=True, 0 cards.
    cfg_no_wiki = make_test_config(tmp_path, chunk_size=400, chunk_overlap=40, min_chunk_size=20)
    empty_report = lint_wiki(cfg_no_wiki)
    assert empty_report.ok is True
    assert empty_report.cards_checked == 0

    corpus_dir = tmp_path / "corpus"
    wiki_dir = tmp_path / "wiki"
    corpus_dir.mkdir(parents=True)
    wiki_dir.mkdir(parents=True)

    # Empty wiki_root -> ok=True, 0 cards.
    cfg = make_test_config(tmp_path, wiki_root=wiki_dir, chunk_size=400, chunk_overlap=40, min_chunk_size=20)
    assert lint_wiki(cfg).ok is True
    assert lint_wiki(cfg).cards_checked == 0

    guide_file = corpus_dir / "guide.md"
    line_1 = "# Reactor Guide"
    line_2 = "Core temperature limit is 420 Kelvin during steady cruise."
    guide_file.write_text(f"{line_1}\n{line_2}\n", encoding="utf-8")

    # Ignored temporary/hidden files under wiki_root.
    (wiki_dir / ".hidden.md").write_text("# Hidden\nIgnored.\n", encoding="utf-8")
    (wiki_dir / "scratch.tmp").write_text("Ignored.\n", encoding="utf-8")

    orig_hash = fingerprint_str(line_2).hex()
    ok_fp, actual_fp = verify_source_fingerprint(corpus_dir, "guide.md", 2, 2, orig_hash)
    assert ok_fp is True
    assert actual_fp == orig_hash

    card_path, _ = write_wiki_card(
        wiki_dir,
        "reactor-note",
        "Reactor Note",
        "Steady cruise temperature limit is 420 Kelvin.",
        sources=[WikiCardSource(rel_path="guide.md", start_line=2, end_line=2, source_hash=orig_hash)],
    )
    clean_report = lint_wiki(cfg)
    assert clean_report.ok is True
    assert clean_report.cards_checked == 1
    assert clean_report.stale_cards == ()
    assert clean_report.issues == ()

    # Pre-reindex same-size + preserved-mtime edit on disk.
    orig_stat = guide_file.stat()
    modified_line_2 = "Core temperature limit is 590 Kelvin during steady cruise."
    assert len(modified_line_2.encode("utf-8")) == len(line_2.encode("utf-8"))
    guide_file.write_text(f"{line_1}\n{modified_line_2}\n", encoding="utf-8")
    os.utime(guide_file, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))

    pre_reindex_report = lint_wiki(cfg)
    assert pre_reindex_report.ok is False
    assert pre_reindex_report.stale_cards == ("reactor-note.md",)
    assert any(issue.code == "STALE_SOURCE" and issue.severity == "error" for issue in pre_reindex_report.issues)

    # Post-reindex drift: chunks.source_hash updates to disk, but wiki card still cites orig_hash.
    session = start_pipeline(cfg, embed_fn=_topic_embed, live=False)
    try:
        update_pipeline_once(session)
    finally:
        close_pipeline(session)

    post_reindex_report = lint_wiki(cfg)
    assert post_reindex_report.ok is False
    assert post_reindex_report.stale_cards == ("reactor-note.md",)
    assert any(issue.code == "STALE_SOURCE" for issue in post_reindex_report.issues)

    # Mark stale: true and verify repeated lint_wiki never clears stale or rewrites source_hash.
    write_wiki_card(
        wiki_dir,
        "reactor-note",
        "Reactor Note",
        "Steady cruise temperature limit is 420 Kelvin.",
        sources=[WikiCardSource(rel_path="guide.md", start_line=2, end_line=2, source_hash=orig_hash)],
        stale=True,
    )
    before_bytes = card_path.read_bytes()
    stale_report = lint_wiki(cfg)
    assert stale_report.ok is False
    assert any(issue.code == "CARD_MARKED_STALE" for issue in stale_report.issues)
    assert card_path.read_bytes() == before_bytes
    assert lint_wiki(cfg).to_dict()["ok"] is False

    # Colliding relative path emits REL_PATH_COLLISION warning while keeping ok=True for fresh cards.
    (corpus_dir / "notes.md").write_text("# Corpus Notes\nAlpha.\n", encoding="utf-8")
    notes_hash = fingerprint_str("Alpha.").hex()
    write_wiki_card(
        wiki_dir,
        "notes",
        "Wiki Notes",
        "Synthesized notes.",
        sources=[WikiCardSource(rel_path="notes.md", start_line=2, end_line=2, source_hash=notes_hash)],
    )
    # Remove the intentionally stale reactor-note to isolate collision warning ok=True check.
    card_path.unlink()
    collision_report = lint_wiki(cfg)
    assert collision_report.ok is True
    assert collision_report.cards_checked == 1
    assert any(
        issue.code == "REL_PATH_COLLISION" and issue.severity == "warning" and issue.card_rel_path == "notes.md"
        for issue in collision_report.issues
    )


def test_scout_gating_and_loopback_dspy_synthesis(tmp_path: Path) -> None:
    ptr = ChunkPointer(
        chunk_id=101,
        rel_path="alpha.md",
        source_hash=fingerprint_str("Cobalt rover battery.").hex(),
        start_line=1,
        end_line=2,
        title="Alpha",
    )
    hp = HydratedPassage(pointer=ptr, text="Cobalt rover battery.", score=1.2)

    assert should_queue_scout(None, [hp]) is False
    assert should_queue_scout(SearchResult(((101, 1.2),), -1.0, 1.2, 0.5, 8.0, 1), ()) is False
    assert should_queue_scout(SearchResult(((101, 1.2),), -math.inf, 1.2, 0.5, 8.0, 1), [hp]) is True
    assert should_queue_scout(SearchResult(((101, 1.2),), 0.0, 1.2, 0.5, 8.0, 1), [hp]) is True
    assert should_queue_scout(SearchResult(((101, 1.2),), 0.3, 1.2, 0.7, 8.0, 1, coverage=0.9), [hp]) is True
    assert (
        should_queue_scout(
            SearchResult(((101, 1.2),), 2.5, 1.2, 0.7, 8.0, 2, coverage=0.3, next_candidates=((102, 0.9),)),
            [hp],
        )
        is True
    )
    # Non-competitive tail (next_candidates << top_mean) with strong log_bf & cosine must NOT trigger scout
    assert (
        should_queue_scout(
            SearchResult(((101, 1.2),), 2.5, 1.2, 0.7, 8.0, 2, coverage=0.3, next_candidates=((102, 0.05),)),
            [hp],
        )
        is False
    )
    assert (
        should_queue_scout(
            SearchResult(((101, 1.2),), 2.5, 1.2, 0.7, 8.0, 2, coverage=0.8, next_candidates=((102, 0.9),)),
            [hp],
        )
        is False
    )
    # Fresh wiki: card already in passages suppresses redundant scout even when coverage < 0.5
    fresh_wiki_hp = HydratedPassage(
        pointer=ChunkPointer(201, "wiki:rover-bridge.md", "wh1", 1, 4, title="Rover Bridge"),
        text="Fresh wiki bridge.",
        score=1.2,
    )
    assert (
        should_queue_scout(
            SearchResult(((201, 1.2),), 0.1, 1.2, 0.2, 8.0, 2, coverage=0.2, next_candidates=((102, 0.9),)),
            [fresh_wiki_hp, hp],
        )
        is False
    )

    card_replies = iter(
        [
            {
                "slug": "cobalt-rover-note",
                "pref_label": "Cobalt Rover Note",
                "alt_labels": "solid-state rover cell, lunar cobalt power",
                "related_titles": "Alpha",
                "kind": "concept",
                "body": "Cobalt powers the rover [chunk_id=101].",
            },
            {
                "slug": "ignored-slug",
                "pref_label": "Ignored",
                "alt_labels": "none",
                "related_titles": "none",
                "kind": "concept",
                "body": "ABSTAIN",
            },
            {
                "slug": "bad-title-slug",
                "pref_label": "###",
                "alt_labels": "none",
                "related_titles": "none",
                "kind": "concept",
                "body": "Valid body [chunk_id=101].",
            },
            {
                "slug": "../escape",
                "pref_label": "Escaped Slug",
                "alt_labels": "none",
                "related_titles": "none",
                "kind": "concept",
                "body": "Valid body [chunk_id=101].",
            },
            {
                "slug": "blank-kind-slug",
                "pref_label": "Blank Kind",
                "alt_labels": "rover alias",
                "related_titles": "Hallucinated Doc Title",
                "kind": "   ",
                "body": "Grounded summary [chunk_id=101].",
            },
            {
                "slug": "uncited-omit-slug",
                "pref_label": "Uncited Omission",
                "alt_labels": "rover alias",
                "related_titles": "Alpha",
                "kind": "concept",
                "body": "Summary omitting inline chunk citation.",
            },
        ]
    )

    def _chat_responder(_turn: int, _req_payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        fields = next(card_replies)
        return 200, tool_reply("Submit scout card", [{"name": "submit", "args": fields}])

    with _wire_server(chat_responder=_chat_responder) as (_srv, state):
        cfg = make_test_config(tmp_path, base_url=state["base_url"], qa_model="openai/mock-scout")
        lm: dspy.LM = create_lm(cfg)
        card_out = synthesize_scout_card(
            "What powers the rover?",
            [hp],
            lm,
            existing_slugs=("old-note",),
            source_titles={101: "Alpha"},
        )
        assert card_out is not None
        slug_out, title_out, body_out, kind_out, cids_out = card_out
        assert (slug_out, title_out, kind_out, cids_out) == (
            "cobalt-rover-note",
            "Cobalt Rover Note",
            "concept",
            (101,),
        )
        assert "Cobalt powers the rover [chunk_id=101]." in body_out
        assert "**Aliases (`skos:altLabel`):** solid-state rover cell, lunar cobalt power" in body_out
        assert "**Related (`skos:related`):** Alpha" in body_out
        assert synthesize_scout_card("Unknown topic?", [hp], lm, source_titles={101: "Alpha"}) is None
        assert synthesize_scout_card("Blank title?", [hp], lm, source_titles={101: "Alpha"}) is None
        assert synthesize_scout_card("Escaping slug?", [hp], lm, source_titles={101: "Alpha"}) is None
        auto_attached = synthesize_scout_card("Blank kind?", [hp], lm, source_titles={101: "Alpha"})
        assert auto_attached is not None
        assert auto_attached[0] == "blank-kind-slug"
        assert auto_attached[1] == "Blank Kind"
        assert auto_attached[3] == "concept"
        assert auto_attached[4] == (101,)
        assert "Grounded summary [chunk_id=101]." in auto_attached[2]
        assert "**Aliases (`skos:altLabel`):** rover alias" in auto_attached[2]
        assert "**Related (`skos:related`):** Alpha" in auto_attached[2]
        assert "Hallucinated Doc Title" not in auto_attached[2]
        # Omitted [chunk_id] is rejected (never fabricated)
        assert synthesize_scout_card("Uncited?", [hp], lm, source_titles={101: "Alpha"}) is None

    # build_scout_predictor constructs bare dspy.ReAct, validates schema, and clears LM via .set_lm(None)
    fresh_pred = build_scout_predictor(artifact_path=tmp_path / "missing_scout.json")
    assert isinstance(fresh_pred, dspy.ReAct)
    assert list(fresh_pred.tools.keys()) == ["submit"]
    fresh_pred.set_lm(dspy.LM("openai/obsolete-scout", api_base="http://127.0.0.1:1/v1"))
    saved_scout = tmp_path / "compiled_scout.json"
    fresh_pred.save(str(saved_scout))
    loaded_pred = build_scout_predictor(artifact_path=saved_scout)
    assert loaded_pred.get_lm() is None

    bad_json = tmp_path / "bad_scout.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(YawRuntimeError) as exc_bad_json:
        build_scout_predictor(artifact_path=bad_json)
    assert exc_bad_json.value.code == "INVALID_INPUT"

    bad_schema = tmp_path / "bad_scout_schema.json"
    bad_schema.write_text(json.dumps({"signature": {}}), encoding="utf-8")
    with pytest.raises(YawRuntimeError) as exc_bad_schema:
        build_scout_predictor(artifact_path=bad_schema)
    assert exc_bad_schema.value.code == "INVALID_INPUT"


def test_scout_rejects_all_stale_and_filters_mixed_passages(tmp_path: Path) -> None:
    stale_ptr = ChunkPointer(101, "stale.md", "h1", 1, 2, title="Stale")
    empty_ptr = ChunkPointer(102, "empty.md", "h2", 1, 2, title="Empty")
    fresh_ptr = ChunkPointer(103, "fresh.md", "h3", 1, 2, title="Fresh")
    stale_hp = HydratedPassage(pointer=stale_ptr, text="STALE_MARKER_TEXT", score=1.2, stale_on_disk=True)
    empty_hp = HydratedPassage(pointer=empty_ptr, text="   \n", score=1.1, stale_on_disk=False)
    fresh_hp = HydratedPassage(pointer=fresh_ptr, text="FRESH_ROVER_EVIDENCE", score=1.0, stale_on_disk=False)

    assert [is_fresh_passage(hp) for hp in (stale_hp, empty_hp, fresh_hp)] == [False, False, True]
    weak_sr = SearchResult(((101, 1.2),), -1.0, 1.2, 0.4, 8.0, 1, coverage=0.2, next_candidates=((102, 0.8),))
    assert should_queue_scout(weak_sr, [stale_hp, empty_hp]) is False
    assert should_queue_scout(weak_sr, [stale_hp, fresh_hp]) is True

    def _mixed_responder(_turn: int, _req_payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        fields = {
            "slug": "fresh-only-card",
            "pref_label": "Fresh Only Card",
            "alt_labels": "fresh rover, solid state",
            "related_titles": "Fresh",
            "kind": "concept",
            "body": "Fresh rover synthesis [chunk_id=103].",
        }
        return 200, tool_reply("Submit fresh card", [{"name": "submit", "args": fields}])

    with _wire_server(chat_responder=_mixed_responder) as (_srv, state):
        cfg = make_test_config(tmp_path, base_url=state["base_url"], qa_model="openai/m")
        lm: dspy.LM = create_lm(cfg)
        assert synthesize_scout_card("Rover?", [stale_hp, empty_hp], lm) is None
        assert state["chat_requests"] == []
        res = synthesize_scout_card("Rover?", [stale_hp, empty_hp, fresh_hp], lm, source_titles={103: "Fresh"})
        assert res is not None
        assert res[0] == "fresh-only-card"
        assert res[1] == "Fresh Only Card"
        assert res[3] == "concept"
        assert res[4] == (103,)
        assert "Fresh rover synthesis [chunk_id=103]." in res[2]
        assert "**Aliases (`skos:altLabel`):** fresh rover, solid state" in res[2]
        assert "**Related (`skos:related`):** Fresh" in res[2]
        assert len(state["chat_requests"]) == 1
        sent_text = json.dumps(state["chat_requests"][0])
        assert "FRESH_ROVER_EVIDENCE" in sent_text
        assert "STALE_MARKER_TEXT" not in sent_text


def test_tmp_exclusions_across_matcher_cards_pipeline_and_malformed_yaml(tmp_path: Path) -> None:
    matcher = build_wiki_path_matcher()
    for excluded_rel in ("draft.tmp.md", "sub/draft.tmp.md", "dir.tmp/card.md", "a/dir.tmp/card.md", ".hidden/card.md"):
        assert is_ignored_wiki_rel(Path(excluded_rel).parts) is True
        assert matcher.is_file_included(Path(excluded_rel)) is False
    for kept_rel in ("card.md", "topic/rover-notes.md"):
        assert is_ignored_wiki_rel(Path(kept_rel).parts) is False
        assert matcher.is_file_included(Path(kept_rel)) is True

    corpus_dir = tmp_path / "corpus"
    wiki_dir = tmp_path / "wiki"
    corpus_dir.mkdir(parents=True)
    wiki_dir.mkdir(parents=True)
    (corpus_dir / "base.md").write_text("# Base\nCobalt lunar rover.\n", encoding="utf-8")
    (wiki_dir / "draft.tmp.md").write_text("# Draft\nShould be ignored.\n", encoding="utf-8")
    (wiki_dir / "sub").mkdir()
    (wiki_dir / "sub" / "draft.tmp.md").write_text("# Sub Draft\nShould be ignored.\n", encoding="utf-8")
    (wiki_dir / "a" / "dir.tmp").mkdir(parents=True)
    (wiki_dir / "a" / "dir.tmp" / "card.md").write_text("# Tmp Dir\nShould be ignored.\n", encoding="utf-8")
    write_wiki_card(wiki_dir, "valid", "Valid Card", "Cobalt lunar rover summary.")

    cfg = make_test_config(tmp_path, wiki_root=wiki_dir, chunk_size=400, chunk_overlap=40, min_chunk_size=20)
    session = start_pipeline(cfg, embed_fn=_topic_embed, live=False)
    try:
        update_pipeline_once(session)
    finally:
        close_pipeline(session)

    assert cfg.db_path is not None
    with contextlib.closing(open_readonly_db(cfg.db_path)) as conn:
        wiki_rels = [
            str(r[0])
            for r in conn.execute("SELECT rel_path FROM chunks WHERE rel_path LIKE 'wiki:%' ORDER BY rel_path")
        ]
    assert wiki_rels == ["wiki:valid.md"]
    assert [item["slug"] for item in list_wiki_cards(wiki_dir)] == ["valid"]
    assert lint_wiki(cfg).cards_checked == 1

    (wiki_dir / "broken.md").write_text("---\nkind: [unterminated\n---\n\n# Broken\n", encoding="utf-8")
    with pytest.raises(YawRuntimeError) as exc_cons:
        list_wiki_cards(wiki_dir)
    assert exc_cons.value.code == "CONSISTENCY_ERROR"

    lint_report = lint_wiki(cfg)
    assert lint_report.ok is False
    assert any(issue.code == "INVALID_CARD" and issue.card_rel_path == "broken.md" for issue in lint_report.issues)


def test_multiline_setext_h1_parse_and_write_no_orphan_underline(tmp_path: Path) -> None:
    wiki_dir = tmp_path / "wiki"
    wiki_dir.mkdir(parents=True)

    two_line_card = wiki_dir / "two-line.md"
    two_line_card.write_text(
        "---\nkind: note\nstale: false\nsources: []\n---\n\nFirst Line\nSecond Line\n===\n\nBody text.\n",
        encoding="utf-8",
    )
    parsed = parse_wiki_card(two_line_card, wiki_dir)
    assert parsed.title == "First Line Second Line"
    assert parsed.body == "Body text."
    assert "===" not in parsed.body
    assert "Second Line" not in parsed.body

    three_line_card = wiki_dir / "three-line.md"
    three_line_card.write_text(
        "---\nkind: note\nstale: false\nsources: []\n---\n\nAlpha\nBeta\nGamma\n===\n\nTrailing body.\n",
        encoding="utf-8",
    )
    parsed_three = parse_wiki_card(three_line_card, wiki_dir)
    assert parsed_three.title == "Alpha Beta Gamma"
    assert parsed_three.body == "Trailing body."

    written_path, wrote = write_wiki_card(
        wiki_dir,
        "setext-strip",
        "First Line Second Line",
        "First Line\nSecond Line\n===\n\nBody text.",
    )
    assert wrote is True
    reparsed = parse_wiki_card(written_path, wiki_dir)
    assert reparsed.title == "First Line Second Line"
    assert reparsed.body == "Body text."
    assert "===" not in reparsed.body
    assert "Second Line" not in reparsed.body

    _, wrote_again = write_wiki_card(
        wiki_dir,
        "setext-strip",
        "First Line Second Line",
        "First Line\nSecond Line\n===\n\nBody text.",
    )
    assert wrote_again is False


def test_wiki_card_synced_returns_false_during_chunk_id_reload_race(tmp_path: Path) -> None:
    import contextlib

    import yaw.runtime.scout as rt_scout

    corpus_dir = tmp_path / "corpus"
    wiki_dir = tmp_path / "wiki"
    corpus_dir.mkdir(parents=True)
    wiki_dir.mkdir(parents=True)
    (corpus_dir / "note.md").write_text("# Source Note\nInitial source line.\n", encoding="utf-8")
    write_wiki_card(wiki_dir, "sync-note", "Sync Note", "Initial wiki card body text.")

    cfg = make_test_config(tmp_path, wiki_root=wiki_dir, chunk_size=400, chunk_overlap=40, min_chunk_size=20)
    assert cfg.db_path is not None
    session = start_pipeline(cfg, embed_fn=_topic_embed, live=False)
    try:
        update_pipeline_once(session)
    finally:
        close_pipeline(session)

    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro:
        stale_index = build_retrieval_index(ro)
    assert rt_scout.is_wiki_card_synced(cfg.db_path, stale_index, "wiki:sync-note.md", corpus_dir, wiki_dir) is True

    # Rewrite wiki card so SQLite chunks get new chunk_ids while stale_index still holds the old ones.
    write_wiki_card(wiki_dir, "sync-note", "Sync Note", "Updated wiki card body with new calibration details.")
    session2 = start_pipeline(cfg, embed_fn=_topic_embed, live=False)
    try:
        update_pipeline_once(session2)
    finally:
        close_pipeline(session2)

    assert rt_scout.is_wiki_card_synced(cfg.db_path, stale_index, "wiki:sync-note.md", corpus_dir, wiki_dir) is False
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro2:
        fresh_index = build_retrieval_index(ro2)
    assert rt_scout.is_wiki_card_synced(cfg.db_path, fresh_index, "wiki:sync-note.md", corpus_dir, wiki_dir) is True


def test_wiki_module_dir_and_unknown_attr() -> None:
    exported = dir(yaw_wiki)
    assert "SCOUT_MAX_ITERS" in exported
    assert yaw_wiki.SCOUT_MAX_ITERS == 10
    assert yaw_wiki.build_scout_predictor(use_bundled=False).max_iters == yaw_wiki.SCOUT_MAX_ITERS
    assert "lint_wiki" in exported
    assert "synthesize_scout_card" in exported
    assert "evaluate_scout_prediction" in exported
    assert "parse_csv_items" in exported
    with pytest.raises(AttributeError):
        _ = yaw_wiki.nonexistent_wiki_symbol


def test_parse_csv_items_and_evaluate_scout_prediction_ssot() -> None:
    assert yaw_wiki.parse_csv_items("none") == ()
    assert yaw_wiki.parse_csv_items(" - `alpha` ;\n* 'Beta'\nalpha\nN/A") == ("alpha", "Beta")
    assert yaw_wiki.parse_csv_items(123) == ()

    hp = HydratedPassage(
        pointer=ChunkPointer(101, "alpha.md", "h1", 1, 2, title="Alpha"),
        text="Alpha evidence.",
        score=1.0,
    )
    abstain_pred = dspy.Prediction(body="abstain")
    assert yaw_wiki.evaluate_scout_prediction(abstain_pred, [hp]) == (None, "abstain")

    # Fallback to `title`, auto_attach_related=False keeps strict grounded related_titles only
    title_pred = dspy.Prediction(
        slug="alpha-note",
        title="Alpha Note",
        alt_labels="alpha alias, Alpha Note",
        related_titles="Hallucinated",
        kind="note",
        body="Summary [chunk_id=101].",
    )
    strict_res, strict_reason = yaw_wiki.evaluate_scout_prediction(
        title_pred, [hp], source_titles={101: "Alpha"}, auto_attach_related=False
    )
    assert strict_reason == "ok" and strict_res is not None
    assert strict_res[1] == "Alpha Note"
    assert "**Related (`skos:related`):** none" in strict_res[2]
    assert "**Aliases (`skos:altLabel`):** alpha alias" in strict_res[2]

    over_res, over_reason = yaw_wiki.evaluate_scout_prediction(
        title_pred, [hp], source_titles={101: "Alpha"}, max_body_bytes=20
    )
    assert over_res is None and "UTF-8 bytes" in over_reason

    uncited_pred = dspy.Prediction(
        slug="uncited-note",
        pref_label="Uncited Note",
        alt_labels="alpha",
        related_titles="Alpha",
        kind="concept",
        body="Summary missing inline chunk citation.",
    )
    strict_uncited, uncited_reason = yaw_wiki.evaluate_scout_prediction(
        uncited_pred, [hp], source_titles={101: "Alpha"}
    )
    assert strict_uncited is None and "[chunk_id=<int>]" in uncited_reason

    # Diacritic & punctuation slug normalization via _sanitize_scout_slug while keeping traversal strict
    diacritic_pred = dspy.Prediction(
        slug="Raghnall Mac Ruaidhrí",
        pref_label="Raghnall Mac Ruaidhrí",
        alt_labels="Raghnall",
        related_titles="Alpha",
        kind="concept",
        body="Normalized slug card [chunk_id=101].",
    )
    dia_res, dia_reason = yaw_wiki.evaluate_scout_prediction(diacritic_pred, [hp], source_titles={101: "Alpha"})
    assert dia_reason == "ok" and dia_res is not None
    assert dia_res[0] == "raghnall-mac-ruaidhri"

    nested_dia_pred = dspy.Prediction(
        slug="Clan_Notes/Café Crème!",
        pref_label="Café Crème",
        alt_labels="none",
        related_titles="Alpha",
        kind="concept",
        body="Nested diacritic slug [chunk_id=101].",
    )
    nested_res, nested_reason = yaw_wiki.evaluate_scout_prediction(nested_dia_pred, [hp], source_titles={101: "Alpha"})
    assert nested_reason == "ok" and nested_res is not None
    assert nested_res[0] == "clan-notes/cafe-creme"

    for bad_slug in ("../escape", "sub/../escape", ".hidden", "draft.tmp", "C:drive"):
        bad_pred = dspy.Prediction(
            slug=bad_slug,
            pref_label="Bad Slug",
            alt_labels="none",
            related_titles="Alpha",
            kind="concept",
            body="Grounded [chunk_id=101].",
        )
        res_bad, _ = yaw_wiki.evaluate_scout_prediction(bad_pred, [hp], source_titles={101: "Alpha"})
        assert res_bad is None


def test_should_queue_scout_real_sqlite_fts5_selectivity(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    wiki_dir = tmp_path / "wiki"
    corpus_dir.mkdir(parents=True)
    wiki_dir.mkdir(parents=True)

    (corpus_dir / "target.md").write_text(
        "# Obsidian Telemetry\nObsidian telemetry beacon transmits calibrated xenon pressure readings.\n",
        encoding="utf-8",
    )
    for i in range(10):
        (corpus_dir / f"bg_{i}.md").write_text(
            f"# Archive Ledger {i}\nUnrelated warehouse mineral manifest record {i}.\n",
            encoding="utf-8",
        )

    topics = (
        ("obsidian", "telemetry", "beacon", "calibrated", "xenon", "pressure"),
        ("warehouse", "mineral", "manifest"),
    )

    def _embed(texts: list[str]) -> NDArray[np.float32]:
        return topic_embed(texts, dim=32, topics=topics, weight=2.0, noise_scale=0.01)

    cfg = make_test_config(tmp_path, wiki_root=wiki_dir, chunk_size=400, chunk_overlap=0, min_chunk_size=10)
    session = start_pipeline(cfg, embed_fn=_embed, live=False)
    try:
        update_pipeline_once(session)
    finally:
        close_pipeline(session)

    assert cfg.db_path is not None
    with contextlib.closing(open_readonly_db(cfg.db_path)) as conn:
        idx = build_retrieval_index(
            conn, expected_embedding_model=cfg.embedding_model, expected_task_mode=cfg.embedding_task_mode
        )
        # Strong direct lexical + semantic match: must NOT queue scout even on 11-doc corpus
        strong_q = "obsidian telemetry beacon calibrated xenon"
        strong_vec = _embed([format_query_for_embedding(strong_q, cfg.embedding_task_mode)])[0]
        strong_sr = search_index(idx, strong_vec, query_text=strong_q, conn=conn, top_k=3)
        strong_ps = hydrate_ranked_passages(idx, strong_sr.ranked, corpus_dir, conn=conn, wiki_root=wiki_dir, top_k=3)
        assert should_queue_scout(strong_sr, strong_ps) is False

        # Vocabulary-gap / unrelated query: weak certainty -> MUST queue scout
        weak_q = "galactic thruster valve"
        weak_vec = _embed([format_query_for_embedding(weak_q, cfg.embedding_task_mode)])[0]
        weak_sr = search_index(idx, weak_vec, query_text=weak_q, conn=conn, top_k=3)
        weak_ps = hydrate_ranked_passages(idx, weak_sr.ranked, corpus_dir, conn=conn, wiki_root=wiki_dir, top_k=3)
        assert should_queue_scout(weak_sr, weak_ps) is True


@pytest.mark.parametrize(
    ("raw_text", "err_match"),
    [
        ("---\nkind: note\n---", "missing an H1 heading"),
        ("---\nkind: note\n# Heading\n", "missing closing YAML frontmatter"),
        ("---\n- item\n---\n\n# Heading\n", "must be a mapping"),
        ("---\ntitle: Forbidden\n---\n\n# Heading\n", "not in YAML frontmatter"),
        ("---\nsources: bad\n---\n\n# Heading\n", "'sources' must be a list"),
        ("---\nsources:\n  - bad\n---\n\n# Heading\n", "source entry must be a mapping"),
        (
            "---\nsources:\n  - rel_path: '   '\n    start_line: 1\n"
            "    end_line: 1\n    source_hash: abc\n---\n\n# H\n",
            "missing valid 'rel_path'",
        ),
        (
            "---\nsources:\n  - rel_path: a.md\n    start_line: true\n"
            "    end_line: 1\n    source_hash: abc\n---\n\n# H\n",
            "invalid 'start_line'",
        ),
        (
            "---\nsources:\n  - rel_path: a.md\n    start_line: 2\n    end_line: 1\n    source_hash: abc\n---\n\n# H\n",
            "invalid 'end_line'",
        ),
        (
            "---\nsources:\n  - rel_path: a.md\n    start_line: 1\n    end_line: 1\n    source_hash: 123\n---\n\n# H\n",
            "invalid 'source_hash'",
        ),
        ("---\nstale: 'yes'\n---\n\n# Heading\n", "'stale' must be a boolean"),
        ("---\nkind: '  '\n---\n\n# Heading\n", "'kind' must be a non-empty string"),
        ("---\nupdated_at: 123\n---\n\n# Heading\n", "'updated_at' must be a string"),
        ("---\nkind: note\n---\n\n## Only H2\n", "missing an H1 heading"),
    ],
)
def test_wiki_card_malformed_inputs(tmp_path: Path, raw_text: str, err_match: str) -> None:
    wiki_dir = tmp_path / "wiki"
    wiki_dir.mkdir(parents=True)
    card_path = wiki_dir / "bad.md"
    card_path.write_text(raw_text, encoding="utf-8")
    with pytest.raises(ValueError, match=err_match):
        parse_wiki_card(card_path, wiki_dir)


def test_wiki_card_edge_and_failure_paths(tmp_path: Path) -> None:
    for slug in (".md", "sub/.md"):
        with pytest.raises(ValueError, match="must not be empty"):
            validate_wiki_slug(slug)

    assert render_wiki_card("Empty Body", "", updated_at="2026-11-26T00:00:00Z").endswith("# Empty Body\n")
    with pytest.raises(ValueError, match="title"):
        render_wiki_card("   ", "body")
    bad_body: Any = 123
    with pytest.raises(TypeError, match="body"):
        render_wiki_card("Title", bad_body)
    with pytest.raises(ValueError, match="kind"):
        render_wiki_card("Title", "body", kind="  ")

    wiki_dir = tmp_path / "wiki"
    assert list_wiki_cards(wiki_dir) == []
    file_as_root = tmp_path / "not_a_dir"
    file_as_root.write_text("x", encoding="utf-8")
    with pytest.raises(YawRuntimeError) as exc_dir:
        list_wiki_cards(file_as_root)
    assert exc_dir.value.code == "CONSISTENCY_ERROR"

    wiki_dir.mkdir(parents=True)
    with pytest.raises(ValueError, match="title"):
        write_wiki_card(wiki_dir, "bad", "   ", "body")
    with pytest.raises(ValueError, match="kind"):
        write_wiki_card(wiki_dir, "bad", "Title", "body", kind="  ")

    # Plain card without frontmatter, empty YAML frontmatter, and null sources.
    plain_path = wiki_dir / "plain.md"
    plain_path.write_text("# Plain Heading\n\nPlain body.\n", encoding="utf-8")
    plain_card = parse_wiki_card(plain_path, wiki_dir)
    assert plain_card.title == "Plain Heading"
    assert plain_card.sources == ()

    empty_yaml = wiki_dir / "empty-yaml.md"
    empty_yaml.write_text("---\n\n---\n\n# Empty YAML\n\nBody.\n", encoding="utf-8")
    assert parse_wiki_card(empty_yaml, wiki_dir).kind == "note"

    null_sources = wiki_dir / "null-sources.md"
    null_sources.write_text("---\nkind: note\nsources: null\n---\n\n# Null Sources\n\nBody.\n", encoding="utf-8")
    assert parse_wiki_card(null_sources, wiki_dir).sources == ()

    # Overwriting an existing corrupt card succeeds.
    corrupt_path = wiki_dir / "corrupt.md"
    corrupt_path.write_text("---\nkind: [unterminated\n---\n", encoding="utf-8")
    _, wrote_corrupt = write_wiki_card(wiki_dir, "corrupt", "Recovered", "Clean body.")
    assert wrote_corrupt is True
    assert parse_wiki_card(corrupt_path, wiki_dir).title == "Recovered"

    # Bad UTF-8 triggers CONSISTENCY_ERROR in both parse_wiki_card and read_wiki_card.
    bad_utf8 = wiki_dir / "bad-utf8.md"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x00")
    for fn in (lambda: parse_wiki_card(bad_utf8, wiki_dir), lambda: read_wiki_card(wiki_dir, "bad-utf8")):
        with pytest.raises(YawRuntimeError) as exc_utf8:
            fn()
        assert exc_utf8.value.code == "CONSISTENCY_ERROR"


def test_lint_wiki_edge_paths(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir(parents=True)
    missing_wiki = tmp_path / "missing_wiki"
    missing_report = lint_wiki(make_test_config(tmp_path, wiki_root=missing_wiki))
    assert missing_report.ok is True and missing_report.cards_checked == 0

    file_wiki = tmp_path / "wiki_file"
    file_wiki.write_text("not a dir", encoding="utf-8")
    with pytest.raises(YawRuntimeError) as exc_nondir:
        lint_wiki(make_test_config(tmp_path, wiki_root=file_wiki))
    assert exc_nondir.value.code == "CONSISTENCY_ERROR"

    wiki_dir = tmp_path / "wiki"
    wiki_dir.mkdir(parents=True)
    write_wiki_card(
        wiki_dir,
        "bad-source",
        "Bad Source",
        "Cites escaping and missing sources.",
        sources=[
            WikiCardSource(rel_path="../escape.md", start_line=1, end_line=1, source_hash="0" * 16),
            WikiCardSource(rel_path="missing.md", start_line=1, end_line=1, source_hash="0" * 16),
        ],
    )
    report = lint_wiki(make_test_config(tmp_path, wiki_root=wiki_dir))
    assert report.ok is False
    assert report.stale_cards == ("bad-source.md",)
    assert len(report.issues) == 2
    assert all(issue.code == "STALE_SOURCE" and issue.severity == "error" for issue in report.issues)


def test_lazy_read_time_wiki_freshness_and_scout_citation_grounding(tmp_path: Path) -> None:
    from cocoindex.connectorkits.fingerprint import fingerprint_str

    from yaw.core import ChunkPointer, HydratedPassage
    from yaw.wiki import (
        find_stale_card_sources,
        is_wiki_card_stale_on_disk,
        iter_wiki_card_paths,
        verify_wiki_passages_freshness,
    )

    corpus_dir = tmp_path / "corpus"
    wiki_dir = tmp_path / "wiki"
    corpus_dir.mkdir(parents=True)
    wiki_dir.mkdir(parents=True)

    src_file = corpus_dir / "source.md"
    src_text = "# Source\nCobalt thruster nominal calibration."
    src_file.write_text(src_text + "\n", encoding="utf-8")
    src_hash = fingerprint_str(src_text).hex()

    # Valid card + stale-source card + ignored tmp/hidden files
    write_wiki_card(
        wiki_dir,
        "fresh-card",
        "Fresh Card",
        "Fresh grounded card.",
        sources=[WikiCardSource(rel_path="source.md", start_line=1, end_line=2, source_hash=src_hash)],
    )
    write_wiki_card(
        wiki_dir,
        "stale-card",
        "Stale Card",
        "Cites drifted source.",
        sources=[WikiCardSource(rel_path="source.md", start_line=1, end_line=2, source_hash="0" * 64)],
    )
    (wiki_dir / "ignore.tmp.md").write_text("# Tmp\n", encoding="utf-8")

    assert [p.name for p in iter_wiki_card_paths(wiki_dir)] == ["fresh-card.md", "stale-card.md"]
    fresh_card = parse_wiki_card(wiki_dir / "fresh-card.md", wiki_dir)
    assert find_stale_card_sources(fresh_card, corpus_dir, wiki_dir) == []
    assert is_wiki_card_stale_on_disk("fresh-card.md", corpus_dir, wiki_dir) is False
    assert is_wiki_card_stale_on_disk("stale-card.md", corpus_dir, wiki_dir) is True

    fresh_wiki_hp = HydratedPassage(
        pointer=ChunkPointer(1, "wiki:fresh-card.md", "w1", 1, 6, title="Fresh Card"),
        text="Fresh grounded card.",
        score=0.9,
    )
    stale_wiki_hp = HydratedPassage(
        pointer=ChunkPointer(2, "wiki:stale-card.md", "w2", 1, 6, title="Stale Card"),
        text="Cites drifted source.",
        score=0.8,
    )
    corpus_hp = HydratedPassage(
        pointer=ChunkPointer(3, "source.md", src_hash, 1, 2, title="Source"),
        text=src_text,
        score=0.7,
    )
    verified = verify_wiki_passages_freshness(
        (fresh_wiki_hp, stale_wiki_hp, corpus_hp),
        corpus_dir,
        wiki_dir,
    )
    assert verified[0].stale_on_disk is False and verified[0].text == "Fresh grounded card."
    assert verified[1].stale_on_disk is True and verified[1].text == ""
    assert verified[2] == corpus_hp

    # should_queue_scout triggers even on high-confidence search when a stale wiki card accompanies fresh evidence
    strong_sr = SearchResult(((2, 2.0), (3, 1.5)), 2.5, 2.0, 2.0, 1.0, 1, coverage=1.0, next_candidates=())
    assert should_queue_scout(strong_sr, [verified[1], verified[2]]) is True

    # synthesize_scout_card passes existing_slugs, binds [chunk_id=<int>] subset, and rejects hallucinated IDs
    card_payloads = iter(
        [
            {
                "slug": "subset-card",
                "pref_label": "Subset Card",
                "alt_labels": "thruster alias",
                "related_titles": "Extra, Source",
                "kind": "synthesis",
                "body": "Uses [chunk_id=3] strictly.",
            },
            {
                "slug": "bad-cite-card",
                "pref_label": "Bad Cite",
                "alt_labels": "none",
                "related_titles": "Source",
                "kind": "concept",
                "body": "Hallucinated [chunk_id=999999].",
            },
        ]
    )

    def _responder(_turn: int, _req_payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return 200, tool_reply("Submit card", [{"name": "submit", "args": next(card_payloads)}])

    fresh_10 = HydratedPassage(
        pointer=ChunkPointer(10, "extra.md", src_hash, 1, 2, title="Extra"),
        text="Extra context.",
        score=0.6,
    )
    with _wire_server(chat_responder=_responder) as (_srv, state):
        cfg = make_test_config(tmp_path, base_url=state["base_url"], qa_model="openai/mock-scout")
        lm = create_lm(cfg)
        card = synthesize_scout_card(
            "Telemetry?",
            [verified[2], fresh_10],
            lm,
            existing_slugs=("fresh-card", "stale-card"),
            source_titles={3: "Source", 10: "Extra"},
        )
        assert card is not None
        assert card[0] == "subset-card"
        assert card[1] == "Subset Card"
        assert card[3] == "synthesis"
        assert card[4] == (3,)
        # 'Extra' is NOT cited in [chunk_id=3], so only 'Source' survives related_titles validation!
        assert "**Related (`skos:related`):** Source" in card[2]
        assert "Extra" not in card[2]
        assert "stale-card" in json.dumps(state["chat_requests"][0])
        assert synthesize_scout_card("Bad?", [verified[2], fresh_10], lm, source_titles={3: "Source"}) is None


def test_format_scout_passages_includes_titles_and_keeps_header_contract() -> None:
    from yaw.qa import PASSAGE_HEAD_RE
    from yaw.retrieval import build_recall_payload, format_recall_text

    hp_a = HydratedPassage(ChunkPointer(11, "a.md", "h1", 2, 5, title="AlphaDoc"), "Body alpha.", 0.9)
    hp_b = HydratedPassage(ChunkPointer(12, "b.md", "h2", 3, 6, title="BetaDoc"), "Body beta.", 0.8)
    assert format_scout_passages([hp_a, hp_b]) == format_recall_text(build_recall_payload([hp_a, hp_b]))

    rendered = format_scout_passages([hp_a, hp_b], source_titles={11: "# Alpha H1", 12: ""})
    lines = rendered.splitlines()
    assert PASSAGE_HEAD_RE.match(lines[0]) is not None
    assert lines[1] == "Title: Alpha H1"
    assert lines[2] == "Body alpha."
    assert any(PASSAGE_HEAD_RE.match(ln) for ln in lines[3:])
    assert "Title: \n" not in rendered


def test_write_raw_note_and_wiki_citing_raw_staleness_lint(tmp_path: Path) -> None:
    from yaw.wiki import find_stale_card_sources, verify_wiki_passages_freshness

    corpus_dir = tmp_path / "corpus"
    wiki_dir = tmp_path / ".yaw" / "wiki"
    raw_dir = tmp_path / ".yaw" / "raw"
    corpus_dir.mkdir(parents=True)
    wiki_dir.mkdir(parents=True)

    # write_raw_note validates inputs, redacts secrets, writes minimal YAML (kind + ingested_at), and deduplicates
    note_path, wrote1 = write_raw_note(
        raw_dir,
        "sessions/day-01.md",
        "Session Log sk-abc123456",
        "# Session Log sk-abc123456\n\nObserved Bearer secret_tok_99 on basalt bus.\n",
        kind="session",
    )
    assert wrote1 is True
    assert note_path == (raw_dir / "sessions" / "day-01.md").resolve()
    raw_text = note_path.read_text(encoding="utf-8")
    assert "sk-abc123456" not in raw_text and "secret_tok_99" not in raw_text
    assert "[REDACTED]" in raw_text
    assert "\n# Session Log [REDACTED]\n" in raw_text
    fm_end = raw_text.index("\n---\n", 4)
    meta = yaml.safe_load(raw_text[4:fm_end])
    assert set(meta.keys()) == {"kind", "ingested_at"}
    assert meta["kind"] == "session"
    assert isinstance(meta["ingested_at"], str) and meta["ingested_at"].endswith("Z")

    _, wrote2 = write_raw_note(
        raw_dir,
        "sessions/day-01",
        "Session Log sk-abc123456",
        "Observed Bearer secret_tok_99 on basalt bus.",
        kind="session",
    )
    assert wrote2 is False

    # Plain non-frontmatter raw note is overwritten cleanly (ValueError), whereas invalid UTF-8 fails fast
    plain_path = raw_dir / "sessions" / "plain.md"
    plain_path.write_text("# Old Plain\n\nLegacy note.\n", encoding="utf-8")
    _, wrote_plain = write_raw_note(raw_dir, "sessions/plain", "New Plain", "Updated body.")
    assert wrote_plain is True
    bad_utf8_path = raw_dir / "sessions" / "corrupt.md"
    bad_utf8_path.write_bytes(b"\xff\xfe# Corrupt")
    with pytest.raises(YawRuntimeError) as exc_bad_utf8:
        write_raw_note(raw_dir, "sessions/corrupt", "Corrupt", "Should fail fast.")
    assert exc_bad_utf8.value.code == "CONSISTENCY_ERROR"

    for bad_slug, bad_title, bad_body, bad_kind in (
        ("../escape", "Title", "Body", "note"),
        ("ok", "   ", "Body", "note"),
        ("ok", "Title", "   ", "note"),
        ("ok", "Title", "# Title\n", "note"),
        ("ok", "Title", "Body", "  "),
    ):
        with pytest.raises(ValueError):
            write_raw_note(raw_dir, bad_slug, bad_title, bad_body, kind=bad_kind)

    # Wiki card citing raw: source passes lint_wiki & verify_wiki_passages_freshness
    raw_lines = raw_text.splitlines()
    h1_line_idx = next(i for i, ln in enumerate(raw_lines, 1) if ln.startswith("# "))
    raw_slice = "\n".join(raw_lines[h1_line_idx - 1 :])
    raw_sha = fingerprint_str(raw_slice).hex()
    write_wiki_card(
        wiki_dir,
        "basalt-summary",
        "Basalt Summary",
        "Grounded in raw session note.",
        sources=[
            WikiCardSource(
                rel_path="raw:sessions/day-01.md",
                start_line=h1_line_idx,
                end_line=len(raw_lines),
                source_hash=raw_sha,
            )
        ],
    )
    cfg = make_test_config(tmp_path, wiki_root=wiki_dir, raw_root=raw_dir)
    rep_ok = lint_wiki(cfg)
    assert rep_ok.ok is True and rep_ok.cards_checked == 1 and rep_ok.stale_cards == ()

    card_obj = parse_wiki_card(wiki_dir / "basalt-summary.md", wiki_dir)
    assert find_stale_card_sources(card_obj, corpus_dir, wiki_dir, raw_root=raw_dir) == []
    hp = HydratedPassage(ChunkPointer(1, "wiki:basalt-summary.md", "w1", 1, 6, title="Basalt Summary"), "Body.", 0.9)
    assert verify_wiki_passages_freshness((hp,), corpus_dir, wiki_dir, raw_root=raw_dir)[0].stale_on_disk is False

    # Omitting raw_root when wiki card cites raw: flags STALE_SOURCE instead of passing silently
    rep_no_raw = lint_wiki(make_test_config(tmp_path, wiki_root=wiki_dir, raw_root=None))
    assert rep_no_raw.ok is False and rep_no_raw.stale_cards == ("basalt-summary.md",)

    # Mutating raw note on disk triggers stale_on_disk=True and lint failure
    note_path.write_text("# Session Log [REDACTED]\n\nMutated raw note.\n", encoding="utf-8")
    rep_stale = lint_wiki(cfg)
    assert rep_stale.ok is False and rep_stale.stale_cards == ("basalt-summary.md",)
    verified_stale = verify_wiki_passages_freshness((hp,), corpus_dir, wiki_dir, raw_root=raw_dir)[0]
    assert verified_stale.stale_on_disk is True and verified_stale.text == ""


def test_react_gold_digger_scout_digs_missed_hop_via_tools_on_real_sqlite(tmp_path: Path) -> None:
    from yaw.retrieval import build_recall_payload, format_recall_text, lexical_search

    corpus_dir = tmp_path / "corpus"
    wiki_dir = tmp_path / "wiki"
    corpus_dir.mkdir(parents=True)
    wiki_dir.mkdir(parents=True)

    (corpus_dir / "bridge_hop.md").write_text(
        "# Helium Cryostat\nHelium Cryostat anchors the secondary valve to Superconducting Coil B.\n",
        encoding="utf-8",
    )
    (corpus_dir / "gold_hop.md").write_text(
        "# Superconducting Coil B\nSuperconducting Coil B operates at 4.2 Kelvin using niobium-titanium.\n",
        encoding="utf-8",
    )
    for i in range(6):
        (corpus_dir / f"noise_{i}.md").write_text(
            f"# Noise {i}\nUnrelated warehouse ledger entry {i}.\n",
            encoding="utf-8",
        )

    topics = (("cryostat", "helium"), ("coil", "niobium", "kelvin"), ("warehouse", "ledger"))

    def _embed(texts: list[str]) -> NDArray[np.float32]:
        return topic_embed(texts, dim=24, topics=topics, weight=2.0, noise_scale=0.01)

    cfg = make_test_config(tmp_path, wiki_root=wiki_dir, chunk_size=400, chunk_overlap=0, min_chunk_size=10)
    session = start_pipeline(cfg, embed_fn=_embed, live=False)
    try:
        update_pipeline_once(session)
    finally:
        close_pipeline(session)

    assert cfg.db_path is not None
    with contextlib.closing(open_readonly_db(cfg.db_path)) as conn:
        idx = build_retrieval_index(
            conn, expected_embedding_model=cfg.embedding_model, expected_task_mode=cfg.embedding_task_mode
        )
        bridge_pos = next(i for i in range(idx.size) if idx.rel_path_at(i) == "bridge_hop.md")
        gold_pos = next(i for i in range(idx.size) if idx.rel_path_at(i) == "gold_hop.md")
        bridge_cid = int(idx.chunk_ids[bridge_pos])
        gold_cid = int(idx.chunk_ids[gold_pos])
        initial_hp = hydrate_ranked_passages(
            idx, [(bridge_cid, 0.5)], corpus_dir, conn=conn, wiki_root=wiki_dir, top_k=1
        )[0]

        def lexical_grep(query: str, top_k: int = 5) -> str:
            """Run zero-embedder FTS5 lexical grep over indexed passages."""
            hits = lexical_search(idx, query, conn, top_k=top_k)
            ps = hydrate_ranked_passages(idx, hits, corpus_dir, conn=conn, wiki_root=wiki_dir, top_k=top_k)
            return format_recall_text(build_recall_payload(ps))

        def expand_neighbors(chunk_id: int, top_k: int = 4) -> str:
            """Expand citation and semantic neighbors for chunk_id."""
            hits = expand_citation_neighbors(
                idx, chunk_id, corpus_root=corpus_dir, wiki_root=wiki_dir, conn=conn, top_k=top_k
            )
            ps = hydrate_ranked_passages(idx, hits, corpus_dir, conn=conn, wiki_root=wiki_dir, top_k=top_k)
            return format_recall_text(build_recall_payload(ps))

        def _resolve_chunks(cids: Any) -> tuple[tuple[HydratedPassage, ...], dict[int, str]]:
            ps = hydrate_ranked_passages(
                idx, [(int(c), 1.0) for c in cids], corpus_dir, conn=conn, wiki_root=wiki_dir, top_k=len(cids)
            )
            titles = {hp.pointer.chunk_id: idx.doc_titles.get(hp.pointer.rel_posix_path, "") for hp in ps}
            return ps, {k: v for k, v in titles.items() if v}

        def _gold_digger_responder(turn_idx: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            assert payload.get("tool_choice") == "required"
            if turn_idx == 0:
                return 200, tool_reply(
                    "Dig missed coil hop",
                    [{"name": "lexical_grep", "args": {"query": "niobium-titanium", "top_k": 3}}],
                )
            if turn_idx == 1:
                return 200, tool_reply(
                    "Verify neighbors from initial chunk",
                    [{"name": "expand_neighbors", "args": {"chunk_id": bridge_cid, "top_k": 3}}],
                )
            return 200, tool_reply(
                "Submit multi-hop bridge card",
                [
                    {
                        "name": "submit",
                        "args": {
                            "slug": "cryostat-coil-bridge",
                            "pref_label": "Cryostat Coil Bridge",
                            "alt_labels": "niobium-titanium coil, helium cryostat temperature",
                            "related_titles": "Helium Cryostat, Superconducting Coil B",
                            "kind": "synthesis",
                            "body": (
                                f"Helium Cryostat links [chunk_id={bridge_cid}] to Superconducting Coil B "
                                f"at 4.2 K [chunk_id={gold_cid}]."
                            ),
                        },
                    }
                ],
            )

        with _wire_server(chat_responder=_gold_digger_responder) as (_srv, state):
            lm_cfg = make_test_config(tmp_path, base_url=state["base_url"], qa_model="openai/mock-digger")
            lm = create_lm(lm_cfg)
            tools = [dspy.Tool(lexical_grep), dspy.Tool(expand_neighbors)]
            card = synthesize_scout_card(
                "What temperature does the cryostat coil use?",
                [initial_hp],
                lm,
                tools=tools,
                max_iters=4,
                source_titles={bridge_cid: "Helium Cryostat"},
                resolve_chunk_fn=_resolve_chunks,
            )
            assert card is not None
            slug, title, body, kind, cited_ids = card
            assert slug == "cryostat-coil-bridge"
            assert title == "Cryostat Coil Bridge"
            assert kind == "synthesis"
            assert cited_ids == (bridge_cid, gold_cid)
            assert "**Related (`skos:related`):** Helium Cryostat, Superconducting Coil B" in body
            assert len(state["chat_requests"]) == 3


def test_uncompiled_runtime_scout_preserves_gold_digger_tools_and_instructions(tmp_path: Path) -> None:
    """Uncompiled YawRuntime keeps all 4 Gold Digger tools in BOTH `payload['tools']` and system instructions."""
    import asyncio
    import re

    import yaw.runtime as yrt

    corpus_dir = tmp_path / "corpus"
    wiki_dir = tmp_path / "wiki"
    corpus_dir.mkdir(parents=True)
    wiki_dir.mkdir(parents=True)
    extra_topics = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota")
    (corpus_dir / "bridge.md").write_text("# Helium Cryostat\nCryostat feed zqzquncompiled99.\n", encoding="utf-8")
    for i in range(6):
        (corpus_dir / f"bg_{i}.md").write_text(
            f"# Ledger {i}\nTelemetry {extra_topics[i]} manifest {i}.\n", encoding="utf-8"
        )
    for i in range(6, 9):
        (corpus_dir / f"bg_{i}.md").write_text(
            f"# Ledger {i}\nUnrelated {extra_topics[i]} manifest {i}.\n", encoding="utf-8"
        )

    topics: tuple[tuple[str, ...], ...] = (
        ("quantum", "xenon", "telemetry"),
        ("helium", "cryostat"),
        *((t,) for t in extra_topics),
    )
    captured_reqs: list[dict[str, Any]] = []

    def _responder(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        captured_reqs.append(payload)
        msgs = payload.get("messages", [])
        tool_msgs = [m for m in msgs if m.get("role") == "tool"]
        if not tool_msgs:
            return 200, tool_reply(
                "Grep", [{"name": "lexical_grep", "args": {"query": "zqzquncompiled99", "top_k": 2}}]
            )
        cids = re.findall(r"\[chunk_id=(\d+)\]", str(tool_msgs))
        cid = int(cids[0]) if cids else 1
        return 200, tool_reply(
            "Submit",
            [
                {
                    "name": "submit",
                    "args": {
                        "slug": "uncompiled-gold-digger-card",
                        "pref_label": "Quantum Xenon Telemetry Bridge",
                        "alt_labels": "quantum xenon telemetry, cryostat feed, zqzquncompiled99",
                        "related_titles": "Helium Cryostat",
                        "kind": "concept",
                        "body": (
                            "Quantum xenon telemetry depends on Helium Cryostat feed "
                            f"zqzquncompiled99 [chunk_id={cid}]."
                        ),
                    },
                }
            ],
        )

    with _wire_server(chat_responder=_responder) as (_srv, state):
        cfg = make_test_config(
            tmp_path,
            wiki_root=wiki_dir,
            base_url=state["base_url"],
            qa_model="openai/mock-uncompiled",
            chunk_size=400,
            chunk_overlap=0,
            min_chunk_size=10,
        )
        assert yrt.resolve_scout_path(cfg) is None

        async def _run() -> None:
            async with yrt.runtime_lifespan(
                cfg,
                live=True,
                wait_for_ready=True,
                ready_timeout=30.0,
                embed_fn=lambda t: topic_embed(t, dim=32, topics=topics, weight=2.0, noise_scale=0.01),
            ) as rt:
                assert rt.scout_predictor is None
                # Also guard against callers setting an uncompiled no-tool dspy.ReAct predictor.
                rt.scout_predictor = yaw_wiki.build_scout_predictor()
                payload = await yrt.arecall_payload(rt, "quantum xenon telemetry", top_k=2, allow_scout=True)
                assert payload["card_queued"] is True
                assert await yrt.wait_for_scout_idle(rt, timeout=15.0) is True

        asyncio.run(_run())

    assert len(captured_reqs) == 2
    tool_names = {t["function"]["name"] for t in captured_reqs[0].get("tools", [])}
    assert {"search_passages", "lexical_grep", "expand_neighbors", "read_chunk", "submit"} <= tool_names
    prompt_blob = "\n".join(str(m.get("content", "")) for m in captured_reqs[0].get("messages", []))
    for tool_name in ("search_passages", "lexical_grep", "expand_neighbors", "read_chunk"):
        assert tool_name in prompt_blob
    assert (wiki_dir / "uncompiled-gold-digger-card.md").is_file()


def test_lint_per_run_file_cache_and_deferred_resolve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    corpus_dir = tmp_path / "corpus"
    wiki_dir = tmp_path / "wiki"
    corpus_dir.mkdir(parents=True)
    wiki_dir.mkdir(parents=True)

    shared_lines = [
        "# Shared Telemetry Spec",
        "Primary bus voltage is 28.0 Volts.",
        "Secondary bus voltage is 12.0 Volts.",
        "Emergency cutoff threshold is 35.0 Volts.",
    ]
    shared_path = corpus_dir / "shared.md"
    shared_path.write_text("\n".join(shared_lines) + "\n", encoding="utf-8")
    h2 = fingerprint_str(shared_lines[1]).hex()
    h3 = fingerprint_str(shared_lines[2]).hex()
    h4 = fingerprint_str(shared_lines[3]).hex()

    for idx, (ln, h) in enumerate(((2, h2), (3, h3), (4, h4)), start=1):
        write_wiki_card(
            wiki_dir,
            f"card-{idx}",
            f"Card {idx}",
            f"Cites shared line {ln}.",
            sources=[WikiCardSource("shared.md", ln, ln, h)],
            relations=[WikiCardRelation("implements", "shared.md", 2, 2, h2)],
        )

    shared_reads = 0
    orig_open = Path.open

    def _counting_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        nonlocal shared_reads
        if self.name == "shared.md":
            shared_reads += 1
        return orig_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _counting_open)

    cfg = make_test_config(tmp_path, wiki_root=wiki_dir)
    report = lint_wiki(cfg)
    assert report.ok is True
    assert report.cards_checked == 3
    assert shared_reads == 1

    # Reusing file_cache across direct find_stale_card_sources calls incurs 0 extra disk reads
    file_cache: dict[str, tuple[Path, str, list[str]] | None] = {}
    card1 = parse_wiki_card(wiki_dir / "card-1.md", wiki_dir)
    shared_reads = 0
    assert find_stale_card_sources(card1, corpus_dir, wiki_dir, file_cache=file_cache) == []
    assert shared_reads == 1
    cached_entry = file_cache["shared.md"]
    assert cached_entry is not None and cached_entry[2] == shared_lines
    card2 = parse_wiki_card(wiki_dir / "card-2.md", wiki_dir)
    assert find_stale_card_sources(card2, corpus_dir, wiki_dir, file_cache=file_cache) == []
    assert shared_reads == 1

    # Deferred Path.resolve() in verify_wiki_passages_freshness when no fresh wiki: passage is present
    resolve_calls = 0
    orig_resolve = Path.resolve

    def _counting_resolve(self: Path, strict: bool = False) -> Path:
        nonlocal resolve_calls
        resolve_calls += 1
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", _counting_resolve)

    corpus_hp = HydratedPassage(ChunkPointer(1, "shared.md", h2, 2, 2, title="Shared"), shared_lines[1], 1.0)
    already_stale_wiki = HydratedPassage(
        ChunkPointer(2, "wiki:card-1.md", "w1", 1, 5, title="Card 1"), "", 0.8, stale_on_disk=True
    )
    assert verify_wiki_passages_freshness((corpus_hp,), corpus_dir, wiki_dir) == (corpus_hp,)
    assert resolve_calls == 0
    assert verify_wiki_passages_freshness((corpus_hp, already_stale_wiki), corpus_dir, wiki_dir) == (
        corpus_hp,
        already_stale_wiki,
    )
    assert resolve_calls == 0

    # When fresh wiki: passages ARE present, resolve() runs and shared file_cache reads shared.md once
    fresh_wiki_1 = HydratedPassage(ChunkPointer(3, "wiki:card-1.md", "w1", 1, 5, title="Card 1"), "Body 1", 0.9)
    fresh_wiki_2 = HydratedPassage(ChunkPointer(4, "wiki:card-2.md", "w2", 1, 5, title="Card 2"), "Body 2", 0.85)
    shared_reads = 0
    verified = verify_wiki_passages_freshness((corpus_hp, fresh_wiki_1, fresh_wiki_2), corpus_dir, wiki_dir)
    assert resolve_calls > 0
    assert shared_reads == 1
    assert all(not hp.stale_on_disk for hp in verified)


def test_typed_provenance_locked_relations_and_wiki_to_wiki_rejection(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    wiki_dir = tmp_path / "wiki"
    corpus_dir.mkdir(parents=True)
    wiki_dir.mkdir(parents=True)

    spec_txt = "# Spec\nBus runs at 28V nominal."
    v1_txt = "# Legacy Spec\nBus ran at 24V nominal."
    errata_txt = "# Errata\nVoltage spike tolerance is 32V."
    (corpus_dir / "spec.md").write_text(spec_txt + "\n", encoding="utf-8")
    (corpus_dir / "v1.md").write_text(v1_txt + "\n", encoding="utf-8")
    errata_file = corpus_dir / "errata.md"
    errata_file.write_text(errata_txt + "\n", encoding="utf-8")

    spec_h = fingerprint_str("Bus runs at 28V nominal.").hex()
    v1_h = fingerprint_str("Bus ran at 24V nominal.").hex()
    errata_h = fingerprint_str("Voltage spike tolerance is 32V.").hex()

    # Backward-clean YAML when relations omitted
    plain_path, _ = write_wiki_card(
        wiki_dir,
        "plain-card",
        "Plain Card",
        "No relations.",
        sources=[WikiCardSource("spec.md", 2, 2, spec_h)],
    )
    plain_raw = plain_path.read_text(encoding="utf-8")
    plain_meta = yaml.safe_load(plain_raw[4 : plain_raw.index("\n---\n", 4)])
    assert "relations" not in plain_meta
    assert parse_wiki_card(plain_path, wiki_dir).relations == ()

    rels = (
        WikiCardRelation("implements", "spec.md", 2, 2, spec_h),
        WikiCardRelation("supersedes", "v1.md", 2, 2, v1_h),
        WikiCardRelation("contradicts", "errata.md", 2, 2, errata_h),
    )
    card_path, wrote1 = write_wiki_card(
        wiki_dir,
        "typed-card",
        "Typed Card",
        "Cross-document provenance-locked card.",
        sources=[WikiCardSource("spec.md", 2, 2, spec_h)],
        relations=rels,
    )
    assert wrote1 is True
    _, wrote2 = write_wiki_card(
        wiki_dir,
        "typed-card",
        "Typed Card",
        "Cross-document provenance-locked card.",
        sources=[WikiCardSource("spec.md", 2, 2, spec_h)],
        relations=rels,
    )
    assert wrote2 is False

    parsed = parse_wiki_card(card_path, wiki_dir)
    assert parsed.relations == rels
    assert validate_wiki_card(parsed, corpus_dir, wiki_dir) == parsed
    cfg = make_test_config(tmp_path, wiki_root=wiki_dir)
    assert lint_wiki(cfg).ok is True

    listed = {item["slug"]: item for item in list_wiki_cards(wiki_dir)}
    assert "relations" not in listed["plain-card"]
    assert len(listed["typed-card"]["relations"]) == 3

    # Reject wiki:-to-wiki:, raw:, traversal, invalid relation type, and empty source_hash
    for bad_rel, err_re in (
        (WikiCardRelation("supersedes", "wiki:other.md", 1, 1, spec_h), "wiki:"),
        (WikiCardRelation("implements", "raw:note.md", 1, 1, spec_h), "raw:"),
        (WikiCardRelation("contradicts", "../escape.md", 1, 1, spec_h), "relative primary"),
        (WikiCardRelation("mentions", "spec.md", 1, 1, spec_h), "invalid 'relation'"),
        (WikiCardRelation("implements", "spec.md", 1, 1, ""), "source_hash"),
    ):
        with pytest.raises(ValueError, match=err_re):
            render_wiki_card("Bad", "Body", relations=[bad_rel])
        with pytest.raises(ValueError, match=err_re):
            write_wiki_card(wiki_dir, "bad-rel", "Bad", "Body", relations=[bad_rel])
        with pytest.raises(ValueError, match=err_re):
            validate_wiki_card(
                WikiCard("bad-rel", "bad-rel.md", "Bad", "Body", (), relations=(bad_rel,)),
            )

    wiki_target_yaml = wiki_dir / "yaml-wiki-rel.md"
    wiki_target_yaml.write_text(
        "---\nkind: note\nstale: false\nsources: []\n"
        f"relations:\n  - relation: supersedes\n    rel_path: wiki:plain-card.md\n"
        f"    start_line: 1\n    end_line: 1\n    source_hash: {spec_h}\n---\n\n# Bad\n\nBody.\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="wiki:"):
        parse_wiki_card(wiki_target_yaml, wiki_dir)
    wiki_target_yaml.unlink()

    # find_stale_card_sources also rejects manual wiki: relation on an unparsed WikiCard
    manual_wiki_rel = WikiCard(
        "manual",
        "manual.md",
        "Manual",
        "Body",
        (),
        relations=(WikiCardRelation("supersedes", "wiki:plain-card.md", 1, 1, spec_h),),
    )
    assert find_stale_card_sources(manual_wiki_rel, corpus_dir, wiki_dir)

    # Same-size preserved-mtime edit on relation target triggers drift across lint & validate_wiki_card
    orig_stat = errata_file.stat()
    new_errata = "Voltage spike tolerance is 48V."
    assert len(new_errata) == len("Voltage spike tolerance is 32V.")
    errata_file.write_text(f"# Errata\n{new_errata}\n", encoding="utf-8")
    os.utime(errata_file, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))

    stale_items = find_stale_card_sources(parsed, corpus_dir, wiki_dir)
    assert len(stale_items) == 1 and stale_items[0][0] == rels[2]
    assert "contradicts" in stale_items[0][1]
    with pytest.raises(YawRuntimeError) as exc_drift:
        validate_wiki_card(parsed, corpus_dir, wiki_dir)
    assert exc_drift.value.code == "CONSISTENCY_ERROR"

    drift_report = lint_wiki(cfg)
    assert drift_report.ok is False
    assert drift_report.stale_cards == ("typed-card.md",)
    assert any(i.code == "STALE_SOURCE" and "contradicts" in i.detail for i in drift_report.issues)

    hp_typed = HydratedPassage(ChunkPointer(99, "wiki:typed-card.md", "wh", 1, 6, title="Typed Card"), "Body", 0.9)
    verified_drift = verify_wiki_passages_freshness((hp_typed,), corpus_dir, wiki_dir)
    assert verified_drift[0].stale_on_disk is True and verified_drift[0].text == ""


def test_scout_rank_6_20_previews_and_novelty_admission_gate(tmp_path: Path) -> None:
    # 1. format_scout_passages compact previews for ranks 1-5 and ranks 6-20
    top5 = [
        HydratedPassage(
            ChunkPointer(i, f"top_{i}.md", f"h{i}", 1, 2, title=f"Top {i}"),
            f"Top {i} " + ("x" * 400),
            1.0 - i * 0.05,
        )
        for i in range(1, 6)
    ]
    tail = [
        HydratedPassage(
            ChunkPointer(i, f"tail_{i}.md", f"h{i}", 1, 2, title=f"Tail {i}"),
            f"Tail {i} " + ("y" * 300),
            0.5 - i * 0.01,
        )
        for i in range(6, 9)
    ]
    titles = {hp.pointer.chunk_id: hp.pointer.title for hp in (*top5, *tail)}
    rendered = format_scout_passages(top5, source_titles=titles, tail_passages=tail)
    assert "Ranks 1-5:" in rendered
    assert "Ranks 6-20:" in rendered
    assert "[chunk_id=1]" in rendered and "[chunk_id=8]" in rendered
    assert "..." in rendered
    assert len(rendered) < sum(len(hp.text) for hp in (*top5, *tail))

    # 2. Real SQLite + CitationGraph novelty admission gate
    corpus_dir = tmp_path / "corpus"
    wiki_dir = tmp_path / "wiki"
    corpus_dir.mkdir(parents=True)
    wiki_dir.mkdir(parents=True)

    # doc_a mentions Beta Relay -> connected to doc_b; doc_c & doc_d are unconnected
    (corpus_dir / "doc_a.md").write_text("# Alpha Hub\nAlpha Hub routes power through Beta Relay.\n", encoding="utf-8")
    (corpus_dir / "doc_b.md").write_text("# Beta Relay\nBeta Relay stabilizes secondary current.\n", encoding="utf-8")
    (corpus_dir / "doc_c.md").write_text("# Gamma Valve\nGamma Valve seals xenon manifold.\n", encoding="utf-8")
    (corpus_dir / "doc_d.md").write_text("# Delta Sensor\nDelta Sensor logs cryogenic drift.\n", encoding="utf-8")
    write_wiki_card(wiki_dir, "existing", "Existing Wiki", "Existing wiki card note.")

    cfg = make_test_config(tmp_path, wiki_root=wiki_dir, chunk_size=400, chunk_overlap=0, min_chunk_size=10)
    session = start_pipeline(cfg, embed_fn=_topic_embed, live=False)
    try:
        update_pipeline_once(session)
    finally:
        close_pipeline(session)

    assert cfg.db_path is not None
    with contextlib.closing(open_readonly_db(cfg.db_path)) as conn:
        idx = build_retrieval_index(
            conn, expected_embedding_model=cfg.embedding_model, expected_task_mode=cfg.embedding_task_mode
        )
        cid_by_rel = {idx.rel_path_at(p): int(idx.chunk_ids[p]) for p in range(idx.size)}
        cid_a = cid_by_rel["doc_a.md"]
        cid_b = cid_by_rel["doc_b.md"]
        cid_c = cid_by_rel["doc_c.md"]
        cid_d = cid_by_rel["doc_d.md"]
        cid_w = cid_by_rel["wiki:existing.md"]

        pass1_top5_ids = (cid_a, cid_b, cid_c)

        # Redundant top-5 single-doc recap -> reject / ABSTAIN
        assert passes_scout_novelty_gate((cid_a,), pass1_top5_ids, index=idx) is False
        # Redundant top-5 connected pair (doc_a -> doc_b already in CitationGraph) -> reject / ABSTAIN
        assert passes_scout_novelty_gate((cid_a, cid_b), pass1_top5_ids, index=idx) is False
        # Citing only a wiki: chunk outside top-5 does NOT count as a primary chunk -> reject / ABSTAIN
        assert passes_scout_novelty_gate((cid_w,), pass1_top5_ids, index=idx) is False
        # Citing >= 1 primary chunk outside Pass-1 top-5 (rank 6..20 doc_d) -> PASS
        assert passes_scout_novelty_gate((cid_d,), pass1_top5_ids, index=idx) is True
        # Bridging >= 2 unconnected primary docs in CitationGraph (doc_a + doc_c) -> PASS
        assert passes_scout_novelty_gate((cid_a, cid_c), pass1_top5_ids, index=idx) is True

        hp_a = HydratedPassage(ChunkPointer(cid_a, "doc_a.md", "", 1, 2, title="Alpha Hub"), "Alpha Hub", 0.9)
        hp_b = HydratedPassage(ChunkPointer(cid_b, "doc_b.md", "", 1, 2, title="Beta Relay"), "Beta Relay", 0.8)
        hp_c = HydratedPassage(ChunkPointer(cid_c, "doc_c.md", "", 1, 2, title="Gamma Valve"), "Gamma Valve", 0.7)
        hp_d = HydratedPassage(ChunkPointer(cid_d, "doc_d.md", "", 1, 2, title="Delta Sensor"), "Delta Sensor", 0.4)
        src_titles = {cid_a: "Alpha Hub", cid_b: "Beta Relay", cid_c: "Gamma Valve", cid_d: "Delta Sensor"}

        recap_pred = dspy.Prediction(
            slug="redundant-recap",
            pref_label="Redundant Recap",
            alt_labels="none",
            related_titles="Alpha Hub, Beta Relay",
            kind="synthesis",
            body=f"Alpha [chunk_id={cid_a}] connects to Beta [chunk_id={cid_b}].",
        )
        assert evaluate_scout_prediction(
            recap_pred,
            (hp_a, hp_b, hp_c),
            tail_passages=(hp_d,),
            source_titles=src_titles,
            pass1_top5_ids=pass1_top5_ids,
            index=idx,
        ) == (None, "abstain")

        tail_pred = dspy.Prediction(
            slug="tail-discovery",
            pref_label="Tail Discovery",
            alt_labels="cryogenic drift",
            related_titles="Alpha Hub, Delta Sensor",
            kind="synthesis",
            body=f"Alpha [chunk_id={cid_a}] pairs with Delta [chunk_id={cid_d}].",
        )
        tail_res, tail_reason = evaluate_scout_prediction(
            tail_pred,
            (hp_a, hp_b, hp_c),
            tail_passages=(hp_d,),
            source_titles=src_titles,
            pass1_top5_ids=pass1_top5_ids,
            index=idx,
        )
        assert tail_reason == "ok" and tail_res is not None and tail_res[4] == (cid_a, cid_d)

        bridge_pred = dspy.Prediction(
            slug="unconnected-bridge",
            pref_label="Alpha Gamma Bridge",
            alt_labels="xenon seal",
            related_titles="Alpha Hub, Gamma Valve",
            kind="synthesis",
            body=f"Alpha [chunk_id={cid_a}] bridges Gamma [chunk_id={cid_c}].",
        )
        bridge_res, bridge_reason = evaluate_scout_prediction(
            bridge_pred,
            (hp_a, hp_b, hp_c),
            source_titles=src_titles,
            pass1_top5_ids=pass1_top5_ids,
            index=idx,
        )
        assert bridge_reason == "ok" and bridge_res is not None and bridge_res[4] == (cid_a, cid_c)

        # End-to-end synthesize_scout_card with tail_passages + pass1_top5_ids
        replies = iter(
            [
                {
                    "slug": "redundant-recap",
                    "pref_label": "Redundant Recap",
                    "alt_labels": "none",
                    "related_titles": "Alpha Hub, Beta Relay",
                    "kind": "synthesis",
                    "body": f"Alpha [chunk_id={cid_a}] and Beta [chunk_id={cid_b}].",
                },
                {
                    "slug": "rank6-bridge",
                    "pref_label": "Rank 6 Bridge",
                    "alt_labels": "cryogenic sensor",
                    "related_titles": "Delta Sensor",
                    "kind": "concept",
                    "body": f"Delta Sensor logs drift [chunk_id={cid_d}].",
                },
            ]
        )

        def _scout_responder(_turn: int, _payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            return 200, tool_reply("Submit", [{"name": "submit", "args": next(replies)}])

        with _wire_server(chat_responder=_scout_responder) as (_srv, state):
            lm_cfg = make_test_config(tmp_path, base_url=state["base_url"], qa_model="openai/mock-scout")
            lm = create_lm(lm_cfg)
            assert (
                synthesize_scout_card(
                    "Alpha Beta?",
                    (hp_a, hp_b, hp_c),
                    lm,
                    tail_passages=(hp_d,),
                    source_titles=src_titles,
                    pass1_top5_ids=pass1_top5_ids,
                    index=idx,
                )
                is None
            )
            accepted = synthesize_scout_card(
                "Delta drift?",
                (hp_a, hp_b, hp_c),
                lm,
                tail_passages=(hp_d,),
                source_titles=src_titles,
                pass1_top5_ids=pass1_top5_ids,
                index=idx,
            )
            assert accepted is not None and accepted[0] == "rank6-bridge" and accepted[4] == (cid_d,)
            assert "Ranks 6-20:" in json.dumps(state["chat_requests"][1])


def test_compiled_scout_bundled_vs_local_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.resources

    pkg_dir = tmp_path / "bundled_yaw"
    pkg_dir.mkdir(parents=True)
    bundled_path = pkg_dir / "compiled_scout.json"
    local_path = tmp_path / ".yaw" / "compiled_scout.json"
    local_path.parent.mkdir(parents=True)

    p_bundled = build_scout_predictor(use_bundled=False)
    assert p_bundled.react.signature is not None
    p_bundled.react.signature = p_bundled.react.signature.with_instructions("BUNDLED_SCOUT_INSTR")
    p_bundled.save(str(bundled_path))

    p_local = build_scout_predictor(use_bundled=False)
    assert p_local.react.signature is not None
    p_local.react.signature = p_local.react.signature.with_instructions("LOCAL_SCOUT_INSTR")
    p_local.save(str(local_path))

    orig_files = importlib.resources.files

    def _mock_files(package: str) -> Any:
        return pkg_dir if package == "yaw" else orig_files(package)

    monkeypatch.setattr(importlib.resources, "files", _mock_files)

    # Missing local override -> loads bundled default weights
    missing_local = tmp_path / ".yaw" / "missing_scout.json"
    target_pred = build_scout_predictor(use_bundled=False)
    assert load_compiled_scout(target_pred, missing_local) == "bundled"
    assert target_pred.react.signature is not None
    assert target_pred.react.signature.instructions == "BUNDLED_SCOUT_INSTR"
    assert target_pred.get_lm() is None

    pred_from_bundled = build_scout_predictor(artifact_path=missing_local)
    assert pred_from_bundled.react.signature is not None
    assert pred_from_bundled.react.signature.instructions == "BUNDLED_SCOUT_INSTR"

    # Present local .yaw/compiled_scout.json -> takes automatic precedence over bundled
    assert load_compiled_scout(target_pred, local_path) == "local"
    assert target_pred.react.signature.instructions == "LOCAL_SCOUT_INSTR"
    pred_from_local = build_scout_predictor(artifact_path=local_path)
    assert pred_from_local.react.signature is not None
    assert pred_from_local.react.signature.instructions == "LOCAL_SCOUT_INSTR"

    # use_bundled=False ignores bundled weights when local is missing
    uncompiled = build_scout_predictor(artifact_path=missing_local, use_bundled=False)
    assert load_compiled_scout(uncompiled, missing_local, use_bundled=False) is None
    assert uncompiled.react.signature is not None
    assert uncompiled.react.signature.instructions not in ("BUNDLED_SCOUT_INSTR", "LOCAL_SCOUT_INSTR")


def test_should_queue_scout_normalizes_diacritics_in_facet_deficit() -> None:
    from yaw.retrieval import RetrievalIndex, SearchResult, empty_retrieval_index

    base = empty_retrieval_index()
    idx = RetrievalIndex(
        chunk_ids=np.arange(1, 21, dtype=np.int64),
        path_idx=np.arange(20, dtype=np.uint32),
        distinct_paths=tuple(f"doc_{i}.md" for i in range(20)),
        start_line=np.ones(20, dtype=np.int32),
        end_line=np.ones(20, dtype=np.int32),
        char_start=np.zeros(20, dtype=np.int32),
        char_end=np.ones(20, dtype=np.int32),
        ast_island_start=np.ones(20, dtype=np.int32),
        ast_island_end=np.ones(20, dtype=np.int32),
        dim=base.dim,
        mean_vec=base.mean_vec,
        d_eff=16.0,
        codes=base.codes,
        ip_norm=base.ip_norm,
        rotator=base.rotator,
        doc_titles=base.doc_titles,
        title_by_first_word=base.title_by_first_word,
        citation_graph=base.citation_graph,
        diffusion_ops=base.diffusion_ops,
        vocab_doc_cache={"cafe": 2, "naivete": 2, "telemetry": 10},
    )
    sr = SearchResult(
        ranked=((1, 1.0),),
        log_bf=4.0,
        max_chunk_score=1.0,
        top1_cosine=0.9,
        d_eff=16.0,
        n_candidates=1,
        coverage=1.0,
    )
    hp = HydratedPassage(ChunkPointer(1, "doc_0.md", "h0", 1, 1, title="Doc 0"), "Telemetry baseline only.", 1.0)
    # Missing folded 'cafe' / 'naivete' -> triggers facet deficit against vocab_doc_cache
    assert should_queue_scout(sr, (hp,), query="Café naïve telemetry", index=idx) is True
    # Covered diacritic/ascii tokens satisfy facet check
    hp_cov = HydratedPassage(
        ChunkPointer(1, "doc_0.md", "h0", 1, 1, title="Doc 0"), "Cafe naivete telemetry covered.", 1.0
    )
    assert should_queue_scout(sr, (hp_cov,), query="Café naïveté telemetry", index=idx) is False
