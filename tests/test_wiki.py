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
from tests.wire_replay import make_test_config, start_wire_replay_server, topic_embed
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
    WikiCardSource,
    build_scout_predictor,
    create_lm,
    is_fresh_passage,
    is_ignored_wiki_rel,
    lint_wiki,
    list_wiki_cards,
    parse_wiki_card,
    read_wiki_card,
    render_wiki_card,
    should_queue_scout,
    synthesize_scout_card,
    validate_wiki_slug,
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
    assert (
        should_queue_scout(
            SearchResult(((101, 1.2),), 2.5, 1.2, 0.7, 8.0, 2, coverage=0.3, next_candidates=((102, 0.9),)),
            [hp],
        )
        is True
    )
    assert (
        should_queue_scout(
            SearchResult(((101, 1.2),), 2.5, 1.2, 0.7, 8.0, 2, coverage=0.8, next_candidates=((102, 0.9),)),
            [hp],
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
                "body": "Grounded summary.",
            },
        ]
    )

    def _format_reply(fields: dict[str, str], req_payload: dict[str, Any]) -> str:
        resp_fmt = req_payload.get("response_format")
        if isinstance(resp_fmt, dict) and resp_fmt.get("type") == "json_object":
            return json.dumps(fields)
        sys_prompt = "\n".join(str(m.get("content", "")) for m in req_payload.get("messages", []))
        if "<slug>" in sys_prompt:
            return (
                f"<slug>{fields['slug']}</slug>\n"
                f"<pref_label>{fields['pref_label']}</pref_label>\n"
                f"<alt_labels>{fields['alt_labels']}</alt_labels>\n"
                f"<related_titles>{fields['related_titles']}</related_titles>\n"
                f"<kind>{fields['kind']}</kind>\n"
                f"<body>{fields['body']}</body>\n"
            )
        return (
            f"[[ ## slug ## ]]\n{fields['slug']}\n"
            f"[[ ## pref_label ## ]]\n{fields['pref_label']}\n"
            f"[[ ## alt_labels ## ]]\n{fields['alt_labels']}\n"
            f"[[ ## related_titles ## ]]\n{fields['related_titles']}\n"
            f"[[ ## kind ## ]]\n{fields['kind']}\n"
            f"[[ ## body ## ]]\n{fields['body']}\n"
            "[[ ## completed ## ]]\n"
        )

    def _chat_responder(_turn: int, req_payload: dict[str, Any]) -> tuple[int, str]:
        return 200, _format_reply(next(card_replies), req_payload)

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
        assert "Grounded summary. [chunk_id=101]" in auto_attached[2]
        assert "**Aliases (`skos:altLabel`):** rover alias" in auto_attached[2]
        assert "**Related (`skos:related`):** Alpha" in auto_attached[2]
        assert "Hallucinated Doc Title" not in auto_attached[2]

    # build_scout_predictor validates schema and clears embedded LM via .set_lm(None)
    fresh_pred = build_scout_predictor(artifact_path=tmp_path / "missing_scout.json")
    assert isinstance(fresh_pred, dspy.Predict)
    fresh_pred.set_lm(dspy.LM("openai/obsolete-scout", api_base="http://127.0.0.1:1/v1"))
    saved_scout = tmp_path / "compiled_scout.json"
    fresh_pred.save(str(saved_scout))
    loaded_pred = build_scout_predictor(artifact_path=saved_scout)
    assert loaded_pred.lm is None

    bad_json = tmp_path / "bad_scout.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(YawRuntimeError) as exc_bad_json:
        build_scout_predictor(artifact_path=bad_json)
    assert exc_bad_json.value.code == "INVALID_INPUT"

    bad_schema = tmp_path / "bad_scout_schema.json"
    bad_schema.write_text(json.dumps({"react": {}}), encoding="utf-8")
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

    def _mixed_responder(_turn: int, req_payload: dict[str, Any]) -> tuple[int, str]:
        fields = {
            "slug": "fresh-only-card",
            "pref_label": "Fresh Only Card",
            "alt_labels": "fresh rover, solid state",
            "related_titles": "Fresh",
            "kind": "concept",
            "body": "Fresh rover synthesis [chunk_id=103].",
        }
        if isinstance(req_payload.get("response_format"), dict):
            return 200, json.dumps(fields)
        if "<slug>" in "\n".join(str(m.get("content", "")) for m in req_payload.get("messages", [])):
            return 200, (
                f"<slug>{fields['slug']}</slug>\n"
                f"<pref_label>{fields['pref_label']}</pref_label>\n"
                f"<alt_labels>{fields['alt_labels']}</alt_labels>\n"
                f"<related_titles>{fields['related_titles']}</related_titles>\n"
                f"<kind>{fields['kind']}</kind>\n"
                f"<body>{fields['body']}</body>\n"
            )
        return 200, (
            f"[[ ## slug ## ]]\n{fields['slug']}\n"
            f"[[ ## pref_label ## ]]\n{fields['pref_label']}\n"
            f"[[ ## alt_labels ## ]]\n{fields['alt_labels']}\n"
            f"[[ ## related_titles ## ]]\n{fields['related_titles']}\n"
            f"[[ ## kind ## ]]\n{fields['kind']}\n"
            f"[[ ## body ## ]]\n{fields['body']}\n"
            "[[ ## completed ## ]]"
        )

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

    def _responder(_turn: int, req_payload: dict[str, Any]) -> tuple[int, str]:
        fields = next(card_payloads)
        if isinstance(req_payload.get("response_format"), dict):
            return 200, json.dumps(fields)
        sys_prompt = "\n".join(str(m.get("content", "")) for m in req_payload.get("messages", []))
        if "<slug>" in sys_prompt:
            return 200, (
                f"<slug>{fields['slug']}</slug>\n"
                f"<pref_label>{fields['pref_label']}</pref_label>\n"
                f"<alt_labels>{fields['alt_labels']}</alt_labels>\n"
                f"<related_titles>{fields['related_titles']}</related_titles>\n"
                f"<kind>{fields['kind']}</kind>\n"
                f"<body>{fields['body']}</body>\n"
            )
        return 200, (
            f"[[ ## slug ## ]]\n{fields['slug']}\n"
            f"[[ ## pref_label ## ]]\n{fields['pref_label']}\n"
            f"[[ ## alt_labels ## ]]\n{fields['alt_labels']}\n"
            f"[[ ## related_titles ## ]]\n{fields['related_titles']}\n"
            f"[[ ## kind ## ]]\n{fields['kind']}\n"
            f"[[ ## body ## ]]\n{fields['body']}\n"
            "[[ ## completed ## ]]"
        )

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
