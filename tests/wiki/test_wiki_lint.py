"""Tests for strictly read-only wiki fingerprint linting and read-time staleness detection."""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
from typing import Any

import pytest
from cocoindex.connectorkits.fingerprint import fingerprint_str

from tests.wiki.wiki_helpers import topic_embed_32 as _topic_embed
from tests.wiki.wiki_helpers import wire_server as _wire_server
from tests.wire_replay import make_test_config, tool_reply
from yaw.core import (
    ChunkPointer,
    HydratedPassage,
    YawRuntimeError,
)
from yaw.pipeline import close_pipeline, start_pipeline, update_pipeline_once
from yaw.retrieval import (
    SearchResult,
    build_retrieval_index,
    open_readonly_db,
    verify_source_fingerprint,
)
from yaw.wiki import (
    WikiCardRelation,
    WikiCardSource,
    create_lm,
    find_stale_card_sources,
    lint_wiki,
    parse_wiki_card,
    should_queue_scout,
    synthesize_scout_card,
    verify_wiki_passages_freshness,
    write_wiki_card,
)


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


def test_wiki_card_synced_returns_false_during_chunk_id_reload_race(tmp_path: Path) -> None:
    import yaw.runtime.wiki_ops as rt_wiki_ops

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
    assert rt_wiki_ops.is_wiki_card_synced(cfg.db_path, stale_index, "wiki:sync-note.md", corpus_dir, wiki_dir) is True

    # Rewrite wiki card so SQLite chunks get new chunk_ids while stale_index still holds the old ones.
    write_wiki_card(wiki_dir, "sync-note", "Sync Note", "Updated wiki card body with new calibration details.")
    session2 = start_pipeline(cfg, embed_fn=_topic_embed, live=False)
    try:
        update_pipeline_once(session2)
    finally:
        close_pipeline(session2)

    assert rt_wiki_ops.is_wiki_card_synced(cfg.db_path, stale_index, "wiki:sync-note.md", corpus_dir, wiki_dir) is False
    with contextlib.closing(open_readonly_db(cfg.db_path)) as ro2:
        fresh_index = build_retrieval_index(ro2)
    assert rt_wiki_ops.is_wiki_card_synced(cfg.db_path, fresh_index, "wiki:sync-note.md", corpus_dir, wiki_dir) is True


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
