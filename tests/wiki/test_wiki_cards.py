"""Tests for wiki card rendering, parsing, dual-root CocoIndex indexing, and typed provenance."""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from cocoindex.connectorkits.fingerprint import fingerprint_str
from numpy.typing import NDArray

import yaw.wiki as yaw_wiki
from tests.wiki.wiki_helpers import topic_embed_32 as _topic_embed
from tests.wire_replay import make_test_config
from yaw.core import (
    ChunkPointer,
    HydratedPassage,
    YawConfig,
    YawRuntimeError,
    format_query_for_embedding,
)
from yaw.pipeline import build_wiki_path_matcher, close_pipeline, start_pipeline, update_pipeline_once
from yaw.retrieval import (
    build_retrieval_index,
    expand_citation_neighbors,
    hydrate_ranked_passages,
    open_readonly_db,
    search_index,
)
from yaw.wiki import (
    WikiCard,
    WikiCardRelation,
    WikiCardSource,
    find_stale_card_sources,
    is_ignored_wiki_rel,
    lint_wiki,
    list_wiki_cards,
    parse_wiki_card,
    read_wiki_card,
    render_wiki_card,
    validate_wiki_card,
    validate_wiki_slug,
    verify_wiki_passages_freshness,
    write_raw_note,
    write_wiki_card,
)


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
        ".md",
        "sub/.md",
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


def test_tmp_exclusions_across_matcher_cards_pipeline_and_malformed_yaml(
    tmp_path: Path, wiki_cards_lint_snapshot: YawConfig
) -> None:
    matcher = build_wiki_path_matcher()
    for excluded_rel in ("draft.tmp.md", "sub/draft.tmp.md", "dir.tmp/card.md", "a/dir.tmp/card.md", ".hidden/card.md"):
        assert is_ignored_wiki_rel(Path(excluded_rel).parts) is True
        assert matcher.is_file_included(Path(excluded_rel)) is False
    for kept_rel in ("card.md", "topic/rover-notes.md"):
        assert is_ignored_wiki_rel(Path(kept_rel).parts) is False
        assert matcher.is_file_included(Path(kept_rel)) is True

    assert wiki_cards_lint_snapshot.db_path is not None and wiki_cards_lint_snapshot.wiki_root is not None
    with contextlib.closing(open_readonly_db(wiki_cards_lint_snapshot.db_path)) as conn:
        wiki_rels = [
            str(r[0])
            for r in conn.execute("SELECT rel_path FROM chunks WHERE rel_path LIKE 'wiki:%' ORDER BY rel_path")
        ]
    assert wiki_rels == ["wiki:sync-note.md", "wiki:valid.md"]
    assert [item["slug"] for item in list_wiki_cards(wiki_cards_lint_snapshot.wiki_root)] == ["sync-note", "valid"]
    assert lint_wiki(wiki_cards_lint_snapshot).cards_checked == 2

    broken_wiki = tmp_path / "broken_wiki"
    broken_wiki.mkdir(parents=True)
    (broken_wiki / "broken.md").write_text("---\nkind: [unterminated\n---\n\n# Broken\n", encoding="utf-8")
    with pytest.raises(YawRuntimeError) as exc_cons:
        list_wiki_cards(broken_wiki)
    assert exc_cons.value.code == "CONSISTENCY_ERROR"

    lint_report = lint_wiki(
        make_test_config(tmp_path, corpus_root=wiki_cards_lint_snapshot.corpus_root, wiki_root=broken_wiki)
    )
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
    assert (raw_dir / "sessions" / ".gitignore").read_text(encoding="utf-8") == "*\n"

    # Custom non-.yaw raw_root sessions/ notes are also gitignored via sessions/.gitignore
    custom_repo = tmp_path / "custom_repo"
    custom_raw = custom_repo / "notes_raw"
    custom_note, custom_wrote = write_raw_note(
        custom_raw,
        "sessions/custom-1",
        "Custom Session",
        "Verified custom raw_root session note.",
        kind="session",
    )
    assert custom_wrote is True
    assert (custom_raw / "sessions" / ".gitignore").read_text(encoding="utf-8") == "*\n"
    git_bin = shutil.which("git")
    assert git_bin is not None
    subprocess.run([git_bin, "init", str(custom_repo)], check=True, capture_output=True)
    chk_custom = subprocess.run(
        [git_bin, "-C", str(custom_repo), "check-ignore", "-q", str(custom_note.relative_to(custom_repo))],
        check=False,
        capture_output=True,
    )
    assert chk_custom.returncode == 0
    # Corrupted sessions/.gitignore is repaired even when note already matches
    (custom_raw / "sessions" / ".gitignore").write_text("# tampered\n", encoding="utf-8")
    _, custom_wrote_dup = write_raw_note(
        custom_raw,
        "sessions/custom-1",
        "Custom Session",
        "Verified custom raw_root session note.",
        kind="session",
    )
    assert custom_wrote_dup is False
    assert (custom_raw / "sessions" / ".gitignore").read_text(encoding="utf-8") == "*\n"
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


def test_compact_flow_yaml_and_commonmark_sources_compilation(tmp_path: Path) -> None:
    from yaw.wiki import format_markdown_sources_section, rewrite_chunk_citations_to_source_refs

    wiki_dir = tmp_path / "wiki"
    wiki_dir.mkdir()
    src_a = WikiCardSource("alpha.md", 1, 3, "h_alpha")
    src_b = WikiCardSource("beta.md", 2, 4, "h_beta")
    rewritten = rewrite_chunk_citations_to_source_refs("Claim [chunk_id=202, chunk_id=101].", {101: 1, 202: 2})
    assert rewritten == "Claim [1] [2]."
    assert rewrite_chunk_citations_to_source_refs("Claim [chunk_id=202, 101].", {101: 1, 202: 2}) == "Claim [1] [2]."
    assert (
        rewrite_chunk_citations_to_source_refs(
            "Claim [chunk_id=101; 202] and [chunk_id=101; chunk_id=202].",
            {101: 1, 202: 2},
        )
        == "Claim [1] [2] and [1] [2]."
    )
    sources_sec = format_markdown_sources_section((src_a, src_b), {"alpha.md": "Alpha Spec", "beta.md": ""})
    assert sources_sec == '## Sources\n[1]: alpha.md#L1-L3 "Alpha Spec"\n[2]: beta.md#L2-L4'

    # Duplicate sources & relations collapse while write_wiki_card stays idempotent without double ## Sources
    card_path, wrote1 = write_wiki_card(
        wiki_dir,
        "bridge-card",
        "Bridge Card",
        "## Facts\n- Claim links [chunk_id=101] and [chunk_id=202].",
        sources=(src_a, src_b, src_a),
        source_chunk_map={101: 1, 202: 2},
        source_titles={"alpha.md": "Alpha Spec", "beta.md": "Beta Spec"},
    )
    assert wrote1 is True
    raw = card_path.read_text(encoding="utf-8")
    assert "- {rel_path: alpha.md, start_line: 1, end_line: 3, source_hash: h_alpha}" in raw
    assert raw.count("rel_path: alpha.md") == 1
    assert "[chunk_id=" not in raw
    assert "Claim links [1] and [2]." in raw
    assert raw.count("## Sources") == 1
    assert '[1]: alpha.md#L1-L3 "Alpha Spec"' in raw
    assert '[2]: beta.md#L2-L4 "Beta Spec"' in raw

    _, wrote2 = write_wiki_card(
        wiki_dir,
        "bridge-card",
        "Bridge Card",
        "## Facts\n- Claim links [chunk_id=101] and [chunk_id=202].",
        sources=(src_a, src_b, src_a),
        source_chunk_map={101: 1, 202: 2},
        source_titles={"alpha.md": "Alpha Spec", "beta.md": "Beta Spec"},
    )
    assert wrote2 is False
    parsed = parse_wiki_card(card_path, wiki_dir)
    assert parsed.sources == (src_a, src_b)
    assert parsed.body.count("## Sources") == 1
