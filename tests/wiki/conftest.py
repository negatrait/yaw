"""Session-scoped pre-indexed real-substrate fixtures for tests/wiki/."""

from __future__ import annotations

import pytest

from tests.wiki.wiki_helpers import scout_topic_embed, topic_embed_32
from tests.wire_replay import make_test_config
from yaw.core import YawConfig
from yaw.pipeline import close_pipeline, start_pipeline, update_pipeline_once
from yaw.wiki import write_wiki_card


@pytest.fixture(scope="session")
def wiki_scout_snapshot(tmp_path_factory: pytest.TempPathFactory) -> YawConfig:
    """Return a pre-indexed read-only workspace shared by scout gating and Gold Digger tests."""
    root = tmp_path_factory.mktemp("wiki_scout_snapshot")
    corpus_dir = root / "corpus"
    wiki_dir = root / "wiki"
    corpus_dir.mkdir(parents=True)
    wiki_dir.mkdir(parents=True)

    # Corpus docs for FTS5 selectivity checks
    (corpus_dir / "target.md").write_text(
        "# Obsidian Telemetry\nObsidian telemetry beacon transmits calibrated xenon pressure readings.\n",
        encoding="utf-8",
    )
    for i in range(10):
        (corpus_dir / f"bg_{i}.md").write_text(
            f"# Archive Ledger {i}\nUnrelated warehouse mineral manifest record {i}.\n",
            encoding="utf-8",
        )

    # Corpus + wiki docs for novelty admission gate checks
    (corpus_dir / "doc_a.md").write_text("# Alpha Hub\nAlpha Hub routes power through Beta Relay.\n", encoding="utf-8")
    (corpus_dir / "doc_b.md").write_text("# Beta Relay\nBeta Relay stabilizes secondary current.\n", encoding="utf-8")
    (corpus_dir / "doc_c.md").write_text("# Gamma Valve\nGamma Valve seals xenon manifold.\n", encoding="utf-8")
    (corpus_dir / "doc_d.md").write_text("# Delta Sensor\nDelta Sensor logs cryogenic drift.\n", encoding="utf-8")
    write_wiki_card(wiki_dir, "existing", "Existing Wiki", "Existing wiki card note.")

    # Corpus docs for Gold Digger multi-hop checks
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

    cfg = make_test_config(root, wiki_root=wiki_dir, chunk_size=400, chunk_overlap=0, min_chunk_size=10)
    session = start_pipeline(cfg, embed_fn=scout_topic_embed, live=False)
    try:
        update_pipeline_once(session)
    finally:
        close_pipeline(session)
    return cfg


@pytest.fixture(scope="session")
def wiki_cards_lint_snapshot(tmp_path_factory: pytest.TempPathFactory) -> YawConfig:
    """Return a pre-indexed workspace with valid cards, temp exclusions, and sync-note."""
    root = tmp_path_factory.mktemp("wiki_cards_lint_snapshot")
    corpus_dir = root / "corpus"
    wiki_dir = root / "wiki"
    corpus_dir.mkdir(parents=True)
    wiki_dir.mkdir(parents=True)

    (corpus_dir / "base.md").write_text("# Base\nCobalt lunar rover.\n", encoding="utf-8")
    (corpus_dir / "note.md").write_text("# Source Note\nInitial source line.\n", encoding="utf-8")
    (wiki_dir / "draft.tmp.md").write_text("# Draft\nShould be ignored.\n", encoding="utf-8")
    (wiki_dir / "sub").mkdir()
    (wiki_dir / "sub" / "draft.tmp.md").write_text("# Sub Draft\nShould be ignored.\n", encoding="utf-8")
    (wiki_dir / "a" / "dir.tmp").mkdir(parents=True)
    (wiki_dir / "a" / "dir.tmp" / "card.md").write_text("# Tmp Dir\nShould be ignored.\n", encoding="utf-8")
    write_wiki_card(wiki_dir, "valid", "Valid Card", "Cobalt lunar rover summary.")
    write_wiki_card(wiki_dir, "sync-note", "Sync Note", "Initial wiki card body text.")

    cfg = make_test_config(root, wiki_root=wiki_dir, chunk_size=400, chunk_overlap=40, min_chunk_size=20)
    session = start_pipeline(cfg, embed_fn=topic_embed_32, live=False)
    try:
        update_pipeline_once(session)
    finally:
        close_pipeline(session)
    return cfg
