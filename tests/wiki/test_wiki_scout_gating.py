"""Tests for Scout cue gating, novelty admission, formatting, and compiled weight precedence."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any

import dspy
import numpy as np
import pytest

import yaw.wiki as yaw_wiki
from tests.wiki.wiki_helpers import scout_topic_embed as _scout_embed
from tests.wiki.wiki_helpers import wire_server as _wire_server
from tests.wire_replay import make_test_config, tool_reply
from yaw.core import (
    ChunkPointer,
    HydratedPassage,
    YawConfig,
    format_query_for_embedding,
)
from yaw.retrieval import (
    SearchResult,
    build_retrieval_index,
    hydrate_ranked_passages,
    open_readonly_db,
    search_index,
)
from yaw.wiki import (
    build_scout_predictor,
    create_lm,
    format_scout_passages,
    load_compiled_scout,
    passes_scout_novelty_gate,
    should_queue_scout,
    synthesize_scout_card,
)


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


def test_should_queue_scout_real_sqlite_fts5_selectivity(wiki_scout_snapshot: YawConfig) -> None:
    cfg = wiki_scout_snapshot
    corpus_dir = cfg.corpus_root
    wiki_dir = cfg.wiki_root
    assert corpus_dir is not None and wiki_dir is not None and cfg.db_path is not None

    with contextlib.closing(open_readonly_db(cfg.db_path)) as conn:
        idx = build_retrieval_index(
            conn, expected_embedding_model=cfg.embedding_model, expected_task_mode=cfg.embedding_task_mode
        )
        # Strong direct lexical + semantic match: must NOT queue scout on pre-indexed corpus
        strong_q = "obsidian telemetry beacon calibrated xenon"
        strong_vec = _scout_embed([format_query_for_embedding(strong_q, cfg.embedding_task_mode)])[0]
        strong_sr = search_index(idx, strong_vec, query_text=strong_q, conn=conn, top_k=3)
        strong_ps = hydrate_ranked_passages(idx, strong_sr.ranked, corpus_dir, conn=conn, wiki_root=wiki_dir, top_k=3)
        assert should_queue_scout(strong_sr, strong_ps) is False

        # Vocabulary-gap / unrelated query: weak certainty -> MUST queue scout
        weak_q = "galactic thruster nozzle"
        weak_vec = _scout_embed([format_query_for_embedding(weak_q, cfg.embedding_task_mode)])[0]
        weak_sr = search_index(idx, weak_vec, query_text=weak_q, conn=conn, top_k=3)
        weak_ps = hydrate_ranked_passages(idx, weak_sr.ranked, corpus_dir, conn=conn, wiki_root=wiki_dir, top_k=3)
        assert should_queue_scout(weak_sr, weak_ps) is True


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


def test_scout_rank_6_20_previews_and_novelty_admission_gate(tmp_path: Path, wiki_scout_snapshot: YawConfig) -> None:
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

    # 2. Real SQLite + CitationGraph novelty admission gate (from pre-indexed snapshot)
    cfg = wiki_scout_snapshot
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
        assert yaw_wiki.evaluate_scout_prediction(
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
        tail_res, tail_reason = yaw_wiki.evaluate_scout_prediction(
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
        bridge_res, bridge_reason = yaw_wiki.evaluate_scout_prediction(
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
    from yaw.retrieval import RetrievalIndex, empty_retrieval_index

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
