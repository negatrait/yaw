"""Tests for loopback DSPy Scout card synthesis and Gold Digger tool-hopping on SQLite."""

from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path
from typing import Any

import dspy
import pytest
from cocoindex.connectorkits.fingerprint import fingerprint_str

import yaw.wiki as yaw_wiki
from tests.wiki.wiki_helpers import wire_server as _wire_server
from tests.wire_replay import make_test_config, tool_reply, topic_embed
from yaw.core import (
    ChunkPointer,
    HydratedPassage,
    YawConfig,
    YawRuntimeError,
)
from yaw.retrieval import (
    SearchResult,
    build_retrieval_index,
    expand_citation_neighbors,
    hydrate_ranked_passages,
    open_readonly_db,
)
from yaw.wiki import (
    build_scout_predictor,
    create_lm,
    is_fresh_passage,
    should_queue_scout,
    synthesize_scout_card,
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


def test_react_gold_digger_scout_digs_missed_hop_via_tools_on_real_sqlite(
    tmp_path: Path, wiki_scout_snapshot: YawConfig
) -> None:
    from yaw.retrieval import build_recall_payload, format_recall_text, lexical_search

    cfg = wiki_scout_snapshot
    corpus_dir = cfg.corpus_root
    wiki_dir = cfg.wiki_root
    assert corpus_dir is not None and wiki_dir is not None and cfg.db_path is not None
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
