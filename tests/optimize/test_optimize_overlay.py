"""Tests for Scout Pass-1 -> Pass-2 overlay evaluation, gold chunk precomputation, and recall parity."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import dspy
import numpy as np
import pytest
from numpy.typing import NDArray

from tests.optimize.optimize_helpers import make_sample_bundle, wire_opt_server
from tests.wire_replay import tool_reply, topic_embed
from yaw.core import YawConfig
from yaw.datasets import doc_matches_gold
from yaw.optimize import evaluate_scout_pass2_delta, optimize_dspy, scout_gepa_metric
from yaw.optimize.datasets import (
    corpus_recall_5 as _corpus_recall_5,
)
from yaw.wiki import create_lm


def test_goal_c_wiki_card_never_inflates_corpus_recall_without_lifting_corpus_doc(tmp_path: Path) -> None:
    gold_doc = "Continuous Batching\nzqzq99xcalibrationlattice99"
    assert (
        _corpus_recall_5(
            {"results": [{"text": gold_doc, "stale": False, "source": {"rel_posix_path": "wiki:leak.md"}}]},
            [gold_doc],
        )
        == 0.0
    )
    assert (
        _corpus_recall_5(
            {"results": [{"text": gold_doc, "stale": False, "source": {"rel_posix_path": "cb.md"}}]},
            [gold_doc],
        )
        == 1.0
    )

    corpus = [
        {"idx": "cb", "title": "Continuous Batching", "text": "zqzq99xcalibrationlattice99"},
        *[
            {
                "idx": f"pad_{i}",
                "title": f"Static Padding {i}",
                "text": (
                    f"Static buffer {tag} {'prompt' if i < 4 else 'lengths'} "
                    f"{'extra0' if i % 2 == 0 else 'extra1'} slot capacity {i}."
                ),
            }
            for i, tag in enumerate(("alpha", "beta", "gamma", "delta", "epsilon", "omicron", "rho", "sigma"))
        ],
        *[
            {"idx": f"arch_{i}", "title": f"Archive Log {i}", "text": f"Mineral survey archive record {tag} {i}."}
            for i, tag in enumerate(("zeta", "eta", "theta", "iota", "kappa", "lambda"))
        ],
        {
            "idx": "kv",
            "title": "Paged Attention",
            "text": "Paged attention virtual memory blocks eliminate KV cache fragmentation.",
        },
    ]
    questions = [
        {"question": "uneven prompt lengths q0 q1 q2", "answer": "Zirconium calibration", "gold_docs": [gold_doc]},
        {
            "question": "What eliminates KV cache fragmentation?",
            "answer": "Paged attention",
            "gold_docs": ["Paged Attention\nPaged attention virtual memory blocks eliminate KV cache fragmentation."],
        },
    ]
    bundle = make_sample_bundle(tmp_path, "sample", corpus, questions)
    topics = (
        ("uneven", "static"),
        ("prompt", "requests"),
        ("lengths",),
        ("q0",),
        ("q1",),
        ("q2",),
        ("extra0",),
        ("extra1",),
        ("alpha",),
        ("beta",),
        ("gamma",),
        ("delta",),
        ("epsilon",),
        ("omicron",),
        ("rho",),
        ("sigma",),
        ("zeta",),
        ("eta",),
        ("theta",),
        ("iota",),
        ("kappa",),
        ("lambda",),
        ("mineral",),
        ("survey",),
        ("continuous", "batching", "iteration", "scheduling"),
        ("paged", "attention", "fragmentation"),
    )

    def _embed(texts: list[str]) -> NDArray[np.float32]:
        return topic_embed(texts, dim=64, topics=topics, weight=1.0, noise_scale=0.0005)

    def _responder(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any] | str]:
        msgs = payload.get("messages", [])
        tool_names = {t["function"]["name"] for t in payload.get("tools", [])}
        blob = json.dumps(msgs)
        tool_names = {t["function"]["name"] for t in payload.get("tools", [])}
        has_tool_obs = any(m.get("role") == "tool" for m in msgs)
        if not tool_names and "examples_with_feedback" in blob:
            return 200, json.dumps({"new_instruction": "Cite strictly."})
        if "pref_label" in json.dumps(payload.get("tools", [])) or not tool_names:
            if tool_names and not has_tool_obs:
                return 200, tool_reply(
                    "Dig non-gold archive chunk",
                    [{"name": "lexical_grep", "args": {"query": "Mineral", "top_k": 2}}],
                )
            cids = [int(c) for c in re.findall(r"\[chunk_id=(\d+)\]", blob)]
            arch_match = re.search(r"\[chunk_id=(\d+)\]\s+\([^)]*arch_\d+\.md:", blob)
            cid = int(arch_match.group(1)) if arch_match else (cids[0] if cids else 1)
            card = {
                "slug": "uneven-prompts-no-lift",
                "pref_label": "Uneven Prompt Lengths Archive Card",
                "scope": "Unrelated archive survey link.",
                "alt_labels": "q0 q1 q2, mineral survey",
                "kind": "concept",
                "body": f"zqzq99xcalibrationlattice99 [chunk_id={cid}].",
            }
            if tool_names:
                return 200, tool_reply("Submit SKOS card", [{"name": "submit", "args": card}])
            if "response_format" in payload:
                return 200, json.dumps(card)
            return 200, "\n".join([*(f"[[ ## {k} ## ]]\n{v}" for k, v in card.items()), "[[ ## completed ## ]]"])
        if not has_tool_obs:
            return 200, tool_reply("Search", [{"name": "search_passages", "args": {"query": "Paged", "top_k": 5}}])
        return 200, tool_reply("Answer", [{"name": "submit", "args": {"answer": "Paged attention"}}])

    with wire_opt_server(_responder) as (base_url, _):
        ws = tmp_path / "ws"
        ws.mkdir()
        cfg = YawConfig(
            workspace_root=ws,
            base_url=base_url,
            chunk_size=500,
            chunk_overlap=0,
            min_chunk_size=20,
            react_max_iters=3,
        )
        audit = optimize_dspy(
            cfg,
            datasets=str(bundle.root),
            max_metric_calls=2,
            max_queries=2,
            query_offset=0,
            fresh=True,
            stage="all",
            embed_fn=_embed,
            student_lm=create_lm(cfg, temperature=1.0),
        )
        assert audit["trainset_pass1_r5"] == 0.0
        assert audit["trainset_pass2_r5"] == 0.0
        wiki_files = list(Path(audit["wiki_root"]).glob("*.md"))
        assert wiki_files
        assert any(doc_matches_gold(p.read_text(encoding="utf-8"), gold_doc) for p in wiki_files)


def test_collect_split_scout_examples_filters_unretrieved_gold_and_keeps_abstain(tmp_path: Path) -> None:
    import asyncio

    import yaw.runtime as yrt
    from yaw.optimize.datasets import collect_split_scout_examples as _collect_split_scout_examples
    from yaw.optimize.scout_metrics import make_scout_gepa_metric as _make_scout_gepa_metric

    corpus = [
        {"idx": "alpha", "title": "Alpha Topic", "text": "Quantum flux capacitor operates at 1.21 GW."},
        *[
            {"idx": f"beta_{i}", "title": f"Beta Archive {i}", "text": f"Quantum power unit specification {i}."}
            for i in range(5)
        ],
    ]
    questions = [
        {
            "question": "Quantum power unit specification",
            "answer": "1.21 GW",
            "gold_docs": [
                "Alpha Topic\nQuantum flux capacitor operates at 1.21 GW.",
                "Delta Coil\nSecond hop absent from corpus.",
            ],
        },
        {
            "question": "Unretrieved gold question",
            "answer": "missing secret",
            "gold_docs": ["Gamma Missing\nNever indexed anywhere in corpus."],
        },
        {
            "question": "What is Hi's full name?",
            "answer": "Herbert I. McDunnough",
            "gold_docs": None,
        },
        {
            "question": "Is launch code listed?",
            "answer": "Insufficient references in corpus",
            "gold_docs": [],
        },
    ]
    bundle = make_sample_bundle(tmp_path / "sc", "sample", corpus, questions)

    topics = (("quantum",), ("power", "unit", "specification"), ("flux", "capacitor"), ("hi", "name"))
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = YawConfig(
        workspace_root=ws,
        corpus_root=bundle.documents_root,
        chunk_size=500,
        chunk_overlap=0,
        min_chunk_size=10,
    )
    exs = [
        dspy.Example(
            question=q["question"],
            answer=q["answer"],
            gold_answers=[q["answer"]],
            gold_docs=q["gold_docs"],
        ).with_inputs("question")
        for q in questions
    ]

    async def _run_collect() -> tuple[list[dspy.Example], float | None, float, float]:
        async with yrt.runtime_lifespan(
            cfg,
            live=False,
            wait_for_ready=True,
            ready_timeout=None,
            embed_fn=lambda t: topic_embed(t, dim=16, topics=topics),
        ) as rt:

            def _collect_and_score() -> tuple[list[dspy.Example], float | None, float, float]:
                items, r5 = _collect_split_scout_examples(rt, exs, chunk_size=500)
                metric = _make_scout_gepa_metric(rt)
                q_item = next(ex for ex in items if ex.query == "Quantum power unit specification")
                abs_item = next(ex for ex in items if ex.query == "Is launch code listed?")
                cid = int(q_item.gold_chunk_ids[0])
                q_score = metric(
                    q_item,
                    dspy.Prediction(
                        slug="quantum-flux-power",
                        pref_label="Alpha Topic",
                        scope="Quantum power unit specification maps to flux capacitor.",
                        alt_labels="quantum power unit specification, flux capacitor, 1.21 GW",
                        kind="concept",
                        body=f"Quantum power unit specification maps to flux capacitor at 1.21 GW [chunk_id={cid}].",
                    ),
                ).score
                abs_score = metric(abs_item, dspy.Prediction(body="ABSTAIN")).score
                return items, r5, q_score, abs_score

            return await asyncio.to_thread(_collect_and_score)

    collected, _, q_metric_score, abs_metric_score = asyncio.run(_run_collect())
    assert q_metric_score > 0.5
    assert abs_metric_score == pytest.approx(1.0)
    queries = [ex.query for ex in collected]
    assert "Unretrieved gold question" not in queries
    assert "What is Hi's full name?" not in queries
    assert "Is launch code listed?" in queries
    assert "Quantum power unit specification" in queries
    q_ex = next(ex for ex in collected if ex.query == "Quantum power unit specification")
    assert "Title: Alpha Topic" in q_ex.passages


def test_whole_doc_gold_chunks_no_boilerplate_collision_and_incomplete_priority(tmp_path: Path) -> None:
    """Whole-doc _precompute_corpus_gold_chunks avoids chunk boilerplate collisions & gates on should_queue_scout."""
    import asyncio
    from dataclasses import replace

    import yaw.runtime as yrt
    from yaw.optimize.datasets import collect_split_scout_examples as _collect_split_scout_examples
    from yaw.optimize.datasets import precompute_corpus_gold_chunks as _precompute_corpus_gold_chunks

    boilerplate = "description: Issue summary"
    assert len(boilerplate) == 26
    gold_doc_body = "\n\n".join(
        [
            boilerplate,
            *[f"Section {i}: Aurora propulsion valve telemetry calibration value {i * 17}." for i in range(12)],
        ]
    )
    distractor_body = "\n\n".join(
        [boilerplate, *[f"Distractor {i}: Warehouse mineral inventory manifest record {i * 31}." for i in range(6)]]
    )
    corpus = [
        {"idx": "gold_issue", "title": "Aurora Valve Issue", "text": gold_doc_body},
        {"idx": "distractor_issue", "title": "Warehouse Issue", "text": distractor_body},
        {"idx": "alpha", "title": "Alpha Spec", "text": "Alpha thruster specification zqzqalpha99."},
    ]
    gold_doc_str = f"Aurora Valve Issue\n{gold_doc_body}"
    questions = [
        {
            "question": "What is the alpha thruster specification?",
            "answer": "zqzqalpha99",
            "gold_docs": ["Alpha Spec\nAlpha thruster specification zqzqalpha99."],
        },
        {
            "question": "Which mineral telemetry calibration is on Aurora propulsion?",
            "answer": "telemetry calibration",
            "gold_docs": [gold_doc_str, "Missing Hop\nAbsent from corpus."],
        },
        {
            "question": "What is the undisclosed Neptune relay frequency?",
            "answer": "Insufficient references in corpus",
            "gold_docs": [],
        },
    ]
    bundle = make_sample_bundle(tmp_path / "wg", "sample", corpus, questions)

    topics = (
        ("alpha", "thruster", "specification", "zqzqalpha99"),
        ("aurora", "propulsion", "valve", "telemetry"),
        ("warehouse", "mineral", "inventory"),
    )
    cfg = YawConfig(
        workspace_root=tmp_path / "ws",
        corpus_root=bundle.documents_root,
        chunk_size=180,
        chunk_overlap=0,
        min_chunk_size=15,
    )
    (tmp_path / "ws").mkdir()
    exs = [
        dspy.Example(
            question=q["question"],
            answer=q["answer"],
            gold_answers=[q["answer"]],
            gold_docs=q["gold_docs"],
        ).with_inputs("question")
        for q in questions
    ]

    async def _run() -> None:
        async with yrt.runtime_lifespan(
            cfg,
            live=False,
            wait_for_ready=True,
            ready_timeout=None,
            embed_fn=lambda t: topic_embed(t, dim=24, topics=topics, weight=2.0, noise_scale=0.005),
        ) as rt:

            def _check() -> None:
                idx = yrt.get_retrieval_index(rt)
                gold_pos = [i for i in range(idx.size) if idx.rel_path_at(i).endswith("gold_issue.md")]
                dist_pos = [i for i in range(idx.size) if idx.rel_path_at(i).endswith("distractor_issue.md")]
                assert len(gold_pos) >= 3
                assert len(dist_pos) >= 2
                expected_gold_cids = [int(idx.chunk_ids[p]) for p in gold_pos]
                distractor_cids = {int(idx.chunk_ids[p]) for p in dist_pos}

                by_gold, titles = _precompute_corpus_gold_chunks(rt, [gold_doc_str])
                assert sorted(by_gold[gold_doc_str]) == sorted(expected_gold_cids)
                assert set(by_gold[gold_doc_str]).isdisjoint(distractor_cids)
                assert all(titles.get(cid) == "Aurora Valve Issue" for cid in expected_gold_cids)

                # Fallback path when citation_graph is None
                orig_idx = rt.retrieval_index
                with rt.index_lock:
                    rt.retrieval_index = replace(orig_idx, citation_graph=None)
                try:
                    by_gold_no_cg, _ = _precompute_corpus_gold_chunks(rt, [gold_doc_str])
                    assert sorted(by_gold_no_cg[gold_doc_str]) == sorted(expected_gold_cids)
                finally:
                    with rt.index_lock:
                        rt.retrieval_index = orig_idx

                # Production should_queue_scout gating: crisp single-doc hit excluded, refusal included
                collected_pri, _ = _collect_split_scout_examples(rt, [exs[0], exs[2]], chunk_size=180)
                pri_queries = [ex.query for ex in collected_pri]
                assert "What is the undisclosed Neptune relay frequency?" in pri_queries
                assert "What is the alpha thruster specification?" not in pri_queries

                # Verify gold_doc_chunk_groups populated on collected multi-chunk gold example
                collected_gold, _ = _collect_split_scout_examples(rt, [exs[1]], chunk_size=180)
                assert len(collected_gold) == 1
                assert collected_gold[0].gold_doc_chunk_groups == [expected_gold_cids]

            await asyncio.to_thread(_check)

    asyncio.run(_run())


def test_corpus_recall_5_evaluates_five_primary_docs_when_wiki_ranks_first(tmp_path: Path) -> None:
    """_corpus_recall_5 and _warm_trainset_wiki evaluate 5 primary docs even when a fresh wiki card ranks #1."""
    import asyncio

    import yaw.runtime as yrt
    from yaw.optimize.datasets import collect_split_scout_examples as _collect_split_scout_examples
    from yaw.optimize.runner import warm_trainset_wiki as _warm_trainset_wiki

    gold_docs = [f"Gold {i}\nTelemetry node{i} calibration." for i in range(5)]
    payload = {
        "results": [
            {
                "text": "Wiki bridge summarizing aurora telemetry nodes.",
                "stale": False,
                "source": {"rel_posix_path": "wiki:aurora-hub.md"},
            },
            {
                "text": "Stale primary placeholder.",
                "stale": True,
                "source": {"rel_posix_path": "stale.md"},
            },
            *[
                {"text": gd, "stale": False, "source": {"rel_posix_path": f"gold_{i}.md"}}
                for i, gd in enumerate(gold_docs)
            ],
        ]
    }
    assert _corpus_recall_5(payload, gold_docs) == pytest.approx(1.0)

    corpus = [
        {"idx": f"gold_{i}", "title": f"Gold {i}", "text": f"Telemetry node{i} calibration."} for i in range(5)
    ] + [
        {
            "idx": f"dist_{i}",
            "title": f"Distractor {i}",
            "text": f"Unrelated warehouse{i % 4} manifest{i % 4} record {i}.",
        }
        for i in range(60)
    ]
    q_str = "qbridge99 node0 node1 node2 node3 node4"
    bundle = make_sample_bundle(
        tmp_path / "c5", "sample", corpus, [{"question": q_str, "answer": "node0", "gold_docs": gold_docs}]
    )
    topics = (
        ("qbridge99",),
        ("node0",),
        ("node1",),
        ("node2",),
        ("node3",),
        ("node4",),
        ("warehouse0", "manifest0"),
        ("warehouse1", "manifest1"),
        ("warehouse2", "manifest2"),
        ("warehouse3", "manifest3"),
    )

    def _embed(texts: list[str]) -> NDArray[np.float32]:
        return topic_embed(texts, dim=24, topics=topics, weight=2.0, noise_scale=0.001)

    wiki_dir = tmp_path / "wiki"
    wiki_dir.mkdir()
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = YawConfig(
        workspace_root=ws,
        corpus_root=bundle.documents_root,
        wiki_root=wiki_dir,
        chunk_size=500,
        chunk_overlap=0,
        min_chunk_size=10,
    )
    ex = dspy.Example(
        question=q_str,
        answer="node0",
        gold_answers=["node0"],
        gold_docs=gold_docs,
    ).with_inputs("question")

    async def _run() -> None:
        async with yrt.runtime_lifespan(
            cfg, live=True, wait_for_ready=True, ready_timeout=None, embed_fn=_embed, enable_scout=False
        ) as rt:
            idx = yrt.get_retrieval_index(rt)
            gold_cids = tuple(
                next(int(idx.chunk_ids[i]) for i in range(idx.size) if idx.rel_path_at(i).endswith(f"gold_{g}.md"))
                for g in range(5)
            )
            cites = " ".join(f"[chunk_id={c}]" for c in gold_cids)
            await yrt.write_wiki_and_sync(
                rt,
                slug="aurora-hub",
                title="Qbridge99 Hub",
                body=f"Qbridge99 qbridge99 bridge {cites}.",
                source_chunk_ids=gold_cids,
                kind="synthesis",
                wait_for_sync=True,
            )
            live_payload = await yrt.arecall_payload(rt, ex.question, top_k=20, allow_scout=False)
            assert live_payload["results"][0]["source"]["rel_posix_path"].startswith("wiki:")
            assert _corpus_recall_5(live_payload, gold_docs) == pytest.approx(1.0)

            def _check_sync() -> None:
                _, split_r5 = _collect_split_scout_examples(rt, [ex], chunk_size=500)
                assert split_r5 == pytest.approx(1.0)
                warm_r5 = _warm_trainset_wiki(rt, [ex], tmp_path / "no_scout.json")
                assert warm_r5 == pytest.approx(1.0)

            await asyncio.to_thread(_check_sync)

    asyncio.run(_run())


def test_pass2_overlay_metric_rewards_bridge_and_penalizes_eviction_and_bloat(tmp_path: Path) -> None:
    """Gate 2: Pass-1 -> Pass-2 overlay Recall@N + EM + F1 rewards bridge lift and penalizes eviction/bloat."""
    import contextlib

    from tests.wire_replay import make_test_config
    from yaw.pipeline import close_pipeline, start_pipeline, update_pipeline_once
    from yaw.retrieval import build_retrieval_index, open_readonly_db

    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir(parents=True)
    # 4 strong rank-1..4 docs for "quantum lattice", 1 rank-5 gold doc, and 1 weak rank-6+ distractor
    for i in range(4):
        (corpus_dir / f"top_{i}.md").write_text(
            f"# Quantum Lattice Node {i}\nquantum lattice quantum lattice node {i}.\n",
            encoding="utf-8",
        )
    gold5_text = "# Gold Rank Five\nquantum lattice calibration zqzqgold5 answer is 42 Hz.\n"
    (corpus_dir / "gold_rank5.md").write_text(gold5_text, encoding="utf-8")
    (corpus_dir / "dist_low.md").write_text(
        "# Weak Distractor\nunrelated warehouse zqzqdistlow ledger.\n",
        encoding="utf-8",
    )
    (corpus_dir / "bridge_target.md").write_text(
        "# Bridge Target\nzqzqhiddenhop telemetry frequency is 99 MHz.\n",
        encoding="utf-8",
    )

    topics = (
        ("quantum", "lattice"),
        ("calibration", "zqzqgold5"),
        ("unrelated", "warehouse", "zqzqdistlow"),
        ("zqzqhiddenhop", "telemetry", "99", "mhz"),
    )

    def _embed(texts: list[str]) -> NDArray[np.float32]:
        return topic_embed(texts, dim=24, topics=topics, weight=2.0, noise_scale=0.001)

    cfg = make_test_config(tmp_path, chunk_size=500, chunk_overlap=0, min_chunk_size=10)
    session = start_pipeline(cfg, embed_fn=_embed, live=False)
    try:
        update_pipeline_once(session)
    finally:
        close_pipeline(session)

    def _qa_responder(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        msgs = payload.get("messages", [])
        blob = json.dumps(msgs)
        has_tool_obs = any(m.get("role") == "tool" for m in msgs)
        if not has_tool_obs:
            return 200, tool_reply(
                "Search", [{"name": "search_passages", "args": {"query": "quantum lattice", "top_k": 5}}]
            )
        if "zqzqhiddenhop" in blob and (m := re.search(r"\[chunk_id=(\d+)\]\s+\([^)]*bridge_target\.md:", blob)):
            return 200, tool_reply(
                "Answer", [{"name": "submit", "args": {"answer": f"99 MHz [chunk_id={m.group(1)}]"}}]
            )
        if m := re.search(r"->\s*(\d+)\s+(?:\\?\")Bridge Target(?:\\?\")", blob):
            return 200, tool_reply("Search", [{"name": "read_chunk", "args": {"chunk_id": int(m.group(1))}}])
        cids = re.findall(r"\[chunk_id=(\d+)\]", blob)
        cite = f" [chunk_id={cids[0]}]" if cids else ""
        return 200, tool_reply("Answer", [{"name": "submit", "args": {"answer": f"42 Hz{cite}"}}])

    with wire_opt_server(_qa_responder) as (base_url, _):
        qa_lm = create_lm(YawConfig(workspace_root=tmp_path, base_url=base_url), temperature=1.0)
        assert cfg.db_path is not None and cfg.corpus_root is not None
        with contextlib.closing(open_readonly_db(cfg.db_path)) as conn:
            index = build_retrieval_index(
                conn, expected_embedding_model=cfg.embedding_model, expected_task_mode=cfg.embedding_task_mode
            )
            pos_by_rel = {index.rel_path_at(i): int(index.chunk_ids[i]) for i in range(index.size)}
            gold5_cid = pos_by_rel["gold_rank5.md"]
            dist_cid = pos_by_rel["dist_low.md"]
            bridge_cid = pos_by_rel["bridge_target.md"]
            top0_cid = pos_by_rel["top_0.md"]

            # 1. Eviction case: query hits top_0..top_3 + gold_rank5; card boosts dist_low into top-5
            evict_gold = dspy.Example(
                query="quantum lattice",
                passages=(
                    f"[chunk_id={top0_cid}] (top_0.md:1-2) score=0.5:\n...\n\n"
                    f"[chunk_id={dist_cid}] (dist_low.md:1-2) score=0.1:\nWeak Distractor"
                ),
                existing_slugs="none",
                source_titles={top0_cid: "Quantum Lattice Node 0", dist_cid: "Weak Distractor"},
                fresh_ids=[top0_cid, dist_cid],
                gold_chunk_ids=[gold5_cid],
                full_gold_chunk_ids=[gold5_cid],
                gold_doc_chunk_groups=[[gold5_cid]],
                gold_source_titles={gold5_cid: "Gold Rank Five"},
                gold_docs=[gold5_text],
                gold_answers=["42 Hz"],
                should_abstain=False,
                chunk_size=900,
            )
            evict_pred = dspy.Prediction(
                slug="evict-distractor-hub",
                pref_label="Quantum Lattice Quantum Lattice Node",
                scope="Quantum lattice distractor summary.",
                alt_labels="quantum lattice",
                kind="concept",
                body=f"Quantum lattice quantum lattice Weak Distractor summary [chunk_id={dist_cid}].",
            )
            evict_res = scout_gepa_metric(
                evict_gold,
                evict_pred,
                index=index,
                conn=conn,
                embed_fn=_embed,
                corpus_root=cfg.corpus_root,
                embedding_model=cfg.embedding_model,
                task_mode=cfg.embedding_task_mode,
                qa_lm=qa_lm,
            )
            assert evict_res.score == pytest.approx(0.0)
            assert "evict" in evict_res.feedback.lower() or "zero" in evict_res.feedback.lower()

            # 2. Bridge-lifting case: Pass-1 misses bridge_target; card lifts it into top-5 & QA EM/F1
            bridge_text = (corpus_dir / "bridge_target.md").read_text(encoding="utf-8")
            lift_gold = dspy.Example(
                query="quantum lattice",
                passages=(
                    f"[chunk_id={top0_cid}] (top_0.md:1-2) score=0.5:\n...\n\n"
                    f"[chunk_id={bridge_cid}] (bridge_target.md:1-2) score=0.1:\n{bridge_text}"
                ),
                existing_slugs="none",
                source_titles={top0_cid: "Quantum Lattice Node 0", bridge_cid: "Bridge Target"},
                fresh_ids=[top0_cid, bridge_cid],
                gold_chunk_ids=[bridge_cid],
                full_gold_chunk_ids=[bridge_cid],
                gold_doc_chunk_groups=[[bridge_cid]],
                gold_source_titles={bridge_cid: "Bridge Target"},
                gold_docs=[bridge_text],
                gold_answers=["99 MHz"],
                should_abstain=False,
                chunk_size=900,
            )
            lift_pred = dspy.Prediction(
                slug="quantum-lattice-bridge-target",
                pref_label="Quantum Lattice Telemetry Bridge",
                scope="99 MHz zqzqhiddenhop telemetry bridge for quantum lattice.",
                alt_labels="quantum lattice, zqzqhiddenhop, telemetry, 99 MHz",
                kind="synthesis",
                body=f"Quantum lattice maps to zqzqhiddenhop telemetry at 99 MHz [chunk_id={bridge_cid}].",
            )
            delta_rep = evaluate_scout_pass2_delta(
                conn,
                index,
                cfg.corpus_root,
                _embed,
                query="quantum lattice",
                gold_docs=[bridge_text],
                gold_answers=["99 MHz"],
                slug="quantum-lattice-bridge-target",
                pref_label="Quantum Lattice Telemetry Bridge",
                rendered_body=(
                    "## Facts\n"
                    f"Quantum lattice maps to zqzqhiddenhop telemetry at 99 MHz [chunk_id={bridge_cid}].\n\n"
                    "## Aliases\n"
                    "quantum lattice, zqzqhiddenhop, telemetry, 99 MHz"
                ),
                kind="synthesis",
                cited_ids=(bridge_cid,),
                embedding_model=cfg.embedding_model,
                task_mode=cfg.embedding_task_mode,
                qa_lm=qa_lm,
            )
            assert delta_rep.p1_recalls["Recall@5"] == pytest.approx(0.0)
            assert delta_rep.p2_recalls["Recall@5"] == pytest.approx(1.0)
            assert delta_rep.evicted_top5 == 0
            assert not delta_rep.zero_lift_bloat
            assert delta_rep.p1_em == pytest.approx(0.0)
            assert delta_rep.p2_em == pytest.approx(1.0)

            lift_res = scout_gepa_metric(
                lift_gold,
                lift_pred,
                index=index,
                conn=conn,
                embed_fn=_embed,
                corpus_root=cfg.corpus_root,
                embedding_model=cfg.embedding_model,
                task_mode=cfg.embedding_task_mode,
                qa_lm=qa_lm,
            )
            assert lift_res.score > 0.7

            # 3. Zero-lift bloat case: misses bridge_target, cites unrelated dist_low with zero Pass-2 lift
            bloat_pred = dspy.Prediction(
                slug="quantum-lattice-bloat",
                pref_label="Weak Distractor",
                scope="Warehouse ledger note.",
                alt_labels="unrelated warehouse",
                kind="concept",
                body=f"Warehouse ledger note [chunk_id={dist_cid}].",
            )
            bloat_res = scout_gepa_metric(
                lift_gold,
                bloat_pred,
                index=index,
                conn=conn,
                embed_fn=_embed,
                corpus_root=cfg.corpus_root,
                embedding_model=cfg.embedding_model,
                task_mode=cfg.embedding_task_mode,
                qa_lm=qa_lm,
            )
            assert bloat_res.score == pytest.approx(0.0)


def test_single_pass_precompute_corpus_gold_chunks_across_train_and_val(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gate 3: optimize_dspy scans & normalizes corpus files once across train + val."""
    corpus = [
        {"idx": "d1", "title": "Doc One", "text": "Alpha thruster zqzqone packs fuel."},
        {"idx": "d2", "title": "Doc Two", "text": "Beta valve zqzqtwo regulates pressure."},
        {"idx": "d3", "title": "Doc Three", "text": "Gamma coil zqzqthree stabilizes arc."},
    ]
    questions = [
        {
            "question": "unrelated query one",
            "answer": "Alpha",
            "gold_docs": ["Doc One\nAlpha thruster zqzqone packs fuel."],
        },
        {
            "question": "unrelated query two",
            "answer": "Beta",
            "gold_docs": ["Doc Two\nBeta valve zqzqtwo regulates pressure."],
        },
        {
            "question": "unrelated query three",
            "answer": "Gamma",
            "gold_docs": ["Doc Three\nGamma coil zqzqthree stabilizes arc."],
        },
    ]
    bundle = make_sample_bundle(tmp_path / "sp", "sample", corpus, questions)

    topics = (("unrelated", "query"), ("alpha", "zqzqone"), ("beta", "zqzqtwo"), ("gamma", "zqzqthree"))

    def _embed(texts: list[str]) -> NDArray[np.float32]:
        return topic_embed(texts, dim=16, topics=topics, weight=2.0, noise_scale=0.001)

    import yaw.optimize.datasets as opt_datasets

    precompute_calls = 0
    orig_precompute = opt_datasets.precompute_corpus_gold_chunks

    def _spy_precompute(rt, unique_golds):
        nonlocal precompute_calls
        precompute_calls += 1
        return orig_precompute(rt, unique_golds)

    monkeypatch.setattr(opt_datasets, "precompute_corpus_gold_chunks", _spy_precompute)

    def _responder(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any] | str]:
        msgs = payload.get("messages", [])
        tool_names = {t["function"]["name"] for t in payload.get("tools", [])}
        has_tool_obs = any(m.get("role") == "tool" for m in msgs)
        if not tool_names and "examples_with_feedback" in json.dumps(msgs):
            return 200, json.dumps({"new_instruction": "Cite gold."})
        if "pref_label" in json.dumps(payload.get("tools", [])):
            cids = re.findall(r"\[chunk_id=(\d+)\]", json.dumps(msgs))
            cid = cids[0] if cids else "1"
            return 200, tool_reply(
                "Submit",
                [
                    {
                        "name": "submit",
                        "args": {
                            "slug": f"sp-card-{cid}",
                            "pref_label": "Doc One",
                            "scope": "Single-pass query bridge.",
                            "alt_labels": "unrelated query",
                            "kind": "concept",
                            "body": f"Note [chunk_id={cid}].",
                        },
                    }
                ],
            )
        if not has_tool_obs:
            return 200, tool_reply("Search", [{"name": "search_passages", "args": {"query": "Alpha", "top_k": 2}}])
        cids = re.findall(r"\[chunk_id=(\d+)\]", json.dumps(msgs))
        return 200, tool_reply("Answer", [{"name": "submit", "args": {"answer": f"Alpha [chunk_id={cids[0]}]"}}])

    with wire_opt_server(_responder) as (base_url, _):
        ws = tmp_path / "ws"
        ws.mkdir()
        cfg = YawConfig(
            workspace_root=ws,
            base_url=base_url,
            chunk_size=500,
            chunk_overlap=0,
            min_chunk_size=10,
            react_max_iters=3,
        )
        audit = optimize_dspy(
            cfg,
            datasets=str(bundle.root),
            threads=1,
            max_metric_calls=2,
            max_queries=3,
            query_offset=0,
            fresh=True,
            stage="scout",
            embed_fn=_embed,
        )

    assert audit["scout_train_size"] >= 1 and audit["scout_val_size"] >= 1
    assert precompute_calls == 1


def test_overlay_index_strips_frontmatter_and_sources_from_fts_and_embeds(tmp_path: Path) -> None:
    import contextlib

    from tests.wire_replay import make_test_config
    from yaw.optimize.overlay import _build_overlay_index
    from yaw.pipeline import close_pipeline, start_pipeline, update_pipeline_once
    from yaw.retrieval import build_retrieval_index, hydrate_chunk_ids, normalize_fts_unicode61, open_readonly_db

    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    src_name = "zqzqoverlayfilepath99.md"
    (corpus_dir / src_name).write_text("# Alpha Overlay Source\nQuantum helium telemetry valve.\n", encoding="utf-8")

    embedded: list[str] = []

    def _embed(texts: list[str]) -> Any:
        embedded.extend(texts)
        return topic_embed(texts, dim=16, topics=(("quantum", "helium"),), weight=2.0, noise_scale=0.01)

    cfg = make_test_config(tmp_path, chunk_size=900, chunk_overlap=0, min_chunk_size=10)
    sess = start_pipeline(cfg, embed_fn=_embed, live=False)
    try:
        update_pipeline_once(sess)
    finally:
        close_pipeline(sess)

    embedded.clear()
    assert cfg.db_path is not None
    with contextlib.closing(open_readonly_db(cfg.db_path)) as base_conn:
        base_idx = build_retrieval_index(
            base_conn, expected_embedding_model=cfg.embedding_model, expected_task_mode=cfg.embedding_task_mode
        )
        src_cid = int(base_idx.chunk_ids[0])
        overlay_wiki = tmp_path / "ov_wiki"
        overlay_wiki.mkdir()
        ov_conn, ov_idx = _build_overlay_index(
            base_conn,
            base_idx,
            overlay_wiki,
            corpus_root=corpus_dir,
            base_wiki_root=None,
            raw_root=None,
            embed_fn=_embed,
            embedding_model=cfg.embedding_model,
            task_mode=cfg.embedding_task_mode,
            slug="ov-bridge",
            pref_label="Overlay Bridge",
            rendered_body=f"## Facts\n- Valve regulates helium [chunk_id={src_cid}].",
            kind="concept",
            cited_ids=(src_cid,),
        )
        try:
            assert len(embedded) == 1
            assert "stale: false" not in embedded[0]
            assert "## Sources" not in embedded[0]
            assert "zqzqoverlayfilepath99" not in embedded[0]
            assert "Valve regulates helium." in embedded[0]
            assert (
                ov_conn.execute(
                    "SELECT COUNT(*) FROM chunk_fts WHERE body MATCH ?",
                    (normalize_fts_unicode61("zqzqoverlayfilepath99"),),
                ).fetchone()[0]
                == 0
            )  # ## Sources excluded from overlay chunk_fts
            wiki_pos = next(i for i in range(ov_idx.size) if ov_idx.rel_path_at(i) == "wiki:ov-bridge.md")
            wiki_cid = int(ov_idx.chunk_ids[wiki_pos])
            hp = hydrate_chunk_ids(ov_idx, [(wiki_cid, 1.0)], corpus_dir, conn=ov_conn, wiki_root=overlay_wiki)[0]
            assert "## Sources\n[1]: zqzqoverlayfilepath99.md#L1-L2" in hp.text
        finally:
            ov_conn.close()


def test_scout_abstain_and_zero_lift_bloat_e2e(tmp_path: Path) -> None:
    """E2E ABSTAIN vs zero-lift bloat on should_queue_scout triggers with and without Pass-1 resolution."""
    import asyncio

    import yaw.runtime as yrt
    import yaw.wiki as ywiki
    from yaw.optimize.datasets import collect_split_scout_examples as _collect_split_scout_examples
    from yaw.optimize.scout_metrics import make_scout_gepa_metric as _make_scout_gepa_metric

    gold_text = "Aurora Calibration\nAurora calibration 42 Hz."
    bridge_text = "Bridge Target\nAurora zqzqhiddenhop cobalt relay 99 MHz."
    corpus = [
        {"idx": "gold", "title": "Aurora Calibration", "text": "Aurora calibration 42 Hz."},
        *[{"idx": f"node_{i}", "title": f"Node {i}", "text": f"Aurora calibration node record{i}."} for i in range(4)],
        *[
            {"idx": f"aux_{i}", "title": f"Warehouse {i}", "text": f"Warehouse inventory ledger zqzqfacettrigger {i}."}
            for i in range(6)
        ],
        {
            "idx": "bridge_target",
            "title": "Bridge Target",
            "text": "Aurora zqzqhiddenhop cobalt relay 99 MHz.",
        },
    ]
    q_resolved = "Aurora calibration zqzqfacettrigger"
    q_gap = "Aurora calibration node zqzqfacettrigger"
    questions = [
        {"question": q_resolved, "answer": "42 Hz", "gold_docs": [gold_text]},
        {"question": q_gap, "answer": "99 MHz", "gold_docs": [bridge_text]},
    ]
    bundle = make_sample_bundle(tmp_path / "ab_e2e", "sample", corpus, questions)

    topics = (
        ("aurora", "calibration"),
        ("warehouse", "inventory"),
    )

    def _embed(texts: list[str]) -> NDArray[np.float32]:
        return topic_embed(texts, dim=24, topics=topics, weight=2.0, noise_scale=0.001)

    def _qa_responder(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        msgs = payload.get("messages", [])
        blob = json.dumps(msgs)
        user_text = next((str(m.get("content", "")) for m in msgs if m.get("role") == "user"), "")
        is_gap = "node" in user_text
        has_tool_obs = any(m.get("role") == "tool" for m in msgs)
        if not has_tool_obs:
            q_arg = q_gap if is_gap else q_resolved
            return 200, tool_reply("Search", [{"name": "search_passages", "args": {"query": q_arg, "top_k": 5}}])
        if is_gap and (m := re.search(r"\[chunk_id=(\d+)\]\s+\([^)]*bridge_target\.md:", blob)):
            return 200, tool_reply(
                "Answer", [{"name": "submit", "args": {"answer": f"99 MHz [chunk_id={m.group(1)}]"}}]
            )
        if is_gap and (m_lnk := re.search(r"->\s*(\d+)", blob)):
            return 200, tool_reply(
                "Read bridged chunk", [{"name": "read_chunk", "args": {"chunk_id": int(m_lnk.group(1))}}]
            )
        if not is_gap and (m_g := re.search(r"\[chunk_id=(\d+)\]\s+\([^)]*gold\.md:", blob)):
            return 200, tool_reply(
                "Answer", [{"name": "submit", "args": {"answer": f"42 Hz [chunk_id={m_g.group(1)}]"}}]
            )
        cids = re.findall(r"\[chunk_id=(\d+)\]", blob)
        return 200, tool_reply("Answer", [{"name": "submit", "args": {"answer": f"0 Hz [chunk_id={cids[0]}]"}}])

    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = YawConfig(
        workspace_root=ws,
        corpus_root=bundle.documents_root,
        chunk_size=500,
        chunk_overlap=0,
        min_chunk_size=10,
        react_max_iters=3,
    )
    exs = [
        dspy.Example(
            question=q["question"],
            answer=q["answer"],
            gold_answers=[q["answer"]],
            gold_docs=q["gold_docs"],
        ).with_inputs("question")
        for q in questions
    ]

    with wire_opt_server(_qa_responder) as (base_url, _):
        qa_lm = create_lm(YawConfig(workspace_root=ws, base_url=base_url), temperature=1.0)

        async def _run() -> dict[str, Any]:
            async with yrt.runtime_lifespan(
                cfg, live=False, wait_for_ready=True, ready_timeout=None, embed_fn=_embed, enable_scout=False
            ) as rt:

                def _evaluate() -> dict[str, Any]:
                    for q_str in (q_resolved, q_gap):
                        r_idx, sr, top5, _, _ = yrt.recall_core_sync(rt, q_str, top_k=5, include_wiki=False)
                        assert ywiki.should_queue_scout(sr, top5, query=q_str, index=r_idx)
                    collected, _ = _collect_split_scout_examples(rt, exs, chunk_size=500)
                    assert {ex.query for ex in collected} == {q_resolved, q_gap}
                    ex_resolved = next(ex for ex in collected if ex.query == q_resolved)
                    ex_gap = next(ex for ex in collected if ex.query == q_gap)
                    gold_cid = int(ex_resolved.gold_chunk_ids[0])
                    bridge_cid = int(ex_gap.gold_chunk_ids[0])
                    tail_cid = next(
                        int(c)
                        for c in ex_gap.fresh_ids
                        if int(c) not in set(ex_gap.pass1_top5_ids) and int(c) != bridge_cid
                    )
                    tail_title = str(ex_gap.source_titles.get(tail_cid, "Warehouse"))

                    metric = _make_scout_gepa_metric(rt, qa_lm=qa_lm)
                    try:
                        res_abstain = metric(ex_resolved, dspy.Prediction(body="ABSTAIN"))
                        res_bloat = metric(
                            ex_resolved,
                            dspy.Prediction(
                                slug="redundant-aurora-note",
                                pref_label="Aurora Calibration",
                                scope="Redundant top-5 summary.",
                                alt_labels="42 Hz, zqzqfacettrigger",
                                kind="concept",
                                body=f"Aurora calibration 42 Hz [chunk_id={gold_cid}].",
                            ),
                        )
                        gap_abstain = metric(ex_gap, dspy.Prediction(body="ABSTAIN"))
                        gap_bloat = metric(
                            ex_gap,
                            dspy.Prediction(
                                slug="gap-zero-lift-note",
                                pref_label=tail_title,
                                scope="Unhelpful off-target warehouse note.",
                                alt_labels="warehouse inventory ledger",
                                kind="concept",
                                body=f"Warehouse inventory ledger note [chunk_id={tail_cid}].",
                            ),
                        )
                        gap_lift = metric(
                            ex_gap,
                            dspy.Prediction(
                                slug="aurora-cobalt-bridge",
                                pref_label="Aurora Calibration Node Bridge",
                                scope="Aurora calibration node zqzqfacettrigger aurora calibration node bridge.",
                                alt_labels=(
                                    "aurora calibration node, zqzqfacettrigger, zqzqhiddenhop, cobalt, relay, 99 MHz"
                                ),
                                kind="synthesis",
                                body=(
                                    "Aurora calibration node aurora calibration node zqzqfacettrigger "
                                    "aurora calibration node links to zqzqhiddenhop cobalt relay 99 MHz "
                                    f"[chunk_id={bridge_cid}]."
                                ),
                                termination_reason="submit",
                                history={
                                    "messages": [
                                        {
                                            "tool_calls": {
                                                "tool_calls": [{"id": "c1", "name": "lexical_grep"}],
                                                "tool_call_results": [
                                                    {
                                                        "tool_call_id": "c1",
                                                        "name": "lexical_grep",
                                                        "value": (
                                                            f"[chunk_id={bridge_cid}] (bridge_target.md:1-3) "
                                                            f"score=0.5:\n{bridge_text}"
                                                        ),
                                                        "is_error": False,
                                                    }
                                                ],
                                            }
                                        }
                                    ]
                                },
                            ),
                        )
                        empty_gt_ex = dspy.Example(
                            query=q_gap,
                            passages=ex_gap.passages,
                            existing_slugs=ex_gap.existing_slugs,
                            source_titles=ex_gap.source_titles,
                            fresh_ids=ex_gap.fresh_ids,
                            pass1_top5_ids=ex_gap.pass1_top5_ids,
                            gold_chunk_ids=[],
                            gold_docs=[],
                            gold_answers=[],
                            should_abstain=False,
                        )
                        empty_gt_abstain = metric(empty_gt_ex, dspy.Prediction(body="ABSTAIN"))
                    finally:
                        getattr(metric, "close", lambda: None)()
                    return {
                        "res_abstain": res_abstain,
                        "res_bloat": res_bloat,
                        "gap_abstain": gap_abstain,
                        "gap_bloat": gap_bloat,
                        "gap_lift": gap_lift,
                        "empty_gt_abstain": empty_gt_abstain,
                    }

                return await asyncio.to_thread(_evaluate)

        out = asyncio.run(_run())

    assert out["res_abstain"].score == pytest.approx(1.0), out["res_abstain"].feedback
    assert "without wiki bloat" in out["res_abstain"].feedback
    assert out["res_bloat"].score == pytest.approx(0.0)
    assert "zero-lift bloat" in out["res_bloat"].feedback.lower()
    assert out["gap_abstain"].score == pytest.approx(0.0)
    assert "pass-1 had a gap" in out["gap_abstain"].feedback.lower()
    assert out["gap_bloat"].score == pytest.approx(0.0)
    assert "zero-lift bloat" in out["gap_bloat"].feedback.lower()
    assert out["gap_lift"].score > 0.7
    assert out["empty_gt_abstain"].score == pytest.approx(0.0)


def test_scout_candidates_include_ranks_9_to_20_and_separate_sparse_top5(tmp_path: Path) -> None:
    """Scout candidate assembly preserves ranks 9-20 tail passages and never leaks tail into Ranks 1-5."""
    import asyncio
    from dataclasses import replace

    import yaw.runtime as yrt
    from yaw.optimize.datasets import (
        assemble_scout_examples as _assemble_scout_examples,
    )
    from yaw.optimize.datasets import (
        precompute_corpus_gold_chunks as _precompute_corpus_gold_chunks,
    )
    from yaw.optimize.datasets import (
        scan_split_scout_candidates as _scan_split_scout_candidates,
    )

    corpus = [
        {
            "idx": f"doc_{i:02d}",
            "title": f"Beacon Doc {i:02d}",
            "text": f"Aurora beacon telemetry sector{i:02d} summary.",
        }
        for i in range(16)
    ]
    questions = [
        {
            "question": "Aurora beacon sector00 sector01 sector02 sector03 sector04 zqzqtailprobe",
            "answer": "sector00",
            "gold_docs": ["Beacon Doc 00\nAurora beacon telemetry sector00 summary."],
        }
    ]
    bundle = make_sample_bundle(tmp_path / "tail16", "sample", corpus, questions)
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = YawConfig(
        workspace_root=ws,
        corpus_root=bundle.documents_root,
        chunk_size=500,
        chunk_overlap=0,
        min_chunk_size=10,
    )
    ex = dspy.Example(
        question=questions[0]["question"],
        answer=questions[0]["answer"],
        gold_answers=[questions[0]["answer"]],
        gold_docs=questions[0]["gold_docs"],
    ).with_inputs("question")

    async def _run() -> tuple[str, str, set[int], set[int]]:
        topics = (
            ("aurora", "beacon", "telemetry"),
            ("sector00",),
            ("sector01",),
            ("sector02",),
            ("sector03",),
            ("sector04",),
        )
        async with yrt.runtime_lifespan(
            cfg,
            live=False,
            wait_for_ready=True,
            ready_timeout=None,
            embed_fn=lambda ts: topic_embed(ts, dim=24, topics=topics),
            enable_scout=False,
        ) as rt:

            def _check() -> tuple[str, str, set[int], set[int]]:
                cands, _ = _scan_split_scout_candidates(rt, [ex])
                assert len(cands) == 1
                _, top5, tail_cands, _ = cands[0]
                assert 2 <= len(top5) <= 5
                assert len(top5) + len(tail_cands) == 16
                precomputed = _precompute_corpus_gold_chunks(rt, list(questions[0]["gold_docs"]))
                full_exs = _assemble_scout_examples(rt, cands, precomputed, chunk_size=500)
                assert len(full_exs) == 1

                # Stale 1 of top-k so fresh_top stays sparse; tail must remain strictly in Ranks 6-20.
                sparse_top5 = [top5[0], replace(top5[1], stale_on_disk=True), *top5[2:]]
                sparse_exs = _assemble_scout_examples(
                    rt, [(ex, sparse_top5, tail_cands, False)], precomputed, chunk_size=500
                )
                assert len(sparse_exs) == 1
                fresh_top_ids = {int(hp.pointer.chunk_id) for hp in sparse_top5 if not hp.stale_on_disk}
                tail_ids = {int(cid) for cid, _ in tail_cands}
                return str(full_exs[0].passages), str(sparse_exs[0].passages), fresh_top_ids, tail_ids

            return await asyncio.to_thread(_check)

    full_passages, sparse_passages, fresh_top_ids, tail_ids = asyncio.run(_run())
    assert "Ranks 1-5:" in full_passages and "Ranks 6-20:" in full_passages
    _, full_tail_sec = full_passages.split("Ranks 6-20:\n", 1)
    assert all(f"[chunk_id={cid}]" in full_tail_sec for cid in tail_ids)

    ranks1_5_sec, ranks6_20_sec = sparse_passages.split("\n\nRanks 6-20:\n", 1)
    assert all(f"[chunk_id={cid}]" in ranks1_5_sec for cid in fresh_top_ids)
    assert all(f"[chunk_id={cid}]" not in ranks1_5_sec for cid in tail_ids)
    assert all(f"[chunk_id={cid}]" in ranks6_20_sec for cid in tail_ids)
