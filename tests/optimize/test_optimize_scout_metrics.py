"""Tests for Scout GEPA rich-feedback metrics, Shannon DF bridge, and SQLite conn pools."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import dspy
import numpy as np
import pytest
from numpy.typing import NDArray

from tests.wire_replay import topic_embed
from yaw.core import YawConfig, YawRuntimeError, require_path
from yaw.datasets import prepare_dataset_bundle
from yaw.optimize import scout_gepa_metric


def test_scout_gepa_metric_scoring_and_guards(tmp_path: Path) -> None:
    import contextlib

    from tests.wire_replay import make_test_config
    from yaw.pipeline import close_pipeline, start_pipeline, update_pipeline_once
    from yaw.retrieval import build_retrieval_index, open_readonly_db

    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir(parents=True)
    # 8 corpus docs: "commonterm" has df=8 (0 bits), "midterm" has df=4 (1 bit),
    # while "dynamic", "iteration", "scheduling", "variable", "sequence" have df=1 (3 bits each).
    (corpus_dir / "cb.md").write_text(
        "# Continuous Batching\ncommonterm midterm dynamic iteration scheduling variable sequence requests.\n",
        encoding="utf-8",
    )
    for i in range(7):
        extra = "midterm " if i < 3 else ""
        (corpus_dir / f"dist_{i}.md").write_text(
            f"# Static Padding {i}\ncommonterm {extra}static slot buffer {i}.\n",
            encoding="utf-8",
        )

    topics = (
        ("continuous", "batching", "dynamic", "iteration", "scheduling", "variable", "sequence"),
        ("uneven", "prompt", "lengths"),
        ("static", "slot", "buffer"),
        ("commonterm",),
    )

    def _embed(texts: list[str]) -> NDArray[np.float32]:
        return topic_embed(texts, dim=32, topics=topics, weight=2.0, noise_scale=0.01)

    cfg = make_test_config(tmp_path, chunk_size=500, chunk_overlap=0, min_chunk_size=10)
    session = start_pipeline(cfg, embed_fn=_embed, live=False)
    try:
        update_pipeline_once(session)
    finally:
        close_pipeline(session)

    assert cfg.db_path is not None
    with contextlib.closing(open_readonly_db(cfg.db_path)) as conn:
        index = build_retrieval_index(
            conn, expected_embedding_model=cfg.embedding_model, expected_task_mode=cfg.embedding_task_mode
        )
        cb_pos = next(i for i in range(index.size) if index.rel_path_at(i) == "cb.md")
        dist_pos = next(i for i in range(index.size) if index.rel_path_at(i) == "dist_0.md")
        cb_cid = int(index.chunk_ids[cb_pos])
        dist_cid = int(index.chunk_ids[dist_pos])

        abstain_gold = dspy.Example(
            query="What is the secret launch code?",
            passages=f"[chunk_id={cb_cid}] (cb.md:1-2) score=0.400:\nContinuous Batching\n...",
            existing_slugs="none",
            source_titles={cb_cid: "Continuous Batching"},
            fresh_ids=[cb_cid],
            gold_docs=[],
            gold_answers=["Insufficient references in corpus"],
            should_abstain=True,
        )
        assert scout_gepa_metric(abstain_gold, dspy.Prediction(body="ABSTAIN")).score == pytest.approx(1.0)
        bad_abstain = scout_gepa_metric(
            abstain_gold, dspy.Prediction(body=f"Apollo launched in 1969 [chunk_id={cb_cid}].")
        )
        assert bad_abstain.score == pytest.approx(0.0)
        assert "ABSTAIN" in bad_abstain.feedback

        gold_doc = "Continuous Batching\ncommonterm midterm dynamic iteration scheduling variable sequence requests."
        gold = dspy.Example(
            query="How are uneven prompt lengths scheduled?",
            passages=(
                f"[chunk_id={cb_cid}] (cb.md:1-2) score=0.400:\n{gold_doc}\n\n"
                f"[chunk_id={dist_cid}] (dist_0.md:1-2) score=0.350:\n"
                "Static Padding 0\ncommonterm midterm static slot buffer 0."
            ),
            existing_slugs="existing-note",
            source_titles={cb_cid: "Continuous Batching", dist_cid: "Static Padding 0"},
            fresh_ids=[cb_cid, dist_cid],
            gold_docs=[gold_doc],
            gold_answers=["continuous batching"],
            should_abstain=False,
            chunk_size=500,
        )

        # Missing RetrievalIndex / conn / embed_fn on valid non-abstain card must fail fast
        with pytest.raises(YawRuntimeError) as exc_ctx:
            scout_gepa_metric(
                gold,
                dspy.Prediction(
                    slug="ok-slug",
                    pref_label="Continuous Batching",
                    alt_labels="dynamic iteration scheduling",
                    related_titles="Continuous Batching",
                    body=f"Summary [chunk_id={cb_cid}].",
                ),
            )
        assert exc_ctx.value.code == "CONSISTENCY_ERROR"

        perfect = scout_gepa_metric(
            gold,
            dspy.Prediction(
                slug="continuous-batching-bridge",
                pref_label="Continuous Batching",
                alt_labels="uneven prompt lengths, dynamic iteration scheduling, variable sequence requests, midterm",
                related_titles="Continuous Batching",
                kind="concept",
                body=f"Uneven prompt lengths map to dynamic iteration scheduling [chunk_id={cb_cid}].",
            ),
            index=index,
            conn=conn,
            embed_fn=_embed,
        )
        assert perfect.score > 0.85

        # Shannon DF weighting: bridging only common/medium-DF terms scores strictly below rare DF=1 terms
        common_only = scout_gepa_metric(
            gold,
            dspy.Prediction(
                slug="common-df-bridge",
                pref_label="Continuous Batching",
                alt_labels="uneven prompt lengths, commonterm, midterm",
                related_titles="Continuous Batching",
                kind="concept",
                body=f"Uneven prompt lengths note [chunk_id={cb_cid}].",
            ),
            index=index,
            conn=conn,
            embed_fn=_embed,
        )
        assert 0.0 < common_only.score < perfect.score

        # Off-topic query alignment drops query_capture and overall utility
        off_topic = scout_gepa_metric(
            gold,
            dspy.Prediction(
                slug="off-topic-bridge",
                pref_label="Continuous Batching",
                alt_labels="dynamic iteration scheduling, variable sequence requests, midterm",
                related_titles="Continuous Batching",
                kind="concept",
                body=f"Static slot buffer unrelated text [chunk_id={cb_cid}].",
            ),
            index=index,
            conn=conn,
            embed_fn=_embed,
        )
        assert off_topic.score < perfect.score

        # Hard epistemic gate failures -> 0.0 (no index needed for early gates; slug collision -> 0.0)
        assert scout_gepa_metric(gold, dspy.Prediction(body="   ")).score == pytest.approx(0.0)
        assert scout_gepa_metric(gold, dspy.Prediction(body="ABSTAIN")).score == pytest.approx(0.0)
        assert scout_gepa_metric(
            gold,
            dspy.Prediction(slug="../escape", pref_label="Bad", alt_labels="x", related_titles="none", body="x"),
        ).score == pytest.approx(0.0)
        assert scout_gepa_metric(
            gold,
            dspy.Prediction(
                slug="ok-slug",
                pref_label="Continuous Batching",
                alt_labels="dynamic scheduling",
                related_titles="Continuous Batching",
                body="Summary omitting inline chunk id.",
            ),
        ).score == pytest.approx(0.0)
        assert scout_gepa_metric(
            gold,
            dspy.Prediction(
                slug="ok-slug",
                pref_label="Continuous Batching",
                alt_labels="dynamic scheduling",
                related_titles="Continuous Batching",
                body="Cites ungrounded [chunk_id=99999999].",
            ),
        ).score == pytest.approx(0.0)
        assert scout_gepa_metric(
            gold,
            dspy.Prediction(
                slug="existing-note",
                pref_label="Continuous Batching",
                alt_labels="dynamic iteration scheduling, variable sequence requests",
                related_titles="Continuous Batching",
                body=f"Colliding slug [chunk_id={cb_cid}].",
            ),
            index=index,
            conn=conn,
            embed_fn=_embed,
        ).score == pytest.approx(0.0)

        oversized = scout_gepa_metric(
            gold,
            dspy.Prediction(
                slug="ok-slug",
                pref_label="Continuous Batching",
                alt_labels="uneven prompt lengths, dynamic iteration scheduling, variable sequence requests, midterm",
                related_titles="Continuous Batching",
                body=("Uneven prompt lengths dynamic iteration scheduling " * 15) + f"[chunk_id={cb_cid}]",
            ),
            index=index,
            conn=conn,
            embed_fn=_embed,
        )
        assert 0.0 < oversized.score < perfect.score
        assert "UTF-8 bytes" in oversized.feedback

        # Missing related_titles and citing distractor gives 0.0 via geometric utility + actionable feedback
        partial = scout_gepa_metric(
            gold,
            dspy.Prediction(
                slug="new-slug",
                pref_label="Scheduling Note",
                alt_labels="none",
                related_titles="Wrong Title",
                body=f"Generic summary citing distractor [chunk_id={dist_cid}].",
            ),
            index=index,
            conn=conn,
            embed_fn=_embed,
        )
        assert partial.score == pytest.approx(0.0)
        assert "related_titles" in partial.feedback
        assert "skos:altLabel" in partial.feedback
        assert "[chunk_id=<int>]" in partial.feedback

        # Non-submit ReAct termination fails hard with 0.0
        bad_term = scout_gepa_metric(
            gold,
            dspy.Prediction(
                slug="ok-slug",
                pref_label="Continuous Batching",
                alt_labels="dynamic iteration scheduling",
                related_titles="Continuous Batching",
                body=f"Summary [chunk_id={cb_cid}].",
                termination_reason="max_iters",
            ),
            index=index,
            conn=conn,
            embed_fn=_embed,
        )
        assert bad_term.score == pytest.approx(0.0)
        assert "max_iters" in bad_term.feedback

        # Reverse full-corpus gold F1: cb_cid omitted from fresh_ids, dug up via pred.history tools
        r5_zero_gold = dspy.Example(
            query="How are uneven prompt lengths scheduled?",
            passages=f"[chunk_id={dist_cid}] (dist_0.md:1-2) score=0.350:\nStatic Padding 0\n...",
            existing_slugs="none",
            source_titles={dist_cid: "Static Padding 0"},
            fresh_ids=[dist_cid],
            gold_chunk_ids=[cb_cid],
            full_gold_chunk_ids=[cb_cid],
            gold_source_titles={cb_cid: "Continuous Batching"},
            gold_docs=[gold_doc],
            gold_answers=["continuous batching"],
            should_abstain=False,
            chunk_size=500,
        )
        assert scout_gepa_metric(
            r5_zero_gold,
            dspy.Prediction(
                slug="dug-gold-no-history",
                pref_label="Continuous Batching",
                alt_labels="uneven prompt lengths, dynamic iteration scheduling",
                related_titles="Continuous Batching",
                body=f"Uneven prompt lengths map to dynamic iteration scheduling [chunk_id={cb_cid}].",
            ),
            index=index,
            conn=conn,
            embed_fn=_embed,
        ).score == pytest.approx(0.0)
        dug_pred = dspy.Prediction(
            slug="dug-gold-bridge",
            pref_label="Continuous Batching",
            alt_labels="uneven prompt lengths, dynamic iteration scheduling, variable sequence requests, midterm",
            related_titles="Continuous Batching",
            kind="concept",
            body=f"Uneven prompt lengths map to dynamic iteration scheduling [chunk_id={cb_cid}].",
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
                                    "value": f"[chunk_id={cb_cid}] (cb.md:1-2) score=0.500:\nContinuous Batching",
                                    "is_error": False,
                                }
                            ],
                        }
                    }
                ]
            },
        )
        dug_res = scout_gepa_metric(r5_zero_gold, dug_pred, index=index, conn=conn, embed_fn=_embed)
        assert dug_res.score > 0.85


def test_gold_doc_set_f1_and_length_invariant_shannon_vocab_bridge(tmp_path: Path) -> None:
    """Gold-Document Set F1 scores 1.0 across 10-chunk docs; Shannon vocab_bridge is length-invariant & anti-spam."""
    import contextlib

    from tests.wire_replay import make_test_config
    from yaw.optimize.scout_scoring import compute_shannon_vocab_bridge as _compute_shannon_vocab_bridge
    from yaw.optimize.scout_scoring import compute_src_f1 as _compute_src_f1
    from yaw.pipeline import close_pipeline, start_pipeline, update_pipeline_once
    from yaw.retrieval import build_retrieval_index, open_readonly_db

    # 1. Unit invariant on _compute_src_f1 with multi-chunk gold_doc_groups
    g1 = list(range(100, 110))
    g2 = list(range(200, 210))
    assert _compute_src_f1([103, 207], [*g1, *g2], [g1, g2]) == pytest.approx(1.0)
    assert _compute_src_f1([103], [*g1, *g2], [g1, g2]) == pytest.approx(2.0 * 1.0 * 0.5 / 1.5)
    assert _compute_src_f1([103, 207, 999], [*g1, *g2], [g1, g2]) == pytest.approx(2.0 * (2 / 3) * 1.0 / (5 / 3))
    assert _compute_src_f1([999], [*g1, *g2], [g1, g2]) == pytest.approx(0.0)
    assert _compute_src_f1([], [*g1, *g2], [g1, g2]) == pytest.approx(0.0)

    # 2. Full-corpus metric + huge-doc Shannon vocab_bridge + anti-spam
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir(parents=True)
    doc1_lines = [f"DocOneFact{i} xenoncryostat{i} telemetry line {i}." for i in range(10)]
    doc2_lines = [f"DocTwoFact{i} niobiumcoil{i} calibration line {i}." for i in range(10)]
    huge_extra = " ".join(f"uniquetok{k}" for k in range(300))
    (corpus_dir / "doc1.md").write_text(
        "# Doc One\n" + "\n".join(doc1_lines) + "\n" + huge_extra + "\n", encoding="utf-8"
    )
    (corpus_dir / "doc2.md").write_text("# Doc Two\n" + "\n".join(doc2_lines) + "\n", encoding="utf-8")
    for i in range(6):
        (corpus_dir / f"dist_{i}.md").write_text(
            f"# Distractor {i}\nUnrelated warehouse manifest {i}.\n", encoding="utf-8"
        )

    topics = (("xenoncryostat0", "niobiumcoil0"), ("warehouse", "manifest"))

    def _embed(texts: list[str]) -> NDArray[np.float32]:
        return topic_embed(texts, dim=24, topics=topics, weight=2.0, noise_scale=0.01)

    cfg = make_test_config(tmp_path, chunk_size=120, chunk_overlap=0, min_chunk_size=15)
    session = start_pipeline(cfg, embed_fn=_embed, live=False)
    try:
        update_pipeline_once(session)
    finally:
        close_pipeline(session)

    assert cfg.db_path is not None
    with contextlib.closing(open_readonly_db(cfg.db_path)) as conn:
        index = build_retrieval_index(
            conn, expected_embedding_model=cfg.embedding_model, expected_task_mode=cfg.embedding_task_mode
        )
        d1_cids = [int(index.chunk_ids[i]) for i in range(index.size) if index.rel_path_at(i) == "doc1.md"]
        d2_cids = [int(index.chunk_ids[i]) for i in range(index.size) if index.rel_path_at(i) == "doc2.md"]
        dist_cid = next(int(index.chunk_ids[i]) for i in range(index.size) if index.rel_path_at(i) == "dist_0.md")
        assert len(d1_cids) >= 3 and len(d2_cids) >= 2

        gd1 = (corpus_dir / "doc1.md").read_text(encoding="utf-8")
        gd2 = (corpus_dir / "doc2.md").read_text(encoding="utf-8")
        gold_ex = dspy.Example(
            query="How do xenoncryostat0 and niobiumcoil0 link?",
            passages=(
                f"[chunk_id={d1_cids[0]}] (doc1.md:1-2) score=0.500:\n{doc1_lines[0]}\n\n"
                f"[chunk_id={d2_cids[0]}] (doc2.md:1-2) score=0.450:\n{doc2_lines[0]}\n\n"
                f"[chunk_id={dist_cid}] (dist_0.md:1-2) score=0.300:\nDistractor 0"
            ),
            existing_slugs="none",
            source_titles={d1_cids[0]: "Doc One", d2_cids[0]: "Doc Two", dist_cid: "Distractor 0"},
            fresh_ids=[d1_cids[0], d2_cids[0], dist_cid],
            gold_chunk_ids=[*d1_cids, *d2_cids],
            full_gold_chunk_ids=[*d1_cids, *d2_cids],
            gold_doc_chunk_groups=[d1_cids, d2_cids],
            gold_source_titles={d1_cids[0]: "Doc One", d2_cids[0]: "Doc Two"},
            gold_docs=[gd1, gd2],
            gold_answers=["xenoncryostat0"],
            should_abstain=False,
            chunk_size=1000,
        )

        perfect_pred = dspy.Prediction(
            slug="doc-one-two-bridge",
            pref_label="Doc One Two Bridge",
            alt_labels="xenoncryostat0, niobiumcoil0, DocOneFact0, DocTwoFact0",
            related_titles="Doc One, Doc Two",
            kind="synthesis",
            body=f"Links xenoncryostat0 [chunk_id={d1_cids[0]}] and niobiumcoil0 [chunk_id={d2_cids[0]}].",
        )
        res_perf = scout_gepa_metric(gold_ex, perfect_pred, index=index, conn=conn, embed_fn=_embed)
        assert "gold_f1=1.00" in res_perf.feedback

        missed_doc_pred = dspy.Prediction(
            slug="doc-one-only",
            pref_label="Doc One Bridge",
            alt_labels="xenoncryostat0, niobiumcoil0, DocOneFact0, DocTwoFact0",
            related_titles="Doc One",
            kind="synthesis",
            body=f"Links xenoncryostat0 [chunk_id={d1_cids[0]}] only.",
        )
        res_missed = scout_gepa_metric(gold_ex, missed_doc_pred, index=index, conn=conn, embed_fn=_embed)
        assert res_perf.score > 0.0
        assert res_missed.score < res_perf.score
        assert "Missed 1 gold document" in res_missed.feedback

        distractor_pred = dspy.Prediction(
            slug="doc-with-distractor",
            pref_label="Doc Bridge",
            alt_labels="xenoncryostat0, niobiumcoil0, DocOneFact0, DocTwoFact0",
            related_titles="Doc One, Doc Two",
            kind="synthesis",
            body=(
                f"Links xenoncryostat0 [chunk_id={d1_cids[0]}] and niobiumcoil0 [chunk_id={d2_cids[0]}] "
                f"with distractor [chunk_id={dist_cid}]."
            ),
        )
        res_dist = scout_gepa_metric(gold_ex, distractor_pred, index=index, conn=conn, embed_fn=_embed)
        assert res_dist.score < res_perf.score
        assert f"Remove distractor [chunk_id=<int>] citation(s) [{dist_cid}]" in res_dist.feedback

        # Length-invariant Shannon vocab_bridge: concise rare-token label scores high even on huge docs;
        # spamming unrelated alt_labels expands k_slot and strictly reduces vocab_bridge.
        concise_vb = _compute_shannon_vocab_bridge(
            conn,
            index,
            "Cryostat link?",
            "DocOneFact1",
            ["xenoncryostat0", "niobiumcoil0", "uniquetok1", "uniquetok2", "DocOneFact0", "DocTwoFact0"],
            [gd1, gd2],
            ["xenoncryostat0"],
            [],
            [*d1_cids, *d2_cids],
        )
        spammed_vb = _compute_shannon_vocab_bridge(
            conn,
            index,
            "Cryostat link?",
            "DocOneFact1",
            ["xenoncryostat0", "niobiumcoil0", *[f"spamnoise{j}" for j in range(40)]],
            [gd1, gd2],
            ["xenoncryostat0"],
            [],
            [*d1_cids, *d2_cids],
        )
        assert concise_vb == pytest.approx(1.0)
        assert spammed_vb < 0.2 < concise_vb


def test_scout_gepa_metric_reuses_thread_local_readonly_sqlite_connections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gate 3: _make_scout_gepa_metric reuses per-thread ?mode=ro WAL connections and closes cleanly."""
    import asyncio
    import sqlite3
    from concurrent.futures import ThreadPoolExecutor

    import yaw.retrieval as yret
    import yaw.runtime as yrt
    from yaw.optimize.scout_metrics import make_scout_gepa_metric as _make_scout_gepa_metric

    corpus = [{"idx": "d1", "title": "Apollo", "text": "Neil Armstrong commanded Apollo 11."}]
    cp, qp = tmp_path / "tl_c.json", tmp_path / "tl_q.json"
    cp.write_text(json.dumps(corpus), encoding="utf-8")
    qp.write_text(
        json.dumps(
            [
                {
                    "question": "Who commanded Apollo 11?",
                    "answer": "Neil Armstrong",
                    "gold_docs": ["Apollo\nNeil Armstrong commanded Apollo 11."],
                }
            ]
        ),
        encoding="utf-8",
    )
    bundle = prepare_dataset_bundle("sample", cp, qp, tmp_path / "tl_bundles")
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = YawConfig(
        workspace_root=ws,
        corpus_root=bundle.documents_root,
        chunk_size=500,
        chunk_overlap=0,
        min_chunk_size=10,
    )
    topics = (("apollo", "armstrong"),)

    opened_conns: list[tuple[int, Any]] = []
    open_lock = threading.Lock()
    orig_open = yret.open_readonly_db

    def _spy_open(db_path):
        conn = orig_open(db_path)
        with open_lock:
            opened_conns.append((threading.get_ident(), conn))
        return conn

    monkeypatch.setattr(yret, "open_readonly_db", _spy_open)

    async def _run() -> None:
        async with yrt.runtime_lifespan(
            cfg,
            live=False,
            wait_for_ready=True,
            ready_timeout=None,
            embed_fn=lambda t: topic_embed(t, dim=16, topics=topics, weight=2.0, noise_scale=0.005),
        ) as rt:
            metric = _make_scout_gepa_metric(rt)
            idx = yrt.get_retrieval_index(rt)
            cid = int(idx.chunk_ids[0])
            ex = dspy.Example(
                query="Who commanded Apollo 11?",
                passages=f"[chunk_id={cid}] (d1.md:1-2) score=0.5:\nApollo\nNeil Armstrong commanded Apollo 11.",
                existing_slugs="none",
                source_titles={cid: "Apollo"},
                fresh_ids=[cid],
                gold_chunk_ids=[cid],
                full_gold_chunk_ids=[cid],
                gold_doc_chunk_groups=[[cid]],
                gold_source_titles={cid: "Apollo"},
                gold_docs=["Apollo\nNeil Armstrong commanded Apollo 11."],
                gold_answers=["Neil Armstrong"],
                should_abstain=False,
                chunk_size=500,
            )
            pred = dspy.Prediction(
                slug="apollo-bridge",
                pref_label="Apollo",
                alt_labels="Neil Armstrong, Apollo 11",
                related_titles="Apollo",
                kind="concept",
                body=f"Neil Armstrong commanded Apollo 11 [chunk_id={cid}].",
            )

            def _worker_eval() -> list[float]:
                return [metric(ex, pred).score for _ in range(4)]

            def _exercise() -> None:
                opened_conns.clear()
                with ThreadPoolExecutor(max_workers=2) as pool:
                    f1 = pool.submit(_worker_eval)
                    f2 = pool.submit(_worker_eval)
                    assert len(f1.result()) == 4
                    assert len(f2.result()) == 4
                # 8 metric evaluations across 2 threads opened at most 1 connection per worker thread
                assert 1 <= len(opened_conns) <= 2
                # Teardown closes every tracked connection
                close_fn = getattr(metric, "close", None)
                assert callable(close_fn)
                close_fn()
                for _, c in opened_conns:
                    with pytest.raises(sqlite3.ProgrammingError):
                        c.execute("SELECT 1")

            await asyncio.to_thread(_exercise)

    asyncio.run(_run())


def test_make_scout_gepa_metric_caches_qa_artifact_and_bypasses_lock_for_openai_embedder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import contextlib
    import threading

    import yaw.qa as yqa
    import yaw.retrieval as yret
    import yaw.runtime as yrt
    from yaw.optimize.scout_metrics import make_scout_gepa_metric as _make_scout_gepa_metric
    from yaw.pipeline import OpenAIBatchEmbedder

    ws = tmp_path / "ws_cache"
    ws.mkdir()
    corpus = ws / "corpus"
    corpus.mkdir()
    (corpus / "doc.md").write_text("# Apollo\nNeil Armstrong commanded Apollo 11.\n", encoding="utf-8")
    qa_prog = ws / "qa.json"
    qa_prog.write_text(json.dumps({"react": {"signature": {"instructions": "TEST_INST"}}}), encoding="utf-8")

    cfg = YawConfig(
        workspace_root=ws,
        corpus_root=corpus,
        compiled_program_path=qa_prog,
        chunk_size=500,
        chunk_overlap=0,
        min_chunk_size=10,
    )
    read_calls = 0
    orig_load_state = yqa.load_qa_artifact_state

    def _spy_load_state(path: Path | None) -> dict[str, Any] | None:
        nonlocal read_calls
        read_calls += 1
        return orig_load_state(path)

    monkeypatch.setattr(yqa, "load_qa_artifact_state", _spy_load_state)

    async def _run() -> None:
        async with yrt.runtime_lifespan(
            cfg,
            live=False,
            wait_for_ready=True,
            ready_timeout=None,
            embed_fn=lambda t: topic_embed(t, dim=16, topics=(("apollo", "armstrong"),), weight=2.0, noise_scale=0.005),
        ) as rt:
            metric = _make_scout_gepa_metric(rt, qa_artifact_path=qa_prog)
            assert read_calls == 1
            getattr(metric, "close", lambda: None)()

            # Verify OpenAIBatchEmbedder bypasses embed_lock (concurrent calls do not serialize)
            batch_embedder = OpenAIBatchEmbedder(cfg)
            entered = threading.Barrier(2, timeout=2.0)
            orig_call = OpenAIBatchEmbedder.__call__

            def _concurrent_call(self: OpenAIBatchEmbedder, texts: list[str]) -> NDArray[np.float32]:
                _ = self
                entered.wait()
                return topic_embed(texts, dim=16, topics=(("apollo", "armstrong"),), weight=2.0, noise_scale=0.005)

            monkeypatch.setattr(OpenAIBatchEmbedder, "__call__", _concurrent_call)
            _ = orig_call
            rt.embed_fn = batch_embedder
            rt.embed_uses_async = True
            metric2 = _make_scout_gepa_metric(rt)
            idx = yrt.get_retrieval_index(rt)
            cid = int(idx.chunk_ids[0])
            ex = dspy.Example(
                query="Who commanded Apollo 11?",
                passages=f"[chunk_id={cid}] (doc.md:1-2) score=0.5:\nApollo\nNeil Armstrong commanded Apollo 11.",
                existing_slugs="none",
                source_titles={cid: "Apollo"},
                fresh_ids=[cid],
                gold_chunk_ids=[cid],
                full_gold_chunk_ids=[cid],
                gold_doc_chunk_groups=[[cid]],
                gold_source_titles={cid: "Apollo"},
                gold_docs=["Apollo\nNeil Armstrong commanded Apollo 11."],
                gold_answers=["Neil Armstrong"],
                should_abstain=False,
                chunk_size=500,
            )
            pred = dspy.Prediction(
                slug="apollo-bridge",
                pref_label="Apollo",
                alt_labels="Neil Armstrong",
                related_titles="Apollo",
                kind="concept",
                body=f"Neil Armstrong commanded Apollo 11 [chunk_id={cid}].",
            )
            try:
                from concurrent.futures import ThreadPoolExecutor

                def _exec() -> tuple[float, float]:
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        f1 = pool.submit(lambda: metric2(ex, pred).score)
                        f2 = pool.submit(lambda: metric2(ex, pred).score)
                        return f1.result(), f2.result()

                s1, s2 = await asyncio.to_thread(_exec)
                assert s1 >= 0.0 and s2 >= 0.0
            finally:
                getattr(metric2, "close", lambda: None)()

            # Verify make_isolated_readonly_tools enforces chunk_id >= 1 and include_island=False on read_chunk
            db_path = require_path(cfg.db_path, "db_path")
            with contextlib.closing(yret.open_readonly_db(db_path)) as ro_conn:
                _, _, _, read_fn = yrt.make_isolated_readonly_tools(
                    ro_conn, idx, corpus, cfg.wiki_root, None, rt.embed_fn, cfg.embedding_task_mode
                )
                with pytest.raises(ValueError, match="positive integer"):
                    read_fn(0)
                assert f"[chunk_id={cid}]" in read_fn(cid)

    asyncio.run(_run())
