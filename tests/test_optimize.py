"""Checks for the active DSPy optimizer's scoring, bare-ReAct proposer, Optuna removal, and workspace boundaries."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, cast, override

import dspy
import numpy as np
import pytest
from dspy.utils.callback import BaseCallback
from filelock import FileLock
from numpy.typing import NDArray

import yaw.optimize
from tests.wire_replay import start_wire_replay_server, tool_reply, topic_embed
from yaw.core import YawConfig, YawRuntimeError, require_path, resolve_coco_state_root
from yaw.datasets import (
    DEFAULT_GEPA_DATASETS,
    doc_matches_gold,
    prepare_dataset_bundle,
    prepare_sharded_dataset_bundle,
    score_retrieval_recalls,
    select_disjoint_dev_indices,
)
from yaw.optimize import (
    _build_train_val_splits,
    _corpus_recall_5,
    _format_reflective_overview,
    _inspect_reflective_example,
    _load_slice,
    _resolve_dataset_refs,
    make_react_instruction_proposer,
    optimize_dspy,
    qa_gepa_metric,
    scout_gepa_metric,
)
from yaw.qa import ABSTAIN_REPLY, QASignature, build_qa_agent
from yaw.wiki import build_scout_predictor, create_lm, lint_wiki


def test_gepa_scores_inline_citations_against_react_observations():
    text = "Neil Armstrong commanded Apollo 11."
    gold = dspy.Example(gold_answers=["Neil Armstrong"], gold_docs=[text])
    history = {
        "messages": [
            {
                "tool_calls": {
                    "tool_calls": [{"id": "search", "name": "search_passages"}],
                    "tool_call_results": [
                        {"tool_call_id": "search", "value": f"[chunk_id=42] (apollo.md:1-2) score=1.000:\n{text}"}
                    ],
                }
            }
        ]
    }
    grounded = qa_gepa_metric(gold, dspy.Prediction(answer="Neil Armstrong [chunk_id=42]", history=history))
    invented = qa_gepa_metric(gold, dspy.Prediction(answer="Neil Armstrong [chunk_id=99]", history=history))
    uncited = qa_gepa_metric(gold, dspy.Prediction(answer="Neil Armstrong", history=history))
    assert grounded.score == pytest.approx(1.0)
    assert invented.score == pytest.approx(0.0)
    assert "citation_grounding=0.00" in invented.feedback
    assert uncited.score == pytest.approx(0.0)

    # Multi-passage dump (20 passages in 1 observation) is strictly penalized vs concise 1-passage retrieval
    bloated_obs = "\n\n".join(
        [f"[chunk_id=42] (apollo.md:1-2) score=1.000:\n{text}"]
        + [f"[chunk_id={100 + i}] (dist_{i}.md:1-1) score=0.100:\nFiller {i}." for i in range(19)]
    )
    bloated_hist = {
        "messages": [
            {
                "tool_calls": {
                    "tool_calls": [{"id": "search", "name": "search_passages"}],
                    "tool_call_results": [{"tool_call_id": "search", "value": bloated_obs}],
                }
            }
        ]
    }
    bloated = qa_gepa_metric(gold, dspy.Prediction(answer="Neil Armstrong [chunk_id=42]", history=bloated_hist))
    assert 0.0 < bloated.score < grounded.score


def test_gepa_abstention_error_tool_calls_and_deduped_gold_docs() -> None:
    assert ABSTAIN_REPLY.lower() in QASignature.instructions.lower()

    assert not hasattr(yaw.optimize, "_ABSTAIN_PHRASES")
    # Answerable query: wrongful abstention MUST score 0.0
    for reply in (ABSTAIN_REPLY, ABSTAIN_REPLY.swapcase()):
        res_abs = qa_gepa_metric(
            dspy.Example(gold_answers=["Neil Armstrong"]),
            dspy.Prediction(answer=reply),
        )
        assert res_abs.score == pytest.approx(0.0)
        assert "Do not abstain" in res_abs.feedback

    # Unanswerable ERB refusal query: exact abstention without citations scores 1.0, others 0.0
    refusal_gold = dspy.Example(gold_answers=["Info Not Found"], gold_docs=[])
    assert qa_gepa_metric(refusal_gold, dspy.Prediction(answer=ABSTAIN_REPLY)).score == pytest.approx(1.0)
    assert qa_gepa_metric(refusal_gold, dspy.Prediction(answer=f"{ABSTAIN_REPLY} [chunk_id=1]")).score == pytest.approx(
        0.0
    )
    assert qa_gepa_metric(refusal_gold, dspy.Prediction(answer="Neil Armstrong [chunk_id=1]")).score == pytest.approx(
        0.0
    )

    res_non_canon = qa_gepa_metric(
        dspy.Example(gold_answers=["Neil Armstrong"]),
        dspy.Prediction(answer="insufficient evidence"),
    )
    assert res_non_canon.score == pytest.approx(0.0)
    assert "citation_grounding=0.00" in res_non_canon.feedback
    assert "Cite passages" in res_non_canon.feedback

    doc1 = "Neil Armstrong commanded Apollo 11."
    doc2 = "Buzz Aldrin piloted the lunar module."
    history = {
        "messages": [
            {
                "tool_calls": {
                    "tool_calls": [
                        {"id": "err1", "name": "read_chunk"},
                        {"id": "ok1", "name": "search_passages"},
                    ],
                    "tool_call_results": [
                        {
                            "tool_call_id": "err1",
                            "name": "read_chunk",
                            "value": "[chunk_id=999] (bad.md:1-1) score=1.000:\nError: bad id",
                            "is_error": True,
                        },
                        {
                            "tool_call_id": "ok1",
                            "name": "search_passages",
                            "value": f"[chunk_id=42] (apollo.md:1-2) score=1.000:\n{doc1}",
                            "is_error": False,
                        },
                    ],
                }
            },
            {
                "tool_calls": {
                    "tool_calls": [{"id": "sub1", "name": "submit"}],
                    "tool_call_results": [
                        {
                            "tool_call_id": "sub1",
                            "name": "submit",
                            "value": {"answer": "Neil Armstrong [chunk_id=42]"},
                            "is_error": False,
                        }
                    ],
                }
            },
        ]
    }
    gold_dup = dspy.Example(gold_answers=["Neil Armstrong"], gold_docs=[doc1, doc1, doc2])
    obs_blocks = [f"[chunk_id=42] (apollo.md:1-2) score=1.000:\n{doc1}"]
    expected_recall = score_retrieval_recalls([[doc1, doc1, doc2]], [obs_blocks], k_list=(1,))[0]["Recall@1"]
    assert expected_recall == pytest.approx(0.5)

    res_err_count = qa_gepa_metric(
        gold_dup,
        dspy.Prediction(answer="Neil Armstrong [chunk_id=42]", history=history),
    )
    assert "tool_calls=2." in res_err_count.feedback
    assert "citation_grounding=1.00" in res_err_count.feedback
    assert 0.0 <= res_err_count.score <= 1.0
    assert res_err_count.score == pytest.approx((1.0 * expected_recall * 1.0 * 1.0) ** 0.25)

    # Citing an errored observation must NOT count as grounded
    res_cite_err = qa_gepa_metric(
        gold_dup,
        dspy.Prediction(answer="Neil Armstrong [chunk_id=999]", history=history),
    )
    assert "tool_calls=2." in res_cite_err.feedback
    assert "citation_grounding=0.00" in res_cite_err.feedback
    assert res_cite_err.score == pytest.approx(0.0)

    # Dead trajectory / citations / pred_trace fields must be ignored when history is absent
    res_no_hist = qa_gepa_metric(
        dspy.Example(gold_answers=["Neil Armstrong"]),
        dspy.Prediction(
            answer="Neil Armstrong [chunk_id=42]",
            citations=["apollo.md:1-2"],
            trajectory={
                "tool_name_0": "search_passages",
                "observation_0": f"[chunk_id=42] (apollo.md:1-2) score=1.000:\n{doc1}",
            },
        ),
        pred_trace=[
            (
                None,
                {"trajectory": f"[chunk_id=42] (apollo.md:1-2) score=1.000:\n{doc1}"},
                dspy.Prediction(trajectory={"observation_0": f"[chunk_id=42] (apollo.md:1-2) score=1.000:\n{doc1}"}),
            )
        ],
    )
    assert "tool_calls=0." in res_no_hist.feedback
    assert "citation_grounding=0.00" in res_no_hist.feedback


def test_optimizers_reject_held_out_overlap_before_indexing(tmp_path):
    cfg = YawConfig(workspace_root=tmp_path)
    with pytest.raises(YawRuntimeError, match="held-out"):
        optimize_dspy(cfg, datasets="2wikimultihopqa", query_offset=0)
    for held_ds in ("enterprise_rag_bench_bench", "enterprise_rag_bench_bench@disjoint:5:1", "nq"):
        for off in (0, 10):
            with pytest.raises(YawRuntimeError, match="held-out") as exc_held:
                optimize_dspy(cfg, datasets=held_ds, query_offset=off)
            assert exc_held.value.code == "INVALID_INPUT"
    for bad_off, bad_max in ((1, 10), (162, 1), (150, 20)):
        with pytest.raises(YawRuntimeError, match="162") as exc_erb:
            optimize_dspy(cfg, datasets="enterprise_rag_bench_dev", query_offset=bad_off, max_queries=bad_max)
        assert exc_erb.value.code == "INVALID_INPUT"
    for bad_spec in ("hotpotqa:bad:2", "hotpotqa@disjoint:0:0", "lveval@disjoint:5:1", "hotpotqa:10:0"):
        with pytest.raises(YawRuntimeError) as exc_spec:
            optimize_dspy(cfg, datasets=bad_spec)
        assert exc_spec.value.code == "INVALID_INPUT"
    with pytest.raises(YawRuntimeError, match="stage") as exc_stage:
        optimize_dspy(cfg, datasets="sample", stage=cast(Any, "invalid"))
    assert exc_stage.value.code == "INVALID_INPUT"
    with pytest.raises(
        YawRuntimeError, match=r"Prepared dataset bundle not found.*scripts\.download_datasets --dataset"
    ) as exc_missing:
        optimize_dspy(cfg, datasets="hotpotqa", query_offset=10)
    assert exc_missing.value.code == "INVALID_INPUT"

    guard_cfg = YawConfig(workspace_root=tmp_path / "int_guard")
    for bad_q in (0, -1, True, False):
        with pytest.raises(YawRuntimeError, match="max_queries") as exc_dq:
            optimize_dspy(guard_cfg, datasets="sample", max_queries=bad_q)
        assert exc_dq.value.code == "INVALID_INPUT"
    for bad_off in (-1, True, False):
        with pytest.raises(YawRuntimeError, match="query_offset") as exc_do:
            optimize_dspy(guard_cfg, datasets="sample", query_offset=bad_off)
        assert exc_do.value.code == "INVALID_INPUT"
    for bad_th in (0, -1, True, False):
        with pytest.raises(YawRuntimeError, match="threads") as exc_th:
            optimize_dspy(guard_cfg, datasets="sample", threads=bad_th)
        assert exc_th.value.code == "INVALID_INPUT"
    for bad_mc in (0, -1, True, False):
        with pytest.raises(YawRuntimeError, match="max_metric_calls") as exc_mc:
            optimize_dspy(guard_cfg, datasets="sample", max_metric_calls=bad_mc)
        assert exc_mc.value.code == "INVALID_INPUT"
    bad_wikis: tuple[Any, ...] = ("", "   ", True, 123, guard_cfg.workspace_root)
    for bad_wiki in bad_wikis:
        with pytest.raises(YawRuntimeError, match="wiki_root") as exc_wiki:
            optimize_dspy(guard_cfg, datasets="sample", wiki_root=bad_wiki)
        assert exc_wiki.value.code == "INVALID_INPUT"

    assert not (tmp_path / "int_guard" / ".yaw").exists()
    assert not list(tmp_path.rglob("*.db"))


def test_gepa_rejects_competing_writer(tmp_path):
    cfg = YawConfig(workspace_root=tmp_path)
    lock_path = cfg.for_optimization().lock_path
    assert lock_path is not None
    lock_path.parent.mkdir(parents=True)
    with FileLock(str(lock_path), timeout=0), pytest.raises(YawRuntimeError, match="BUSY"):
        optimize_dspy(cfg, datasets="2wikimultihopqa", query_offset=10)


def test_optimize_optuna_removed_and_shared_em_f1_metric(tmp_path: Path) -> None:
    for retired in (
        "optimize_optuna",
        "normalize_qa_answer",
        "compute_em",
        "compute_f1",
        "_NORM_ARTICLES_RE",
        "compute_recall_at_k",
        "_SPAN_HEADER_RE",
        "evaluate_optimization",
        "_index_bundle_slices",
    ):
        assert not hasattr(yaw.optimize, retired)

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import ast, inspect, sys\n"
                "import yaw.optimize\n"
                "assert 'optuna' not in sys.modules\n"
                "assert not hasattr(yaw.optimize, 'optimize_optuna')\n"
                "src = inspect.getsource(yaw.optimize)\n"
                "tree = ast.parse(src)\n"
                "mods = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module]\n"
                "assert not any(m == 'yaw.pipeline' or m.startswith('yaw.pipeline.') for m in mods)\n"
            ),
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    # Uses yaw.datasets.compute_qa_em_f1 (NFD normalization) and skips blank gold answers
    hist_1 = {
        "messages": [
            {
                "tool_calls": {
                    "tool_calls": [{"id": "c1", "name": "search_passages"}],
                    "tool_call_results": [{"tool_call_id": "c1", "value": "[chunk_id=1] (a.md:1-1) score=1.000:\nX"}],
                }
            }
        ]
    }
    nfd_res = qa_gepa_metric(
        dspy.Example(gold_answers=["Café", ""]), dspy.Prediction(answer="Cafe\u0301 [chunk_id=1]", history=hist_1)
    )
    assert nfd_res.score == pytest.approx(1.0)
    blank_res = qa_gepa_metric(
        dspy.Example(gold_answers=["", "   ", "Paris"]), dspy.Prediction(answer="[chunk_id=1]", history=hist_1)
    )
    assert blank_res.score == pytest.approx(0.0)
    assert "EM=0.0" in blank_res.feedback

    # Fallback gold_answers=None -> gold.answer, string gold_answers, and empty gold_answers/answer
    single_ans = qa_gepa_metric(
        dspy.Example(answer="Neil Armstrong"), dspy.Prediction(answer="Neil Armstrong [chunk_id=1]", history=hist_1)
    )
    assert single_ans.score == pytest.approx(1.0)
    str_ans = qa_gepa_metric(
        dspy.Example(gold_answers="Neil Armstrong"),
        dspy.Prediction(answer="Neil Armstrong [chunk_id=1]", history=hist_1),
    )
    assert str_ans.score == pytest.approx(1.0)
    empty_gold = qa_gepa_metric(dspy.Example(gold_answers=[]), dspy.Prediction(answer=""))
    assert empty_gold.score == pytest.approx(0.0)


def test_react_instruction_proposer_untruncated_tools_stripped_and_native_errors(tmp_path: Path) -> None:
    dummy_lm = create_lm(YawConfig(workspace_root=tmp_path, base_url="http://127.0.0.1:1/v1"))
    for bad_chars in (0, -5, True, False):
        with pytest.raises(ValueError, match="max_chars"):
            make_react_instruction_proposer(dummy_lm, max_chars=bad_chars)
    for bad_iters in (0, -1, True, False):
        with pytest.raises(ValueError, match="max_iters"):
            make_react_instruction_proposer(dummy_lm, max_iters=bad_iters)

    long_context = "C" * 5600 + "_TAIL_5600"
    rows = [
        {
            "Inputs": {
                "question": "Who commanded Apollo 11?",
                "tools": "LEAKED_STUDENT_TOOLS_SCHEMA_XYZ",
                "Context": long_context,
            },
            "Generated Outputs": {"answer": "Wrong"},
            "Feedback": "F1=0.000, EM=0.0, citation_grounding=0.00.",
            "score": 0.0,
        },
        {
            "Inputs": {
                "question": "What instrument did Armstrong play?",
                "tools": "LEAKED_STUDENT_TOOLS_SCHEMA_ABC",
                "Context": "Short context",
            },
            "Generated Outputs": {"answer": "XylophoneZither [chunk_id=1]"},
            "Feedback": "F1=1.000, EM=1.0.",
            "score": 1.0,
        },
    ]

    def responder(turn_idx: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        assert payload.get("tool_choice") == "required"
        if turn_idx == 0:
            return 200, tool_reply("List available examples", [{"name": "list_examples", "args": {}}])
        if turn_idx == 1:
            return 200, tool_reply(
                "Probe boundary indices and missing field",
                [
                    {"name": "inspect_example", "args": {"index": -1}},
                    {"name": "inspect_example", "args": {"index": 999}},
                    {"name": "inspect_example", "args": {"index": True}},
                    {"name": "inspect_example", "args": {"index": 0, "field": "missing_field"}},
                ],
            )
        if turn_idx == 2:
            return 200, tool_reply(
                "Inspect full example 0 and its Inputs",
                [
                    {"name": "inspect_example", "args": {"index": 0}},
                    {"name": "inspect_example", "args": {"index": 0, "field": "Inputs"}},
                ],
            )
        return 200, tool_reply(
            "Submit improved instruction",
            [{"name": "submit", "args": {"improved_instruction": "Ground answers strictly in cited passages."}}],
        )

    captured_preds: list[dspy.Prediction] = []

    class _CaptureReAct(BaseCallback):
        @override
        def on_module_end(self, call_id: str, outputs: Any | None, exception: BaseException | None = None) -> None:
            _ = (call_id, exception)
            if isinstance(outputs, dspy.Prediction) and hasattr(outputs, "improved_instruction"):
                captured_preds.append(outputs)

    srv, state = start_wire_replay_server(chat_responder=responder)
    try:
        lm = create_lm(YawConfig(workspace_root=tmp_path, base_url=f"http://127.0.0.1:{srv.server_port}/v1"))
        propose = make_react_instruction_proposer(lm, max_chars=200, max_iters=6)
        with dspy.context(callbacks=[_CaptureReAct()]):
            updated = propose({"react": "Initial instruction."}, {"react": rows}, ["react"])
    finally:
        srv.shutdown()
        srv.server_close()

    requests_seen = state["chat_requests"]
    assert updated == {"react": "Ground answers strictly in cited passages."}
    assert len(requests_seen) == 4

    # Caller input rows must not be mutated in place
    assert rows[0]["Inputs"]["tools"] == "LEAKED_STUDENT_TOOLS_SCHEMA_XYZ"

    # Initial prompt conveys metadata cleanly without stuffing raw traces or leaked tools schemas
    turn0_blob = json.dumps(requests_seen[0]["messages"])
    assert "Initial instruction." in turn0_blob
    assert "Must be at most 200 characters." in turn0_blob
    assert "_TAIL_5600" not in turn0_blob
    for req in requests_seen:
        blob = json.dumps(req["messages"])
        assert "LEAKED_STUDENT_TOOLS_SCHEMA_XYZ" not in blob
        assert "LEAKED_STUDENT_TOOLS_SCHEMA_ABC" not in blob

    # Turn 1 carries list_examples JSON without "tools" in input_keys
    turn1_tools = [m["content"] for m in requests_seen[1]["messages"] if m.get("role") == "tool"]
    assert len(turn1_tools) == 1
    listed = json.loads(turn1_tools[0])
    assert [entry["index"] for entry in listed] == [0, 1]
    assert listed[0]["score"] == 0.0
    assert "tools" not in listed[0]["input_keys"]
    assert "tools" not in listed[1]["input_keys"]

    # Turn 2 carries 4 native error observations and zero clamped index-0 data
    turn2_tools = [m["content"] for m in requests_seen[2]["messages"] if m.get("role") == "tool"]
    err_obs = turn2_tools[-4:]
    assert all("_TAIL_5600" not in msg for msg in err_obs)
    assert any("-1" in msg and "out of range" in msg for msg in err_obs)
    assert any("999" in msg and "out of range" in msg for msg in err_obs)
    assert any("integer" in msg for msg in err_obs)
    assert any("missing_field" in msg for msg in err_obs)

    # Turn 3 carries full >5,600-char Context intact and zero "tools" inside Inputs
    turn3_tools = [m["content"] for m in requests_seen[3]["messages"] if m.get("role") == "tool"]
    obs_full, obs_inputs = json.loads(turn3_tools[-2]), json.loads(turn3_tools[-1])
    assert obs_full["Inputs"]["Context"] == long_context
    assert "tools" not in obs_full["Inputs"]
    assert obs_inputs["Context"] == long_context
    assert "tools" not in obs_inputs

    # Verify history recorded native is_error=True on all 4 bad tool calls
    assert len(captured_preds) == 1
    tool_results = [
        res
        for msg in captured_preds[0].history.messages
        if isinstance(msg, dict) and (tc := msg.get("tool_calls")) is not None
        for res in (getattr(getattr(tc, "tool_call_results", None), "tool_call_results", None) or ())
    ]
    err_results = [r for r in tool_results if getattr(r, "is_error", False)]
    assert len(err_results) == 4


def test_react_instruction_proposer_rejects_empty_overlong_and_handles_forced_submit(tmp_path: Path) -> None:
    rows = [{"Inputs": {"question": "Q?"}, "Generated Outputs": {"answer": "A"}, "Feedback": "Bad"}]

    # Direct helper edge checks: lowercase "feedback" and TypeError guards on index/field
    overview = json.loads(_format_reflective_overview([{"Inputs": {"question": "Q?"}, "feedback": "low"}]))
    assert overview == [
        {"index": 0, "fields": ["Inputs", "feedback"], "input_keys": ["question"], "question": "Q?", "feedback": "low"}
    ]
    with pytest.raises(TypeError, match="integer"):
        _inspect_reflective_example(rows, cast(Any, True))
    with pytest.raises(TypeError, match="string"):
        _inspect_reflective_example(rows, 0, cast(Any, 123))

    # 1. Empty submitted instruction raises ValueError (no fallback to current)
    srv_empty, _ = start_wire_replay_server(
        chat_responder=lambda _t, _p: (
            200,
            tool_reply("Empty", [{"name": "submit", "args": {"improved_instruction": "   "}}]),
        )
    )
    try:
        lm_empty = create_lm(
            YawConfig(workspace_root=tmp_path, base_url=f"http://127.0.0.1:{srv_empty.server_port}/v1")
        )
        with pytest.raises(ValueError, match="empty instruction"):
            make_react_instruction_proposer(lm_empty)({"react": "Keep me?"}, {"react": rows}, ["react"])
    finally:
        srv_empty.shutdown()
        srv_empty.server_close()

    # 2. Overlong submitted instruction raises ValueError (no silent truncation)
    srv_long, _ = start_wire_replay_server(
        chat_responder=lambda _t, _p: (
            200,
            tool_reply("Long", [{"name": "submit", "args": {"improved_instruction": "X" * 25}}]),
        )
    )
    try:
        lm_long = create_lm(YawConfig(workspace_root=tmp_path, base_url=f"http://127.0.0.1:{srv_long.server_port}/v1"))
        with pytest.raises(ValueError, match="exceeds max_chars=20"):
            make_react_instruction_proposer(lm_long, max_chars=20)({"react": "Current"}, {"react": rows}, ["react"])
    finally:
        srv_long.shutdown()
        srv_long.server_close()

    # 3. max_iters=1 forces submit cleanly on turn 1
    def forced_responder(turn_idx: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if turn_idx == 0:
            assert payload.get("tool_choice") == "required"
            return 200, tool_reply("List first", [{"name": "list_examples", "args": {}}])
        assert payload.get("tool_choice") == {"type": "function", "function": {"name": "submit"}}
        return 200, tool_reply("Forced submit", [{"name": "submit", "args": {"improved_instruction": "Concise."}}])

    srv_forced, state_forced = start_wire_replay_server(chat_responder=forced_responder)
    try:
        lm_forced = create_lm(
            YawConfig(workspace_root=tmp_path, base_url=f"http://127.0.0.1:{srv_forced.server_port}/v1")
        )
        res = make_react_instruction_proposer(lm_forced, max_iters=1)({"react": "Old"}, {"react": rows}, ["react"])
    finally:
        srv_forced.shutdown()
        srv_forced.server_close()

    assert len(state_forced["chat_requests"]) == 2
    assert res == {"react": "Concise."}

    # 4. Missing/empty reflective components or missing candidate keys skip HTTP calls cleanly
    srv_skip, state_skip = start_wire_replay_server(chat_responder=forced_responder)
    try:
        lm_skip = create_lm(YawConfig(workspace_root=tmp_path, base_url=f"http://127.0.0.1:{srv_skip.server_port}/v1"))
        propose = make_react_instruction_proposer(lm_skip)
        assert propose({"react": "Current"}, {}, ["react"]) == {}
        assert propose({"react": "Current"}, {"react": []}, ["react"]) == {}
        assert propose({}, {"react": rows}, ["react"]) == {}
    finally:
        srv_skip.shutdown()
        srv_skip.server_close()
    assert state_skip["chat_requests"] == []


def test_optimize_dspy_locks_and_redacted_failure_status(tmp_path: Path) -> None:
    corpus = [
        {"idx": "d1", "title": "Apollo", "text": "Neil Armstrong commanded Apollo 11."},
        {"idx": "d2", "title": "Voyager", "text": "Voyager 1 entered interstellar space."},
    ]
    questions = [
        {
            "question": "Who commanded Apollo 11?",
            "answer": "Neil Armstrong",
            "gold_docs": ["Apollo\nNeil Armstrong commanded Apollo 11."],
        },
        {
            "question": "What entered interstellar space?",
            "answer": "Voyager 1",
            "gold_docs": ["Voyager\nVoyager 1 entered interstellar space."],
        },
    ]
    cp, qp = tmp_path / "c.json", tmp_path / "q.json"
    cp.write_text(json.dumps(corpus), encoding="utf-8")
    qp.write_text(json.dumps(questions), encoding="utf-8")
    ws = tmp_path / "ws"
    ws.mkdir()
    bundle = prepare_dataset_bundle("sample", cp, qp, tmp_path / "bundles")
    named_bundle = prepare_dataset_bundle("hotpotqa", cp, qp, ws / "outputs" / "datasets")

    secret = "secret-token-123"
    cfg = YawConfig(workspace_root=ws, api_key=secret, chunk_size=240, chunk_overlap=0, min_chunk_size=20)

    # Path, dataset ref, and slice-size guards
    with pytest.raises(YawRuntimeError, match="must not be None") as exc_null_path:
        require_path(None, "db_path")
    assert exc_null_path.value.code == "INVALID_INPUT"
    with pytest.raises(YawRuntimeError, match="At least one dataset") as exc_empty_ds:
        _resolve_dataset_refs(ws, [], query_offset=10, max_queries=2)
    assert exc_empty_ds.value.code == "INVALID_INPUT"
    with pytest.raises(YawRuntimeError, match="yielded < 2 questions") as exc_tiny:
        optimize_dspy(cfg, datasets=str(bundle.root), max_queries=1, query_offset=0)
    assert exc_tiny.value.code == "INVALID_INPUT"
    # Named dataset bundle under ws/outputs/datasets/<canonical> resolves cleanly
    resolved_refs = _resolve_dataset_refs(ws, ["hotpotqa"], query_offset=10, max_queries=2)
    assert len(resolved_refs) == 1 and resolved_refs[0].bundle.root == named_bundle.root

    # 1. Pre-running held-out validation must NOT write dspy_status.json
    dspy_cfg = cfg.for_optimization()
    assert dspy_cfg.lock_path is not None and dspy_cfg.db_path is not None
    dspy_status = dspy_cfg.db_path.parent / "dspy_status.json"
    with pytest.raises(YawRuntimeError, match="held-out"):
        optimize_dspy(cfg, datasets="2wikimultihopqa", query_offset=0)
    assert not dspy_status.exists()

    # 2. Lock contention raises BUSY without writing failed status
    dspy_cfg.lock_path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(dspy_cfg.lock_path), timeout=0), pytest.raises(YawRuntimeError, match="BUSY"):
        optimize_dspy(
            cfg,
            datasets=str(bundle.root),
            max_metric_calls=2,
            max_queries=2,
            query_offset=0,
            embed_fn=lambda ts: np.ones((len(ts), 8), dtype=np.float32),
        )
    assert not dspy_status.exists()

    # 3. Post-running failure in optimize_dspy writes failed + redacted error (secret stripped)
    def _fail_on_doc_embed(texts: list[str]) -> NDArray[np.float32]:
        if texts == ["dimension probe"]:
            return np.ones((1, 8), dtype=np.float32)
        raise RuntimeError(f"boom {secret}")

    with pytest.raises(Exception, match=secret):
        optimize_dspy(
            cfg,
            datasets=str(bundle.root),
            max_metric_calls=2,
            max_queries=2,
            query_offset=0,
            fresh=True,
            embed_fn=_fail_on_doc_embed,
        )
    st_dspy = json.loads(dspy_status.read_text(encoding="utf-8"))
    assert st_dspy["state"] == "failed"
    assert st_dspy["pid"] is None
    assert secret not in st_dspy["error"]
    assert "[REDACTED]" in st_dspy["error"]


def test_optimize_dspy_multithreaded_uses_per_call_readonly_sqlite(tmp_path: Path) -> None:
    corpus = [
        {"idx": "d1", "title": "Apollo 11", "text": "Neil Armstrong commanded Apollo 11 to the Moon."},
        {"idx": "d2", "title": "Voyager 1", "text": "Voyager 1 entered interstellar space in August 2012."},
        {"idx": "d3", "title": "Hubble", "text": "Hubble Space Telescope launched aboard Discovery in 1990."},
        {"idx": "d4", "title": "Cassini", "text": "Cassini orbited Saturn for thirteen years until 2017."},
    ]
    questions = [
        {
            "question": "Who commanded Apollo 11?",
            "answer": "Neil Armstrong",
            "gold_docs": ["Apollo 11\nNeil Armstrong commanded Apollo 11 to the Moon."],
        },
        {
            "question": "When did Voyager 1 enter interstellar space?",
            "answer": "August 2012",
            "gold_docs": ["Voyager 1\nVoyager 1 entered interstellar space in August 2012."],
        },
        {
            "question": "When did Hubble launch?",
            "answer": "1990",
            "gold_docs": ["Hubble\nHubble Space Telescope launched aboard Discovery in 1990."],
        },
        {
            "question": "Until what year did Cassini orbit Saturn?",
            "answer": "2017",
            "gold_docs": ["Cassini\nCassini orbited Saturn for thirteen years until 2017."],
        },
    ]
    cp, qp = tmp_path / "c.json", tmp_path / "q.json"
    cp.write_text(json.dumps(corpus), encoding="utf-8")
    qp.write_text(json.dumps(questions), encoding="utf-8")
    bundle = prepare_dataset_bundle("sample", cp, qp, tmp_path / "bundles")

    topics = (("apollo", "armstrong"), ("voyager", "interstellar"), ("hubble", "discovery"), ("cassini", "saturn"))

    def _embed(texts: list[str]) -> NDArray[np.float32]:
        return topic_embed(texts, dim=16, topics=topics, weight=2.0, noise_scale=0.05)

    stat_lock = threading.Lock()
    tools_used: set[str] = set()
    reflection_temps: list[float | None] = []

    def _responder(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any] | str]:
        msgs = payload.get("messages", [])
        tool_names = {t["function"]["name"] for t in payload.get("tools", [])}
        has_tool_obs = any(m.get("role") == "tool" for m in msgs)
        blob = json.dumps(msgs)
        if "list_examples" in tool_names:
            with stat_lock:
                reflection_temps.append(payload.get("temperature"))
            if not has_tool_obs:
                return 200, tool_reply("List examples", [{"name": "list_examples", "args": {}}])
            return 200, tool_reply(
                "Propose instruction",
                [{"name": "submit", "args": {"improved_instruction": "Search and cite [chunk_id=<int>]."}}],
            )
        if "pref_label" in json.dumps(payload.get("tools", [])) or not tool_names:
            cids = re.findall(r"\[chunk_id=(\d+)\]", blob)
            cid = cids[0] if cids else "1"
            card = {
                "slug": f"bridge-note-{cid}",
                "pref_label": "Apollo 11",
                "alt_labels": "lunar mission, armstrong flight",
                "related_titles": "Apollo 11",
                "kind": "concept",
                "body": f"Synthesized reference [chunk_id={cid}].",
            }
            if tool_names:
                return 200, tool_reply("Submit SKOS card", [{"name": "submit", "args": card}])
            if "response_format" in payload:
                return 200, json.dumps(card)
            return 200, "\n".join([*(f"[[ ## {k} ## ]]\n{v}" for k, v in card.items()), "[[ ## completed ## ]]"])
        if not has_tool_obs:
            kw = next((k for k in ("Apollo", "Voyager", "Hubble", "Cassini") if k in blob), "Apollo")
            with stat_lock:
                tools_used.update({"search_passages", "lexical_grep"})
            return 200, tool_reply(
                "Query vector and lexical tools",
                [
                    {"name": "search_passages", "args": {"query": kw, "top_k": 2}},
                    {"name": "lexical_grep", "args": {"query": kw, "top_k": 2}},
                ],
            )
        cids = re.findall(r"\[chunk_id=(\d+)\]", blob)
        ans = (
            "Neil Armstrong"
            if "Apollo" in blob
            else "August 2012"
            if "Voyager" in blob
            else "1990"
            if "Hubble" in blob
            else "2017"
        )
        return 200, tool_reply(
            "Submit cited answer", [{"name": "submit", "args": {"answer": f"{ans} [chunk_id={cids[0]}]"}}]
        )

    srv, _ = start_wire_replay_server(chat_responder=_responder)
    try:
        ws = tmp_path / "ws"
        ws.mkdir()
        lm_cfg = YawConfig(
            workspace_root=ws,
            base_url=f"http://127.0.0.1:{srv.server_port}/v1",
            chunk_size=240,
            chunk_overlap=0,
            min_chunk_size=20,
        )
        audit = optimize_dspy(
            lm_cfg,
            datasets=str(bundle.root),
            threads=4,
            max_metric_calls=4,
            max_queries=4,
            query_offset=0,
            fresh=True,
            embed_fn=_embed,
            student_lm=create_lm(lm_cfg, temperature=1.0),
        )
        # Second fresh=True pass exercises drop_pipeline + extra_wipe cleanup (program, audit, gepa_logs)
        audit_fresh = optimize_dspy(
            lm_cfg,
            datasets=str(bundle.root),
            threads=1,
            auto="light",
            max_queries=2,
            query_offset=0,
            fresh=True,
            embed_fn=_embed,
            student_lm=create_lm(lm_cfg, temperature=1.0),
        )
        assert audit_fresh["train_size"] == 1 and audit_fresh["val_size"] == 1
    finally:
        srv.shutdown()
        srv.server_close()

    assert audit["train_size"] == 3 and audit["val_size"] == 1
    assert {"search_passages", "lexical_grep"} <= tools_used
    assert reflection_temps and all(t == 1.0 for t in reflection_temps)
    opt_db = lm_cfg.for_optimization().db_path
    assert opt_db is not None
    opt_dir = opt_db.parent
    assert not (opt_dir / "dspy_corpus").exists()
    assert (opt_dir / "optimize_program.json").is_file()
    audit_path = opt_dir / "dspy_gepa_audit.json"
    assert audit_path.is_file()
    audit_disk = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit_disk["agent_mode"] == "react"
    assert audit_disk["max_iters"] == lm_cfg.react_max_iters
    assert audit_disk["wiki_root"] == str((opt_dir / "optimize_wiki").resolve())
    status_data = json.loads((opt_dir / "dspy_status.json").read_text(encoding="utf-8"))
    assert status_data["state"] == "completed"


def test_optimize_dspy_fresh_preserves_live_wiki_and_coco_state(tmp_path: Path) -> None:
    corpus = [{"idx": f"d{i}", "title": f"Doc {i}", "text": f"Fact {i} in document {i}."} for i in range(4)]
    questions = [
        {
            "question": f"What is fact {i}?",
            "answer": f"Fact {i}",
            "gold_docs": [f"Doc {i}\nFact {i} in document {i}."],
        }
        for i in range(4)
    ]
    cp, qp = tmp_path / "c.json", tmp_path / "q.json"
    cp.write_text(json.dumps(corpus), encoding="utf-8")
    qp.write_text(json.dumps(questions), encoding="utf-8")
    bundle = prepare_dataset_bundle("enterprise_rag_bench_dev", cp, qp, tmp_path / "bundles")

    ws = tmp_path / "ws"
    ws.mkdir()
    live_wiki = ws / ".yaw" / "wiki"
    live_raw = ws / ".yaw" / "raw"
    live_wiki.mkdir(parents=True)
    live_raw.mkdir(parents=True)
    live_card = live_wiki / "live-card.md"
    live_raw_note = live_raw / "live-raw.md"
    live_card.write_text("# Live Card\nPreserved across fresh optimization.\n", encoding="utf-8")
    live_raw_note.write_text("# Live Raw\nPreserved raw note.\n", encoding="utf-8")

    def _embed(texts: list[str]) -> NDArray[np.float32]:
        return topic_embed(texts, dim=8, topics=(), noise_scale=0.1)

    def _responder(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any] | str]:
        msgs = payload.get("messages", [])
        tool_names = {t["function"]["name"] for t in payload.get("tools", [])}
        has_tool_obs = any(m.get("role") == "tool" for m in msgs)
        if "list_examples" in tool_names:
            if not has_tool_obs:
                return 200, tool_reply("List", [{"name": "list_examples", "args": {}}])
            return 200, tool_reply("Submit", [{"name": "submit", "args": {"improved_instruction": "Cite chunks."}}])
        if "pref_label" in json.dumps(payload.get("tools", [])) or not tool_names:
            cids = re.findall(r"\[chunk_id=(\d+)\]", json.dumps(msgs))
            cid = cids[0] if cids else "1"
            card = {
                "slug": f"opt-bridge-{cid}",
                "pref_label": "Doc 0",
                "alt_labels": "fact zero",
                "related_titles": "Doc 0",
                "kind": "concept",
                "body": f"Fact note [chunk_id={cid}].",
            }
            if tool_names:
                return 200, tool_reply("Submit SKOS card", [{"name": "submit", "args": card}])
            if "response_format" in payload:
                return 200, json.dumps(card)
            return 200, "\n".join([*(f"[[ ## {k} ## ]]\n{v}" for k, v in card.items()), "[[ ## completed ## ]]"])
        if not has_tool_obs:
            return 200, tool_reply("Search", [{"name": "search_passages", "args": {"query": "Fact", "top_k": 1}}])
        cids = re.findall(r"\[chunk_id=(\d+)\]", json.dumps(msgs))
        cid = cids[0] if cids else "1"
        return 200, tool_reply("Submit", [{"name": "submit", "args": {"answer": f"Fact 0 [chunk_id={cid}]"}}])

    srv, _ = start_wire_replay_server(chat_responder=_responder)
    try:
        cfg = YawConfig(
            workspace_root=ws,
            wiki_root=Path(".yaw/wiki"),
            raw_root=Path(".yaw/raw"),
            base_url=f"http://127.0.0.1:{srv.server_port}/v1",
            chunk_size=240,
            chunk_overlap=0,
            min_chunk_size=20,
        )
        assert cfg.state_dir is not None
        live_lmdb_root = resolve_coco_state_root(cfg.state_dir)
        live_lmdb_root.mkdir(parents=True, exist_ok=True)
        live_lmdb_marker = live_lmdb_root / "live.mdb"
        live_lmdb_marker.write_bytes(b"live-lmdb")

        opt_cfg = cfg.for_optimization()
        assert opt_cfg.state_dir is not None
        assert resolve_coco_state_root(opt_cfg.state_dir) != live_lmdb_root

        audit = optimize_dspy(
            cfg,
            datasets=str(bundle.root),
            threads=1,
            max_metric_calls=2,
            max_queries=2,
            query_offset=0,
            fresh=True,
            embed_fn=_embed,
            student_lm=create_lm(cfg, temperature=1.0),
        )
    finally:
        srv.shutdown()
        srv.server_close()

    assert live_card.read_text(encoding="utf-8") == "# Live Card\nPreserved across fresh optimization.\n"
    assert live_raw_note.read_text(encoding="utf-8") == "# Live Raw\nPreserved raw note.\n"
    assert live_lmdb_marker.read_bytes() == b"live-lmdb"
    assert audit["wiki_root"] == str((ws / ".yaw" / "optimize_wiki").resolve())
    assert (ws / ".yaw" / "optimize_coco" / "coco_lmdb").is_dir()


def test_optimize_dspy_erb_dev_partition_split_and_db_override_wiki_root(tmp_path: Path) -> None:
    corpus = [{"idx": f"d{i}", "title": f"Doc {i}", "text": f"Fact {i} in document {i}."} for i in range(6)]
    questions = [
        {
            "question": f"What is fact {i}?",
            "answer": f"Fact {i}",
            "gold_docs": [f"Doc {i % 6}\nFact {i % 6} in document {i % 6}."],
        }
        for i in range(162)
    ]
    cp, qp = tmp_path / "erb_c.json", tmp_path / "erb_q.json"
    cp.write_text(json.dumps(corpus), encoding="utf-8")
    qp.write_text(json.dumps(questions), encoding="utf-8")
    bundle = prepare_dataset_bundle("enterprise_rag_bench_dev", cp, qp, tmp_path / "bundles")

    ws = tmp_path / "ws"
    ws.mkdir()
    wiki_dir = tmp_path / "wiki_cards"
    wiki_dir.mkdir()
    (wiki_dir / "note.md").write_text("# Note Card\nWikiCardUniqueToken42 helps answer questions.\n", encoding="utf-8")
    custom_db = ws / "custom_opt" / "optimize_yaw_exp1.db"

    def _embed(texts: list[str]) -> NDArray[np.float32]:
        return topic_embed(texts, dim=8, topics=(), noise_scale=0.1)

    wiki_hits: list[str] = []

    def _responder(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any] | str]:
        msgs = payload.get("messages", [])
        tool_names = {t["function"]["name"] for t in payload.get("tools", [])}
        has_tool_obs = any(m.get("role") == "tool" for m in msgs)
        if "list_examples" in tool_names:
            if not has_tool_obs:
                return 200, tool_reply("List", [{"name": "list_examples", "args": {}}])
            return 200, tool_reply("Submit", [{"name": "submit", "args": {"improved_instruction": "Cite chunks."}}])
        if "pref_label" in json.dumps(payload.get("tools", [])) or not tool_names:
            blob = json.dumps(msgs)
            cids = re.findall(r"\[chunk_id=(\d+)\]", blob)
            cid = cids[0] if cids else "1"
            card = {
                "slug": f"erb-bridge-{cid}",
                "pref_label": "Doc 0",
                "alt_labels": "fact zero, erb bridge",
                "related_titles": "Doc 0",
                "kind": "concept",
                "body": f"Fact note [chunk_id={cid}].",
            }
            if tool_names:
                return 200, tool_reply("Submit SKOS card", [{"name": "submit", "args": card}])
            if "response_format" in payload:
                return 200, json.dumps(card)
            return 200, "\n".join([*(f"[[ ## {k} ## ]]\n{v}" for k, v in card.items()), "[[ ## completed ## ]]"])
        if not has_tool_obs:
            return 200, tool_reply(
                "Grep wiki card", [{"name": "lexical_grep", "args": {"query": "WikiCardUniqueToken42", "top_k": 1}}]
            )
        blob = json.dumps(msgs)
        if "WikiCardUniqueToken42" in blob:
            wiki_hits.append(blob)
        cids = re.findall(r"\[chunk_id=(\d+)\]", blob)
        cite = f" [chunk_id={cids[0]}]" if cids else ""
        return 200, tool_reply("Answer", [{"name": "submit", "args": {"answer": f"Fact 0{cite}"}}])

    srv, _ = start_wire_replay_server(chat_responder=_responder)
    try:
        lm_cfg = YawConfig(
            workspace_root=ws,
            base_url=f"http://127.0.0.1:{srv.server_port}/v1",
            chunk_size=240,
            chunk_overlap=0,
            min_chunk_size=20,
            react_max_iters=3,
        )
        audit = optimize_dspy(
            lm_cfg,
            datasets=str(bundle.root),
            max_metric_calls=2,
            max_queries=162,
            query_offset=0,
            threads=4,
            fresh=True,
            db_override=custom_db,
            wiki_root=wiki_dir,
            embed_fn=_embed,
            student_lm=create_lm(lm_cfg, temperature=1.0),
        )
    finally:
        srv.shutdown()
        srv.server_close()

    assert audit["train_size"] == 135
    assert audit["val_size"] == 27
    assert audit["agent_mode"] == "react"
    assert audit["max_iters"] == 3
    assert audit["wiki_root"] == str(wiki_dir.resolve())
    assert (wiki_dir / "note.md").is_file()
    assert wiki_hits
    assert custom_db.is_file()
    assert (custom_db.parent / "optimize_program_exp1.json").is_file()
    assert (custom_db.parent / "optimize_status_exp1.json").is_file()
    disk_audit = json.loads((custom_db.parent / "dspy_gepa_audit.json").read_text(encoding="utf-8"))
    assert disk_audit == audit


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


def test_optimize_dspy_disjoint_default_mix_165_plus_33_and_singletons(tmp_path: Path) -> None:
    ds_root = tmp_path / "outputs" / "datasets"
    ds_root.mkdir(parents=True)

    # 1. enterprise_rag_bench_dev: 135 train + 27 val = 162
    erb_docs = [{"idx": f"ed{i}", "title": f"ERB Doc {i}", "text": f"ERB body {i}."} for i in range(10)]
    erb_qs = [
        {
            "id": f"eq_{i}",
            "question": f"ERB question {i}?",
            "answer": f"ERB answer {i}",
            "question_type": "Basic",
            "expected_doc_ids": [f"ed{i % 10}"],
            "split": "train" if i < 135 else "val",
        }
        for i in range(162)
    ]
    prepare_sharded_dataset_bundle("enterprise_rag_bench_dev", erb_docs, erb_qs, ds_root, sharded=False)

    # 2. Five 1000-like retrieval bundles with shared hub traps at indices 0..1 and singletons at indices 2..9
    for ds_name in ("musique", "nq", "popqa", "hotpotqa", "2wikimultihopqa"):
        docs = [{"idx": f"{ds_name}_hub", "title": f"{ds_name} Hub", "text": f"Shared hub for {ds_name}."}]
        docs.extend(
            {"idx": f"{ds_name}_d{i}", "title": f"{ds_name} Title {i}", "text": f"Singleton body {i} for {ds_name}."}
            for i in range(2, 12)
        )
        qs: list[dict[str, Any]] = [
            {
                "question": f"{ds_name} hub q{i}?",
                "answer": "Hub ans",
                "paragraphs": [
                    {"title": f"{ds_name} Hub", "text": f"Shared hub for {ds_name}.", "is_supporting": True}
                ],
            }
            for i in range(2)
        ]
        qs.extend(
            {
                "question": f"{ds_name} singleton q{i}?",
                "answer": f"Ans {i}",
                "paragraphs": [
                    {
                        "title": f"{ds_name} Title {i}",
                        "text": f"Singleton body {i} for {ds_name}.",
                        "is_supporting": True,
                    }
                ],
            }
            for i in range(2, 12)
        )
        prepare_sharded_dataset_bundle(ds_name, docs, qs, ds_root, sharded=False)

    # 3. narrativeqa: 10 stories (story_0..story_9) with 6 questions each; only stories 0 & 1 selected
    nqa_docs = [{"idx": f"s{st}_0", "title": f"Story {st}", "text": f"Story {st} text."} for st in range(10)]
    nqa_qs = [
        {"question": f"NQA s{st} q{k}?", "answer": f"NQA ans {st}", "document": {"id": f"s{st}"}}
        for st in range(10)
        for k in range(6)
    ]
    prepare_sharded_dataset_bundle("narrativeqa", nqa_docs, nqa_qs, ds_root, sharded=False)

    refs = _resolve_dataset_refs(tmp_path, list(DEFAULT_GEPA_DATASETS), query_offset=0, max_queries=162)
    loaded = [_load_slice(r) for r in refs]
    trainset, valset = _build_train_val_splits(loaded)
    assert len(trainset) == 165
    assert len(valset) == 33
    assert len(trainset) + len(valset) == 198

    # Verify narrativeqa scoped strictly to stories 0 and 1 (not stories 2..9)
    nqa_ref = next(r for r in refs if r.canonical == "narrativeqa")
    nqa_doc_ids = next(doc_ids for r, (doc_ids, _, _, _, _) in zip(refs, loaded, strict=True) if r is nqa_ref)
    assert set(nqa_doc_ids) == {"s0_0", "s1_0"}

    # Verify singleton selections avoided the shared-hub trap at indices 0..1 and stayed disjoint from remaining queries
    for ds_name in ("musique", "nq", "popqa", "hotpotqa", "2wikimultihopqa"):
        ref = next(r for r in refs if r.canonical == ds_name)
        tr_idx, va_idx = select_disjoint_dev_indices(ref.bundle, train_count=5, val_count=1)
        assert tr_idx == [2, 3, 4, 5, 6]
        assert va_idx == [7]

    # Explicit @disjoint and :offset:count slice specs resolve cleanly
    slice_refs = _resolve_dataset_refs(
        tmp_path, ["hotpotqa@disjoint:2:1", "popqa:disjoint:2:1", "musique:10:2"], query_offset=0, max_queries=5
    )
    slice_loaded = [_load_slice(r) for r in slice_refs]
    s_tr, s_va = _build_train_val_splits(slice_loaded)
    assert len(s_tr) == 5 and len(s_va) == 3


def test_optimize_dspy_4_stage_end_to_end_gate_g3_and_stage_modes(tmp_path: Path) -> None:
    corpus = [
        {
            "idx": "cb",
            "title": "Continuous Batching",
            "text": "Iteration-level scheduling packs incoming decoder workloads extra0 extra1.",
        },
        *[
            {
                "idx": f"pad_{i}",
                "title": f"Static Padding {i}",
                "text": f"Static buffer {tag} slot capacity {i}.",
            }
            for i, tag in enumerate(("alpha", "beta", "gamma", "delta", "epsilon"))
        ],
        *[
            {
                "idx": f"arch_{i}",
                "title": f"Archive Log {i}",
                "text": f"Mineral survey archive record {tag} {i}.",
            }
            for i, tag in enumerate(("zeta", "eta", "theta", "iota", "kappa", "lambda"))
        ],
        {
            "idx": "kv",
            "title": "Paged Attention",
            "text": "Paged attention virtual memory blocks eliminate KV cache fragmentation.",
        },
    ]
    questions = [
        {
            "question": "uneven prompt lengths q0 q1 q2",
            "answer": "Iteration-level scheduling",
            "gold_docs": [
                "Continuous Batching\nIteration-level scheduling packs incoming decoder workloads extra0 extra1."
            ],
        },
        {
            "question": "What eliminates KV cache fragmentation?",
            "answer": "Paged attention",
            "gold_docs": ["Paged Attention\nPaged attention virtual memory blocks eliminate KV cache fragmentation."],
        },
        {
            "question": "What is the undisclosed Mars launch frequency?",
            "answer": "Insufficient references in corpus",
            "expected_doc_ids": [],
        },
        {
            "question": "Which protocol reduces KV cache fragmentation?",
            "answer": "Paged attention",
            "gold_docs": ["Paged Attention\nPaged attention virtual memory blocks eliminate KV cache fragmentation."],
        },
    ]
    cp, qp = tmp_path / "g3_c.json", tmp_path / "g3_q.json"
    cp.write_text(json.dumps(corpus), encoding="utf-8")
    qp.write_text(json.dumps(questions), encoding="utf-8")
    bundle = prepare_dataset_bundle("sample", cp, qp, tmp_path / "bundles")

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
        cur_start = max(
            (
                i
                for i, m in enumerate(msgs)
                if m.get("role") == "user"
                and any(k in str(m.get("content", "")) for k in ("[[ ## query ## ]]", "[[ ## question ## ]]"))
            ),
            default=0,
        )
        cur_msgs = msgs[cur_start:]
        cur_user = str(msgs[cur_start].get("content", "")) if cur_msgs else ""
        cur_blob = json.dumps(cur_msgs)
        has_tool_obs = any(m.get("role") == "tool" for m in cur_msgs)
        if "list_examples" in tool_names:
            if not has_tool_obs:
                return 200, tool_reply("List", [{"name": "list_examples", "args": {}}])
            return 200, tool_reply(
                "Submit",
                [{"name": "submit", "args": {"improved_instruction": "Ground citations strictly with [chunk_id]."}}],
            )
        if "pref_label" in json.dumps(payload.get("tools", [])) or not tool_names:
            cids = [int(c) for c in re.findall(r"\[chunk_id=(\d+)\]", cur_user + cur_blob)]
            if "Mars launch frequency" in cur_user:
                card = {
                    "slug": "mars-abstain",
                    "pref_label": "Mars Launch",
                    "alt_labels": "none",
                    "related_titles": "none",
                    "kind": "concept",
                    "body": "ABSTAIN",
                }
                if tool_names:
                    return 200, tool_reply("Submit abstain SKOS card", [{"name": "submit", "args": card}])
            elif tool_names and not has_tool_obs:
                return 200, tool_reply(
                    "Dig gold chunk via lexical_grep",
                    [{"name": "lexical_grep", "args": {"query": "extra0", "top_k": 2}}],
                )
            else:
                cb_match = re.search(r"\[chunk_id=(\d+)\]\s+\([^)]*cb\.md:", cur_blob)
                cid = int(cb_match.group(1)) if cb_match else (cids[-1] if cids else 1)
                card = {
                    "slug": "continuous-batching-uneven-prompts",
                    "pref_label": "Continuous Batching for Uneven Prompt Lengths",
                    "alt_labels": "uneven prompt lengths, q0 q1 q2, iteration scheduling",
                    "related_titles": "Continuous Batching",
                    "kind": "concept",
                    "body": (
                        f"Continuous batching handles uneven prompt lengths via iteration scheduling [chunk_id={cid}]."
                    ),
                }
                if tool_names:
                    return 200, tool_reply("Submit grounded SKOS card", [{"name": "submit", "args": card}])
            if "response_format" in payload:
                return 200, json.dumps(card)
            return 200, "\n".join([*(f"[[ ## {k} ## ]]\n{v}" for k, v in card.items()), "[[ ## completed ## ]]"])
        if not has_tool_obs:
            q = "Paged attention" if "fragmentation" in cur_user else "Continuous Batching"
            return 200, tool_reply("Search", [{"name": "search_passages", "args": {"query": q, "top_k": 5}}])
        cids = re.findall(r"\[chunk_id=(\d+)\]", cur_blob)
        cite = f" [chunk_id={cids[0]}]" if cids else ""
        if "Mars launch frequency" in cur_user:
            ans = ABSTAIN_REPLY
        elif "fragmentation" in cur_user:
            ans = f"Paged attention{cite}"
        else:
            ans = f"Iteration-level scheduling{cite}"
        return 200, tool_reply("Answer", [{"name": "submit", "args": {"answer": ans}}])

    srv, _ = start_wire_replay_server(chat_responder=_responder)
    try:
        ws = tmp_path / "ws"
        ws.mkdir()
        cfg = YawConfig(
            workspace_root=ws,
            base_url=f"http://127.0.0.1:{srv.server_port}/v1",
            chunk_size=500,
            chunk_overlap=0,
            min_chunk_size=20,
            react_max_iters=3,
        )
        audit = optimize_dspy(
            cfg,
            datasets=str(bundle.root),
            max_metric_calls=2,
            max_queries=4,
            query_offset=0,
            fresh=True,
            stage="all",
            embed_fn=_embed,
            student_lm=create_lm(cfg, temperature=1.0),
        )

        assert audit["stage"] == "all"
        assert audit["scout_train_size"] >= 1
        assert audit["scout_program_path"] is not None
        assert audit["program_path"] is not None
        assert audit["trainset_pass1_r5"] is not None
        assert audit["trainset_pass2_r5"] is not None
        assert audit["trainset_pass2_r5"] > audit["trainset_pass1_r5"]

        scout_path = Path(audit["scout_program_path"])
        qa_path = Path(audit["program_path"])
        wiki_dir = Path(audit["wiki_root"])
        assert scout_path.is_file()
        assert qa_path.is_file()
        assert wiki_dir.is_dir() and any(wiki_dir.glob("*.md"))

        # Both saved artifacts reload cleanly and decouple LM state (set_lm(None))
        reloaded_scout = build_scout_predictor(artifact_path=scout_path)
        reloaded_qa = build_qa_agent([], max_iters=3, artifact_path=qa_path)
        assert reloaded_scout.get_lm() is None
        assert reloaded_qa.get_lm() is None

        # Synthesized wiki card passes provenance lint against corpus
        lint_report = lint_wiki(
            replace_cfg := YawConfig(workspace_root=ws, corpus_root=bundle.documents_root, wiki_root=wiki_dir)
        )
        assert replace_cfg.wiki_root == wiki_dir
        assert lint_report.ok

        # Staged execution: stage="scout" then stage="qa" (fresh=False)
        ws_staged = tmp_path / "ws_staged"
        ws_staged.mkdir()
        cfg_staged = YawConfig(
            workspace_root=ws_staged,
            base_url=f"http://127.0.0.1:{srv.server_port}/v1",
            chunk_size=500,
            chunk_overlap=0,
            min_chunk_size=20,
            react_max_iters=3,
        )
        scout_only = optimize_dspy(
            cfg_staged,
            datasets=str(bundle.root),
            max_metric_calls=2,
            max_queries=4,
            query_offset=0,
            fresh=True,
            stage="scout",
            embed_fn=_embed,
            student_lm=create_lm(cfg_staged, temperature=1.0),
        )
        assert scout_only["stage"] == "scout"
        assert scout_only["program_path"] is None
        assert scout_only["scout_program_path"] is not None
        assert Path(scout_only["scout_program_path"]).is_file()

        qa_only = optimize_dspy(
            cfg_staged,
            datasets=str(bundle.root),
            max_metric_calls=2,
            max_queries=4,
            query_offset=0,
            fresh=False,
            stage="qa",
            embed_fn=_embed,
            student_lm=create_lm(cfg_staged, temperature=1.0),
        )
        assert qa_only["stage"] == "qa"
        assert qa_only["program_path"] is not None
        assert Path(qa_only["program_path"]).is_file()
        assert Path(qa_only["scout_program_path"]).is_file()
    finally:
        srv.shutdown()
        srv.server_close()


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
                "text": f"Static buffer {tag} prompt slot capacity {i}.",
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
    cp, qp = tmp_path / "gc_c.json", tmp_path / "gc_q.json"
    cp.write_text(json.dumps(corpus), encoding="utf-8")
    qp.write_text(json.dumps(questions), encoding="utf-8")
    bundle = prepare_dataset_bundle("sample", cp, qp, tmp_path / "bundles")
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
        if "list_examples" in tool_names:
            if not has_tool_obs:
                return 200, tool_reply("List", [{"name": "list_examples", "args": {}}])
            return 200, tool_reply("Submit", [{"name": "submit", "args": {"improved_instruction": "Cite strictly."}}])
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
                "alt_labels": "uneven prompt lengths, q0 q1 q2, mineral survey",
                "related_titles": "Archive Log 0",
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

    srv, _ = start_wire_replay_server(chat_responder=_responder)
    try:
        ws = tmp_path / "ws"
        ws.mkdir()
        cfg = YawConfig(
            workspace_root=ws,
            base_url=f"http://127.0.0.1:{srv.server_port}/v1",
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
    finally:
        srv.shutdown()
        srv.server_close()


def test_collect_split_scout_examples_filters_unretrieved_gold_and_keeps_abstain(tmp_path: Path) -> None:
    import asyncio

    import yaw.runtime as yrt
    from yaw.optimize import _collect_split_scout_examples, _make_scout_gepa_metric

    corpus = [
        {"idx": "alpha", "title": "Alpha Topic", "text": "Quantum flux capacitor operates at 1.21 GW."},
        {"idx": "beta", "title": "Beta Archive", "text": "Unrelated warehouse inventory manifest ledger."},
    ]
    questions = [
        {
            "question": "What power does quantum flux capacitor use?",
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
    cp, qp = tmp_path / "sc_c.json", tmp_path / "sc_q.json"
    cp.write_text(json.dumps(corpus), encoding="utf-8")
    qp.write_text(json.dumps(questions), encoding="utf-8")
    bundle = prepare_dataset_bundle("sample", cp, qp, tmp_path / "sc_bundles")

    topics = (("quantum", "flux", "capacitor"), ("warehouse", "inventory"), ("hi", "name"))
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
                q_item = next(ex for ex in items if ex.query == "What power does quantum flux capacitor use?")
                abs_item = next(ex for ex in items if ex.query == "Is launch code listed?")
                cid = int(q_item.gold_chunk_ids[0])
                q_score = metric(
                    q_item,
                    dspy.Prediction(
                        slug="quantum-flux-power",
                        pref_label="Alpha Topic",
                        alt_labels="quantum flux capacitor power, 1.21 GW",
                        related_titles="Alpha Topic",
                        kind="concept",
                        body=f"Quantum flux capacitor operates at 1.21 GW [chunk_id={cid}].",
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
    assert "What power does quantum flux capacitor use?" in queries
    q_ex = next(ex for ex in collected if ex.query == "What power does quantum flux capacitor use?")
    assert "Title: Alpha Topic" in q_ex.passages


def test_react_gold_digger_scout_gepa_and_pass2_recall_lift(tmp_path: Path) -> None:
    """Scout Gold Digger lifts Pass-1 r5==0.0 via FTS5 lexical_grep + graph diffusion on a real corpus."""
    corpus = [
        {
            "idx": "slot_engine",
            "title": "Slot Engine",
            "text": "Iteration-level scheduler zqzqslotengine packs variable sequences.",
        },
        *[
            {
                "idx": f"pad_{i}",
                "title": f"Static Padding {i}",
                "text": (
                    f"Static buffer {tag} allocation; see zqzqslotengine notes."
                    if i == 0
                    else f"Static buffer {tag} fixed slot padding {i}."
                ),
            }
            for i, tag in enumerate(("alpha", "beta", "gamma", "delta", "epsilon", "zeta"))
        ],
        *[
            {"idx": f"misc_{i}", "title": f"Archive {i}", "text": f"Unrelated archive note {tag}."}
            for i, tag in enumerate(("eta", "theta"))
        ],
    ]
    questions = [
        {
            "question": "uneven prompt lengths q0 q1 q2",
            "answer": "Iteration-level scheduler",
            "gold_docs": ["Slot Engine\nIteration-level scheduler zqzqslotengine packs variable sequences."],
        },
        {
            "question": "uneven prompt lengths q0 q1 q2 followup",
            "answer": "Iteration-level scheduler",
            "gold_docs": ["Slot Engine\nIteration-level scheduler zqzqslotengine packs variable sequences."],
        },
    ]
    cp, qp = tmp_path / "gd_c.json", tmp_path / "gd_q.json"
    cp.write_text(json.dumps(corpus), encoding="utf-8")
    qp.write_text(json.dumps(questions), encoding="utf-8")
    bundle = prepare_dataset_bundle("sample", cp, qp, tmp_path / "gd_bundles")

    topics = (
        ("uneven", "static"),
        ("prompt", "buffer"),
        ("lengths", "fixed"),
        ("q0",),
        ("q1",),
        ("q2",),
        ("alpha",),
        ("beta",),
        ("gamma",),
        ("delta",),
        ("epsilon",),
        ("zeta",),
        ("eta",),
        ("theta",),
        ("iteration", "scheduler", "variable", "sequences", "slot", "engine"),
    )

    def _embed(texts: list[str]) -> NDArray[np.float32]:
        return topic_embed(texts, dim=32, topics=topics, weight=1.0, noise_scale=0.0005)

    scout_dug_tools: list[str] = []
    tool_lock = threading.Lock()

    def _responder(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any] | str]:
        msgs = payload.get("messages", [])
        tool_names = {t["function"]["name"] for t in payload.get("tools", [])}
        blob = json.dumps(msgs)
        tool_names = {t["function"]["name"] for t in payload.get("tools", [])}
        has_tool_obs = any(m.get("role") == "tool" for m in msgs)
        if "list_examples" in tool_names:
            if not has_tool_obs:
                return 200, tool_reply("List", [{"name": "list_examples", "args": {}}])
            return 200, tool_reply(
                "Submit",
                [{"name": "submit", "args": {"improved_instruction": "Dig zqzqslotengine via lexical_grep."}}],
            )
        if "pref_label" in json.dumps(payload.get("tools", [])):
            if not has_tool_obs:
                with tool_lock:
                    scout_dug_tools.append("lexical_grep")
                return 200, tool_reply(
                    "Dig slot engine gold chunk",
                    [{"name": "lexical_grep", "args": {"query": "zqzqslotengine", "top_k": 2}}],
                )
            slot_match = re.search(r"\[chunk_id=(\d+)\]\s+\([^)]*slot_engine\.md:", blob)
            cid = int(slot_match.group(1)) if slot_match else 999999
            return 200, tool_reply(
                "Submit Gold Digger SKOS card",
                [
                    {
                        "name": "submit",
                        "args": {
                            "slug": "uneven-prompts-slot-engine",
                            "pref_label": "Slot Engine for Uneven Prompt Lengths",
                            "alt_labels": "uneven prompt lengths, q0 q1 q2, iteration scheduler, variable sequences",
                            "related_titles": "Slot Engine",
                            "kind": "concept",
                            "body": f"Uneven prompt lengths route to the slot engine scheduler [chunk_id={cid}].",
                        },
                    }
                ],
            )
        if not has_tool_obs:
            return 200, tool_reply(
                "Search", [{"name": "lexical_grep", "args": {"query": "zqzqslotengine", "top_k": 2}}]
            )
        cids = re.findall(r"\[chunk_id=(\d+)\]", blob)
        cite = f" [chunk_id={cids[0]}]" if cids else ""
        return 200, tool_reply("Answer", [{"name": "submit", "args": {"answer": f"Iteration-level scheduler{cite}"}}])

    srv, _ = start_wire_replay_server(chat_responder=_responder)
    try:
        ws = tmp_path / "ws"
        ws.mkdir()
        cfg = YawConfig(
            workspace_root=ws,
            base_url=f"http://127.0.0.1:{srv.server_port}/v1",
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
            max_queries=2,
            query_offset=0,
            fresh=True,
            stage="all",
            embed_fn=_embed,
            student_lm=create_lm(cfg, temperature=1.0),
            reflection_lm=create_lm(cfg, temperature=1.0),
        )
    finally:
        srv.shutdown()
        srv.server_close()

    assert "lexical_grep" in scout_dug_tools
    assert audit["trainset_pass1_r5"] == pytest.approx(0.0)
    assert audit["trainset_pass2_r5"] is not None and audit["trainset_pass2_r5"] > 0.0
    scout_prog_path = Path(audit["scout_program_path"])
    assert scout_prog_path.is_file()
    scout_prog = json.loads(scout_prog_path.read_text(encoding="utf-8"))
    assert isinstance(scout_prog.get("react"), dict) and "generate_action" not in scout_prog


def test_whole_doc_gold_chunks_no_boilerplate_collision_and_incomplete_priority(tmp_path: Path) -> None:
    """Whole-doc _precompute_corpus_gold_chunks avoids chunk boilerplate collisions & prioritizes r5 < 1.0."""
    import asyncio
    from dataclasses import replace

    import yaw.runtime as yrt
    from yaw.optimize import _collect_split_scout_examples, _precompute_corpus_gold_chunks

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
            "question": "Which telemetry calibration is on Aurora propulsion?",
            "answer": "telemetry calibration",
            "gold_docs": [gold_doc_str, "Missing Hop\nAbsent from corpus."],
        },
        {
            "question": "What is the undisclosed Neptune relay frequency?",
            "answer": "Insufficient references in corpus",
            "gold_docs": [],
        },
    ]
    cp, qp = tmp_path / "wg_c.json", tmp_path / "wg_q.json"
    cp.write_text(json.dumps(corpus), encoding="utf-8")
    qp.write_text(json.dumps(questions), encoding="utf-8")
    bundle = prepare_dataset_bundle("sample", cp, qp, tmp_path / "wg_bundles")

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

                # Primary incomplete-recall + refusal priority over r5 == 1.0 queries
                # Even when alpha has r5 == 1.0 (and weak certainty if triggered), primary candidates win.
                # Probe with alpha (r5 == 1.0) vs Neptune refusal: alpha must be excluded when refusal is present,
                # and fallback_candidates activates only when primary candidates is empty.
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


def test_gold_doc_set_f1_and_length_invariant_shannon_vocab_bridge(tmp_path: Path) -> None:
    """Gold-Document Set F1 scores 1.0 across 10-chunk docs; Shannon vocab_bridge is length-invariant & anti-spam."""
    import contextlib

    from tests.wire_replay import make_test_config
    from yaw.optimize import _compute_shannon_vocab_bridge, _compute_src_f1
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


def test_corpus_recall_5_evaluates_five_primary_docs_when_wiki_ranks_first(tmp_path: Path) -> None:
    """_corpus_recall_5 and _warm_trainset_wiki evaluate 5 primary docs even when a fresh wiki card ranks #1."""
    import asyncio

    import yaw.runtime as yrt
    from yaw.optimize import _collect_split_scout_examples, _warm_trainset_wiki

    gold_docs = [f"Gold {i}\nAurora telemetry node{i} calibration." for i in range(5)]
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
        {"idx": f"gold_{i}", "title": f"Gold {i}", "text": f"Aurora telemetry node{i} calibration."} for i in range(5)
    ] + [
        {
            "idx": f"dist_{i}",
            "title": f"Distractor {i}",
            "text": f"Unrelated warehouse{i % 4} manifest{i % 4} record {i}.",
        }
        for i in range(16)
    ]
    q_str = "qbridge99 zqzqhub77 aurora node0 node1 node2 node3 node4"
    cp, qp = tmp_path / "c5.json", tmp_path / "q5.json"
    cp.write_text(json.dumps(corpus), encoding="utf-8")
    qp.write_text(
        json.dumps([{"question": q_str, "answer": "node0", "gold_docs": gold_docs}]),
        encoding="utf-8",
    )
    bundle = prepare_dataset_bundle("sample", cp, qp, tmp_path / "c5_bundles")
    topics = (
        ("qbridge99",),
        ("zqzqhub77",),
        ("aurora",),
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
            gold0_cid = next(int(idx.chunk_ids[i]) for i in range(idx.size) if idx.rel_path_at(i).endswith("gold_0.md"))
            await yrt.write_wiki_and_sync(
                rt,
                slug="aurora-hub",
                title="Qbridge99 Zqzqhub77 Aurora Calibration Hub",
                body=f"Qbridge99 zqzqhub77 aurora calibration bridge [chunk_id={gold0_cid}].",
                source_chunk_ids=(gold0_cid,),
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


def test_decoupled_reflection_lm_unstarved_scout_no_brevity_bias_and_bootstrapped_demos(tmp_path: Path) -> None:
    """Gate 2: decoupled reflection_model/reflection_base_url, max_iters 8..12, no brevity bias, and demos."""
    corpus = [
        {
            "idx": "slot_engine",
            "title": "Slot Engine",
            "text": "Iteration-level scheduler zqzqslotengine packs variable sequences.",
        },
        *[
            {
                "idx": f"pad_{i}",
                "title": f"Static Padding {i}",
                "text": (
                    f"Static buffer {tag} allocation; see zqzqslotengine notes."
                    if i == 0
                    else f"Static buffer {tag} fixed slot padding {i}."
                ),
            }
            for i, tag in enumerate(("alpha", "beta", "gamma", "delta", "epsilon", "zeta"))
        ],
    ]
    questions = [
        {
            "question": "uneven prompt lengths q0 q1 q2",
            "answer": "Iteration-level scheduler",
            "gold_docs": ["Slot Engine\nIteration-level scheduler zqzqslotengine packs variable sequences."],
        },
        {
            "question": "What is the secret Mars launch frequency?",
            "answer": "Insufficient references in corpus",
            "expected_doc_ids": [],
        },
    ]
    cp, qp = tmp_path / "r_c.json", tmp_path / "r_q.json"
    cp.write_text(json.dumps(corpus), encoding="utf-8")
    qp.write_text(json.dumps(questions), encoding="utf-8")
    bundle = prepare_dataset_bundle("sample", cp, qp, tmp_path / "r_bundles")

    topics = (
        ("uneven", "static"),
        ("prompt", "buffer"),
        ("lengths", "fixed"),
        ("q0",),
        ("q1",),
        ("q2",),
        ("alpha",),
        ("beta",),
        ("gamma",),
        ("delta",),
        ("epsilon",),
        ("zeta",),
        ("iteration", "scheduler", "variable", "sequences", "slot", "engine"),
    )

    def _embed(texts: list[str]) -> NDArray[np.float32]:
        return topic_embed(texts, dim=32, topics=topics, weight=1.0, noise_scale=0.0005)

    student_models: list[str] = []
    student_turn_budgets: list[str] = []
    reflection_models: list[str] = []
    reflection_prompts: list[str] = []
    lock = threading.Lock()

    def _student_responder(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any] | str]:
        msgs = payload.get("messages", [])
        cur_start = max(
            (
                i
                for i, m in enumerate(msgs)
                if m.get("role") == "user"
                and any(k in str(m.get("content", "")) for k in ("[[ ## query ## ]]", "[[ ## question ## ]]"))
            ),
            default=0,
        )
        cur_msgs = msgs[cur_start:]
        cur_user = str(msgs[cur_start].get("content", "")) if cur_msgs else ""
        cur_blob = json.dumps(cur_msgs)
        with lock:
            student_models.append(str(payload.get("model", "")))
            if m_tb := re.search(r"Turn \d+ of \d+", cur_blob):
                student_turn_budgets.append(m_tb.group(0))
        has_tool_obs = any(m.get("role") == "tool" for m in cur_msgs)
        if "pref_label" in json.dumps(payload.get("tools", [])):
            if "Mars launch frequency" in cur_user:
                return 200, tool_reply(
                    "Abstain",
                    [
                        {
                            "name": "submit",
                            "args": {
                                "slug": "mars-abstain",
                                "pref_label": "Mars",
                                "alt_labels": "none",
                                "related_titles": "none",
                                "kind": "concept",
                                "body": "ABSTAIN",
                            },
                        }
                    ],
                )
            if not has_tool_obs:
                return 200, tool_reply(
                    "Dig gold chunk", [{"name": "lexical_grep", "args": {"query": "zqzqslotengine", "top_k": 2}}]
                )
            slot_match = re.search(r"\[chunk_id=(\d+)\]\s+\([^)]*slot_engine\.md:", cur_blob)
            cid = int(slot_match.group(1)) if slot_match else 1
            return 200, tool_reply(
                "Submit bridge",
                [
                    {
                        "name": "submit",
                        "args": {
                            "slug": "uneven-prompts-slot-engine",
                            "pref_label": "Slot Engine for Uneven Prompt Lengths",
                            "alt_labels": "uneven prompt lengths, q0 q1 q2, iteration scheduler",
                            "related_titles": "Slot Engine",
                            "kind": "concept",
                            "body": f"Uneven prompt lengths route to the slot engine scheduler [chunk_id={cid}].",
                        },
                    }
                ],
            )
        if not has_tool_obs:
            return 200, tool_reply(
                "Search", [{"name": "lexical_grep", "args": {"query": "zqzqslotengine", "top_k": 2}}]
            )
        cids = re.findall(r"\[chunk_id=(\d+)\]", cur_blob)
        cite = f" [chunk_id={cids[0]}]" if cids else ""
        return 200, tool_reply("Answer", [{"name": "submit", "args": {"answer": f"Iteration-level scheduler{cite}"}}])

    def _reflection_responder(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        msgs = payload.get("messages", [])
        with lock:
            reflection_models.append(str(payload.get("model", "")))
            reflection_prompts.append(json.dumps(msgs))
        has_tool_obs = any(m.get("role") == "tool" for m in msgs)
        if not has_tool_obs:
            return 200, tool_reply("List", [{"name": "list_examples", "args": {}}])
        return 200, tool_reply(
            "Propose",
            [{"name": "submit", "args": {"improved_instruction": "Dig missed hops and bridge with SKOS."}}],
        )

    srv_stu, _ = start_wire_replay_server(chat_responder=_student_responder)
    srv_ref, _ = start_wire_replay_server(chat_responder=_reflection_responder)
    try:
        ws = tmp_path / "ws"
        ws.mkdir()
        cfg = YawConfig(
            workspace_root=ws,
            base_url=f"http://127.0.0.1:{srv_stu.server_port}/v1",
            qa_model="student-slm-4b",
            reflection_model="frontier-reflector",
            reflection_base_url=f"http://127.0.0.1:{srv_ref.server_port}/v1",
            chunk_size=500,
            chunk_overlap=0,
            min_chunk_size=10,
            react_max_iters=3,
        )
        # Unconstrained proposer prompt removes brevity bias
        propose_default = make_react_instruction_proposer(create_lm(cfg, temperature=1.0), max_chars=None, max_iters=6)
        assert propose_default is not None

        audit = optimize_dspy(
            cfg,
            datasets=str(bundle.root),
            threads=1,
            max_metric_calls=2,
            max_queries=2,
            query_offset=0,
            fresh=True,
            stage="scout",
            embed_fn=_embed,
        )
    finally:
        srv_stu.shutdown()
        srv_stu.server_close()
        srv_ref.shutdown()
        srv_ref.server_close()

    assert student_models and all(m == "student-slm-4b" for m in student_models)
    assert reflection_models and all(m == "frontier-reflector" for m in reflection_models)
    # Scout turn budget granted >= 8 and <= 12
    assert student_turn_budgets
    budget_max = max(int(tb.split(" of ")[1]) for tb in student_turn_budgets)
    assert 8 <= budget_max <= 12
    # ProposeInstruction removes brevity bias when unconstrained
    assert reflection_prompts and all("be concise" not in p.lower() for p in reflection_prompts)
    # Bootstrapped few-shot demos persisted in compiled scout JSON
    scout_payload = json.loads(Path(audit["scout_program_path"]).read_text(encoding="utf-8"))
    assert len(scout_payload["react"]["demos"]) >= 1

    # Fallback when reflection_model / reflection_base_url are empty uses qa_model / base_url
    srv_fb, st_fb = start_wire_replay_server(
        chat_responder=lambda t, p: (
            _reflection_responder(t, p)
            if any(tl["function"]["name"] == "list_examples" for tl in p.get("tools", []))
            else _student_responder(t, p)
        )
    )
    try:
        ws_fb = tmp_path / "ws_fb"
        ws_fb.mkdir()
        cfg_fb = YawConfig(
            workspace_root=ws_fb,
            base_url=f"http://127.0.0.1:{srv_fb.server_port}/v1",
            qa_model="shared-slm",
            reflection_model="",
            reflection_base_url="",
            chunk_size=500,
            chunk_overlap=0,
            min_chunk_size=10,
            react_max_iters=3,
        )
        optimize_dspy(
            cfg_fb,
            datasets=str(bundle.root),
            threads=1,
            max_metric_calls=2,
            max_queries=2,
            query_offset=0,
            fresh=True,
            stage="scout",
            embed_fn=_embed,
        )
    finally:
        srv_fb.shutdown()
        srv_fb.server_close()
    assert st_fb["chat_requests"]
    assert all(req["model"] == "shared-slm" for req in st_fb["chat_requests"])


def test_pass2_overlay_metric_rewards_bridge_and_penalizes_eviction_and_bloat(tmp_path: Path) -> None:
    """Gate 2: Pass-1 -> Pass-2 overlay Recall@N + EM + F1 rewards bridge lift and penalizes eviction/bloat."""
    import contextlib

    from tests.wire_replay import make_test_config
    from yaw.optimize import evaluate_scout_pass2_delta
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
        cids = re.findall(r"\[chunk_id=(\d+)\]", blob)
        cite = f" [chunk_id={cids[0]}]" if cids else ""
        return 200, tool_reply("Answer", [{"name": "submit", "args": {"answer": f"42 Hz{cite}"}}])

    srv, _ = start_wire_replay_server(chat_responder=_qa_responder)
    try:
        qa_lm = create_lm(
            YawConfig(workspace_root=tmp_path, base_url=f"http://127.0.0.1:{srv.server_port}/v1"), temperature=1.0
        )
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
                chunk_size=1000,
            )
            evict_pred = dspy.Prediction(
                slug="evict-distractor-hub",
                pref_label="Quantum Lattice Quantum Lattice Node",
                alt_labels="quantum lattice",
                related_titles="Weak Distractor",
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
                chunk_size=1000,
            )
            lift_pred = dspy.Prediction(
                slug="quantum-lattice-bridge-target",
                pref_label="Quantum Lattice Telemetry Bridge",
                alt_labels="quantum lattice, zqzqhiddenhop, telemetry, 99 MHz",
                related_titles="Bridge Target",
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
                    f"Quantum lattice maps to zqzqhiddenhop telemetry at 99 MHz [chunk_id={bridge_cid}].\n\n"
                    "**Aliases (`skos:altLabel`):** quantum lattice, zqzqhiddenhop, telemetry, 99 MHz\n"
                    "**Related (`skos:related`):** Bridge Target"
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
                alt_labels="unrelated warehouse",
                related_titles="Weak Distractor",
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
    finally:
        srv.shutdown()
        srv.server_close()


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
    cp, qp = tmp_path / "sp_c.json", tmp_path / "sp_q.json"
    cp.write_text(json.dumps(corpus), encoding="utf-8")
    qp.write_text(json.dumps(questions), encoding="utf-8")
    bundle = prepare_dataset_bundle("sample", cp, qp, tmp_path / "sp_bundles")

    topics = (("unrelated", "query"), ("alpha", "zqzqone"), ("beta", "zqzqtwo"), ("gamma", "zqzqthree"))

    def _embed(texts: list[str]) -> NDArray[np.float32]:
        return topic_embed(texts, dim=16, topics=topics, weight=2.0, noise_scale=0.001)

    precompute_calls = 0
    orig_precompute = yaw.optimize._precompute_corpus_gold_chunks

    def _spy_precompute(rt, unique_golds):
        nonlocal precompute_calls
        precompute_calls += 1
        return orig_precompute(rt, unique_golds)

    monkeypatch.setattr(yaw.optimize, "_precompute_corpus_gold_chunks", _spy_precompute)

    def _responder(_turn_idx: int, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        msgs = payload.get("messages", [])
        tool_names = {t["function"]["name"] for t in payload.get("tools", [])}
        has_tool_obs = any(m.get("role") == "tool" for m in msgs)
        if "list_examples" in tool_names:
            if not has_tool_obs:
                return 200, tool_reply("List", [{"name": "list_examples", "args": {}}])
            return 200, tool_reply("Submit", [{"name": "submit", "args": {"improved_instruction": "Cite gold."}}])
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
                            "alt_labels": "unrelated query",
                            "related_titles": "Doc One",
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

    srv, _ = start_wire_replay_server(chat_responder=_responder)
    try:
        ws = tmp_path / "ws"
        ws.mkdir()
        cfg = YawConfig(
            workspace_root=ws,
            base_url=f"http://127.0.0.1:{srv.server_port}/v1",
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
    finally:
        srv.shutdown()
        srv.server_close()

    assert audit["scout_train_size"] >= 1 and audit["scout_val_size"] >= 1
    assert precompute_calls == 1


def test_scout_gepa_metric_reuses_thread_local_readonly_sqlite_connections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gate 3: _make_scout_gepa_metric reuses per-thread ?mode=ro WAL connections and closes cleanly."""
    import asyncio
    import sqlite3
    from concurrent.futures import ThreadPoolExecutor

    import yaw.retrieval as yret
    import yaw.runtime as yrt
    from yaw.optimize import _make_scout_gepa_metric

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


def test_make_scout_gepa_metric_caches_qa_artifact_and_bypasses_lock_for_dspy_embedder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import contextlib
    import threading

    import yaw.qa as yqa
    import yaw.retrieval as yret
    import yaw.runtime as yrt
    from yaw.optimize import _make_scout_gepa_metric
    from yaw.pipeline import DspyBatchEmbedder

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

            # Verify DspyBatchEmbedder bypasses embed_lock (concurrent calls do not serialize)
            batch_embedder = DspyBatchEmbedder(cfg)
            entered = threading.Barrier(2, timeout=2.0)
            orig_call = DspyBatchEmbedder.__call__

            def _concurrent_call(self: DspyBatchEmbedder, texts: list[str]) -> NDArray[np.float32]:
                _ = self
                entered.wait()
                return topic_embed(texts, dim=16, topics=(("apollo", "armstrong"),), weight=2.0, noise_scale=0.005)

            monkeypatch.setattr(DspyBatchEmbedder, "__call__", _concurrent_call)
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
