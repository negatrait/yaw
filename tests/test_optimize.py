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
from yaw.core import YawConfig, YawRuntimeError, require_path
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
    assert grounded.score == pytest.approx(1.0)
    assert invented.score == pytest.approx(0.85)
    assert "citation_grounding=0.00" in invented.feedback


def test_gepa_abstention_error_tool_calls_and_deduped_gold_docs() -> None:
    assert ABSTAIN_REPLY.lower() in QASignature.instructions.lower()

    assert not hasattr(yaw.optimize, "_ABSTAIN_PHRASES")
    for reply in (ABSTAIN_REPLY, ABSTAIN_REPLY.swapcase()):
        res_abs = qa_gepa_metric(
            dspy.Example(gold_answers=["Neil Armstrong"]),
            dspy.Prediction(answer=reply),
        )
        assert res_abs.score == pytest.approx(0.15)
        assert "citation_grounding=1.00" in res_abs.feedback
        assert "Cite passages" not in res_abs.feedback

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
    assert res_err_count.score == pytest.approx(0.55 + 0.15 + 0.15 + 0.15 * expected_recall)

    # Citing an errored observation must NOT count as grounded
    res_cite_err = qa_gepa_metric(
        gold_dup,
        dspy.Prediction(answer="Neil Armstrong [chunk_id=999]", history=history),
    )
    assert "tool_calls=2." in res_cite_err.feedback
    assert "citation_grounding=0.00" in res_cite_err.feedback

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
    nfd_res = qa_gepa_metric(dspy.Example(gold_answers=["Café", ""]), dspy.Prediction(answer="Cafe\u0301"))
    assert nfd_res.score == pytest.approx(0.85)
    blank_res = qa_gepa_metric(dspy.Example(gold_answers=["", "   ", "Paris"]), dspy.Prediction(answer=""))
    assert blank_res.score == pytest.approx(0.0)
    assert "EM=0.0" in blank_res.feedback

    # Fallback gold_answers=None -> gold.answer, string gold_answers, and empty gold_answers/answer
    single_ans = qa_gepa_metric(dspy.Example(answer="Neil Armstrong"), dspy.Prediction(answer="Neil Armstrong"))
    assert single_ans.score == pytest.approx(0.85)
    str_ans = qa_gepa_metric(dspy.Example(gold_answers="Neil Armstrong"), dspy.Prediction(answer="Neil Armstrong"))
    assert str_ans.score == pytest.approx(0.85)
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
        if not tool_names:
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
    assert audit_disk["wiki_root"] == str((opt_dir / "wiki").resolve())
    status_data = json.loads((opt_dir / "dspy_status.json").read_text(encoding="utf-8"))
    assert status_data["state"] == "completed"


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
        if not tool_names:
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


def test_scout_gepa_metric_scoring_and_guards() -> None:
    abstain_gold = dspy.Example(
        query="What is the secret launch code?",
        passages="[chunk_id=10] (note.md:1-2) score=0.400:\nPublic Mission\nApollo 11 launched in 1969.",
        existing_slugs="none",
        source_titles={10: "Public Mission"},
        fresh_ids=[10],
        gold_docs=[],
        gold_answers=["Insufficient references in corpus"],
        should_abstain=True,
    )
    assert scout_gepa_metric(abstain_gold, dspy.Prediction(body="ABSTAIN")).score == pytest.approx(1.0)
    bad_abstain = scout_gepa_metric(abstain_gold, dspy.Prediction(body="Apollo launched in 1969 [chunk_id=10]."))
    assert bad_abstain.score == pytest.approx(0.0)
    assert "ABSTAIN" in bad_abstain.feedback

    gold = dspy.Example(
        query="How are uneven prompt lengths scheduled?",
        passages=(
            "[chunk_id=10] (cb.md:1-3) score=0.400:\n"
            "Continuous Batching\n"
            "Dynamic iteration scheduling packs variable sequence requests together."
        ),
        existing_slugs="existing-note",
        source_titles={10: "Continuous Batching", 20: "Distractor"},
        fresh_ids=[10, 20],
        gold_docs=["Continuous Batching\nDynamic iteration scheduling packs variable sequence requests together."],
        gold_answers=["continuous batching"],
        should_abstain=False,
        chunk_size=500,
    )
    perfect = scout_gepa_metric(
        gold,
        dspy.Prediction(
            slug="continuous-batching-bridge",
            pref_label="Continuous Batching",
            alt_labels="dynamic iteration scheduling, variable sequence requests",
            related_titles="Continuous Batching",
            kind="concept",
            body="Iteration scheduling packs variable requests [chunk_id=10].",
        ),
    )
    assert perfect.score == pytest.approx(1.0)

    # Hard validity gate failures -> 0.0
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
            body="Cites ungrounded [chunk_id=999].",
        ),
    ).score == pytest.approx(0.0)
    assert scout_gepa_metric(
        gold,
        dspy.Prediction(
            slug="ok-slug",
            pref_label="Continuous Batching",
            alt_labels="dynamic scheduling",
            related_titles="Continuous Batching",
            body=("Long prose " * 50) + "[chunk_id=10]",
        ),
    ).score == pytest.approx(0.0)

    # Missing related_titles, missing alt_labels, colliding slug, and omitted inline [chunk_id]
    partial = scout_gepa_metric(
        gold,
        dspy.Prediction(
            slug="existing-note",
            pref_label="Scheduling Note",
            alt_labels="none",
            related_titles="Wrong Title",
            body="Generic summary without citations.",
        ),
    )
    assert 0.0 <= partial.score < 0.2
    assert "related_titles" in partial.feedback
    assert "skos:altLabel" in partial.feedback
    assert "[chunk_id=<int>]" in partial.feedback
    assert "collides" in partial.feedback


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
            "text": "Iteration-level scheduling packs incoming decoder requests extra0 extra1.",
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
                "Continuous Batching\nIteration-level scheduling packs incoming decoder requests extra0 extra1."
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
        blob = json.dumps(msgs)
        has_tool_obs = any(m.get("role") == "tool" for m in msgs)
        if "list_examples" in tool_names:
            if not has_tool_obs:
                return 200, tool_reply("List", [{"name": "list_examples", "args": {}}])
            return 200, tool_reply(
                "Submit",
                [{"name": "submit", "args": {"improved_instruction": "Ground citations strictly with [chunk_id]."}}],
            )
        if not tool_names:
            cids = [int(c) for c in re.findall(r"\[chunk_id=(\d+)\]", blob)]
            if "Mars launch frequency" in blob:
                card = {
                    "slug": "mars-abstain",
                    "pref_label": "Mars Launch",
                    "alt_labels": "none",
                    "related_titles": "none",
                    "kind": "concept",
                    "body": "ABSTAIN",
                }
            else:
                cb_match = re.search(r"\[chunk_id=(\d+)\]\s+\([^)]*cb\.md:", blob)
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
            if "response_format" in payload:
                return 200, json.dumps(card)
            return 200, "\n".join([*(f"[[ ## {k} ## ]]\n{v}" for k, v in card.items()), "[[ ## completed ## ]]"])
        if not has_tool_obs:
            q = "Paged attention" if "fragmentation" in blob else "Continuous Batching"
            return 200, tool_reply("Search", [{"name": "search_passages", "args": {"query": q, "top_k": 5}}])
        cids = re.findall(r"\[chunk_id=(\d+)\]", blob)
        cite = f" [chunk_id={cids[0]}]" if cids else ""
        if "Mars launch frequency" in blob:
            ans = ABSTAIN_REPLY
        elif "fragmentation" in blob:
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
            {"idx": f"pad_{i}", "title": f"Static Padding {i}", "text": f"Static buffer {tag} slot capacity {i}."}
            for i, tag in enumerate(("alpha", "beta", "gamma", "delta", "epsilon"))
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
        has_tool_obs = any(m.get("role") == "tool" for m in msgs)
        if "list_examples" in tool_names:
            if not has_tool_obs:
                return 200, tool_reply("List", [{"name": "list_examples", "args": {}}])
            return 200, tool_reply("Submit", [{"name": "submit", "args": {"improved_instruction": "Cite strictly."}}])
        if not tool_names:
            cids = [int(c) for c in re.findall(r"\[chunk_id=(\d+)\]", blob)]
            pad_match = re.search(r"\[chunk_id=(\d+)\]\s+\([^)]*pad_0\.md:", blob)
            cid = int(pad_match.group(1)) if pad_match else (cids[0] if cids else 1)
            card = {
                "slug": "uneven-prompts-no-lift",
                "pref_label": "Uneven Prompt Card",
                "alt_labels": "uneven prompt lengths, q0 q1 q2",
                "related_titles": "none",
                "kind": "concept",
                "body": f"zqzq99xcalibrationlattice99 [chunk_id={cid}].",
            }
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
