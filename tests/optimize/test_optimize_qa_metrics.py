"""Tests for QA GEPA rich-feedback metrics, abstention gates, and Optuna removal."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import dspy
import pytest

import yaw.optimize
from yaw.datasets import score_retrieval_recalls
from yaw.optimize import qa_gepa_metric
from yaw.qa import ABSTAIN_REPLY, QASignature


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
    assert qa_gepa_metric(refusal_gold, dspy.Prediction(answer=f"{ABSTAIN_REPLY}!")).score == pytest.approx(1.0)
    assert qa_gepa_metric(refusal_gold, dspy.Prediction(answer=f"{ABSTAIN_REPLY} [chunk_id=1]")).score == pytest.approx(
        0.0
    )
    prefix_extra = qa_gepa_metric(refusal_gold, dspy.Prediction(answer=f"{ABSTAIN_REPLY} extra text"))
    assert prefix_extra.score == pytest.approx(0.0)
    assert "Corpus lacks evidence" in prefix_extra.feedback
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


def test_optimize_optuna_removed_and_shared_em_f1_metric(tmp_path: Path) -> None:
    for retired in (
        "optimize_optuna",
        "make_react_instruction_proposer",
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
                "import ast, pathlib, sys\n"
                "import yaw.optimize\n"
                "assert 'optuna' not in sys.modules\n"
                "assert not hasattr(yaw.optimize, 'optimize_optuna')\n"
                "for p in pathlib.Path(yaw.optimize.__file__).parent.glob('*.py'):\n"
                "    tree = ast.parse(p.read_text(encoding='utf-8'))\n"
                "    mods = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module]\n"
                "    assert not any(m == 'yaw.pipeline' or m.startswith('yaw.pipeline.') for m in mods)\n"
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
