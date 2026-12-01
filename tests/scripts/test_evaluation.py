"""Exact numerical contracts for the benchmark's production metrics."""

import pytest

from scripts.evaluation import (
    check_benchmark_integrity,
    evaluate_benchmark_gate,
    evaluate_pareto_promotion_gate,
    holm_bonferroni,
    paired_bootstrap_ci,
    paired_bootstrap_test,
    run_b5_random_controls,
)
from yaw.core import format_doc_for_embedding, format_query_for_embedding
from yaw.datasets import score_qa_em_f1, score_retrieval_recalls


@pytest.mark.parametrize(
    ("retrieved", "gold", "matched"),
    [
        ("exact", "exact", 1.0),
        ("", "nonempty", 0.0),
        ("nonempty", "", 0.0),
        (" text \n", "text", 1.0),
        ("Wikipedia Title: content", "Title: content", 1.0),
        ("many    words", "many words", 1.0),
        ("a sufficiently long source passage", "a sufficiently long source passage with more context", 1.0),
        (
            "Retrieved heading\nShared body with sufficiently detailed content",
            "Gold heading\nShared body with sufficiently detailed content",
            1.0,
        ),
        ("Heading\nshort", "unrelated", 0.0),
        ("Heading\na longer body with nothing in common", "a separate unrelated passage entirely", 0.0),
        ("short", "other", 0.0),
        ("content\n[... AST section cropped due to context window limitations ...]", "content", 1.0),
        (
            "Header\nfirst sufficient span here\n[... lines 2-4 omitted ...]\nfinal sufficient span here",
            "Header\nfirst sufficient span here\nomitted middle text\nfinal sufficient span here",
            1.0,
        ),
    ],
)
def test_retrieval_matching_is_normalized_without_counting_unrelated_passages(retrieved, gold, matched):
    pooled, examples = score_retrieval_recalls([[gold]], [[retrieved]], k_list=(1,))
    assert pooled == {"Recall@1": matched}
    assert examples == [{"Recall@1": matched}]


def test_retrieval_deduplicates_gold_orders_ranks_and_averages_examples():
    pooled, individual = score_retrieval_recalls([["one", "one", "two"], []], [["one", "two"], []], k_list=[2, 1, 2])
    assert pooled == {"Recall@1": 0.25, "Recall@2": 0.5}
    assert individual == [{"Recall@1": 0.5, "Recall@2": 1.0}, {"Recall@1": 0.0, "Recall@2": 0.0}]
    assert score_retrieval_recalls([], [], k_list=[1]) == ({"Recall@1": 0.0}, [])
    with pytest.raises(ValueError, match="same length"):
        score_retrieval_recalls([["one"]], [])
    for ranks in ([], [0], [-1, 1]):
        with pytest.raises(ValueError, match="positive integer"):
            score_retrieval_recalls([], [], k_list=ranks)


def test_qa_aliases_aggregation_and_empty_examples_have_exact_scores():
    gold = [["the brown fox", "brown fox"], ["one two"], []]
    predicted = ["Brown fox!", "one three", "anything"]
    pooled, cases = score_qa_em_f1(gold, predicted)
    assert [row["ExactMatch"] for row in cases] == [1.0, 0.0, 0.0]
    assert pooled["ExactMatch"] == pytest.approx(1 / 3)
    assert [row["F1"] for row in cases] == [1.0, 0.5, 0.0]
    assert pooled["F1"] == pytest.approx(0.5)
    assert score_qa_em_f1([["", "no overlap"]], [""])[1][0]["F1"] == 0.0
    assert score_qa_em_f1([], []) == ({"ExactMatch": 0.0, "F1": 0.0}, [])
    with pytest.raises(ValueError, match="same length"):
        score_qa_em_f1([["one"]], [])


@pytest.mark.parametrize(
    ("mode", "expected_query_prefix", "expected_doc_prefix"),
    [
        ("search", "task: search result | query: ", "title: none | text: "),
        ("titled", "task: search result | query: ", "title: Doc | text: "),
        ("qa", "task: question answering | query: ", "title: none | text: "),
        ("distinct", "task: question answering | query: ", "title: none | text: "),
        ("distinct-titled", "task: question answering | query: ", "title: Doc | text: "),
        ("fact", "task: fact checking | query: ", "title: none | text: "),
    ],
)
def test_embedding_query_and_doc_formatting_modes_and_invalid_mode(
    mode: str, expected_query_prefix: str, expected_doc_prefix: str
) -> None:
    assert format_query_for_embedding("who?", task_mode=mode) == expected_query_prefix + "who?"
    assert format_doc_for_embedding("body", title="Doc", task_mode=mode) == expected_doc_prefix + "body"
    assert format_doc_for_embedding("body", title="", task_mode=mode) == "title: none | text: body"


def test_embedding_formatting_rejects_invalid_mode_and_double_prefixing() -> None:
    with pytest.raises(ValueError, match="Unsupported embedding task_mode"):
        format_query_for_embedding("who?", task_mode="unknown-mode")
    with pytest.raises(ValueError, match="Unsupported embedding task_mode"):
        format_doc_for_embedding("body", title="Doc", task_mode="unknown-mode")
    with pytest.raises(ValueError, match="already prefixed"):
        format_query_for_embedding("task: question answering | query: who?")
    with pytest.raises(ValueError, match="already prefixed"):
        format_doc_for_embedding("title: none | text: body")


def test_check_benchmark_integrity_clean_slate_rules() -> None:
    assert (
        check_benchmark_integrity(
            [{"answer": "Ada", "retrieved_chunk_ids": [1]}, {"answer": "Grace", "retrieved_chunk_ids": []}],
            {"num_passage_nodes": 3},
            expected_doc_count=3,
        )
        == []
    )
    assert (
        check_benchmark_integrity(
            [{"answer": "Ada", "graph_seeds": ["seed"]}, {"answer": "Grace", "graph_seeds": []}],
            {"num_passage_nodes": 3},
            expected_doc_count=3,
        )
        == []
    )
    errs = check_benchmark_integrity(
        [{"answer": "", "retrieved_chunk_ids": []}, {"answer": "Grace", "retrieved_chunk_ids": []}],
        {"num_passage_nodes": 0},
        expected_doc_count=2,
        extraction_errors=["idx failed"],
        qa_errors=["qa failed"],
        include_qa=True,
    )
    assert len(errs) == 6
    assert any("extraction_llm: idx failed" in e for e in errs)
    assert any("qa_llm: qa failed" in e for e in errs)
    assert any("mismatch" in e for e in errs)
    assert any("No chunks indexed" in e for e in errs)
    assert any("Question 1: empty QA answer" in e for e in errs)
    assert any("empty retrieval results" in e for e in errs)

    # Partial document drops cannot hide behind multi-chunk passage counts
    drop_errs = check_benchmark_integrity(
        [{"answer": "Ada", "retrieved_chunk_ids": [1]}],
        {"num_passage_nodes": 5, "num_indexed_docs": 2},
        expected_doc_count=3,
    )
    assert drop_errs == ["Index passage count mismatch: 2 != 3"]


def test_evaluate_benchmark_gate_preserves_null_qa_and_fails_fast_in_eval_mode() -> None:
    report = {
        "evaluation_metrics": {
            "hipporag": {
                "retrieval": {"Recall@1": 0.6, "Recall@2": 0.75, "Recall@5": 0.85},
                "qa": None,
            }
        }
    }
    spec = {
        "datasets": {
            "popqa": {
                "monkeypatched_hipporag": {
                    "Recall@1": 0.5,
                    "Recall@2": 0.7,
                    "Recall@5": 0.8,
                    "ExactMatch": 0.7,
                    "F1": 0.75,
                }
            }
        }
    }

    ret_gate = evaluate_benchmark_gate({"popqa": report}, spec, mode="retrieval")
    assert ret_gate["overall_gate_passed"] is True
    ret_ds = ret_gate["datasets"]["popqa"]
    assert ret_ds["yaw_hipporag"]["ExactMatch"] is None
    assert ret_ds["yaw_hipporag"]["F1"] is None
    assert ret_ds["delta_yaw_vs_hipporag"]["ExactMatch"] is None
    assert ret_ds["delta_yaw_vs_hipporag"]["F1"] is None

    eval_gate = evaluate_benchmark_gate({"popqa": report}, spec, mode="eval")
    assert eval_gate["overall_gate_passed"] is False
    eval_ds = eval_gate["datasets"]["popqa"]
    assert eval_ds["gate_passed"] is False
    assert eval_ds["yaw_hipporag"]["ExactMatch"] is None
    assert eval_ds["yaw_hipporag"]["F1"] is None
    assert eval_ds["delta_yaw_vs_hipporag"]["ExactMatch"] is None
    assert eval_ds["delta_yaw_vs_hipporag"]["F1"] is None
    assert "Missing QA F1 metric in eval mode" in eval_ds["failure_reasons"]
    assert "Missing QA ExactMatch metric in eval mode" in eval_ds["failure_reasons"]


def test_check_benchmark_integrity_tolerates_num_wiki_docs() -> None:
    graph_info = {"num_passage_nodes": 8, "num_indexed_docs": 5, "num_wiki_docs": 3}
    records = [{"answer": "Ada", "retrieved_chunk_ids": [1]}]
    assert check_benchmark_integrity(records, graph_info, expected_doc_count=5) == []

    # Wiki doc count cannot mask a missing corpus document
    drop_errs = check_benchmark_integrity(
        records,
        {"num_passage_nodes": 5, "num_indexed_docs": 2, "num_wiki_docs": 3},
        expected_doc_count=5,
    )
    assert drop_errs == ["Index passage count mismatch: 2 != 5"]

    bad_wiki = check_benchmark_integrity(
        records,
        {"num_passage_nodes": 5, "num_indexed_docs": 5, "num_wiki_docs": -1},
        expected_doc_count=5,
    )
    assert bad_wiki == ["Invalid num_wiki_docs count: -1"]


def test_paired_bootstrap_ci_contracts_and_edge_cases() -> None:
    cand = [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0] * 3
    ctrl = [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] * 3
    res = paired_bootstrap_ci(cand, ctrl, n_resamples=2000, seed=42)
    assert res["delta_mean"] == pytest.approx(0.5)
    assert 0.0 < res["ci_low"] <= res["delta_mean"] <= res["ci_high"] <= 1.0
    assert 0.0 < res["p_value"] < 0.05
    assert res == paired_bootstrap_ci(cand, ctrl, n_resamples=2000, seed=42)

    identical = paired_bootstrap_ci(ctrl, ctrl, n_resamples=500, seed=42)
    assert identical == {"delta_mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}

    with pytest.raises(ValueError, match="must not be empty"):
        paired_bootstrap_ci([], [])
    with pytest.raises(ValueError, match="same length"):
        paired_bootstrap_ci([1.0], [1.0, 0.0])
    with pytest.raises(ValueError, match="finite"):
        paired_bootstrap_ci([float("nan")], [0.0])


def test_holm_bonferroni_step_down_and_explicit_m() -> None:
    out = holm_bonferroni([0.04, 0.01, 0.03], alpha=0.05)
    assert [row["index"] for row in out] == [0, 1, 2]
    assert out[1] == {"index": 1, "p_raw": 0.01, "p_holm": pytest.approx(0.03), "rejected": True}
    assert out[2] == {"index": 2, "p_raw": 0.03, "p_holm": pytest.approx(0.06), "rejected": False}
    assert out[0] == {"index": 0, "p_raw": 0.04, "p_holm": pytest.approx(0.06), "rejected": False}

    out_m4 = holm_bonferroni([0.015, 0.03], m=4, alpha=0.05)
    assert out_m4[0]["p_holm"] == pytest.approx(0.06)
    assert out_m4[0]["rejected"] is False
    assert out_m4[1]["p_holm"] == pytest.approx(0.09)
    assert out_m4[1]["rejected"] is False

    assert holm_bonferroni([]) == []
    with pytest.raises(ValueError, match="m must be >="):
        holm_bonferroni([0.01, 0.02], m=1)


def test_evaluate_pareto_promotion_gate_quality_and_token_cost() -> None:
    ctrl_em = [0.0, 1.0, 0.0, 0.0, 1.0] * 10
    cand_em = [1.0, 1.0, 0.0, 1.0, 1.0] * 10  # +0.40 EM
    ctrl_f1 = [0.2, 1.0, 0.1, 0.2, 1.0] * 10
    cand_f1 = [0.9, 1.0, 0.1, 0.9, 1.0] * 10  # +0.28 F1

    cheap = evaluate_pareto_promotion_gate(
        cand_em, cand_f1, ctrl_em, ctrl_f1, cand_tokens=950.0, ctrl_tokens=1000.0, n_resamples=1000
    )
    assert cheap["passed"] is True
    assert cheap["quality_passed"] is True
    assert cheap["token_passed"] is True
    assert cheap["token_ratio"] == pytest.approx(0.95)
    assert "ExactMatch" in cheap["winning_metrics"]

    pareto_ok = evaluate_pareto_promotion_gate(
        cand_em, cand_f1, ctrl_em, ctrl_f1, cand_tokens=1200.0, ctrl_tokens=1000.0, n_resamples=1000
    )
    assert pareto_ok["passed"] is True
    assert pareto_ok["token_ratio"] == pytest.approx(1.20)

    too_costly = evaluate_pareto_promotion_gate(
        cand_em, cand_f1, ctrl_em, ctrl_f1, cand_tokens=1300.0, ctrl_tokens=1000.0, n_resamples=1000
    )
    assert too_costly["quality_passed"] is True
    assert too_costly["token_passed"] is False
    assert too_costly["passed"] is False

    small_gain = [0.01 if i == 0 else 0.0 for i in range(50)]
    small_ctrl = [0.0] * 50
    small_res = evaluate_pareto_promotion_gate(
        small_gain, small_gain, small_ctrl, small_ctrl, cand_tokens=1100.0, ctrl_tokens=1000.0, n_resamples=500
    )
    assert small_res["passed"] is False

    with pytest.raises(ValueError, match="ctrl_tokens"):
        evaluate_pareto_promotion_gate(
            cand_em, cand_f1, ctrl_em, ctrl_f1, cand_tokens=100.0, ctrl_tokens=0.0, n_resamples=100
        )


def test_run_b5_random_controls_without_replacement_and_empirical_span() -> None:
    doc_lookup = {f"d{i}": f"Title {i}\nBody passage number {i} with distinct content." for i in range(10)}
    pools = [[f"d{i}" for i in range(10)] for _ in range(40)]
    gold_docs = [[doc_lookup["d0"]] for _ in range(40)]
    res = run_b5_random_controls(pools, gold_docs, doc_lookup, top_k=5, n_draws=20, seed=42)
    assert res["top_k"] == 5
    assert res["n_draws"] == 20
    assert len(res["per_draw_recall"]) == 20
    assert 0.30 <= res["mean_recall"] <= 0.70
    assert res["span_95"][0] <= res["mean_recall"] <= res["span_95"][1]
    assert res == run_b5_random_controls(pools, gold_docs, doc_lookup, top_k=5, n_draws=20, seed=42)

    with pytest.raises(ValueError, match="same length"):
        run_b5_random_controls([["d0"]], [], doc_lookup)
    with pytest.raises(KeyError):
        run_b5_random_controls([["missing"]], [[doc_lookup["d0"]]], doc_lookup)


def test_paired_bootstrap_test_contracts_and_edge_cases() -> None:
    baseline = [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] * 3
    candidate = [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0] * 3
    res = paired_bootstrap_test(baseline, candidate, n_resamples=2000, seed=0)
    assert res["mean_delta"] == pytest.approx(0.5)
    assert res["delta_mean"] == pytest.approx(0.5)
    assert 0.0 < res["ci_low"] <= res["mean_delta"] <= res["ci_high"] <= 1.0
    assert 0.0 < res["p_value"] < 0.01
    assert res == paired_bootstrap_test(baseline, candidate, n_resamples=2000, seed=0)

    # Reversed direction (candidate worse than baseline): negative delta, one-sided p_value near 1.0
    worse = paired_bootstrap_test(candidate, baseline, n_resamples=2000, seed=0)
    assert worse["mean_delta"] == pytest.approx(-0.5)
    assert worse["p_value"] > 0.99

    # Tied / identical scores
    tied = paired_bootstrap_test(baseline, baseline, n_resamples=500, seed=0)
    assert tied == {"mean_delta": 0.0, "delta_mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}

    # All-equal non-zero positive deltas across n=20
    const_pos = paired_bootstrap_test([0.0] * 20, [0.5] * 20, n_resamples=2000, seed=0)
    assert const_pos["mean_delta"] == pytest.approx(0.5)
    assert const_pos["ci_low"] == pytest.approx(0.5)
    assert const_pos["ci_high"] == pytest.approx(0.5)
    assert const_pos["p_value"] < 0.01

    # Single-sample sanity check: n=1 cannot claim p < 0.01
    single = paired_bootstrap_test([0.0], [0.5], n_resamples=1000, seed=0)
    assert single["mean_delta"] == pytest.approx(0.5)
    assert single["p_value"] >= 0.4

    with pytest.raises(ValueError, match="must not be empty"):
        paired_bootstrap_test([], [])
    with pytest.raises(ValueError, match="same length"):
        paired_bootstrap_test([1.0], [1.0, 0.0])
    with pytest.raises(ValueError, match="finite"):
        paired_bootstrap_test([0.0], [float("nan")])
    with pytest.raises(ValueError, match="positive integer"):
        paired_bootstrap_test([0.0], [1.0], n_resamples=0)
