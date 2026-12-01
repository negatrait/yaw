"""Self-contained evaluation metrics, parity gate, and integrity checks for benchmarks."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

__all__ = [
    "check_benchmark_integrity",
    "evaluate_benchmark_gate",
    "evaluate_pareto_promotion_gate",
    "holm_bonferroni",
    "paired_bootstrap_ci",
    "paired_bootstrap_test",
    "run_b5_random_controls",
]


def _compute_metric_confidence(yaw_val: float, base_val: float, n: int) -> dict[str, Any]:
    """Compute binomial normal-approximation standard error, z-score, and parity/difference confidence."""
    n_eff = max(1, int(n))
    delta_k = float(yaw_val) - float(base_val)
    p_k, p0_k = min(1.0, max(0.0, float(yaw_val))), min(1.0, max(0.0, float(base_val)))
    se_k = math.sqrt(max((p_k * (1.0 - p_k) + p0_k * (1.0 - p0_k)) / n_eff, 1e-9))
    z_k = 0.0 if abs(delta_k) < 1e-12 else delta_k / se_k
    c_k = round(0.5 * (1.0 + math.erf(z_k / math.sqrt(2.0))), 4)
    c_diff_k = round(math.erf(abs(z_k) / math.sqrt(2.0)), 4)
    ci_95 = [round(delta_k - 1.96 * se_k, 4), round(delta_k + 1.96 * se_k, 4)]
    return {
        "n": n_eff,
        "delta": round(delta_k, 4),
        "se": round(se_k, 4),
        "z": round(z_k, 4),
        "confidence": c_k,
        "parity_confidence": c_k,
        "difference_confidence": c_diff_k,
        "diff_confidence": c_diff_k,
        "ci_95": ci_95,
    }


def _round_opt(val: Any) -> float | None:
    return round(float(val), 4) if val is not None else None


def _round_diff(a: float | None, b: float | None) -> float | None:
    return round(float(a) - float(b), 4) if a is not None and b is not None else None


def _extract_report_blocks(
    rep: Mapping[str, Any],
) -> tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]]:
    def _m(v: Any) -> Mapping[str, Any]:
        return v if isinstance(v, Mapping) else {}

    if isinstance(em := rep.get("evaluation_metrics"), Mapping) and "hipporag" in em:
        hb = _m(em.get("hipporag"))
        return (
            _m(hb.get("retrieval")),
            _m(hb.get("qa")),
            _m(_m(em.get("standard_dpr")).get("retrieval")),
            _m(em.get("recognition_memory")),
        )
    if isinstance(yh := rep.get("yaw_hipporag"), Mapping):
        return yh, yh, _m(rep.get("yaw_dpr")), _m(rep.get("recognition_memory"))
    if isinstance(ret := rep.get("retrieval"), Mapping):
        return ret, _m(rep.get("qa")), _m(rep.get("standard_dpr")), _m(rep.get("recognition_memory"))
    return rep, rep, _m(rep.get("dpr")), {}


def _lookup_spec_blocks(
    canonical: str,
    cleaned: str,
    raw_stripped: str,
    maps: tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]],
    primary_target: str,
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    spec_datasets, spec_lower, target_datasets, target_lower = maps
    ds_spec: Any = None
    for mapping, keys in (
        (spec_datasets, (canonical, cleaned, raw_stripped)),
        (spec_lower, (canonical.lower(), cleaned)),
        (target_datasets, (canonical, cleaned, raw_stripped)),
        (target_lower, (canonical.lower(), cleaned)),
    ):
        for k in keys:
            if ds_spec := mapping.get(k):
                break
        if ds_spec:
            break
    if not isinstance(ds_spec, Mapping):
        ds_spec = {}
    base_block = ds_spec.get(primary_target, ds_spec.get("monkeypatched_hipporag", ds_spec))
    if not isinstance(base_block, Mapping):
        base_block = {}
    paper_block = ds_spec.get("hipporag2_llama3.3_70b_nvembed_v2", ds_spec.get("paper_70b", {}))
    if not isinstance(paper_block, Mapping):
        paper_block = {}
    elif isinstance(paper_block.get("hipporag2_llama3.3_70b_nvembed_v2"), Mapping):
        paper_block = paper_block["hipporag2_llama3.3_70b_nvembed_v2"]
    return base_block, paper_block


def _extract_query_and_doc_counts(rep: Mapping[str, Any], gate_spec: Mapping[str, Any]) -> tuple[int, int, int]:
    raw_q = rep.get("num_queries") or rep.get("queries_count")
    if raw_q is None:
        q_field = rep.get("queries")
        if isinstance(q_field, Sequence) and not isinstance(q_field, (str, bytes)):
            raw_q = len(q_field)
        elif isinstance(q_field, (int, float)):
            raw_q = int(q_field)
        elif isinstance(rep.get("records"), Sequence) and not isinstance(rep.get("records"), (str, bytes)):
            raw_q = len(rep["records"])
    queries_count = int(raw_q if raw_q is not None else gate_spec.get("queries_per_dataset", 0))
    n_queries = max(1, int(raw_q or gate_spec.get("queries_per_dataset", 25) or 25))
    graph_block = rep.get("graph", {})
    raw_docs = rep.get("docs", rep.get("num_docs", 0))
    docs_fallback = (
        len(raw_docs)
        if isinstance(raw_docs, Sequence) and not isinstance(raw_docs, (str, bytes))
        else int(raw_docs or 0)
    )
    passage_nodes = (
        int(graph_block.get("num_passage_nodes", docs_fallback) or docs_fallback)
        if isinstance(graph_block, Mapping)
        else docs_fallback
    )
    return queries_count, n_queries, passage_nodes


def _collect_dataset_failures(
    rep: Mapping[str, Any],
    delta_vs_hippo: Mapping[str, float | None],
    yaw_metrics: Mapping[str, float | None],
    base_em_opt: float | None,
    base_f1_opt: float | None,
    effective_mode: str,
    tolerance: float,
) -> list[str]:
    failures: list[str] = []
    integrity = rep.get("integrity", {})
    if isinstance(integrity, Mapping) and not integrity.get("passed", True):
        failures.append(f"Integrity gate failed: {integrity.get('errors', [])}")
    if (d_r5 := delta_vs_hippo["Recall@5"]) is not None and d_r5 < tolerance - 1e-9:
        failures.append(f"Recall@5 delta vs historical HippoRAG ({d_r5:+.4f}) < {tolerance:+.2f}")
    if effective_mode == "eval":
        for key, base_val, label in (("F1", base_f1_opt, "QA F1"), ("ExactMatch", base_em_opt, "ExactMatch")):
            if base_val is not None:
                if yaw_metrics[key] is None:
                    failures.append(f"Missing QA {label.removeprefix('QA ')} metric in eval mode")
                elif (delta_v := delta_vs_hippo[key]) is not None and delta_v < tolerance - 1e-9:
                    failures.append(f"{label} delta vs historical HippoRAG ({delta_v:+.4f}) < {tolerance:+.2f}")
    return failures


def _evaluate_single_dataset(
    canonical: str,
    cleaned: str,
    raw_stripped: str,
    rep: Mapping[str, Any],
    gate_spec: Mapping[str, Any],
    maps: tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]],
    *,
    effective_mode: str,
    tolerance: float,
    primary_target: str,
) -> tuple[dict[str, Any], int, float | None, float | None]:
    ret_block, qa_block, dpr_ret, rec_mem = _extract_report_blocks(rep)
    ret_keys = ("Recall@1", "Recall@2", "Recall@5")
    paper_keys = ("Recall@2", "Recall@5", "ExactMatch", "F1")
    yaw_metrics: dict[str, float | None] = {
        **{k: _round_opt(ret_block.get(k)) for k in ret_keys},
        "ExactMatch": _round_opt(qa_block.get("ExactMatch")),
        "F1": _round_opt(qa_block.get("F1")),
    }
    dpr_metrics = {k: round(float(dpr_ret.get(k, 0.0) or 0.0), 4) for k in ret_keys}
    base_block, paper_block = _lookup_spec_blocks(canonical, cleaned, raw_stripped, maps, primary_target)
    base_em_opt, base_f1_opt = _round_opt(base_block.get("ExactMatch")), _round_opt(base_block.get("F1"))
    hippo_metrics: dict[str, float] = {
        **{k: round(float(base_block.get(k, 0.0) or 0.0), 4) for k in ret_keys},
        "ExactMatch": base_em_opt if base_em_opt is not None else 0.0,
        "F1": base_f1_opt if base_f1_opt is not None else 0.0,
    }
    paper_metrics: dict[str, float | None] = {k: _round_opt(paper_block.get(k)) for k in paper_keys}
    delta_vs_hippo: dict[str, float | None] = {
        **{k: _round_diff(yaw_metrics[k], hippo_metrics[k]) for k in ret_keys},
        "ExactMatch": _round_diff(yaw_metrics["ExactMatch"], base_em_opt),
        "F1": _round_diff(yaw_metrics["F1"], base_f1_opt),
    }
    delta_vs_paper: dict[str, float | None] = {k: _round_diff(yaw_metrics[k], paper_metrics[k]) for k in paper_keys}
    delta_vs_dpr: dict[str, float | None] = {k: _round_diff(yaw_metrics[k], dpr_metrics[k]) for k in ret_keys}
    failures = _collect_dataset_failures(
        rep, delta_vs_hippo, yaw_metrics, base_em_opt, base_f1_opt, effective_mode, tolerance
    )
    queries_count, n_queries, passage_nodes = _extract_query_and_doc_counts(rep, gate_spec)
    ds_confidence = {
        k: _compute_metric_confidence(float(yaw_metrics[k] or 0.0), hippo_metrics[k], n_queries)
        for k in ("Recall@5", "ExactMatch", "F1")
    }
    ds_eval = {
        "dataset": canonical,
        "queries": queries_count,
        "docs": passage_nodes,
        "yaw_hipporag": yaw_metrics,
        "monkeypatched_hipporag": hippo_metrics,
        "paper_70b": paper_metrics,
        "yaw_dpr": dpr_metrics,
        "recognition_memory": dict(rec_mem),
        "delta_yaw_vs_hipporag": delta_vs_hippo,
        "delta_yaw_vs_paper": delta_vs_paper,
        "delta_yaw_vs_dpr": delta_vs_dpr,
        "confidence": ds_confidence,
        "gate_passed": len(failures) == 0,
        "gate_status": "PASS" if len(failures) == 0 else "FAIL",
        "failure_reasons": failures,
    }
    return ds_eval, n_queries, base_em_opt, base_f1_opt


def _collect_macro_failures(
    completed: Sequence[Mapping[str, Any]],
    macro_means: Mapping[str, Any],
    gate_spec: Mapping[str, Any],
    spec_datasets: Mapping[str, Any],
    target_datasets: Mapping[str, Any],
    effective_mode: str,
    primary_target: str,
) -> list[str]:
    if not completed:
        return ["No datasets completed"]
    summary_failures = [f"{d['dataset']}: {'; '.join(d['failure_reasons'])}" for d in completed if not d["gate_passed"]]
    if (
        gate_spec.get("require_mean_recall5_parity", True)
        and (mr5 := float(macro_means["delta_yaw_vs_hipporag"]["Recall@5"])) < -1e-9
    ):
        summary_failures.append(f"Macro-average Recall@5 delta vs historical HippoRAG ({mr5:+.4f}) < 0.0000")
    if effective_mode != "eval":
        return summary_failures

    all_specs = (*spec_datasets.values(), *target_datasets.values())
    for metric_key, gate_key, label in (
        ("F1", "require_mean_f1_parity", "QA F1"),
        ("ExactMatch", "require_mean_em_parity", "ExactMatch"),
    ):
        has_spec = any(
            isinstance(ds, Mapping)
            and isinstance(b := ds.get(primary_target, ds.get("monkeypatched_hipporag", ds)), Mapping)
            and b.get(metric_key) is not None
            for ds in all_specs
        )
        if (
            gate_spec.get(gate_key, has_spec)
            and (md := float(macro_means["delta_yaw_vs_hipporag"][metric_key])) < -1e-9
        ):
            summary_failures.append(f"Macro-average {label} delta vs historical HippoRAG ({md:+.4f}) < 0.0000")
    return summary_failures


def _mean_defined(vals: Sequence[float | None]) -> float:
    valid = [float(v) for v in vals if v is not None]
    return round(sum(valid) / len(valid), 4) if valid else 0.0


def _extract_gate_maps(
    gate_spec: Mapping[str, Any], primary_target: str
) -> tuple[
    Mapping[str, Any],
    Mapping[str, Any],
    tuple[Mapping[str, Any], dict[str, Any], Mapping[str, Any], dict[str, Any]],
]:
    raw_spec_ds = gate_spec.get("baselines", gate_spec.get("datasets", {}))
    spec_datasets = raw_spec_ds if isinstance(raw_spec_ds, Mapping) else {}
    targets_map = gate_spec.get("targets", {})
    t_entry = targets_map.get(primary_target, {}) if isinstance(targets_map, Mapping) else {}
    target_datasets = (
        t_entry["datasets"] if isinstance(t_entry, Mapping) and isinstance(t_entry.get("datasets"), Mapping) else {}
    )
    spec_lower = {str(k).strip().lower(): v for k, v in spec_datasets.items()}
    target_lower = {str(k).strip().lower(): v for k, v in target_datasets.items()}
    return spec_datasets, target_datasets, (spec_datasets, spec_lower, target_datasets, target_lower)


def _build_macro_means(
    completed: Sequence[Mapping[str, Any]],
    base_qa_vals: Mapping[str, Sequence[float | None]],
    total_queries: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    ret_keys = ("Recall@1", "Recall@2", "Recall@5")
    paper_keys = ("Recall@2", "Recall@5", "ExactMatch", "F1")
    all_keys = (*ret_keys, "ExactMatch", "F1")
    macro_means: dict[str, Any] = {
        blk: {k: _mean_defined([d[blk][k] for d in completed]) for k in keys}
        for blk, keys in (
            ("yaw_hipporag", all_keys),
            ("paper_70b", paper_keys),
            ("yaw_dpr", ret_keys),
            ("delta_yaw_vs_hipporag", all_keys),
            ("delta_yaw_vs_paper", paper_keys),
            ("delta_yaw_vs_dpr", ret_keys),
        )
    }
    macro_means["monkeypatched_hipporag"] = {
        **{k: _mean_defined([d["monkeypatched_hipporag"][k] for d in completed]) for k in ret_keys},
        **{k: _mean_defined(base_qa_vals[k]) for k in ("ExactMatch", "F1")},
    }
    pooled_confidence = (
        {
            k: _compute_metric_confidence(
                float(macro_means["yaw_hipporag"][k]), float(macro_means["monkeypatched_hipporag"][k]), total_queries
            )
            for k in ("Recall@5", "ExactMatch", "F1")
        }
        if completed
        else {}
    )
    macro_means["confidence"] = pooled_confidence
    return macro_means, pooled_confidence


def evaluate_benchmark_gate(
    dataset_reports: Mapping[str, Any],
    gate_spec: Mapping[str, Any],
    *,
    mode: Literal["eval", "retrieval"] = "eval",
    target: str | None = None,
) -> dict[str, Any]:
    """Evaluate per-dataset benchmark reports against a baselines.json specification."""
    effective_mode = str(mode or gate_spec.get("mode", "eval")).strip().lower()
    tolerance = float(gate_spec.get("per_dataset_tolerance", gate_spec.get("tolerance", 0.0)))
    primary_target = str(target or gate_spec.get("primary_target", "monkeypatched_hipporag"))
    spec_datasets, target_datasets, maps = _extract_gate_maps(gate_spec, primary_target)

    dataset_evaluations: dict[str, dict[str, Any]] = {}
    total_queries = 0
    base_qa_vals: dict[str, list[float | None]] = {"ExactMatch": [], "F1": []}
    for raw_name, rep in dataset_reports.items():
        if not isinstance(rep, Mapping):
            continue
        raw_stripped = str(raw_name).strip()
        cleaned = raw_stripped.lower()
        canonical = (
            cleaned
            if (cleaned in spec_datasets or cleaned in target_datasets or raw_stripped == cleaned)
            else raw_stripped
        )
        ds_eval, n_queries, b_em, b_f1 = _evaluate_single_dataset(
            canonical,
            cleaned,
            raw_stripped,
            rep,
            gate_spec,
            maps,
            effective_mode=effective_mode,
            tolerance=tolerance,
            primary_target=primary_target,
        )
        dataset_evaluations[canonical] = ds_eval
        total_queries += n_queries
        base_qa_vals["ExactMatch"].append(b_em)
        base_qa_vals["F1"].append(b_f1)

    completed = list(dataset_evaluations.values())
    macro_means, pooled_confidence = _build_macro_means(completed, base_qa_vals, total_queries)
    summary_failures = _collect_macro_failures(
        completed, macro_means, gate_spec, spec_datasets, target_datasets, effective_mode, primary_target
    )
    overall_passed = len(summary_failures) == 0
    return {
        "passed": overall_passed,
        "overall_gate_passed": overall_passed,
        "overall_gate_status": "PASS" if overall_passed else "FAIL",
        "mode": effective_mode,
        "per_dataset_tolerance": tolerance,
        "datasets_completed": len(completed),
        "datasets_passed": sum(1 for d in completed if d["gate_passed"]),
        "datasets": dataset_evaluations,
        "macro_means": macro_means,
        "confidence": pooled_confidence,
        "failures": summary_failures,
        "failure_reasons": summary_failures,
    }


def _validate_paired_scores(
    cand_scores: Sequence[float],
    ctrl_scores: Sequence[float],
    *,
    n_resamples: int,
    confidence: float,
) -> tuple[NDArray[np.float64], int]:
    if len(cand_scores) != len(ctrl_scores):
        raise ValueError("cand_scores and ctrl_scores must have the same length.")
    n = len(cand_scores)
    if n == 0:
        raise ValueError("cand_scores and ctrl_scores must not be empty.")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 1:
        raise ValueError("n_resamples must be a positive integer.")
    if isinstance(confidence, bool) or not (0.0 < float(confidence) < 1.0):
        raise ValueError("confidence must be strictly between 0 and 1.")
    import numpy as np

    cand = np.asarray(cand_scores, dtype=np.float64)
    ctrl = np.asarray(ctrl_scores, dtype=np.float64)
    if not np.all(np.isfinite(cand)) or not np.all(np.isfinite(ctrl)):
        raise ValueError("cand_scores and ctrl_scores must contain only finite numbers.")
    return cand - ctrl, n


def _paired_bootstrap_core(
    cand_scores: Sequence[float],
    ctrl_scores: Sequence[float],
    *,
    n_resamples: int,
    seed: int,
    confidence: float,
    two_sided: bool,
) -> tuple[float, float, float, float]:
    import numpy as np

    diffs, n = _validate_paired_scores(cand_scores, ctrl_scores, n_resamples=n_resamples, confidence=confidence)
    delta_mean = float(np.mean(diffs))
    if np.all(diffs == 0.0):
        return 0.0, 0.0, 0.0, 1.0

    rng = np.random.default_rng(seed)
    chunk = max(1, min(n_resamples, 4_000_000 // max(1, n)))
    boot_means = np.empty(n_resamples, dtype=np.float64)
    exceed = 0
    abs_obs = abs(delta_mean)
    for start in range(0, n_resamples, chunk):
        size = min(chunk, n_resamples - start)
        idx = rng.integers(0, n, size=(size, n))
        boot_means[start : start + size] = diffs[idx].mean(axis=1)
        signs = (rng.integers(0, 2, size=(size, n), dtype=np.int8) * 2) - 1
        perm_means = (diffs * signs).mean(axis=1)
        if two_sided:
            exceed += int(np.sum(np.abs(perm_means) >= abs_obs - 1e-12))
        else:
            exceed += int(np.sum(perm_means >= delta_mean - 1e-12))

    alpha = 1.0 - float(confidence)
    ci_low = float(np.quantile(boot_means, alpha / 2.0))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    p_value = float((exceed + 1) / (n_resamples + 1))
    return delta_mean, ci_low, ci_high, p_value


def paired_bootstrap_ci(
    cand_scores: Sequence[float],
    ctrl_scores: Sequence[float],
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Compute paired delta mean, percentile bootstrap CI, and two-sided sign-flip p-value."""
    delta_mean, ci_low, ci_high, p_value = _paired_bootstrap_core(
        cand_scores,
        ctrl_scores,
        n_resamples=n_resamples,
        seed=seed,
        confidence=confidence,
        two_sided=True,
    )
    return {
        "delta_mean": delta_mean,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_value,
    }


def paired_bootstrap_test(
    baseline_scores: Sequence[float],
    candidate_scores: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Compute deterministic paired mean delta, 95% bootstrap CI, and one-sided H1(cand > base) p-value."""
    mean_delta, ci_low, ci_high, p_value = _paired_bootstrap_core(
        candidate_scores,
        baseline_scores,
        n_resamples=n_resamples,
        seed=seed,
        confidence=0.95,
        two_sided=False,
    )
    return {
        "mean_delta": mean_delta,
        "delta_mean": mean_delta,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_value,
    }


def holm_bonferroni(
    p_values: Sequence[float],
    *,
    m: int | None = None,
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """Step-down Holm-Bonferroni adjustment supporting explicit family size `m`."""
    if isinstance(alpha, bool) or not (0.0 < float(alpha) < 1.0):
        raise ValueError("alpha must be strictly between 0 and 1.")
    eff_m = len(p_values) if m is None else m
    if isinstance(eff_m, bool) or not isinstance(eff_m, int) or eff_m < 0:
        raise ValueError("m must be a non-negative integer.")
    if p_values and eff_m < len(p_values):
        raise ValueError("m must be >= len(p_values).")

    cleaned: list[tuple[float, int]] = []
    for idx, raw_p in enumerate(p_values):
        p_val = float(raw_p)
        if not math.isfinite(p_val) or not (0.0 <= p_val <= 1.0):
            raise ValueError(f"p_values[{idx}] must be finite in [0, 1], got {raw_p!r}.")
        cleaned.append((p_val, idx))

    results: list[dict[str, Any]] = [{} for _ in cleaned]
    prev = 0.0
    for rank, (raw_p, orig_idx) in enumerate(sorted(cleaned)):
        p_holm = min(1.0, max(prev, raw_p * (eff_m - rank)))
        prev = p_holm
        results[orig_idx] = {"index": orig_idx, "p_raw": raw_p, "p_holm": p_holm, "rejected": p_holm < alpha}
    return results


def evaluate_pareto_promotion_gate(
    cand_em: Sequence[float],
    cand_f1: Sequence[float],
    ctrl_em: Sequence[float],
    ctrl_f1: Sequence[float],
    *,
    cand_tokens: float,
    ctrl_tokens: float,
    m: int = 2,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate Holm-corrected paired EM/F1 quality and Pareto token-cost promotion gate."""
    c_tok, b_tok = float(cand_tokens), float(ctrl_tokens)
    if not math.isfinite(c_tok) or c_tok < 0.0 or not math.isfinite(b_tok) or b_tok <= 0.0:
        raise ValueError("cand_tokens must be >= 0 and ctrl_tokens must be > 0 (both finite).")

    em_stats = paired_bootstrap_ci(cand_em, ctrl_em, n_resamples=n_resamples, seed=seed)
    f1_stats = paired_bootstrap_ci(cand_f1, ctrl_f1, n_resamples=n_resamples, seed=seed)
    em_holm, f1_holm = holm_bonferroni([em_stats["p_value"], f1_stats["p_value"]], m=m, alpha=0.05)

    em_wins = em_holm["p_holm"] < 0.05 and em_stats["ci_low"] > 0.0 and f1_stats["ci_low"] >= -0.02
    f1_wins = f1_holm["p_holm"] < 0.05 and f1_stats["ci_low"] > 0.0 and em_stats["ci_low"] >= -0.02
    quality_passed = em_wins or f1_wins

    gain = max(
        (s["delta_mean"] for won, s in ((em_wins, em_stats), (f1_wins, f1_stats)) if won),
        default=max(em_stats["delta_mean"], f1_stats["delta_mean"]),
    )
    token_ratio = c_tok / b_tok
    token_passed = token_ratio <= 1.00 or (gain >= 0.05 and token_ratio <= 1.25)

    return {
        "passed": quality_passed and token_passed,
        "quality_passed": quality_passed,
        "token_passed": token_passed,
        "winning_metrics": [name for name, won in (("ExactMatch", em_wins), ("F1", f1_wins)) if won],
        "m": m,
        "ExactMatch": {**em_stats, "p_holm": em_holm["p_holm"], "rejected": em_holm["rejected"], "won": em_wins},
        "F1": {**f1_stats, "p_holm": f1_holm["p_holm"], "rejected": f1_holm["rejected"], "won": f1_wins},
        "cand_tokens": c_tok,
        "ctrl_tokens": b_tok,
        "token_ratio": token_ratio,
        "gain": gain,
    }


def _build_query_pool_hit_masks(
    pool_ids: Sequence[str],
    golds: Sequence[str],
    doc_lookup: Mapping[str, str],
) -> tuple[list[int], int]:
    unique_gold = list(dict.fromkeys(golds))
    dedup_pool = list(dict.fromkeys(pool_ids))
    if not unique_gold or not dedup_pool:
        return [], len(unique_gold)
    from yaw.datasets import doc_matches_gold

    masks: list[int] = []
    for did in dedup_pool:
        if did not in doc_lookup:
            raise KeyError(f"Document ID {did!r} missing from doc_lookup.")
        text = doc_lookup[did]
        mask = 0
        for g_idx, gold in enumerate(unique_gold):
            if doc_matches_gold(text, gold):
                mask |= 1 << g_idx
        masks.append(mask)
    return masks, len(unique_gold)


def run_b5_random_controls(
    pool_doc_ids_per_query: Sequence[Sequence[str]],
    gold_docs: Sequence[Sequence[str]],
    doc_lookup: Mapping[str, str],
    *,
    top_k: int = 5,
    n_draws: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Run uniform random-without-replacement (`B5-S`) Recall@k controls over each query's pool."""
    if len(pool_doc_ids_per_query) != len(gold_docs):
        raise ValueError("pool_doc_ids_per_query and gold_docs must have the same length.")
    if not pool_doc_ids_per_query:
        raise ValueError("pool_doc_ids_per_query must not be empty.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")
    if isinstance(n_draws, bool) or not isinstance(n_draws, int) or n_draws < 1:
        raise ValueError("n_draws must be a positive integer.")

    query_masks = [
        _build_query_pool_hit_masks(pool, golds, doc_lookup)
        for pool, golds in zip(pool_doc_ids_per_query, gold_docs, strict=True)
    ]
    rng = random.Random(seed)
    n_queries = len(query_masks)
    per_draw_recall: list[float] = []
    for _ in range(n_draws):
        total = 0.0
        for masks, n_gold in query_masks:
            if not masks or n_gold == 0:
                continue
            picked = rng.sample(masks, min(top_k, len(masks)))
            union_mask = 0
            for m_val in picked:
                union_mask |= m_val
            total += union_mask.bit_count() / n_gold
        per_draw_recall.append(total / n_queries)

    import numpy as np

    arr = np.asarray(per_draw_recall, dtype=np.float64)
    span_low, span_high = float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))
    return {
        "top_k": top_k,
        "n_draws": n_draws,
        "per_draw_recall": per_draw_recall,
        "mean_recall": float(np.mean(arr)),
        "span_95": [span_low, span_high],
        "ci_low": span_low,
        "ci_high": span_high,
    }


def _check_index_counts(graph_info: Mapping[str, Any], expected_doc_count: int | None, has_records: bool) -> list[str]:
    errors: list[str] = []
    if (
        expected_doc_count is not None
        and (num_idx := graph_info.get("num_indexed_docs", graph_info.get("num_passage_nodes"))) != expected_doc_count
    ):
        errors.append(f"Index passage count mismatch: {num_idx} != {expected_doc_count}")
    if (rw := graph_info.get("num_wiki_docs")) is not None and (
        isinstance(rw, bool) or not isinstance(rw, int) or rw < 0
    ):
        errors.append(f"Invalid num_wiki_docs count: {rw!r}")
    rc = graph_info.get("num_passage_nodes", 0)
    num_chunks = int(rc) if isinstance(rc, (int, float)) and not isinstance(rc, bool) else 0
    if (bool(expected_doc_count) or has_records) and num_chunks <= 0:
        errors.append("No chunks indexed in SQLite index")
    return errors


def check_benchmark_integrity(
    records: Sequence[Mapping[str, Any]],
    graph_info: Mapping[str, Any],
    expected_doc_count: int | None = None,
    extraction_errors: Sequence[str] = (),
    qa_errors: Sequence[str] = (),
    include_qa: bool = True,
) -> list[str]:
    """Fail-fast integrity checks on indexed chunk counts, retrieval outputs, and QA answers."""
    errors: list[str] = [f"extraction_llm: {err}" for err in extraction_errors]
    if include_qa:
        errors.extend(f"qa_llm: {err}" for err in qa_errors)
    errors.extend(_check_index_counts(graph_info, expected_doc_count, bool(records)))
    if include_qa:
        errors.extend(
            f"Question {idx + 1}: empty QA answer"
            for idx, r in enumerate(records)
            if not str(r.get("answer", "")).strip()
        )
    if len(records) > 1 and not any(r.get("retrieved_chunk_ids") or r.get("graph_seeds") for r in records):
        errors.append("All queries returned empty retrieval results (retrieved_chunk_ids/graph_seeds)")
    return errors
