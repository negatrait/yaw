"""4-stage sequential dspy.GEPA optimization pipeline runner."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import yaw.core as yc
import yaw.datasets as yds
import yaw.optimize.datasets as opt_ds
import yaw.qa as yqa
import yaw.runtime as yrt
import yaw.wiki as ywiki
from yaw.optimize.qa_metrics import qa_gepa_metric
from yaw.optimize.scout_metrics import make_scout_gepa_metric

if TYPE_CHECKING:
    import dspy
    from dspy.teleprompt.gepa.gepa_utils import ScoreWithFeedback


_MAX_FAILURE_TRACES = 20
_PASS2_DELTA_R5_RE = re.compile(r"P1->P2 R@5=[-+]?\d+(?:\.\d+)?->[-+]?\d+(?:\.\d+)?\s*\(([-+]?\d+(?:\.\d+)?)\)")


@dataclass(frozen=True, slots=True)
class _GepaOpts:
    s_lm: dspy.LM
    r_lm: dspy.LM
    proposer: Callable[..., dict[str, str]] | None
    threads: int
    auto: str | None
    max_metric_calls: int | None
    default_auto: str


def warm_trainset_wiki(rt: yrt.YawRuntime, trainset: Sequence[dspy.Example], scout_prog_path: Path) -> float | None:
    """Reload compiled Scout if present, warm `trainset` queries via `recall_payload_sync`, and report Pass-2 R@5."""
    if scout_prog_path.is_file():
        yrt.reload_scout_predictor(rt, scout_prog_path)
    pass1_payloads: list[tuple[Sequence[str], dict[str, Any]]] = []
    any_queued = False
    for ex in trainset:
        payload = yrt.recall_payload_sync(rt, str(ex.question), top_k=20, allow_scout=True)
        if payload.get("card_queued"):
            any_queued = True
        if gd := getattr(ex, "gold_docs", None):
            pass1_payloads.append((gd, payload))
    yrt.call_on_loop(rt, yrt.wait_for_scout_idle(rt, timeout=None))
    if not any_queued:
        scores = [opt_ds.corpus_recall_5(payload, gd) for gd, payload in pass1_payloads]
        return (sum(scores) / len(scores)) if scores else None
    scores = [
        opt_ds.corpus_recall_5(yrt.recall_payload_sync(rt, str(ex.question), top_k=20, allow_scout=False), gd)
        for ex in trainset
        if (gd := getattr(ex, "gold_docs", None))
    ]
    return (sum(scores) / len(scores)) if scores else None


def _compact_gold_label(gold_doc: str) -> str:
    for line in gold_doc.splitlines():
        if stripped := line.strip():
            return stripped[:120]
    return gold_doc.strip()[:120]


_SCOUT_ABSTAIN_MARKERS: tuple[tuple[str, str], ...] = (
    ("Evicted", "evicted_top5"),
    ("Zero-lift bloat", "zero_lift_bloat"),
    ("Pass-2 QA regressed", "qa_regressed"),
    ("Cited zero gold chunks", "no_gold_citations"),
)


def _resolve_abstain_reason(
    stage_label: str,
    gold: dspy.Example,
    pred: Any,
    feedback: str,
    score: float,
    *,
    abstained: bool,
) -> str | None:
    term_reason = getattr(pred, "termination_reason", None)
    if term_reason not in (None, "submit", "forced_submit"):
        return f"termination:{term_reason}"
    if abstained:
        return "abstained"
    if stage_label == "scout":
        if bool(getattr(gold, "should_abstain", False)):
            return "missed_abstain"
        for marker, label in _SCOUT_ABSTAIN_MARKERS:
            if marker in feedback:
                return label
    else:
        gold_docs, gold_answers = opt_ds.extract_gold_strings(gold)
        if opt_ds.is_refusal_gold(gold_docs, gold_answers):
            return "missed_abstain"
        if "Cite passages observed" in feedback:
            return "ungrounded_citations"
    return feedback.split(".", 1)[0].strip()[:120] if score <= 0.0 and feedback else None


def _build_failure_trace(
    stage_label: str,
    gold: dspy.Example,
    pred: Any,
    res: ScoreWithFeedback,
) -> dict[str, Any] | None:
    score = float(res.score)
    if score >= 1.0 - 1e-9:
        return None
    query = str(getattr(gold, "query", None) or getattr(gold, "question", "") or "")
    feedback = str(getattr(res, "feedback", "") or "")
    m_p2 = _PASS2_DELTA_R5_RE.search(feedback)
    pass2_delta_r5 = float(m_p2.group(1)) if m_p2 is not None else None
    obs_blocks, _, _ = yqa.collect_tool_history(pred)
    if stage_label == "scout":
        raw_body = str(getattr(pred, "body", "") or "").strip()
        pref_label = str(getattr(pred, "pref_label", "") or "").strip()
        abstained = raw_body.casefold() == "abstain"
        kb_cost = (
            0.0 if (not raw_body or abstained) else round(len(f"# {pref_label}\n\n{raw_body}\n".encode()) / 1024.0, 4)
        )
        cited_ids = set(yc.extract_inline_chunk_ids(raw_body))
        gold_passages = opt_ds.extract_passage_blocks(str(getattr(gold, "passages", "") or ""))
        observed_texts = [*obs_blocks, *(t for cid, t in gold_passages if cid in cited_ids)]
    else:
        raw_ans = str(getattr(pred, "answer", "") or "").strip()
        abstained = yqa.is_abstain_reply(yc.strip_inline_citations(raw_ans))
        kb_cost = round(sum(len(b.encode()) for b in obs_blocks) / 1024.0, 4)
        observed_texts = obs_blocks
    abstain_reason = _resolve_abstain_reason(stage_label, gold, pred, feedback, score, abstained=abstained)
    gold_docs = getattr(gold, "gold_docs", None) or ()
    missing = [
        _compact_gold_label(g_str)
        for g_str in dict.fromkeys(str(g) for g in gold_docs if g)
        if not any(yds.doc_matches_gold(txt, g_str) for txt in observed_texts)
    ]
    return {
        "stage": stage_label,
        "query": query,
        "score": round(score, 4),
        "abstain_reason": abstain_reason,
        "pass2_delta_r5": pass2_delta_r5,
        "kb_cost": kb_cost,
        "missing_gold_docs": missing,
    }


def _run_gepa_compile(
    student: dspy.Module,
    trainset: list[dspy.Example],
    valset: list[dspy.Example] | None,
    metric: Callable[..., ScoreWithFeedback],
    opts: _GepaOpts,
    save_path: Path,
    log_dir: Path,
    *,
    stage_label: str = "qa",
) -> tuple[float | None, int, list[float], list[dict[str, Any]]]:
    import dspy

    log_dir.mkdir(parents=True, exist_ok=True)
    trace_lock = threading.Lock()
    failures_by_key: dict[tuple[str, str], dict[str, Any]] = {}

    def _tracked_metric(
        gold: dspy.Example,
        pred: dspy.Prediction,
        trace: Any = None,
        pred_name: str | None = None,
        pred_trace: Any = None,
        program_trace: Any = None,
    ) -> ScoreWithFeedback:
        _ = program_trace
        res = metric(gold, pred, trace, pred_name, pred_trace)
        if (entry := _build_failure_trace(stage_label, gold, pred, res)) is not None:
            with trace_lock:
                failures_by_key[(stage_label, entry["query"])] = entry
        return res

    budget: dict[str, Any] = (
        {"max_metric_calls": opts.max_metric_calls}
        if opts.max_metric_calls is not None
        else {"auto": opts.auto if opts.auto is not None else opts.default_auto}
    )
    compiled = dspy.GEPA(
        metric=_tracked_metric,
        reflection_lm=opts.r_lm,
        instruction_proposer=opts.proposer,
        num_threads=opts.threads,
        log_dir=str(log_dir),
        track_stats=True,
        seed=42,
        **budget,
    )
    with dspy.context(lm=opts.s_lm):
        compiled = compiled.compile(student, trainset=trainset, valset=valset)
    compiled.save(str(save_path))
    vs = [float(s) for s in getattr(getattr(compiled, "detailed_results", None), "val_aggregate_scores", ())]
    traces = sorted(failures_by_key.values(), key=lambda r: (r["score"], r["stage"], r["query"]))[:_MAX_FAILURE_TRACES]
    return (float(max(vs)) if vs else None), len(vs), vs, traces


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    yc.write_text_atomic(path, json.dumps(data, indent=2) + "\n")


def _create_reflection_lm(cfg: yc.YawConfig) -> Any:
    r_model = cfg.reflection_model.strip() or cfg.qa_model
    r_base_url = cfg.reflection_base_url.strip() or cfg.base_url
    return ywiki.create_lm(replace(cfg, qa_model=r_model, base_url=r_base_url), temperature=1.0)


def _select_scout_demo_pool(trainset: Sequence[dspy.Example], limit: int = 12) -> list[dspy.Example]:
    bridges = [ex for ex in trainset if not getattr(ex, "should_abstain", False)]
    abstains = [ex for ex in trainset if getattr(ex, "should_abstain", False)]
    pool: list[dspy.Example] = []
    idx_b = idx_a = 0
    while len(pool) < limit and (idx_b < len(bridges) or idx_a < len(abstains)):
        if idx_b < len(bridges):
            pool.append(bridges[idx_b])
            idx_b += 1
        if len(pool) < limit and idx_a < len(abstains):
            pool.append(abstains[idx_a])
            idx_a += 1
    return pool


def _bootstrap_scout_demos(
    student: dspy.ReAct,
    trainset: Sequence[dspy.Example],
    metric: Callable[..., ScoreWithFeedback],
    s_lm: Any,
    *,
    max_bootstrapped_demos: int = 4,
) -> dspy.ReAct:
    import dspy

    pool = _select_scout_demo_pool(trainset, limit=max_bootstrapped_demos * 3)
    if not pool:
        return student

    def _demo_metric(gold: dspy.Example, pred: dspy.Prediction, trace: Any = None) -> float:
        return float(metric(gold, pred, trace).score)

    teleprompter = dspy.BootstrapFewShot(
        metric=_demo_metric,
        metric_threshold=0.5,
        max_bootstrapped_demos=max_bootstrapped_demos,
        max_labeled_demos=0,
    )
    with dspy.context(lm=s_lm):
        compiled = teleprompter.compile(student, trainset=pool)
    assert isinstance(compiled, dspy.ReAct)
    return compiled


def _execute_4_stage_pipeline(
    rt: yrt.YawRuntime,
    stage: Literal["all", "scout", "qa"],
    refs: Sequence[opt_ds.DatasetSpecRef],
    trainset: list[dspy.Example],
    valset: list[dspy.Example],
    run_cfg: yc.YawConfig,
    opts: _GepaOpts,
    paths: tuple[Path, Path, Path, Path],
) -> dict[str, Any]:
    prog_path, scout_prog_path, telem_dir, eff_wiki_root = paths

    scout_train, scout_val, pass1_r5, pass2_r5 = [], [], None, None
    best_scout, scout_n, scout_scores, scout_traces = None, 0, [], []
    if stage in ("all", "scout"):
        tr_cands, pass1_r5 = opt_ds.scan_split_scout_candidates(rt, trainset)
        va_cands, _ = opt_ds.scan_split_scout_candidates(rt, valset)
        unique_golds: dict[str, None] = {}
        for ex, _, _, _, should_abstain in (*tr_cands, *va_cands):
            if not should_abstain:
                for g in getattr(ex, "gold_docs", None) or ():
                    unique_golds.setdefault(g, None)
        precomputed = opt_ds.precompute_corpus_gold_chunks(rt, list(unique_golds))
        scout_train = opt_ds.assemble_scout_examples(rt, tr_cands, precomputed, chunk_size=run_cfg.chunk_size)
        scout_val = opt_ds.assemble_scout_examples(rt, va_cands, precomputed, chunk_size=run_cfg.chunk_size)
        if scout_train:
            scout_tools = yqa.make_qa_tools(rt, allow_scout=False, include_title=True)
            scout_metric = make_scout_gepa_metric(
                rt,
                qa_lm=opts.s_lm,
                qa_artifact_path=yrt.resolve_program_path(run_cfg),
                qa_max_iters=run_cfg.react_max_iters,
            )
            try:
                bootstrapped_scout = _bootstrap_scout_demos(
                    ywiki.build_scout_predictor(tools=scout_tools, max_iters=ywiki.SCOUT_MAX_ITERS),
                    scout_train,
                    scout_metric,
                    opts.s_lm,
                )
                best_scout, scout_n, scout_scores, scout_traces = _run_gepa_compile(
                    bootstrapped_scout,
                    scout_train,
                    scout_val or None,
                    scout_metric,
                    opts,
                    scout_prog_path,
                    telem_dir / "scout",
                    stage_label="scout",
                )
            finally:
                if callable(close_fn := getattr(scout_metric, "close", None)):
                    close_fn()
    if stage == "all" and rt.scout_queue is not None:
        pass2_r5 = warm_trainset_wiki(rt, trainset, scout_prog_path)
    best_qa, qa_n, qa_scores, qa_traces = 0.0, 0, [], []
    if stage in ("all", "qa"):
        student = yqa.build_qa_agent(yqa.make_qa_tools(rt, allow_scout=False), max_iters=run_cfg.react_max_iters)
        b_qa, qa_n, qa_scores, qa_traces = _run_gepa_compile(
            student, trainset, valset, qa_gepa_metric, opts, prog_path, telem_dir / "qa", stage_label="qa"
        )
        best_qa = 0.0 if b_qa is None else b_qa
    failure_traces = sorted([*scout_traces, *qa_traces], key=lambda r: (r["score"], r["stage"], r["query"]))[
        :_MAX_FAILURE_TRACES
    ]
    return {
        "program_path": str(prog_path) if prog_path.is_file() and stage in ("all", "qa") else None,
        "scout_program_path": str(scout_prog_path) if scout_prog_path.is_file() else None,
        "stage": stage,
        "datasets": [r.canonical for r in refs],
        "train_size": len(trainset),
        "val_size": len(valset),
        "scout_train_size": len(scout_train),
        "scout_val_size": len(scout_val),
        "scout_num_candidates": scout_n,
        "best_scout_val_score": best_scout,
        "scout_val_aggregate_scores": scout_scores,
        "trainset_pass1_r5": pass1_r5,
        "trainset_pass2_r5": pass2_r5,
        "num_candidates": qa_n,
        "best_val_score": best_qa,
        "val_aggregate_scores": qa_scores,
        "failure_traces": failure_traces,
        "agent_mode": "react",
        "max_iters": int(run_cfg.react_max_iters),
        "wiki_root": str(eff_wiki_root),
    }


def _validate_optimize_args(
    cfg: yc.YawConfig,
    stage: str,
    auto: str | None,
    max_metric_calls: int | None,
    threads: int | None,
    max_queries: int | None,
    query_offset: int | None,
) -> tuple[int, int | None, int, int]:
    if stage not in opt_ds.VALID_STAGES:
        raise yc.YawRuntimeError("INVALID_INPUT", f"stage must be one of {sorted(opt_ds.VALID_STAGES)}, got {stage!r}.")
    if auto is not None and max_metric_calls is not None:
        raise yc.YawRuntimeError("INVALID_INPUT", "auto and max_metric_calls are mutually exclusive.")
    si = yc.require_strict_int
    eff_threads = 1 if threads is None else si(threads, "threads", min_value=1)
    eff_calls = None if max_metric_calls is None else si(max_metric_calls, "max_metric_calls", min_value=1)
    eff_max_q = cfg.optimize_max_queries if max_queries is None else si(max_queries, "max_queries", min_value=1)
    eff_offset = cfg.optimize_query_offset if query_offset is None else si(query_offset, "query_offset", min_value=0)
    return eff_threads, eff_calls, eff_max_q, eff_offset


def _paths_overlap(a: Path, b: Path) -> bool:
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def _wipe_fresh_optimization_state(
    cfg: yc.YawConfig,
    opt_cfg: yc.YawConfig,
    *,
    db_path: Path,
    prog_path: Path,
    scout_prog_path: Path,
    audit_path: Path,
    telem_dir: Path,
    eff_wiki_root: Path,
) -> None:
    live_roots = tuple(Path(p).resolve() for p in (cfg.wiki_root, cfg.raw_root) if p is not None)
    wiki_overlaps_live = any(_paths_overlap(eff_wiki_root, r) for r in live_roots)
    opt_state_root = None if opt_cfg.state_dir is None else yc.resolve_coco_state_root(opt_cfg.state_dir)
    live_state_root = None if cfg.state_dir is None else yc.resolve_coco_state_root(cfg.state_dir)
    state_overlaps_live = (
        opt_state_root is not None and live_state_root is not None and _paths_overlap(opt_state_root, live_state_root)
    )
    wipe = (
        prog_path,
        scout_prog_path,
        audit_path,
        telem_dir,
        *(Path(f"{db_path}{s}") for s in ("", "-wal", "-shm", "-journal")),
        *([] if opt_cfg.wiki_root is not None or wiki_overlaps_live else [eff_wiki_root]),
        *([] if opt_state_root is None or state_overlaps_live else [opt_state_root]),
    )
    for p in wipe:
        shutil.rmtree(p) if p.is_dir() else p.unlink(missing_ok=True)


def _prepare_optimization_workspace(
    opt_cfg: yc.YawConfig,
    *,
    datasets: str | None,
    eff_offset: int,
    eff_max_q: int,
) -> tuple[list[opt_ds.DatasetSpecRef], list[dspy.Example], list[dspy.Example], Path, tuple[str, ...], Path, Path]:
    opt_dir = yc.require_path(opt_cfg.db_path, "db_path").parent
    ds_list = yc.parse_dataset_list(datasets) if datasets is not None else list(opt_cfg.optimize_datasets)
    refs = opt_ds.resolve_dataset_refs(opt_cfg.workspace_root, ds_list, query_offset=eff_offset, max_queries=eff_max_q)
    loaded = [opt_ds.load_slice(r) for r in refs]
    corpus_root, slice_patterns = yds.resolve_slice_corpus_scope(
        [(r.bundle, d_ids) for r, (d_ids, _, _, _, _) in zip(refs, loaded, strict=True)]
    )
    trainset, valset = opt_ds.build_train_val_splits(loaded)
    if len(valset) > 35:
        yc.get_logger("yaw.optimize").info("Validation set has %d (> 35 GEPA Pareto threshold).", len(valset))
    eff_wiki_root = (
        Path(opt_cfg.wiki_root) if opt_cfg.wiki_root is not None else (opt_dir / "optimize_wiki")
    ).resolve()
    opt_dir.mkdir(parents=True, exist_ok=True)
    return refs, trainset, valset, corpus_root, slice_patterns, opt_dir, eff_wiki_root


def optimize_dspy(
    cfg: yc.YawConfig,
    *,
    datasets: str | None = None,
    auto: str | None = None,
    max_metric_calls: int | None = None,
    max_queries: int | None = None,
    query_offset: int | None = None,
    threads: int | None = None,
    fresh: bool = False,
    stage: Literal["all", "scout", "qa"] = "all",
    db_override: Path | str | None = None,
    wiki_root: Path | str | None = None,
    embed_fn: yc.EmbedFn | None = None,
    student_lm: Any = None,
    reflection_lm: Any = None,
    instruction_proposer: Callable[..., dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Run canonical-engine 4-stage GEPA optimization and persist scout/QA programs + audit artifacts."""
    eff_threads, eff_calls, eff_max_q, eff_offset = _validate_optimize_args(
        cfg, stage, auto, max_metric_calls, threads, max_queries, query_offset
    )
    from filelock import FileLock, Timeout

    opt_cfg = cfg.for_optimization(db_override=db_override, wiki_root=wiki_root)
    lock_path = yc.require_path(opt_cfg.lock_path, "lock_path")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(lock_path), timeout=0)
    try:
        lock.acquire()
    except Timeout as exc:
        raise yc.YawRuntimeError("BUSY", f"Optimization lock is already held: {lock_path}") from exc
    try:
        db_path = yc.require_path(opt_cfg.db_path, "db_path")
        prog_path = yc.require_path(opt_cfg.compiled_program_path, "compiled_program_path")
        scout_prog_path = yc.require_path(opt_cfg.compiled_scout_path, "compiled_scout_path")
        status_path = yc.require_path(opt_cfg.status_path, "status_path")
        refs, trainset, valset, corpus_root, slice_patterns, opt_dir, eff_wiki_root = _prepare_optimization_workspace(
            opt_cfg, datasets=datasets, eff_offset=eff_offset, eff_max_q=eff_max_q
        )
        audit_path, telem_dir = opt_dir / "dspy_gepa_audit.json", opt_dir / "gepa_logs"
        _write_json(status_path, {"state": "running", "pid": os.getpid(), "started_at": time.time()})
        try:
            if fresh:
                _wipe_fresh_optimization_state(
                    cfg,
                    opt_cfg,
                    db_path=db_path,
                    prog_path=prog_path,
                    scout_prog_path=scout_prog_path,
                    audit_path=audit_path,
                    telem_dir=telem_dir,
                    eff_wiki_root=eff_wiki_root,
                )
            eff_wiki_root.mkdir(parents=True, exist_ok=True)
            telem_dir.mkdir(parents=True, exist_ok=True)
            s_lm = student_lm or ywiki.create_lm(opt_cfg, temperature=1.0)
            r_lm = reflection_lm or _create_reflection_lm(opt_cfg)
            gepa_opts = _GepaOpts(s_lm, r_lm, instruction_proposer, eff_threads, auto, eff_calls, opt_cfg.optimize_auto)
            run_cfg = replace(
                opt_cfg,
                corpus_root=corpus_root,
                included_patterns=slice_patterns,
                wiki_root=eff_wiki_root,
                status_path=opt_dir / "optimize_runtime_status.json",
            )
            paths = (prog_path, scout_prog_path, telem_dir, eff_wiki_root)

            async def _run_pipeline() -> dict[str, Any]:
                async with yrt.runtime_lifespan(
                    run_cfg,
                    live=True,
                    wait_for_ready=True,
                    ready_timeout=None,
                    embed_fn=embed_fn,
                    lm=s_lm,
                    file_lock=lock,
                ) as rt:
                    return await asyncio.to_thread(
                        _execute_4_stage_pipeline, rt, stage, refs, trainset, valset, run_cfg, gepa_opts, paths
                    )

            audit = asyncio.run(_run_pipeline())
            _write_json(audit_path, audit)
            _write_json(status_path, {"state": "completed", "completed_at": time.time(), **audit})
            return audit
        except KeyboardInterrupt:
            _write_json(status_path, {"state": "interrupted", "pid": None})
            raise
        except Exception as exc:
            err = yc.redact_secrets(f"{type(exc).__name__}: {exc}", opt_cfg.api_key, opt_cfg.auth_token)
            _write_json(status_path, {"state": "failed", "pid": None, "error": err})
            raise
    finally:
        lock.release()
