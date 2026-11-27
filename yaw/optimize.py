"""Offline 4-stage DSPy GEPA optimization over the canonical YawRuntime engine."""

from __future__ import annotations

import asyncio
import functools
import json
import os
import re
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import yaw.core as yc
import yaw.datasets as yds

if TYPE_CHECKING:
    import dspy
    from dspy.teleprompt.gepa.gepa_utils import DSPyTrace, ScoreWithFeedback

    import yaw.runtime as yrt


@functools.cache
def _swf_cls() -> type[ScoreWithFeedback]:
    from dspy.teleprompt.gepa.gepa_utils import ScoreWithFeedback

    return ScoreWithFeedback


def _score_feedback(score: float, feedback: str) -> ScoreWithFeedback:
    return _swf_cls()(score=float(score), feedback=feedback)


_VALID_STAGES: frozenset[str] = frozenset({"all", "scout", "qa"})
_WORDS_RE = re.compile(r"[a-z0-9]+")
_REFUSAL_MARKERS: tuple[str, ...] = (
    "insufficient references in corpus",
    "info not found",
    "information not found",
    "not fully answerable",
    "not answerable",
    "cannot be answered",
)


def _extract_gold_strings(gold: dspy.Example) -> tuple[list[str] | None, list[str]]:
    raw_ans = x if (x := getattr(gold, "gold_answers", None)) is not None else getattr(gold, "answer", None)
    ans: list[str]
    if isinstance(raw_ans, str):
        ans = [s] if (s := raw_ans.strip()) else []
    elif isinstance(raw_ans, Sequence):
        ans = [s for a in raw_ans if a is not None and (s := str(a).strip())]
    else:
        ans = []
    raw_docs = getattr(gold, "gold_docs", None)
    docs = (
        [s for d in raw_docs if d is not None and (s := str(d).strip())]
        if isinstance(raw_docs, Sequence) and not isinstance(raw_docs, (str, bytes))
        else None
    )
    return docs, ans


def qa_gepa_metric(
    gold: dspy.Example,
    pred: dspy.Prediction,
    trace: DSPyTrace | None = None,
    pred_name: str | None = None,
    pred_trace: DSPyTrace | None = None,
) -> ScoreWithFeedback:
    """5-argument GEPA metric returning ScoreWithFeedback with diagnostic grounding critique."""
    import yaw.qa as yqa

    _ = (trace, pred_name, pred_trace)
    raw_ans = str(getattr(pred, "answer", "") or "").strip()
    gold_docs, gold_answers = _extract_gold_strings(gold)
    em, f1 = yds.compute_qa_em_f1(yc.strip_inline_citations(raw_ans), gold_answers)
    obs_blocks, tool_calls, seen_chunks = yqa.collect_tool_history(pred)
    abstained = yqa.ABSTAIN_REPLY.lower() in raw_ans.lower()
    cites = yc.extract_inline_chunk_ids(raw_ans)
    grounded = (sum(c in seen_chunks for c in cites) / len(cites)) if cites else 0.0
    cite_score = (1.0 if not cites else 0.5) if abstained else grounded
    ev_recall: float | None = None
    if gold_docs is not None and bool(gold_docs):
        k_ev = max(len(obs_blocks), 1)
        ev_recall = yds.score_retrieval_recalls([gold_docs], [obs_blocks], k_list=(k_ev,))[0][f"Recall@{k_ev}"]
        score = 0.55 * f1 + 0.15 * em + 0.15 * cite_score + 0.15 * ev_recall
    else:
        score = 0.65 * f1 + 0.20 * em + 0.15 * cite_score
    notes = [f"F1={f1:.3f}, EM={em:.1f}, citation_grounding={cite_score:.2f}, tool_calls={tool_calls}."]
    if f1 < 0.8 and gold_answers:
        notes.append(f"Expected concise answer matching {gold_answers[0]!r}, got {raw_ans!r}.")
    if not abstained and cite_score < 1.0:
        notes.append("Cite passages observed in tool outputs using their inline chunk IDs.")
    if ev_recall is not None and ev_recall < 1.0:
        notes.append(
            f"Evidence coverage={ev_recall:.2f}; issue follow-up `search_passages` or `expand_neighbors` calls."
        )
    return _score_feedback(score, " ".join(notes))


def _int_seq(raw: object) -> list[int] | None:
    return [int(c) for c in raw] if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) else None


def _build_scout_eval_inputs(
    gold: dspy.Example, gold_docs: Sequence[str] | None
) -> tuple[list[yc.HydratedPassage], list[int], dict[int, str] | None]:
    import yaw.qa as yqa

    p_text = str(getattr(gold, "passages", "") or "")
    matches = list(yqa.PASSAGE_HEAD_RE.finditer(p_text))
    blocks: list[tuple[int, str]] = []
    for idx, m in enumerate(matches):
        body = (
            p_text[m.end() : (matches[idx + 1].start() if idx + 1 < len(matches) else len(p_text))]
            .split("\nnext:", 1)[0]
            .split("\nlinks:", 1)[0]
            .split("\nscout:", 1)[0]
            .strip()
        )
        blocks.append((int(m.group(1)), body))
    bmap, gd = dict(blocks), gold_docs or ()
    f_ids = [c for c, _ in blocks] if (rf := _int_seq(getattr(gold, "fresh_ids", None))) is None else rf
    rg = _int_seq(getattr(gold, "gold_chunk_ids", None))
    gold_cids = [c for c, t in blocks if any(yds.doc_matches_gold(t, g) for g in gd)] if rg is None else rg
    raw_st = getattr(gold, "source_titles", None)
    st = {int(k): str(v) for k, v in raw_st.items()} if isinstance(raw_st, Mapping) else {}
    fps = [
        yc.HydratedPassage(
            yc.ChunkPointer(c, f"c_{c}.md", "", 1, 1, title=st.get(c, "")), bmap.get(c) or f"chunk {c}", 1.0
        )
        for c in f_ids
    ]
    return fps, gold_cids, (st or None)


def _scout_graph_edge_and_targets(
    gold_docs: Sequence[str] | None,
    source_titles: Mapping[int, str] | None,
    gold_chunk_ids: Sequence[int],
    cited_body: str,
    related_part: str,
) -> tuple[float, list[str]]:
    import numpy as np

    from yaw.retrieval.graph import build_title_index, extract_title_keys, match_title_keys

    raw_lines: list[str] = []
    for gd in gold_docs or ():
        for ln in gd.splitlines():
            if ln.strip():
                raw_lines.append(ln)
                break
    if source_titles is not None and bool(source_titles):
        raw_lines.extend(source_titles.get(cid, "") for cid in gold_chunk_ids)
    seen: dict[str, str] = {}
    for raw in raw_lines:
        if raw and (norm := yc.normalize_ast_heading(raw)) and extract_title_keys(norm):
            seen.setdefault(norm.casefold(), norm)
    targets = list(seen.values())
    has_rel = bool(related_part and related_part != "none")
    if not targets:
        return ((1.0 if has_rel else 0.0) if bool(source_titles) else 1.0), targets
    paths = [f"g_{i}.md" for i in range(len(targets))]
    tbl = build_title_index(np.arange(len(targets), dtype=np.uint32), paths, dict(zip(paths, targets, strict=True)))
    matched = set(match_title_keys(f"{cited_body}\n{related_part if has_rel else ''}".casefold(), tbl))
    return sum(1 for t in targets if not matched.isdisjoint(extract_title_keys(t))) / len(targets), targets


def _vocab_tokens(text: str) -> set[str]:
    return {t for t in _WORDS_RE.findall(text.casefold()) if len(t) >= 2}


def _compute_vocab_bridge(
    query: str, clean_pref: str, alt_labels: Sequence[str], gold_docs: Sequence[str] | None, gold_answers: Sequence[str]
) -> float:
    q_toks = _vocab_tokens(query)
    g_toks = _vocab_tokens(" ".join(gold_docs or gold_answers))
    lbl_toks = _vocab_tokens(f"{clean_pref} {' '.join(alt_labels)}")
    targets = (g_toks - q_toks) or g_toks
    if not targets:
        return 1.0 if alt_labels else 0.0
    overlap = min(1.0, len(lbl_toks & targets) / min(3, len(targets)))
    return overlap if alt_labels else 0.5 * overlap


def scout_gepa_metric(
    gold: dspy.Example,
    pred: dspy.Prediction,
    trace: DSPyTrace | None = None,
    pred_name: str | None = None,
    pred_trace: DSPyTrace | None = None,
) -> ScoreWithFeedback:
    """5-argument GEPA metric scoring grounded SKOS wiki card synthesis strictly in `[0.0, 1.0]`."""
    import yaw.wiki as ywiki

    _ = (trace, pred_name, pred_trace)
    clean_body = raw_body.strip() if isinstance(raw_body := getattr(pred, "body", ""), str) else ""
    if getattr(gold, "should_abstain", False):
        return _score_feedback(
            1.0 if clean_body.casefold() == "abstain" else 0.0,
            "Correctly abstained on insufficient grounded evidence."
            if clean_body.casefold() == "abstain"
            else "Evidence insufficient; output 'ABSTAIN' in body.",
        )

    gold_docs, gold_answers = _extract_gold_strings(gold)
    fresh_passages, gold_cids, source_titles = _build_scout_eval_inputs(gold, gold_docs)
    max_bytes = int(getattr(gold, "chunk_size", 1000) or 1000)
    evaluated, reason = ywiki.evaluate_scout_prediction(
        pred, fresh_passages, source_titles=source_titles, auto_attach_related=False, max_body_bytes=max_bytes
    )
    if evaluated is None:
        abstain_msg = "Do not abstain when fresh passages are present; synthesize a concise SKOS card."
        return _score_feedback(0.0, abstain_msg if reason == "abstain" else reason)

    clean_slug, clean_pref, rendered_body, _kind, _cited_ids = evaluated
    cited_body, _, tail = rendered_body.partition("\n\n**Aliases (`skos:altLabel`):**")
    related_part = tail.partition("\n**Related (`skos:related`):**")[2].strip()
    inline_ids = yc.extract_inline_chunk_ids(clean_body)
    alt_labels = [
        lbl for lbl in ywiki.parse_csv_items(getattr(pred, "alt_labels", "")) if lbl.casefold() != clean_pref.casefold()
    ]
    graph_hit, target_titles = _scout_graph_edge_and_targets(
        gold_docs, source_titles, gold_cids, cited_body, related_part
    )
    vocab_bridge = _compute_vocab_bridge(
        str(getattr(gold, "query", "") or ""), clean_pref, alt_labels, gold_docs, gold_answers
    )
    cset, gset = set(inline_ids), set(gold_cids)
    src_rec = 0.0 if not inline_ids else (1.0 if not gold_cids else (2.0 * len(cset & gset)) / (len(cset) + len(gset)))
    existing = {s.casefold() for s in ywiki.parse_csv_items(getattr(gold, "existing_slugs", ""))}
    slug_ok = 1.0 if clean_slug.casefold() not in existing else 0.0
    ratio = len(f"# {clean_pref}\n\n{rendered_body}\n".encode()) / max(1, max_bytes)
    conc = 0.5 * slug_ok + 0.5 * (1.0 if ratio <= 0.6 else max(0.0, (1.0 - ratio) / 0.4))

    score = min(1.0, max(0.0, 0.35 * graph_hit + 0.25 * vocab_bridge + 0.25 * src_rec + 0.15 * conc))
    notes = [
        f"graph_edge_hit={graph_hit:.2f}, vocab_bridge={vocab_bridge:.2f}, "
        f"source_recall={src_rec:.2f}, conciseness={conc:.2f}."
    ]
    if graph_hit < 1.0 and target_titles:
        notes.append(f"Include exact target H1 title(s) in related_titles: {', '.join(target_titles)}.")
    if not alt_labels or vocab_bridge < 0.8:
        notes.append("Provide distinct skos:altLabel synonyms bridging query terms to corpus vocabulary.")
    if not inline_ids or src_rec < 1.0:
        notes.append("Cite supporting source passages explicitly with inline [chunk_id=<int>] markers.")
    if slug_ok == 0.0:
        notes.append(f"Choose a slug distinct from existing_slugs ({clean_slug!r} collides).")
    return _score_feedback(score, " ".join(notes))


@functools.cache
def _propose_instruction_cls() -> type[Any]:
    import dspy

    class ProposeInstruction(dspy.Signature):
        """Inspect reflective traces via tools and refine the predictor instruction to fix failure modes."""

        component_name: str = dspy.InputField(desc="Name of the DSPy predictor component being updated.")
        current_instruction: str = dspy.InputField(desc="Current system instruction for the target predictor.")
        num_examples: int = dspy.InputField(desc="Number of reflective trace examples available via tools.")
        length_guidance: str = dspy.InputField(desc="Maximum length or conciseness guidance for the instruction.")
        improved_instruction: str = dspy.OutputField(desc="Improved concise instruction addressing failure modes.")

    return ProposeInstruction


def _format_reflective_overview(cleaned_rows: Sequence[Mapping[str, Any]]) -> str:
    overview: list[dict[str, Any]] = []
    for idx, row in enumerate(cleaned_rows):
        entry: dict[str, Any] = {"index": idx, "fields": list(row.keys())}
        if isinstance(inputs := row.get("Inputs"), Mapping):
            entry["input_keys"] = list(inputs.keys())
            if (qkey := "question" if "question" in inputs else ("query" if "query" in inputs else None)) is not None:
                entry[qkey] = inputs[qkey]
        if isinstance(outputs := row.get("Generated Outputs"), Mapping):
            entry["output_keys"] = list(outputs.keys())
        if (score_val := row.get("score", row.get("Score"))) is not None or "score" in row or "Score" in row:
            entry["score"] = score_val
        if (fb_key := "Feedback" if "Feedback" in row else ("feedback" if "feedback" in row else None)) is not None:
            entry["feedback"] = row[fb_key]
        overview.append(entry)
    return json.dumps(overview, ensure_ascii=False, default=str)


def _inspect_reflective_example(cleaned_rows: Sequence[Mapping[str, Any]], index: int, field: str = "") -> str:
    if isinstance(index, bool) or not isinstance(index, int):
        raise TypeError("index must be an integer.")
    if not isinstance(field, str):
        raise TypeError("field must be a string.")
    if index < 0 or index >= len(cleaned_rows):
        raise IndexError(f"Example index {index} out of range for {len(cleaned_rows)} examples.")
    row = cleaned_rows[index]
    if not field:
        return json.dumps(row, ensure_ascii=False, default=str)
    if field not in row:
        raise KeyError(f"Unknown field {field!r}.")
    val = row[field]
    return val if isinstance(val, str) else json.dumps(val, ensure_ascii=False, default=str)


def _propose_single_component(
    reflection_lm: dspy.LM,
    comp: str,
    current: str,
    rows: Sequence[Mapping[str, Any]],
    max_chars: int | None,
    max_iters: int,
    guide: str,
) -> str:
    cleaned = [
        {**r, "Inputs": {k: v for k, v in r["Inputs"].items() if k != "tools"}}
        if isinstance(r.get("Inputs"), Mapping)
        else dict(r)
        for r in rows
    ]

    def list_examples() -> str:
        """List available reflective example indices, keys, scores, and question/feedback overview."""
        return _format_reflective_overview(cleaned)

    def inspect_example(index: int, field: str = "") -> str:
        """Return the full uncropped JSON for one reflective example or a single top-level field."""
        return _inspect_reflective_example(cleaned, index, field)

    import dspy

    proposer = dspy.ReAct(_propose_instruction_cls(), tools=[list_examples, inspect_example], max_iters=max_iters)
    proposer.react.update_config(tool_choice="required")
    with dspy.context(lm=reflection_lm):
        res = proposer(
            component_name=comp, current_instruction=current, num_examples=len(cleaned), length_guidance=guide
        )
    if (reason := getattr(res, "termination_reason", None)) is not None and reason not in ("submit", "forced_submit"):
        raise ValueError(f"Instruction proposer did not submit (termination_reason={reason!r}).")
    if not (improved := str(getattr(res, "improved_instruction", "") or "").strip()):
        raise ValueError("Instruction proposer returned an empty instruction.")
    if max_chars is not None and len(improved) > max_chars:
        raise ValueError(f"Proposed instruction length {len(improved)} exceeds max_chars={max_chars}.")
    return improved


def make_react_instruction_proposer(
    reflection_lm: dspy.LM, *, max_chars: int | None = None, max_iters: int = 6
) -> Callable[..., dict[str, str]]:
    """Build a bare dspy.ReAct GEPA instruction proposer with tools for inspecting reflective traces."""
    if max_chars is not None and (isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1):
        raise ValueError("max_chars must be None or a positive integer.")
    if isinstance(max_iters, bool) or not isinstance(max_iters, int) or max_iters < 1:
        raise ValueError("max_iters must be a positive integer.")
    guide = (
        f"Must be at most {max_chars} characters."
        if max_chars is not None
        else "No hard character limit; be concise and clear."
    )

    def propose(
        candidate: dict[str, str],
        reflective_dataset: Mapping[str, Sequence[Mapping[str, Any]]],
        components_to_update: Sequence[str],
    ) -> dict[str, str]:
        return {
            c: _propose_single_component(reflection_lm, c, candidate[c], rows, max_chars, max_iters, guide)
            for c in components_to_update
            if c in candidate and (rows := reflective_dataset.get(c)) is not None and bool(rows)
        }

    return propose


@dataclass(frozen=True, slots=True)
class _DatasetSpecRef:
    canonical: str
    bundle: yds.DatasetBundle
    mode: str | None = None
    first: int | None = None
    second: int | None = None


@dataclass(frozen=True, slots=True)
class _GepaOpts:
    s_lm: dspy.LM
    r_lm: dspy.LM
    proposer: Callable[..., dict[str, str]]
    threads: int
    auto: str | None
    max_metric_calls: int | None
    default_auto: str


def _guard_slice_spec(canonical: str, mode: str | None, first: int | None, second: int | None) -> None:
    if canonical == "enterprise_rag_bench_bench" or (canonical in yds.HELD_OUT_DATASETS and mode != "disjoint"):
        raise yc.YawRuntimeError(
            "INVALID_INPUT", f"Optimization cannot run on held-out evaluation dataset(s): {canonical}."
        )
    if mode == "disjoint":
        train_c, val_c = (0 if first is None else first), (0 if second is None else second)
        if train_c < 1 or train_c + val_c < 2:
            raise yc.YawRuntimeError(
                "INVALID_INPUT", f"Disjoint slice for {canonical!r} requires train_count >= 1 and total >= 2."
            )
        return
    offset, max_q = (0 if first is None else first), (1 if second is None else second)
    if canonical == "enterprise_rag_bench_dev" and (offset != 0 or offset + max_q > 162):
        raise yc.YawRuntimeError(
            "INVALID_INPUT",
            "enterprise_rag_bench_dev has 162 queries; require query_offset=0 and "
            "query_offset + max_queries <= 162 (or use @disjoint).",
        )
    if offset < 10 and (canonical in yds.TIER2_CORPORA or canonical in yds.DEFAULT_PARITY_DATASETS):
        raise yc.YawRuntimeError(
            "INVALID_INPUT",
            "query_offset < 10 overlaps held-out evaluation; pass --query-offset 10, "
            "set [optimization].query_offset >= 10 in yaw.toml, or use @disjoint:<train>:<val>.",
        )


def _resolve_dataset_refs(
    ws: Path, names: Sequence[str], *, query_offset: int, max_queries: int
) -> list[_DatasetSpecRef]:
    if not names:
        raise yc.YawRuntimeError("INVALID_INPUT", "At least one dataset must be specified for optimization.")
    try:
        parsed = [yds.parse_dataset_slice_spec(raw) for raw in names]
    except ValueError as exc:
        raise yc.YawRuntimeError("INVALID_INPUT", str(exc)) from exc
    promote = (
        len(parsed) == len(yds.DEFAULT_GEPA_DATASETS)
        and all(m is None for _, m, _, _ in parsed)
        and tuple(t.strip().lower() for t, _, _, _ in parsed) == yds.DEFAULT_GEPA_DATASETS
    )
    out: list[_DatasetSpecRef] = []
    for target, mode, first, second in parsed:
        path = Path(target)
        try:
            if path.is_dir() or path.is_file():
                bundle: yds.DatasetBundle | None = yds.resolve_dataset_bundle(path)
                canonical = bundle.dataset
            else:
                bundle, canonical = None, yds.resolve_dataset_name(target)
        except (ValueError, FileNotFoundError) as exc:
            raise yc.YawRuntimeError("INVALID_INPUT", str(exc)) from exc
        eff_mode, eff_first, eff_second = (
            ("disjoint", *((135, 27) if canonical == "enterprise_rag_bench_dev" else (5, 1)))
            if promote
            else ((mode, first, second) if mode in ("disjoint", "slice") else (None, query_offset, max_queries))
        )
        _guard_slice_spec(canonical, eff_mode, eff_first, eff_second)
        if bundle is None:
            ds_dir = ws / "outputs" / "datasets" / canonical
            if not (ds_dir / "manifest.json").is_file():
                msg = (
                    f"Prepared dataset bundle not found for {canonical!r}; "
                    f"run python -m scripts.download_datasets --dataset {canonical}."
                )
                raise yc.YawRuntimeError("INVALID_INPUT", msg)
            bundle = yds.load_dataset_bundle(ds_dir)
        out.append(_DatasetSpecRef(canonical, bundle, eff_mode, eff_first, eff_second))
    return out


def _load_slice(ref: _DatasetSpecRef) -> tuple[list[str], list[str], list[list[str]] | None, list[list[str]], int]:
    if ref.mode == "disjoint":
        assert ref.first is not None and ref.second is not None
        try:
            tr_i, va_i = yds.select_disjoint_dev_indices(ref.bundle, train_count=ref.first, val_count=ref.second)
            sl = yds.build_bundle_benchmark_slice(ref.bundle, selected_indices=[*tr_i, *va_i])
        except ValueError as exc:
            raise yc.YawRuntimeError("INVALID_INPUT", str(exc)) from exc
        doc_ids, questions, gold_docs, gold_answers, split_at = *sl[:4], len(tr_i)
    else:
        eff_offset, eff_max = (0 if ref.first is None else ref.first), (1 if ref.second is None else ref.second)
        sl = yds.build_bundle_benchmark_slice(ref.bundle, max_queries=eff_max, query_offset=eff_offset)
        doc_ids, questions, gold_docs, gold_answers = sl[:4]
        tp = yds.dataset_spec(ref.canonical).get("train_partition_size")
        split_at = (
            int(tp)
            if (eff_offset == 0 and tp is not None and len(questions) > int(tp) > 0)
            else max(1, min(len(questions) - 1, round(len(questions) * 0.7)))
        )
    if len(questions) < 2:
        raise yc.YawRuntimeError("INVALID_INPUT", f"Dataset {ref.canonical!r} yielded < 2 questions.")
    return doc_ids, questions, gold_docs, gold_answers, split_at


def _build_train_val_splits(
    loaded: Sequence[tuple[list[str], list[str], list[list[str]] | None, list[list[str]], int]],
) -> tuple[list[dspy.Example], list[dspy.Example]]:
    import dspy

    trainset: list[dspy.Example] = []
    valset: list[dspy.Example] = []
    for _, questions, gold_docs, gold_answers, split_at in loaded:
        exs = [
            dspy.Example(
                question=q,
                answer=(ga[0] if ga else ""),
                gold_answers=ga,
                gold_docs=(gold_docs[i] if gold_docs is not None and i < len(gold_docs) else None),
            ).with_inputs("question")
            for i, q in enumerate(questions)
            for ga in (gold_answers[i] if i < len(gold_answers) else [],)
        ]
        trainset.extend(exs[:split_at])
        valset.extend(exs[split_at:])
    return trainset, valset


def _corpus_recall_5(payload: Mapping[str, Any], gold_docs: Sequence[str]) -> float:
    texts = [
        str(item.get("text", ""))
        for item in (payload.get("results") or ())[:5]
        if not item.get("stale") and not str(item.get("source", {}).get("rel_posix_path", "")).startswith("wiki:")
    ]
    return float(yds.score_retrieval_recalls([gold_docs], [texts], k_list=(5,))[0]["Recall@5"])


def _collect_split_scout_examples(
    rt: yrt.YawRuntime, examples: Sequence[dspy.Example], *, chunk_size: int
) -> tuple[list[dspy.Example], float | None]:
    import dspy

    import yaw.retrieval as yret
    import yaw.runtime as yrt
    import yaw.wiki as ywiki

    collected: list[dspy.Example] = []
    r5_scores: list[float] = []
    for ex in examples:
        payload = yrt.call_on_loop(rt, yrt.arecall_payload(rt, str(ex.question), top_k=5, allow_scout=False))
        passages = [
            yc.HydratedPassage(
                yc.ChunkPointer(
                    int(it["chunk_id"]),
                    str(s["rel_posix_path"]),
                    "",
                    int(s["start_line"]),
                    int(s["end_line"]),
                    title=str(s.get("title", "")),
                ),
                str(it.get("text", "")),
                float(it["score"]),
                bool(it.get("stale")),
            )
            for it in payload.get("results") or ()
            for s in (it["source"],)
        ]
        next_cands = tuple([(int(n["chunk_id"]), float(n["score"])) for n in (payload.get("next") or ())])
        sr: yret.SearchResult | None = None
        if passages or "log_bf" in payload:
            ranked = tuple([(hp.pointer.chunk_id, hp.score) for hp in passages])
            lbf, cov = float(payload.get("log_bf", float("nan"))), float(payload.get("coverage", 0.0))
            max_sc = max([hp.score for hp in passages], default=0.0)
            sr = yret.SearchResult(ranked, lbf, max_sc, 0.0, 0.0, len(passages), cov, next_candidates=next_cands)
        gold_docs, gold_answers = getattr(ex, "gold_docs", None), getattr(ex, "gold_answers", ()) or ()
        if (r5 := _corpus_recall_5(payload, gold_docs) if gold_docs else None) is not None:
            r5_scores.append(r5)
        no_docs = gold_docs is not None and len(gold_docs) == 0
        ga_lows = [a.casefold() for a in gold_answers] if no_docs else ()
        should_abstain = no_docs and any(m in a for a in ga_lows for m in _REFUSAL_MARKERS)
        if not (should_abstain or ywiki.should_queue_scout(sr, passages) or (r5 is not None and r5 < 1.0)):
            continue
        fresh, slugs, src_titles = yrt.prepare_scout_context(rt, passages, next_cands)
        if not fresh:
            continue
        gd = gold_docs or ()
        gcids = [hp.pointer.chunk_id for hp in fresh if any(yds.doc_matches_gold(hp.text, g) for g in gd)] if gd else []
        ex_out = dspy.Example(
            query=str(ex.question),
            passages=yret.format_recall_text(yret.build_recall_payload(fresh)),
            existing_slugs=", ".join(slugs) if slugs else "none",
            source_titles=src_titles,
            fresh_ids=[hp.pointer.chunk_id for hp in fresh],
            gold_chunk_ids=gcids,
            gold_docs=gold_docs,
            gold_answers=list(gold_answers),
            should_abstain=should_abstain,
            chunk_size=chunk_size,
        ).with_inputs("query", "passages", "existing_slugs")
        collected.append(ex_out)
    return collected, (sum(r5_scores) / len(r5_scores) if r5_scores else None)


def _warm_trainset_wiki(rt: yrt.YawRuntime, trainset: Sequence[dspy.Example], scout_prog_path: Path) -> float | None:
    import yaw.runtime as yrt

    if scout_prog_path.is_file():
        yrt.reload_scout_predictor(rt, scout_prog_path)
    for ex in trainset:
        yrt.call_on_loop(rt, yrt.arecall_payload(rt, str(ex.question), top_k=5, allow_scout=True))
    yrt.call_on_loop(rt, yrt.wait_for_scout_idle(rt, timeout=120.0))
    scores = [
        _corpus_recall_5(
            yrt.call_on_loop(rt, yrt.arecall_payload(rt, str(ex.question), top_k=5, allow_scout=False)), gd
        )
        for ex in trainset
        if (gd := getattr(ex, "gold_docs", None))
    ]
    return (sum(scores) / len(scores)) if scores else None


def _run_gepa_compile(
    student: dspy.Module,
    trainset: list[dspy.Example],
    valset: list[dspy.Example] | None,
    metric: Callable[..., ScoreWithFeedback],
    opts: _GepaOpts,
    save_path: Path,
    log_dir: Path,
) -> tuple[float | None, int, list[float]]:
    import dspy

    log_dir.mkdir(parents=True, exist_ok=True)
    budget: dict[str, Any] = (
        {"max_metric_calls": opts.max_metric_calls}
        if opts.max_metric_calls is not None
        else {"auto": opts.auto if opts.auto is not None else opts.default_auto}
    )
    compiled = dspy.GEPA(
        metric=metric,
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
    return (float(max(vs)) if vs else None), len(vs), vs


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    yc.write_text_atomic(path, json.dumps(data, indent=2) + "\n")


def _execute_4_stage_pipeline(
    rt: yrt.YawRuntime,
    stage: Literal["all", "scout", "qa"],
    refs: Sequence[_DatasetSpecRef],
    trainset: list[dspy.Example],
    valset: list[dspy.Example],
    run_cfg: yc.YawConfig,
    opts: _GepaOpts,
    paths: tuple[Path, Path, Path, Path],
) -> dict[str, Any]:
    prog_path, scout_prog_path, telem_dir, eff_wiki_root = paths
    import yaw.qa as yqa
    import yaw.wiki as ywiki

    scout_train, scout_val, pass1_r5, pass2_r5 = [], [], None, None
    best_scout, scout_n, scout_scores = None, 0, []
    if stage in ("all", "scout"):
        scout_train, pass1_r5 = _collect_split_scout_examples(rt, trainset, chunk_size=run_cfg.chunk_size)
        scout_val, _ = _collect_split_scout_examples(rt, valset, chunk_size=run_cfg.chunk_size)
        if scout_train:
            best_scout, scout_n, scout_scores = _run_gepa_compile(
                ywiki.build_scout_predictor(),
                scout_train,
                scout_val or None,
                scout_gepa_metric,
                opts,
                scout_prog_path,
                telem_dir / "scout",
            )
    if stage == "all" and rt.scout_queue is not None:
        pass2_r5 = _warm_trainset_wiki(rt, trainset, scout_prog_path)
    best_qa, qa_n, qa_scores = 0.0, 0, []
    if stage in ("all", "qa"):
        student = yqa.build_qa_agent(yqa.make_qa_tools(rt, allow_scout=False), max_iters=run_cfg.react_max_iters)
        b_qa, qa_n, qa_scores = _run_gepa_compile(
            student, trainset, valset, qa_gepa_metric, opts, prog_path, telem_dir / "qa"
        )
        best_qa = 0.0 if b_qa is None else b_qa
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
        "agent_mode": "react",
        "max_iters": int(run_cfg.react_max_iters),
        "wiki_root": str(eff_wiki_root),
    }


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
    if stage not in _VALID_STAGES:
        raise yc.YawRuntimeError("INVALID_INPUT", f"stage must be one of {sorted(_VALID_STAGES)}, got {stage!r}.")
    if auto is not None and max_metric_calls is not None:
        raise yc.YawRuntimeError("INVALID_INPUT", "auto and max_metric_calls are mutually exclusive.")
    si = yc.require_strict_int
    eff_threads = 1 if threads is None else si(threads, "threads", min_value=1)
    eff_calls = None if max_metric_calls is None else si(max_metric_calls, "max_metric_calls", min_value=1)
    eff_max_q = cfg.optimize_max_queries if max_queries is None else si(max_queries, "max_queries", min_value=1)
    eff_offset = cfg.optimize_query_offset if query_offset is None else si(query_offset, "query_offset", min_value=0)
    from filelock import FileLock, Timeout

    import yaw.runtime as yrt
    import yaw.wiki as ywiki

    opt_cfg = cfg.for_optimization(db_override=db_override, wiki_root=wiki_root)
    lock_path = yc.require_path(opt_cfg.lock_path, "lock_path")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(lock_path), timeout=0)
    try:
        lock.acquire()
    except Timeout as exc:
        raise yc.YawRuntimeError("BUSY", f"Optimization lock is already held: {lock_path}") from exc
    try:
        opt_dir = (db_path := yc.require_path(opt_cfg.db_path, "db_path")).parent
        prog_path = yc.require_path(opt_cfg.compiled_program_path, "compiled_program_path")
        scout_prog_path = yc.require_path(opt_cfg.compiled_scout_path, "compiled_scout_path")
        status_path = yc.require_path(opt_cfg.status_path, "status_path")
        audit_path, telem_dir = opt_dir / "dspy_gepa_audit.json", opt_dir / "gepa_logs"
        ds_list = yc.parse_dataset_list(datasets) if datasets is not None else list(opt_cfg.optimize_datasets)
        refs = _resolve_dataset_refs(opt_cfg.workspace_root, ds_list, query_offset=eff_offset, max_queries=eff_max_q)
        loaded = [_load_slice(r) for r in refs]
        corpus_root, slice_patterns = yds.resolve_slice_corpus_scope(
            [(r.bundle, d_ids) for r, (d_ids, _, _, _, _) in zip(refs, loaded, strict=True)]
        )
        trainset, valset = _build_train_val_splits(loaded)
        if len(valset) > 35:
            yc.get_logger("yaw.optimize").info("Validation set has %d (> 35 GEPA Pareto threshold).", len(valset))
        eff_wiki_root = (Path(opt_cfg.wiki_root) if opt_cfg.wiki_root is not None else (opt_dir / "wiki")).resolve()
        opt_dir.mkdir(parents=True, exist_ok=True)
        _write_json(status_path, {"state": "running", "pid": os.getpid(), "started_at": time.time()})
        try:
            if fresh:
                wipe = (
                    prog_path,
                    scout_prog_path,
                    audit_path,
                    telem_dir,
                    *(Path(f"{db_path}{s}") for s in ("", "-wal", "-shm", "-journal")),
                    *([] if opt_cfg.wiki_root is not None else [eff_wiki_root]),
                    *([] if opt_cfg.state_dir is None else [yc.resolve_coco_state_root(opt_cfg.state_dir)]),
                )
                for p in wipe:
                    shutil.rmtree(p) if p.is_dir() else p.unlink(missing_ok=True)
            eff_wiki_root.mkdir(parents=True, exist_ok=True)
            telem_dir.mkdir(parents=True, exist_ok=True)
            s_lm = student_lm or ywiki.create_lm(opt_cfg, temperature=1.0)
            r_lm = reflection_lm or ywiki.create_lm(opt_cfg, temperature=1.0)
            proposer = instruction_proposer or make_react_instruction_proposer(r_lm, max_iters=opt_cfg.react_max_iters)
            gepa_opts = _GepaOpts(s_lm, r_lm, proposer, eff_threads, auto, eff_calls, opt_cfg.optimize_auto)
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
            err = yc.redact_secrets(f"{type(exc).__name__}: {exc}", opt_cfg.api_key)
            _write_json(status_path, {"state": "failed", "pid": None, "error": err})
            raise
    finally:
        lock.release()
