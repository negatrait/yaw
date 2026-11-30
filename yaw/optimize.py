"""Offline 4-stage DSPy GEPA optimization over the canonical YawRuntime engine."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import math
import os
import re
import shutil
import sqlite3
import tempfile
import threading
import time
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import yaw.core as yc
import yaw.datasets as yds
import yaw.qa as yqa
import yaw.retrieval as yret
import yaw.runtime as yrt
import yaw.wiki as ywiki

if TYPE_CHECKING:
    import dspy
    import numpy as np
    from dspy.teleprompt.gepa.gepa_utils import DSPyTrace, ScoreWithFeedback
    from numpy.typing import NDArray


def _score_feedback(score: float, feedback: str) -> ScoreWithFeedback:
    from dspy.teleprompt.gepa.gepa_utils import ScoreWithFeedback

    return ScoreWithFeedback(score=float(score), feedback=feedback)


_VALID_STAGES: frozenset[str] = frozenset({"all", "scout", "qa"})
_U61_TOK_RE = re.compile(r"[^\W_]+")
_REFUSAL_MARKERS: tuple[str, ...] = (
    "insufficient references in corpus",
    "info not found",
    "information not found",
    "not fully answerable",
    "not answerable",
    "cannot be answered",
)


def _is_refusal_gold(gold_docs: Sequence[str] | None, gold_answers: Sequence[str]) -> bool:
    if gold_docs is None or len(gold_docs) != 0:
        return False
    ga_lows = [a.casefold() for a in gold_answers]
    return any(m in a for a in ga_lows for m in _REFUSAL_MARKERS)


def _extract_passage_blocks(text: str) -> list[tuple[int, str]]:
    matches = list(yqa.PASSAGE_HEAD_RE.finditer(text))
    blocks: list[tuple[int, str]] = []
    for idx, m in enumerate(matches):
        body = (
            text[m.end() : (matches[idx + 1].start() if idx + 1 < len(matches) else len(text))]
            .split("\nnext:", 1)[0]
            .split("\nlinks:", 1)[0]
            .split("\nscout:", 1)[0]
            .strip()
        )
        blocks.append((int(m.group(1)), body))
    return blocks


def _split_observed_passages(obs_blocks: Sequence[str]) -> list[str]:
    passages: list[str] = []
    for blk in obs_blocks:
        if blocks := _extract_passage_blocks(blk):
            passages.extend(body for _, body in blocks if body)
        elif stripped := blk.strip():
            passages.append(stripped)
    return passages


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
    """5-argument GEPA metric enforcing hard abstention/grounding gates and parameter-free utility."""
    _ = (trace, pred_name, pred_trace)
    raw_ans = str(getattr(pred, "answer", "") or "").strip()
    gold_docs, gold_answers = _extract_gold_strings(gold)
    obs_blocks, tool_calls, seen_chunks = yqa.collect_tool_history(pred)
    cites = yc.extract_inline_chunk_ids(raw_ans)
    clean_ans = yc.strip_inline_citations(raw_ans)
    abstained = clean_ans.rstrip(".").strip().casefold() == yqa.ABSTAIN_REPLY.casefold()

    if _is_refusal_gold(gold_docs, gold_answers):
        if abstained and not cites:
            return _score_feedback(1.0, f"Correctly abstained with zero citations (tool_calls={tool_calls}).")
        if abstained:
            return _score_feedback(0.0, "Abstention must not include [chunk_id=<int>] citations.")
        return _score_feedback(0.0, f"Corpus lacks evidence; output exact '{yqa.ABSTAIN_REPLY}' with zero citations.")

    if abstained:
        return _score_feedback(
            0.0, "Do not abstain on an answerable question; retrieve evidence and cite [chunk_id=<int>]."
        )

    em, f1 = yds.compute_qa_em_f1(clean_ans, gold_answers)
    cite_score = (sum(c in seen_chunks for c in cites) / len(cites)) if cites else 0.0
    if not cites or cite_score < 1.0:
        return _score_feedback(
            0.0,
            f"F1={f1:.3f}, EM={em:.1f}, citation_grounding={cite_score:.2f}, tool_calls={tool_calls}. "
            "Cite passages observed in non-error tool outputs using exact [chunk_id=<int>] markers.",
        )

    obs_passages = _split_observed_passages(obs_blocks)
    ev_recall: float | None = None
    if gold_docs is not None and bool(gold_docs):
        unique_gold = list(dict.fromkeys(gold_docs))
        k_ev = max(len(obs_passages), 1)
        ev_recall = yds.score_retrieval_recalls([unique_gold], [obs_passages], k_list=(k_ev,))[0][f"Recall@{k_ev}"]
        turn_eff = min(1.0, len(unique_gold) / max(1, tool_calls))
        pass_eff = 1.0 / (1.0 + math.log(max(1.0, len(obs_passages) / max(1, len(unique_gold)))))
        score = min(1.0, max(0.0, (f1 * ev_recall * turn_eff * pass_eff) ** 0.25))
    else:
        turn_eff = 1.0 / (1.0 + math.log(max(1, tool_calls)))
        score = min(1.0, max(0.0, (f1 * turn_eff) ** 0.5))

    notes = [
        f"F1={f1:.3f}, EM={em:.1f}, citation_grounding={cite_score:.2f}, "
        f"passages={len(obs_passages)}, tool_calls={tool_calls}."
    ]
    if f1 < 0.8 and gold_answers:
        notes.append(f"Expected concise answer matching {gold_answers[0]!r}, got {raw_ans!r}.")
    if ev_recall is not None and ev_recall < 1.0:
        notes.append(
            f"Evidence coverage={ev_recall:.2f}; issue follow-up `search_passages` or `expand_neighbors` calls."
        )
    return _score_feedback(score, " ".join(notes))


def _int_seq(raw: object) -> list[int] | None:
    return [int(c) for c in raw] if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) else None


def _build_scout_eval_inputs(
    gold: dspy.Example, gold_docs: Sequence[str] | None, gold_answers: Sequence[str]
) -> tuple[list[yc.HydratedPassage], list[int], list[list[int]] | None, dict[int, str] | None]:
    blocks = _extract_passage_blocks(str(getattr(gold, "passages", "") or ""))
    bmap, gd = dict(blocks), gold_docs or ()
    f_ids = [c for c, _ in blocks] if (rf := _int_seq(getattr(gold, "fresh_ids", None))) is None else rf
    rfg = _int_seq(getattr(gold, "full_gold_chunk_ids", None))
    rg = _int_seq(getattr(gold, "gold_chunk_ids", None))
    if rfg is not None:
        gold_cids = rfg
    elif rg is not None:
        gold_cids = rg
    elif gd:
        gold_cids = [c for c, t in blocks if any(yds.doc_matches_gold(t, g) for g in gd)]
    else:
        ans_lows = [a.strip().casefold() for a in gold_answers if a.strip()]
        gold_cids = [c for c, t in blocks if any(a in t.casefold() for a in ans_lows)] if ans_lows else []
    raw_groups = getattr(gold, "gold_doc_chunk_groups", None)
    gold_doc_groups = (
        [g for grp in raw_groups if (g := _int_seq(grp)) is not None and bool(g)]
        if isinstance(raw_groups, Sequence) and not isinstance(raw_groups, (str, bytes))
        else None
    )
    st: dict[int, str] = {}
    for attr in ("source_titles", "gold_source_titles"):
        raw_st = getattr(gold, attr, None)
        if isinstance(raw_st, Mapping):
            st.update({int(k): str(v) for k, v in raw_st.items()})
    fps = [
        yc.HydratedPassage(
            yc.ChunkPointer(c, f"c_{c}.md", "", 1, 1, title=st.get(c, "")), bmap.get(c) or f"chunk {c}", 1.0
        )
        for c in f_ids
    ]
    return fps, gold_cids, (gold_doc_groups or None), (st or None)


def _merge_scout_observed_passages(
    pred: dspy.Prediction,
    fresh_passages: Sequence[yc.HydratedPassage],
    source_titles: Mapping[int, str] | None,
    index: yret.RetrievalIndex | None,
) -> tuple[list[yc.HydratedPassage], dict[int, str] | None]:
    from yaw.wiki.scout import extract_observed_chunk_ids

    merged = list(fresh_passages)
    seen = {hp.pointer.chunk_id for hp in merged}
    st: dict[int, str] = dict(source_titles) if source_titles is not None else {}
    for cid in extract_observed_chunk_ids(pred):
        if cid in seen:
            continue
        seen.add(cid)
        rel = f"c_{cid}.md"
        if index is not None:
            pos = index.pos_of(cid)
            if pos is None:
                continue
            rel = index.rel_path_at(pos)
            if cid not in st and (title := index.doc_titles.get(rel, "")):
                st[cid] = str(title)
        merged.append(
            yc.HydratedPassage(yc.ChunkPointer(cid, rel, "", 1, 1, title=st.get(cid, "")), f"chunk {cid}", 1.0)
        )
    return merged, (st or None)


def _scout_graph_edge_and_targets(
    index: yret.RetrievalIndex,
    gold_docs: Sequence[str] | None,
    source_titles: Mapping[int, str] | None,
    gold_chunk_ids: Sequence[int],
    cited_body: str,
    related_part: str,
) -> tuple[float, list[str]]:
    import numpy as np

    raw_lines: list[str] = []
    for gd in gold_docs or ():
        for ln in gd.splitlines():
            if ln.strip():
                raw_lines.append(ln)
                break
    if source_titles is not None and bool(source_titles):
        raw_lines.extend(source_titles.get(cid, "") for cid in gold_chunk_ids)
    prop_nouns = index.citation_graph.prop_nouns if index.citation_graph is not None else None
    seen: dict[str, str] = {}
    for raw in raw_lines:
        if raw and (norm := yc.normalize_ast_heading(raw)) and yret.extract_title_keys(norm, prop_nouns=prop_nouns):
            seen.setdefault(norm.casefold(), norm)
    targets = list(seen.values())
    if not targets:
        return 1.0, targets
    paths = [f"g_{i}.md" for i in range(len(targets))]
    tbl = yret.build_title_index(
        np.arange(len(targets), dtype=np.uint32),
        paths,
        dict(zip(paths, targets, strict=True)),
        prop_nouns=prop_nouns,
    )
    has_rel = bool(related_part and related_part != "none")
    matched = set(yret.match_title_keys(f"{cited_body}\n{related_part if has_rel else ''}".casefold(), tbl))
    return (
        sum(1 for t in targets if not matched.isdisjoint(yret.extract_title_keys(t, prop_nouns=prop_nouns)))
        / len(targets),
        targets,
    )


def _u61_tokens(text: str) -> set[str]:
    return {yret.u61_vocab_key(t) for t in _U61_TOK_RE.findall(yret.normalize_fts_unicode61(text))}


def _compute_shannon_vocab_bridge(
    conn: sqlite3.Connection,
    index: yret.RetrievalIndex,
    query: str,
    clean_pref: str,
    alt_labels: Sequence[str],
    gold_docs: Sequence[str] | None,
    gold_answers: Sequence[str],
    fresh_passages: Sequence[yc.HydratedPassage],
    gold_cids: Sequence[int],
) -> float:
    q_toks = _u61_tokens(query)
    if gold_docs is not None and bool(gold_docs):
        gold_text = " ".join(gold_docs)
    elif gold_cids:
        gset = set(gold_cids)
        gold_text = " ".join([*(hp.text for hp in fresh_passages if hp.pointer.chunk_id in gset), *gold_answers])
    else:
        gold_text = " ".join(gold_answers)
    g_toks = _u61_tokens(gold_text)
    targets = (g_toks - q_toks) or g_toks
    if not targets:
        return 1.0
    lbl_toks = _u61_tokens(f"{clean_pref} {' '.join(alt_labels)}")
    with yret.snapshot_tx(conn, require_fts=True):
        yret.fetch_vocab_docs(conn, sorted(targets), index.vocab_doc_cache)
    n_docs = max(1, index.size)
    with yret.CACHE_LOCK:
        target_bits = {
            t: math.log2(n_docs / df) for t in targets if 0 < (df := index.vocab_doc_cache.get(t, 0)) < n_docs
        }
    total_bits = sum(target_bits.values())
    if total_bits <= 0.0:
        k_slot = min(len(targets), max(len(lbl_toks), len(q_toks), 1))
        return min(1.0, len(lbl_toks & targets) / k_slot)
    k_slot = min(len(target_bits), max(len(lbl_toks), len(q_toks), 1))
    denom = sum(sorted(target_bits.values(), reverse=True)[:k_slot])
    achieved = sum(bits for t, bits in target_bits.items() if t in lbl_toks)
    return min(1.0, achieved / denom)


def _get_query_capture_ref(
    conn: sqlite3.Connection,
    index: yret.RetrievalIndex,
    embed_fn: yc.EmbedFn,
    query: str,
    task_mode: str,
    query_cache: dict[str, tuple[NDArray[np.float32], NDArray[np.float64]]] | None,
    cache_lock: threading.Lock | None,
) -> tuple[NDArray[np.float32], NDArray[np.float64]]:
    import numpy as np

    if query_cache is not None:
        if cache_lock is not None:
            with cache_lock:
                cached = query_cache.get(query)
        else:
            cached = query_cache.get(query)
        if cached is not None:
            return cached

    q_raw = np.asarray(embed_fn([yc.format_query_for_embedding(query, task_mode)]), dtype=np.float32).reshape(-1)
    q_hat = yret.prepare_query_vector(index, q_raw)
    corpus_mask = np.array([not p.startswith(yc.WIKI_REL_PREFIX) for p in index.distinct_paths], dtype=bool)[
        index.path_idx
    ]
    corpus_pos = np.flatnonzero(corpus_mask)
    if corpus_pos.size == 0:
        topk_nats = np.zeros(0, dtype=np.float64)
    else:
        all_cos = yret.compute_all_query_cosines(index, q_hat)
        m_cand = min(20, int(corpus_pos.size))
        cand_pos = corpus_pos[np.argsort(-all_cos[corpus_pos], kind="stable")[:m_cand]].tolist()
        vec_cache: dict[int, NDArray[np.float32]] = {}
        with yret.snapshot_tx(conn, require_fts=False):
            yret.fetch_point_vectors(conn, index, cand_pos, vec_cache)
        v_mat = np.vstack([vec_cache[p] for p in cand_pos]).astype(np.float64, copy=False)
        exact_cos = np.clip(v_mat @ q_hat.astype(np.float64), 0.0, 1.0)
        topk_cos = np.sort(exact_cos)[::-1][: min(5, exact_cos.size)]
        topk_nats = yret.eval_pos_beta_nats_lut(
            topk_cos, index.d_eff, index.sem_beta_lut, index.sem_beta_lut_diff, index.sem_beta_scale
        )
    ref = (q_hat, topk_nats)
    if query_cache is not None:
        if cache_lock is not None:
            with cache_lock:
                query_cache.setdefault(query, ref)
        else:
            query_cache.setdefault(query, ref)
    return ref


def _compute_query_capture(
    conn: sqlite3.Connection,
    index: yret.RetrievalIndex,
    embed_fn: yc.EmbedFn,
    query: str,
    clean_pref: str,
    rendered_card_md: str,
    *,
    task_mode: str,
    query_cache: dict[str, tuple[NDArray[np.float32], NDArray[np.float64]]] | None,
    cache_lock: threading.Lock | None,
) -> float:
    import numpy as np

    if index.size == 0:
        raise yc.YawRuntimeError("EMPTY_INDEX", "scout_gepa_metric requires a non-empty RetrievalIndex.")
    q_hat, topk_nats = _get_query_capture_ref(conn, index, embed_fn, query, task_mode, query_cache, cache_lock)
    c_raw = embed_fn([yc.format_doc_for_embedding(rendered_card_md, title=clean_pref, task_mode=task_mode)])
    c_unit = yret.normalize_embedding_batch(c_raw, expected_rows=1, expected_dim=index.dim, label="Scout card embedder")
    c_hat = yret.transform_vectors(c_unit, index.mean_vec)[0]
    card_cos = float(np.clip(np.dot(c_hat.astype(np.float64), q_hat.astype(np.float64)), -1.0, 1.0))
    if card_cos <= 0.0:
        return 0.0
    pos_topk = topk_nats[topk_nats > 1e-12]
    if pos_topk.size == 0:
        return 1.0
    card_nats = float(
        yret.eval_pos_beta_nats_lut(
            np.array([card_cos], dtype=np.float64),
            index.d_eff,
            index.sem_beta_lut,
            index.sem_beta_lut_diff,
            index.sem_beta_scale,
        )[0]
    )
    return float(np.mean(np.minimum(1.0, card_nats / pos_topk)))


def _compute_src_f1(
    inline_ids: Sequence[int],
    gold_cids: Sequence[int],
    gold_doc_groups: Sequence[Sequence[int]] | None = None,
) -> float:
    if not inline_ids:
        return 0.0
    cset = set(inline_ids)
    groups = [set(grp) for grp in (gold_doc_groups or ()) if grp]
    if groups:
        all_gold = {c for grp in groups for c in grp}
        prec = len(cset & all_gold) / len(cset)
        rec = sum(1 for grp in groups if cset & grp) / len(groups)
        return (2.0 * prec * rec) / (prec + rec) if (prec + rec) > 0.0 else 0.0
    if not gold_cids:
        return 1.0
    gset = set(gold_cids)
    return (2.0 * len(cset & gset)) / (len(cset) + len(gset))


def _scout_feedback_notes(
    *,
    query_capture: float,
    graph_hit: float,
    vocab_bridge: float,
    src_f1: float,
    card_bytes: int,
    max_bytes: int,
    cited_body: str,
    target_titles: Sequence[str],
    alt_labels: Sequence[str],
    inline_ids: Sequence[int],
    gold_cids: Sequence[int] = (),
    gold_doc_groups: Sequence[Sequence[int]] | None = None,
    slug_ok: float,
    clean_slug: str,
) -> str:
    notes = [
        f"query_capture={query_capture:.2f}, graph_edge_hit={graph_hit:.2f}, "
        f"vocab_bridge={vocab_bridge:.2f}, gold_f1={src_f1:.2f}, card_bytes={card_bytes}/{max_bytes}."
    ]
    if card_bytes > max_bytes:
        overhead = card_bytes - len(cited_body.encode())
        target_body = max(120, max_bytes - overhead)
        notes.append(
            f"Rendered card is {card_bytes} UTF-8 bytes (exceeds {max_bytes}; metadata uses {overhead} bytes); "
            f"tighten body to <= {target_body} bytes."
        )
    if query_capture < 0.8:
        notes.append("Align card title/body semantically with query intent so it ranks in corpus top-k.")
    if graph_hit < 1.0 and target_titles:
        notes.append(f"Include exact target H1 title(s) in related_titles: {', '.join(target_titles)}.")
    if not alt_labels or vocab_bridge < 0.8:
        notes.append("Provide distinct skos:altLabel synonyms bridging query terms to rare corpus vocabulary.")
    if not inline_ids:
        notes.append(
            "Cite supporting source passages explicitly with exact [chunk_id=<int>] markers "
            "(not bare [id] or <chunk_id=...>)."
        )
    elif src_f1 < 1.0:
        cset = set(inline_ids)
        groups = [set(grp) for grp in (gold_doc_groups or ()) if grp]
        if groups:
            all_gold = {c for grp in groups for c in grp}
            missed_docs = sum(1 for grp in groups if not (cset & grp))
            distractors = sorted(cset - all_gold)
        else:
            gset = set(gold_cids)
            missed_docs = 1 if (gset and not (cset & gset)) else 0
            distractors = sorted(cset - gset)
        if missed_docs:
            notes.append(
                f"Missed {missed_docs} gold document(s); dig with tools and cite their [chunk_id=<int>] markers."
            )
        elif not groups and (missing_cids := sorted(set(gold_cids) - cset)):
            notes.append(f"Cite missing gold [chunk_id=<int>] markers ({missing_cids}).")
        if distractors:
            notes.append(f"Remove distractor [chunk_id=<int>] citation(s) {distractors}.")
    if slug_ok == 0.0:
        notes.append(f"Choose a slug distinct from existing_slugs ({clean_slug!r} collides).")
    return " ".join(notes)


_PASS2_K_LIST = (1, 2, 5, 10, 20)


@dataclass(frozen=True, slots=True)
class Pass2DeltaReport:
    """Measured Pass-1 vs. Pass-2 retrieval (Recall@1/2/5/10/20) and QA (EM/F1) deltas on an overlay index."""

    p1_recalls: dict[str, float]
    p2_recalls: dict[str, float]
    delta_recalls: dict[str, float]
    p1_em: float | None
    p2_em: float | None
    p1_f1: float | None
    p2_f1: float | None
    evicted_top5: int
    zero_lift_bloat: bool


def _make_isolated_qa_tools(
    conn: sqlite3.Connection,
    index: yret.RetrievalIndex,
    corpus_root: Path,
    wiki_root: Path | None,
    raw_root: Path | None,
    embed_fn: yc.EmbedFn,
    task_mode: str,
) -> list[dspy.Tool]:
    import dspy

    fns = yrt.make_isolated_readonly_tools(conn, index, corpus_root, wiki_root, raw_root, embed_fn, task_mode)
    return [dspy.Tool(fn, arg_desc=desc) for fn, desc in zip(fns, yrt.RUNTIME_TOOL_ARG_DESCS, strict=True)]


def _eval_isolated_qa(
    conn: sqlite3.Connection,
    index: yret.RetrievalIndex,
    corpus_root: Path,
    wiki_root: Path | None,
    raw_root: Path | None,
    embed_fn: yc.EmbedFn,
    task_mode: str,
    query: str,
    gold_answers: Sequence[str],
    qa_lm: Any,
    qa_artifact_path: Path | None,
    qa_max_iters: int,
    qa_artifact_state: dict[str, Any] | None = None,
) -> tuple[float, float]:
    import dspy
    from dspy.utils.exceptions import AdapterParseError, ContextWindowExceededError

    tools = _make_isolated_qa_tools(conn, index, corpus_root, wiki_root, raw_root, embed_fn, task_mode)
    agent = yqa.build_qa_agent(
        tools, max_iters=qa_max_iters, artifact_path=None if qa_artifact_state is not None else qa_artifact_path
    )
    if qa_artifact_state is not None:
        agent.load_state(qa_artifact_state)
        agent.set_lm(None)
    try:
        with dspy.context(lm=qa_lm):
            pred = agent(question=query)
        raw_ans, _, _, _ = yqa.validate_qa_prediction(pred, index, require_citations=True)
    except (AdapterParseError, ContextWindowExceededError, ValueError):
        return 0.0, 0.0
    except yc.YawRuntimeError as exc:
        if exc.code == "MODEL_ERROR":
            return 0.0, 0.0
        raise
    return yds.compute_qa_em_f1(yc.strip_inline_citations(raw_ans), gold_answers)


def _copy_base_wiki_cards(base_wiki_root: Path | None, overlay_wiki: Path) -> None:
    if base_wiki_root is None or not base_wiki_root.is_dir():
        return
    for src in ywiki.iter_wiki_card_paths(base_wiki_root):
        rel = src.relative_to(base_wiki_root.resolve())
        dst = overlay_wiki / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _resolve_overlay_sources(
    base_conn: sqlite3.Connection,
    base_index: yret.RetrievalIndex,
    cited_ids: Sequence[int],
    corpus_root: Path,
    base_wiki_root: Path | None,
    raw_root: Path | None,
) -> tuple[ywiki.WikiCardSource, ...]:
    ranked = [(cid, 1.0) for cid in dict.fromkeys(int(c) for c in cited_ids) if base_index.pos_of(cid) is not None]
    if not ranked:
        return ()
    raw = yret.hydrate_chunk_ids(
        base_index, ranked, corpus_root, conn=base_conn, strict=False, wiki_root=base_wiki_root, raw_root=raw_root
    )
    sources: list[ywiki.WikiCardSource] = []
    for hp in ywiki.verify_wiki_passages_freshness(raw, corpus_root, base_wiki_root, raw_root=raw_root):
        p = hp.pointer
        if (
            not hp.stale_on_disk
            and not yc.is_wiki_rel_path(p.rel_posix_path)
            and not yc.is_raw_rel_path(p.rel_posix_path)
        ):
            sources.append(ywiki.WikiCardSource(p.rel_path, p.start_line, p.end_line, p.source_hash))
    return tuple(sources)


def _build_overlay_index(
    base_conn: sqlite3.Connection,
    base_index: yret.RetrievalIndex,
    overlay_wiki: Path,
    *,
    corpus_root: Path,
    base_wiki_root: Path | None,
    raw_root: Path | None,
    embed_fn: yc.EmbedFn,
    embedding_model: str | None,
    task_mode: str,
    slug: str,
    pref_label: str,
    rendered_body: str,
    kind: str,
    cited_ids: Sequence[int],
) -> tuple[sqlite3.Connection, yret.RetrievalIndex]:
    _copy_base_wiki_cards(base_wiki_root, overlay_wiki)
    sources = _resolve_overlay_sources(base_conn, base_index, cited_ids, corpus_root, base_wiki_root, raw_root)
    clean_slug = ywiki.validate_wiki_slug(slug)
    ywiki.write_wiki_card(overlay_wiki, clean_slug, pref_label, rendered_body, sources=sources, kind=kind)
    card_text = ywiki.read_wiki_card(overlay_wiki, clean_slug)
    lines = yc.split_lf_lines(card_text)
    rel_path = yc.make_wiki_rel_path(f"{clean_slug}.md")
    sl, el = 1, max(1, len(lines))
    cs, ce = 0, len(card_text)
    _, source_hash = yret.verify_source_fingerprint(
        corpus_root, rel_path, sl, el, "", wiki_root=overlay_wiki, raw_root=raw_root
    )
    cid = yc.compute_chunk_int_id(rel_path, sl, el, cs, ce, source_hash)
    emb_raw = embed_fn([yc.format_doc_for_embedding(card_text, title=pref_label, task_mode=task_mode)])
    emb_unit = yret.normalize_embedding_batch(
        emb_raw, expected_rows=1, expected_dim=base_index.dim, label="Overlay slip"
    )[0]
    emb_f16 = emb_unit.astype("<f2").tobytes()

    overlay_conn = sqlite3.connect(":memory:")
    try:
        base_conn.backup(overlay_conn)
        eff_model = embedding_model
        if eff_model is None and (
            r_row := overlay_conn.execute("SELECT embedding_model FROM rabitq_index WHERE id = 1").fetchone()
        ):
            eff_model = str(r_row[0])
        for (old_id,) in overlay_conn.execute("SELECT chunk_id FROM chunks WHERE rel_path = ?", (rel_path,)).fetchall():
            overlay_conn.execute("DELETE FROM chunk_fts WHERE rowid = ?", (old_id,))
        overlay_conn.execute("DELETE FROM chunks WHERE rel_path = ?", (rel_path,))
        overlay_conn.execute(
            "INSERT INTO chunks (chunk_id, embedding_f16, rel_path, source_hash, start_line, end_line, "
            "char_start, char_end, ast_island_start, ast_island_end, title) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (cid, emb_f16, rel_path, source_hash, sl, el, cs, ce, 1, 1, pref_label),
        )
        overlay_conn.execute(
            "INSERT OR REPLACE INTO chunk_fts(rowid, title, body) VALUES (?, ?, ?)",
            (cid, yret.normalize_fts_unicode61(pref_label), yret.normalize_fts_unicode61(card_text)),
        )
        overlay_conn.commit()
        artifacts = yret.compute_index_artifacts(overlay_conn, corpus_root, wiki_root=overlay_wiki, raw_root=raw_root)
        overlay_conn.execute(
            "INSERT OR REPLACE INTO rabitq_index (id, n_chunks, dim, embedding_model, task_mode, vec_sha256, "
            "source_sha256, n_words, codes_blob, ip_norm_blob, mean_blob, d_eff_shannon) "
            "VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                artifacts.n_chunks,
                artifacts.dim,
                eff_model or "default",
                task_mode,
                artifacts.vec_sha256,
                artifacts.source_sha256,
                artifacts.n_words,
                artifacts.codes_blob,
                artifacts.ip_norm_blob,
                artifacts.mean_blob,
                artifacts.d_eff_shannon,
            ),
        )
        overlay_conn.execute(
            "INSERT OR REPLACE INTO citation_graph "
            "(id, n_chunks, vec_sha256, source_sha256, doc_titles_blob, graph_blob) "
            "VALUES (1, ?, ?, ?, ?, ?)",
            (
                artifacts.n_chunks,
                artifacts.vec_sha256,
                artifacts.source_sha256,
                artifacts.doc_titles_blob,
                artifacts.graph_blob,
            ),
        )
        overlay_conn.commit()
        overlay_index = yret.build_retrieval_index(
            overlay_conn, expected_embedding_model=embedding_model, expected_task_mode=task_mode
        )
    except Exception:
        overlay_conn.close()
        raise
    return overlay_conn, overlay_index


def _eval_retrieval_top20(
    conn: sqlite3.Connection,
    index: yret.RetrievalIndex,
    q_vec: NDArray[np.float32],
    query: str,
    gold_docs: Sequence[str] | None,
    *,
    embed_fn: yc.EmbedFn,
    corpus_root: Path,
    wiki_root: Path | None,
    raw_root: Path | None,
    task_mode: str,
) -> tuple[dict[str, float], dict[str, int | None]]:
    res = yret.search_index(
        index,
        q_vec,
        query_text=query,
        conn=conn,
        top_k=20,
        embed_fn=embed_fn,
        corpus_root=corpus_root,
        wiki_root=wiki_root,
        raw_root=raw_root,
        embedding_task_mode=task_mode,
    )
    raw = yret.hydrate_ranked_passages(
        index, res.ranked, corpus_root, conn=conn, top_k=20, include_island=True, wiki_root=wiki_root, raw_root=raw_root
    )
    verified = ywiki.verify_wiki_passages_freshness(raw, corpus_root, wiki_root, raw_root=raw_root)
    primary_texts = [
        hp.text for hp in verified if not hp.stale_on_disk and not yc.is_wiki_rel_path(hp.pointer.rel_posix_path)
    ]
    if gold_docs is None or not gold_docs:
        return {f"Recall@{k}": 0.0 for k in _PASS2_K_LIST}, {}
    recalls = yds.score_retrieval_recalls([gold_docs], [primary_texts], k_list=_PASS2_K_LIST)[0]
    ranks = {
        g: next((i for i, txt in enumerate(primary_texts, 1) if yds.doc_matches_gold(txt, g)), None)
        for g in dict.fromkeys(gold_docs)
    }
    return recalls, ranks


def evaluate_scout_pass2_delta(
    base_conn: sqlite3.Connection,
    base_index: yret.RetrievalIndex,
    corpus_root: Path,
    embed_fn: yc.EmbedFn,
    *,
    query: str,
    gold_docs: Sequence[str] | None,
    gold_answers: Sequence[str],
    slug: str,
    pref_label: str,
    rendered_body: str,
    kind: str,
    cited_ids: Sequence[int],
    base_wiki_root: Path | None = None,
    raw_root: Path | None = None,
    embedding_model: str | None = None,
    task_mode: str = "distinct-titled",
    qa_lm: Any = None,
    qa_artifact_path: Path | None = None,
    qa_max_iters: int = 6,
    qa_artifact_state: dict[str, Any] | None = None,
    achievable_r5: float | None = None,
    pass1_cache: dict[str, tuple[dict[str, float], dict[str, int | None], float | None, float | None]] | None = None,
    cache_lock: threading.Lock | None = None,
) -> Pass2DeltaReport:
    """Insert a candidate wiki slip into an isolated overlay index and measure Pass-1 -> Pass-2 deltas."""
    q_raw = embed_fn([yc.format_query_for_embedding(query, task_mode)])
    q_vec = yret.normalize_embedding_batch(q_raw, expected_rows=1, expected_dim=base_index.dim, label="Pass-1 query")[0]

    cached: tuple[dict[str, float], dict[str, int | None], float | None, float | None] | None = None
    if pass1_cache is not None:
        with cache_lock if cache_lock is not None else contextlib.nullcontext():
            cached = pass1_cache.get(query)
    if cached is not None:
        p1_recalls, p1_ranks, p1_em, p1_f1 = cached
    else:
        p1_recalls, p1_ranks = _eval_retrieval_top20(
            base_conn,
            base_index,
            q_vec,
            query,
            gold_docs,
            embed_fn=embed_fn,
            corpus_root=corpus_root,
            wiki_root=base_wiki_root,
            raw_root=raw_root,
            task_mode=task_mode,
        )
        p1_em, p1_f1 = (
            _eval_isolated_qa(
                base_conn,
                base_index,
                corpus_root,
                base_wiki_root,
                raw_root,
                embed_fn,
                task_mode,
                query,
                gold_answers,
                qa_lm,
                qa_artifact_path,
                qa_max_iters,
                qa_artifact_state,
            )
            if qa_lm is not None and gold_answers
            else (None, None)
        )
        if pass1_cache is not None:
            with cache_lock if cache_lock is not None else contextlib.nullcontext():
                pass1_cache.setdefault(query, (p1_recalls, p1_ranks, p1_em, p1_f1))

    with tempfile.TemporaryDirectory() as td:
        overlay_wiki = Path(td) / "wiki"
        overlay_wiki.mkdir(parents=True, exist_ok=True)
        overlay_conn, overlay_index = _build_overlay_index(
            base_conn,
            base_index,
            overlay_wiki,
            corpus_root=corpus_root,
            base_wiki_root=base_wiki_root,
            raw_root=raw_root,
            embed_fn=embed_fn,
            embedding_model=embedding_model,
            task_mode=task_mode,
            slug=slug,
            pref_label=pref_label,
            rendered_body=rendered_body,
            kind=kind,
            cited_ids=cited_ids,
        )
        try:
            p2_recalls, p2_ranks = _eval_retrieval_top20(
                overlay_conn,
                overlay_index,
                q_vec,
                query,
                gold_docs,
                embed_fn=embed_fn,
                corpus_root=corpus_root,
                wiki_root=overlay_wiki,
                raw_root=raw_root,
                task_mode=task_mode,
            )
            p2_em, p2_f1 = (
                _eval_isolated_qa(
                    overlay_conn,
                    overlay_index,
                    corpus_root,
                    overlay_wiki,
                    raw_root,
                    embed_fn,
                    task_mode,
                    query,
                    gold_answers,
                    qa_lm,
                    qa_artifact_path,
                    qa_max_iters,
                    qa_artifact_state,
                )
                if qa_lm is not None and gold_answers
                else (None, None)
            )
        finally:
            overlay_conn.close()

    delta_recalls = {k: p2_recalls[k] - p1_recalls[k] for k in p1_recalls}
    evicted = sum(
        1 for g, r1 in p1_ranks.items() if r1 is not None and r1 <= 5 and ((r2 := p2_ranks.get(g)) is None or r2 > 5)
    )
    ret_lift = any(delta_recalls[k] > 1e-9 for k in delta_recalls)
    qa_lift = (p1_em is not None and p2_em is not None and p2_em > p1_em + 1e-9) or (
        p1_f1 is not None and p2_f1 is not None and p2_f1 > p1_f1 + 1e-9
    )
    r5_ceil = 1.0 if achievable_r5 is None else achievable_r5
    has_gap = (bool(gold_docs) and p1_recalls["Recall@5"] + 1e-9 < r5_ceil) or (
        p1_f1 is not None and p1_f1 + 1e-9 < 1.0
    )
    return Pass2DeltaReport(
        p1_recalls=p1_recalls,
        p2_recalls=p2_recalls,
        delta_recalls=delta_recalls,
        p1_em=p1_em,
        p2_em=p2_em,
        p1_f1=p1_f1,
        p2_f1=p2_f1,
        evicted_top5=evicted,
        zero_lift_bloat=has_gap and not ret_lift and not qa_lift,
    )


def _score_pass2_report(
    proxy_mean: float,
    size_ok: float,
    slug_ok: float,
    gold_f1: float,
    has_gold_cids: bool,
    rep: Pass2DeltaReport,
    *,
    has_gold_docs: bool,
) -> tuple[float, str]:
    d_r5 = rep.delta_recalls["Recall@5"]
    summary = (
        f"P1->P2 R@5={rep.p1_recalls['Recall@5']:.2f}->{rep.p2_recalls['Recall@5']:.2f} ({d_r5:+.2f}), "
        f"R@20={rep.p2_recalls['Recall@20']:.2f}"
    )
    if rep.p1_f1 is not None and rep.p2_f1 is not None and rep.p1_em is not None and rep.p2_em is not None:
        summary += f", EM={rep.p1_em:.2f}->{rep.p2_em:.2f}, F1={rep.p1_f1:.2f}->{rep.p2_f1:.2f}"
    if rep.evicted_top5 > 0 or d_r5 < -1e-9:
        return 0.0, f"{summary}. Evicted {rep.evicted_top5} gold doc(s) from top-5; preserve Pass-1 ranks."
    qa_regressed = (
        rep.p1_f1 is not None
        and rep.p2_f1 is not None
        and rep.p1_em is not None
        and rep.p2_em is not None
        and (rep.p2_f1 + 1e-9 < rep.p1_f1 or rep.p2_em + 1e-9 < rep.p1_em)
        and d_r5 <= 1e-9
    )
    if qa_regressed:
        return 0.0, f"{summary}. Pass-2 QA regressed without Recall@5 lift."
    if rep.zero_lift_bloat:
        return 0.0, f"{summary}. Zero-lift bloat; dig for missed gold hops or ABSTAIN."
    if has_gold_cids and gold_f1 <= 0.0:
        return 0.0, f"{summary}. Cited zero gold chunks."
    r_mean = sum(rep.p2_recalls.values()) / len(rep.p2_recalls)
    if rep.p2_em is not None and rep.p2_f1 is not None:
        qa_mean = 0.5 * (rep.p2_em + rep.p2_f1)
        e2e = 0.5 * r_mean + 0.5 * qa_mean if has_gold_docs else qa_mean
    elif has_gold_docs:
        e2e = r_mean
    else:
        return min(1.0, max(0.0, proxy_mean * size_ok * slug_ok)), summary
    blended = (0.75 * e2e + 0.25 * proxy_mean) * size_ok * slug_ok
    return min(1.0, max(0.0, blended)), summary


def scout_gepa_metric(
    gold: dspy.Example,
    pred: dspy.Prediction,
    trace: DSPyTrace | None = None,
    pred_name: str | None = None,
    pred_trace: DSPyTrace | None = None,
    *,
    index: yret.RetrievalIndex | None = None,
    conn: sqlite3.Connection | None = None,
    embed_fn: yc.EmbedFn | None = None,
    task_mode: str = "distinct-titled",
    query_cache: dict[str, tuple[NDArray[np.float32], NDArray[np.float64]]] | None = None,
    cache_lock: threading.Lock | None = None,
    corpus_root: Path | None = None,
    wiki_root: Path | None = None,
    raw_root: Path | None = None,
    embedding_model: str | None = None,
    qa_lm: Any = None,
    qa_artifact_path: Path | None = None,
    qa_max_iters: int = 6,
    qa_artifact_state: dict[str, Any] | None = None,
    pass1_cache: dict[str, tuple[dict[str, float], dict[str, int | None], float | None, float | None]] | None = None,
) -> ScoreWithFeedback:
    """5-argument GEPA metric scoring SKOS cards via static bridge quality and Pass-1->Pass-2 overlay deltas."""
    _ = (trace, pred_name, pred_trace)
    term_reason = getattr(pred, "termination_reason", None)
    if term_reason not in (None, "submit", "forced_submit"):
        return _score_feedback(0.0, f"Scout ReAct terminated without submit ({term_reason}).")
    clean_body = raw_body.strip() if isinstance(raw_body := getattr(pred, "body", ""), str) else ""
    if getattr(gold, "should_abstain", False):
        return _score_feedback(
            1.0 if clean_body.casefold() == "abstain" else 0.0,
            "Correctly abstained on insufficient grounded evidence."
            if clean_body.casefold() == "abstain"
            else "Evidence insufficient; output 'ABSTAIN' in body.",
        )

    gold_docs, gold_answers = _extract_gold_strings(gold)
    fresh_passages, gold_cids, gold_doc_groups, source_titles = _build_scout_eval_inputs(gold, gold_docs, gold_answers)
    eval_fresh, eval_titles = _merge_scout_observed_passages(pred, fresh_passages, source_titles, index)
    max_bytes = int(getattr(gold, "chunk_size", 1000) or 1000)
    raw_top5 = _int_seq(getattr(gold, "pass1_top5_ids", None))
    enforce_novelty = (
        raw_top5
        if raw_top5 is not None
        and (
            any(c not in set(raw_top5) for c in gold_cids)
            or (gold_doc_groups is not None and len(gold_doc_groups) >= 2)
        )
        else None
    )
    evaluated, reason = ywiki.evaluate_scout_prediction(
        pred,
        eval_fresh,
        source_titles=eval_titles,
        auto_attach_related=False,
        max_body_bytes=None,
        pass1_top5_ids=enforce_novelty,
        index=index,
    )
    if evaluated is None:
        abstain_msg = (
            "Do not abstain or repeat Pass-1 top-5 without bridging; cite >=1 chunk outside top-5 "
            "or bridge >=2 unconnected docs via tools."
        )
        return _score_feedback(0.0, abstain_msg if reason == "abstain" else reason)

    if index is None or conn is None or embed_fn is None:
        raise yc.YawRuntimeError(
            "CONSISTENCY_ERROR", "scout_gepa_metric requires loaded RetrievalIndex, SQLite conn, and embed_fn."
        )

    clean_slug, clean_pref, rendered_body, clean_kind, cited_ids = evaluated
    existing = {s.casefold() for s in ywiki.parse_csv_items(getattr(gold, "existing_slugs", ""))}
    slug_ok = 1.0 if clean_slug.casefold() not in existing else 0.0
    cited_body, _, tail = rendered_body.partition("\n\n**Aliases (`skos:altLabel`):**")
    related_part = tail.partition("\n**Related (`skos:related`):**")[2].strip()
    inline_ids = yc.extract_inline_chunk_ids(clean_body)
    alt_labels = [
        lbl for lbl in ywiki.parse_csv_items(getattr(pred, "alt_labels", "")) if lbl.casefold() != clean_pref.casefold()
    ]
    query_str = str(getattr(gold, "query", "") or "")
    card_md = f"# {clean_pref}\n\n{rendered_body}\n"
    card_bytes = len(card_md.encode())

    query_capture = _compute_query_capture(
        conn,
        index,
        embed_fn,
        query_str,
        clean_pref,
        card_md,
        task_mode=task_mode,
        query_cache=query_cache,
        cache_lock=cache_lock,
    )
    graph_hit, target_titles = _scout_graph_edge_and_targets(
        index, gold_docs, eval_titles, gold_cids, cited_body, related_part
    )
    gold_f1 = _compute_src_f1(inline_ids, gold_cids, gold_doc_groups)
    vocab_bridge = _compute_shannon_vocab_bridge(
        conn, index, query_str, clean_pref, alt_labels, gold_docs, gold_answers, eval_fresh, gold_cids
    )
    utility = (query_capture * graph_hit * gold_f1 * vocab_bridge) ** 0.25
    score = min(1.0, max(0.0, utility * min(1.0, max_bytes / max(1, card_bytes)) * slug_ok))
    feedback = _scout_feedback_notes(
        query_capture=query_capture,
        graph_hit=graph_hit,
        vocab_bridge=vocab_bridge,
        src_f1=gold_f1,
        card_bytes=card_bytes,
        max_bytes=max_bytes,
        cited_body=cited_body,
        target_titles=target_titles,
        alt_labels=alt_labels,
        inline_ids=inline_ids,
        gold_cids=gold_cids,
        gold_doc_groups=gold_doc_groups,
        slug_ok=slug_ok,
        clean_slug=clean_slug,
    )
    if corpus_root is not None and slug_ok > 0.0 and (bool(gold_docs) or qa_lm is not None):
        achievable = (
            min(1.0, len(gold_doc_groups) / max(1, len(dict.fromkeys(gold_docs))))
            if gold_docs is not None and bool(gold_docs) and gold_doc_groups is not None and bool(gold_doc_groups)
            else None
        )
        rep = evaluate_scout_pass2_delta(
            conn,
            index,
            corpus_root,
            embed_fn,
            query=query_str,
            gold_docs=gold_docs,
            gold_answers=gold_answers,
            slug=clean_slug,
            pref_label=clean_pref,
            rendered_body=rendered_body,
            kind=clean_kind,
            cited_ids=cited_ids,
            base_wiki_root=wiki_root,
            raw_root=raw_root,
            embedding_model=embedding_model,
            task_mode=task_mode,
            qa_lm=qa_lm,
            qa_artifact_path=qa_artifact_path,
            qa_max_iters=qa_max_iters,
            qa_artifact_state=qa_artifact_state,
            achievable_r5=achievable,
            pass1_cache=pass1_cache,
            cache_lock=cache_lock,
        )
        size_ok = min(1.0, max_bytes / max(1, card_bytes))
        proxy_mean = (query_capture + graph_hit + gold_f1 + vocab_bridge) / 4.0
        score, pass2_note = _score_pass2_report(
            proxy_mean, size_ok, slug_ok, gold_f1, bool(gold_cids), rep, has_gold_docs=bool(gold_docs)
        )
        feedback = f"{pass2_note} {feedback}"
    return _score_feedback(score, feedback)


def _make_ro_conn_pool(db_path: Path) -> tuple[Callable[[], sqlite3.Connection], Callable[[], None]]:
    local_state = threading.local()
    guard = threading.Lock()
    opened: list[sqlite3.Connection] = []

    def _get_conn() -> sqlite3.Connection:
        cached = getattr(local_state, "conn", None)
        if isinstance(cached, sqlite3.Connection):
            return cached
        conn = yret.open_readonly_db(db_path)
        local_state.conn = conn
        with guard:
            opened.append(conn)
        return conn

    def _close_all() -> None:
        with guard:
            conns = list(opened)
            opened.clear()
        for conn in conns:
            with contextlib.suppress(sqlite3.Error):
                conn.close()

    return _get_conn, _close_all


def _make_scout_gepa_metric(
    rt: yrt.YawRuntime,
    *,
    qa_lm: Any = None,
    qa_artifact_path: Path | None = None,
    qa_max_iters: int = 6,
) -> Callable[..., ScoreWithFeedback]:
    index = yrt.get_retrieval_index(rt)
    db_path = yc.require_path(rt.config.db_path, "db_path")
    corpus_root = rt.config.corpus_root
    wiki_root = rt.config.wiki_root
    raw_root = yrt.resolve_raw_root(rt.config)
    embed_fn = rt.embed_fn
    embedding_model = rt.config.embedding_model
    task_mode = rt.config.embedding_task_mode
    embed_lock = threading.Lock()
    use_unlocked_embed = rt.embed_uses_async or yrt.is_async_embedder(embed_fn)
    qa_artifact_state = yqa.load_qa_artifact_state(qa_artifact_path)
    cache_lock = threading.Lock()
    query_cache: dict[str, tuple[NDArray[np.float32], NDArray[np.float64]]] = {}
    pass1_cache: dict[str, tuple[dict[str, float], dict[str, int | None], float | None, float | None]] = {}
    get_conn, close_all = _make_ro_conn_pool(db_path)

    def _locked_embed(texts: list[str]) -> Any:
        if use_unlocked_embed:
            return embed_fn(texts)
        with embed_lock:
            return embed_fn(texts)

    def _metric(
        gold: dspy.Example,
        pred: dspy.Prediction,
        trace: DSPyTrace | None = None,
        pred_name: str | None = None,
        pred_trace: DSPyTrace | None = None,
    ) -> ScoreWithFeedback:
        return scout_gepa_metric(
            gold,
            pred,
            trace,
            pred_name,
            pred_trace,
            index=index,
            conn=get_conn(),
            embed_fn=_locked_embed,
            task_mode=task_mode,
            query_cache=query_cache,
            cache_lock=cache_lock,
            corpus_root=corpus_root,
            wiki_root=wiki_root,
            raw_root=raw_root,
            embedding_model=embedding_model,
            qa_lm=qa_lm,
            qa_artifact_path=qa_artifact_path,
            qa_max_iters=qa_max_iters,
            qa_artifact_state=qa_artifact_state,
            pass1_cache=pass1_cache,
        )

    cast(Any, _metric).close = close_all
    weakref.finalize(_metric, close_all)
    return _metric


@functools.cache
def _propose_instruction_cls() -> type[Any]:
    import dspy

    class ProposeInstruction(dspy.Signature):
        """Inspect reflective traces via tools and refine the predictor instruction to fix failure modes."""

        component_name: str = dspy.InputField(desc="Name of the DSPy predictor component being updated.")
        current_instruction: str = dspy.InputField(desc="Current system instruction for the target predictor.")
        num_examples: int = dspy.InputField(desc="Number of reflective trace examples available via tools.")
        length_guidance: str = dspy.InputField(
            desc="Optional hard character limit, or guidance when instruction length is unconstrained."
        )
        improved_instruction: str = dspy.OutputField(
            desc="Improved instruction thoroughly addressing failure modes, edge cases, and domain rules."
        )

    return ProposeInstruction


def _format_reflective_overview(cleaned_rows: Sequence[Mapping[str, Any]]) -> str:
    overview: list[dict[str, Any]] = []
    for idx, row in enumerate(cleaned_rows):
        entry: dict[str, Any] = {"index": idx, "fields": list(row.keys())}
        if isinstance(inputs := row.get("Inputs"), Mapping):
            entry["input_keys"] = list(inputs.keys())
            for qkey in ("question", "query"):
                if qkey in inputs:
                    entry[qkey] = inputs[qkey]
                    break
        if isinstance(outputs := row.get("Generated Outputs"), Mapping):
            entry["output_keys"] = list(outputs.keys())
        if "score" in row or "Score" in row:
            entry["score"] = row.get("score", row.get("Score"))
        for fb_key in ("Feedback", "feedback"):
            if fb_key in row:
                entry["feedback"] = row[fb_key]
                break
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
        else "No hard character limit; include all necessary rules, edge cases, and multi-hop tool strategies."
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
        if promote:
            eff_mode = "disjoint"
            eff_first, eff_second = (135, 27) if canonical == "enterprise_rag_bench_dev" else (5, 1)
        elif mode in ("disjoint", "slice"):
            eff_mode, eff_first, eff_second = mode, first, second
        else:
            eff_mode, eff_first, eff_second = None, query_offset, max_queries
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
        for item in (payload.get("results") or ())
        if not item.get("stale") and not str(item.get("source", {}).get("rel_posix_path", "")).startswith("wiki:")
    ][:5]
    return float(yds.score_retrieval_recalls([gold_docs], [texts], k_list=(5,))[0]["Recall@5"])


def _precompute_corpus_gold_chunks(
    rt: yrt.YawRuntime, unique_golds: Sequence[str]
) -> tuple[dict[str, list[int]], dict[int, str]]:
    if not unique_golds:
        return {}, {}
    corpus_root = yc.require_path(rt.config.corpus_root, "corpus_root")
    wiki_root = rt.config.wiki_root
    raw_root = yrt.resolve_raw_root(rt.config)
    index = yrt.get_retrieval_index(rt)
    by_gold: dict[str, list[int]] = {g: [] for g in unique_golds}
    titles: dict[int, str] = {}
    cg = index.citation_graph
    for doc_i, rel_path in enumerate(index.distinct_paths):
        if rel_path.startswith(yc.WIKI_REL_PREFIX):
            continue
        src_path = yc.resolve_source_path(rel_path, corpus_root, wiki_root=wiki_root, raw_root=raw_root)
        if not src_path.is_file():
            continue
        doc_text = yc.normalize_lf(src_path.read_text(encoding="utf-8"))
        matched_golds = [g for g in unique_golds if yds.doc_matches_gold(doc_text, g)]
        if not matched_golds:
            continue
        positions = (
            cg.dc_indices[int(cg.dc_indptr[doc_i]) : int(cg.dc_indptr[doc_i + 1])]
            if cg is not None
            else (index.path_idx == doc_i).nonzero()[0]
        )
        cids = [int(index.chunk_ids[int(pos)]) for pos in positions]
        title = index.doc_titles.get(rel_path, "")
        for g in matched_golds:
            by_gold[g].extend(cids)
        if title:
            for cid in cids:
                titles[cid] = title
    return by_gold, titles


def _payload_to_passages(payload: Mapping[str, Any]) -> tuple[list[yc.HydratedPassage], tuple[tuple[int, float], ...]]:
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
    return passages, next_cands


def _scan_split_scout_candidates(
    rt: yrt.YawRuntime, examples: Sequence[dspy.Example]
) -> tuple[
    list[tuple[dspy.Example, list[yc.HydratedPassage], list[yc.HydratedPassage], tuple[tuple[int, float], ...], bool]],
    float | None,
]:
    candidates: list[
        tuple[dspy.Example, list[yc.HydratedPassage], list[yc.HydratedPassage], tuple[tuple[int, float], ...], bool]
    ] = []
    fallback_candidates: list[
        tuple[dspy.Example, list[yc.HydratedPassage], list[yc.HydratedPassage], tuple[tuple[int, float], ...], bool]
    ] = []
    r5_scores: list[float] = []
    index = yrt.get_retrieval_index(rt)
    for ex in examples:
        payload = yrt.call_on_loop(rt, yrt.arecall_payload(rt, str(ex.question), top_k=20, allow_scout=False))
        gold_docs, gold_answers = getattr(ex, "gold_docs", None), getattr(ex, "gold_answers", ()) or ()
        if (r5 := _corpus_recall_5(payload, gold_docs) if gold_docs else None) is not None:
            r5_scores.append(r5)
        should_abstain = _is_refusal_gold(gold_docs, gold_answers)
        if not should_abstain and not gold_docs:
            continue
        all_passages, next_cands = _payload_to_passages(payload)
        top5 = all_passages[:5]
        tail_passages = all_passages[5:20]
        sr: yret.SearchResult | None = None
        if all_passages or "log_bf" in payload:
            ranked = tuple((hp.pointer.chunk_id, hp.score) for hp in all_passages[:20])
            lbf, cov = float(payload.get("log_bf", float("nan"))), float(payload.get("coverage", 0.0))
            max_sc = max([hp.score for hp in all_passages[:20]], default=0.0)
            sr = yret.SearchResult(ranked, lbf, max_sc, 0.0, 0.0, len(ranked), cov, next_candidates=next_cands)
        if should_abstain or (r5 is not None and r5 < 1.0):
            candidates.append((ex, top5, tail_passages, next_cands, should_abstain))
        elif ywiki.should_queue_scout(sr, top5, query=str(ex.question), index=index):
            fallback_candidates.append((ex, top5, tail_passages, next_cands, should_abstain))
    active = candidates if candidates else fallback_candidates
    return active, (sum(r5_scores) / len(r5_scores) if r5_scores else None)


def _assemble_scout_examples(
    rt: yrt.YawRuntime,
    active_candidates: Sequence[
        tuple[dspy.Example, list[yc.HydratedPassage], list[yc.HydratedPassage], tuple[tuple[int, float], ...], bool]
    ],
    precomputed_golds: tuple[dict[str, list[int]], dict[int, str]],
    *,
    chunk_size: int,
) -> list[dspy.Example]:
    import dspy

    by_gold, all_titles = precomputed_golds
    index = yrt.get_retrieval_index(rt)
    collected: list[dspy.Example] = []
    for ex, top5, tail_passages, next_cands, should_abstain in active_candidates:
        fresh, slugs, src_titles = yrt.prepare_scout_context(rt, top5, next_cands)
        if not fresh:
            continue
        fresh_id_set = {hp.pointer.chunk_id for hp in fresh}
        fresh_tail = [
            hp for hp in tail_passages if hp.pointer.chunk_id not in fresh_id_set and ywiki.is_fresh_passage(hp)
        ]
        merged_titles = dict(src_titles)
        for hp in fresh_tail:
            cid = hp.pointer.chunk_id
            if (
                cid not in merged_titles
                and (pos := index.pos_of(cid)) is not None
                and (t := index.doc_titles.get(index.rel_path_at(pos), ""))
            ):
                merged_titles[cid] = t
        gold_docs = getattr(ex, "gold_docs", None)
        gold_answers = getattr(ex, "gold_answers", ()) or ()
        if should_abstain:
            full_gcids: list[int] = []
            gold_doc_chunk_groups: list[list[int]] = []
        else:
            gold_doc_chunk_groups = [
                list(dict.fromkeys(grp)) for g in dict.fromkeys(gold_docs or ()) if (grp := by_gold.get(g, ()))
            ]
            full_gcids = list(dict.fromkeys([cid for grp in gold_doc_chunk_groups for cid in grp]))
            if not full_gcids:
                continue
        gold_titles = {cid: all_titles[cid] for cid in full_gcids if cid in all_titles}
        all_fresh = [*fresh, *fresh_tail]
        ex_out = dspy.Example(
            query=str(ex.question),
            passages=ywiki.format_scout_passages(fresh, source_titles=merged_titles, tail_passages=fresh_tail),
            existing_slugs=", ".join(slugs) if slugs else "none",
            source_titles=merged_titles,
            fresh_ids=[hp.pointer.chunk_id for hp in all_fresh],
            pass1_top5_ids=[hp.pointer.chunk_id for hp in top5],
            gold_chunk_ids=full_gcids,
            full_gold_chunk_ids=full_gcids,
            gold_doc_chunk_groups=gold_doc_chunk_groups,
            gold_source_titles=gold_titles,
            gold_docs=gold_docs,
            gold_answers=list(gold_answers),
            should_abstain=should_abstain,
            chunk_size=chunk_size,
        ).with_inputs("query", "passages", "existing_slugs")
        collected.append(ex_out)
    return collected


def _collect_split_scout_examples(
    rt: yrt.YawRuntime,
    examples: Sequence[dspy.Example],
    *,
    chunk_size: int,
    precomputed_golds: tuple[dict[str, list[int]], dict[int, str]] | None = None,
) -> tuple[list[dspy.Example], float | None]:
    active, avg_r5 = _scan_split_scout_candidates(rt, examples)
    if precomputed_golds is None:
        unique_golds: dict[str, None] = {}
        for ex, _, _, _, should_abstain in active:
            if not should_abstain:
                for g in getattr(ex, "gold_docs", None) or ():
                    unique_golds.setdefault(g, None)
        precomputed_golds = _precompute_corpus_gold_chunks(rt, list(unique_golds))
    return _assemble_scout_examples(rt, active, precomputed_golds, chunk_size=chunk_size), avg_r5


def _warm_trainset_wiki(rt: yrt.YawRuntime, trainset: Sequence[dspy.Example], scout_prog_path: Path) -> float | None:
    if scout_prog_path.is_file():
        yrt.reload_scout_predictor(rt, scout_prog_path)
    pass1_payloads: list[tuple[Sequence[str], dict[str, Any]]] = []
    any_queued = False
    for ex in trainset:
        payload = yrt.call_on_loop(rt, yrt.arecall_payload(rt, str(ex.question), top_k=20, allow_scout=True))
        if payload.get("card_queued"):
            any_queued = True
        if gd := getattr(ex, "gold_docs", None):
            pass1_payloads.append((gd, payload))
    yrt.call_on_loop(rt, yrt.wait_for_scout_idle(rt, timeout=None))
    if not any_queued:
        scores = [_corpus_recall_5(payload, gd) for gd, payload in pass1_payloads]
        return (sum(scores) / len(scores)) if scores else None
    scores = [
        _corpus_recall_5(
            yrt.call_on_loop(rt, yrt.arecall_payload(rt, str(ex.question), top_k=20, allow_scout=False)), gd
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
    refs: Sequence[_DatasetSpecRef],
    trainset: list[dspy.Example],
    valset: list[dspy.Example],
    run_cfg: yc.YawConfig,
    opts: _GepaOpts,
    paths: tuple[Path, Path, Path, Path],
) -> dict[str, Any]:
    prog_path, scout_prog_path, telem_dir, eff_wiki_root = paths

    scout_train, scout_val, pass1_r5, pass2_r5 = [], [], None, None
    best_scout, scout_n, scout_scores = None, 0, []
    if stage in ("all", "scout"):
        tr_cands, pass1_r5 = _scan_split_scout_candidates(rt, trainset)
        va_cands, _ = _scan_split_scout_candidates(rt, valset)
        unique_golds: dict[str, None] = {}
        for ex, _, _, _, should_abstain in (*tr_cands, *va_cands):
            if not should_abstain:
                for g in getattr(ex, "gold_docs", None) or ():
                    unique_golds.setdefault(g, None)
        precomputed = _precompute_corpus_gold_chunks(rt, list(unique_golds))
        scout_train = _assemble_scout_examples(rt, tr_cands, precomputed, chunk_size=run_cfg.chunk_size)
        scout_val = _assemble_scout_examples(rt, va_cands, precomputed, chunk_size=run_cfg.chunk_size)
        if scout_train:
            scout_tools = yqa.make_qa_tools(rt, allow_scout=False, include_title=True)
            scout_metric = _make_scout_gepa_metric(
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
                best_scout, scout_n, scout_scores = _run_gepa_compile(
                    bootstrapped_scout,
                    scout_train,
                    scout_val or None,
                    scout_metric,
                    opts,
                    scout_prog_path,
                    telem_dir / "scout",
                )
            finally:
                if callable(close_fn := getattr(scout_metric, "close", None)):
                    close_fn()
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
        eff_wiki_root = (
            Path(opt_cfg.wiki_root) if opt_cfg.wiki_root is not None else (opt_dir / "optimize_wiki")
        ).resolve()
        opt_dir.mkdir(parents=True, exist_ok=True)
        _write_json(status_path, {"state": "running", "pid": os.getpid(), "started_at": time.time()})
        try:
            if fresh:
                live_roots = tuple(Path(p).resolve() for p in (cfg.wiki_root, cfg.raw_root) if p is not None)
                wiki_overlaps_live = any(
                    eff_wiki_root == r or eff_wiki_root.is_relative_to(r) or r.is_relative_to(eff_wiki_root)
                    for r in live_roots
                )
                opt_state_root = None if opt_cfg.state_dir is None else yc.resolve_coco_state_root(opt_cfg.state_dir)
                live_state_root = None if cfg.state_dir is None else yc.resolve_coco_state_root(cfg.state_dir)
                state_overlaps_live = (
                    opt_state_root is not None
                    and live_state_root is not None
                    and (
                        opt_state_root == live_state_root
                        or opt_state_root.is_relative_to(live_state_root)
                        or live_state_root.is_relative_to(opt_state_root)
                    )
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
            eff_wiki_root.mkdir(parents=True, exist_ok=True)
            telem_dir.mkdir(parents=True, exist_ok=True)
            s_lm = student_lm or ywiki.create_lm(opt_cfg, temperature=1.0)
            r_lm = reflection_lm or _create_reflection_lm(opt_cfg)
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
            err = yc.redact_secrets(f"{type(exc).__name__}: {exc}", opt_cfg.api_key, opt_cfg.auth_token)
            _write_json(status_path, {"state": "failed", "pid": None, "error": err})
            raise
    finally:
        lock.release()
