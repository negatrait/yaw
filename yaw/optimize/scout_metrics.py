"""GEPA rich-feedback metric and thread-safe SQLite pool wrapper for Gold Digger SKOS Scout compilation."""

from __future__ import annotations

import contextlib
import sqlite3
import threading
import weakref
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import yaw.core as yc
import yaw.datasets as yds
import yaw.qa as yqa
import yaw.retrieval as yret
import yaw.runtime as yrt
import yaw.wiki as ywiki
from yaw.optimize.datasets import extract_gold_strings, extract_passage_blocks, int_seq
from yaw.optimize.overlay import (
    PassEvalSnapshot,
    evaluate_scout_pass2_delta,
    get_or_eval_pass1_snapshot,
    score_pass2_report,
)
from yaw.optimize.qa_metrics import score_feedback
from yaw.optimize.scout_scoring import (
    compute_query_capture,
    compute_shannon_vocab_bridge,
    compute_src_f1,
    scout_feedback_notes,
    scout_graph_edge_and_targets,
)

if TYPE_CHECKING:
    import dspy
    import numpy as np
    from dspy.teleprompt.gepa.gepa_utils import DSPyTrace, ScoreWithFeedback
    from numpy.typing import NDArray


def _extract_gold_chunk_ids(
    gold: dspy.Example,
    blocks: Sequence[tuple[int, str]],
    gold_docs: Sequence[str],
    gold_answers: Sequence[str],
) -> list[int]:
    if (rfg := int_seq(getattr(gold, "full_gold_chunk_ids", None))) is not None:
        return rfg
    if (rg := int_seq(getattr(gold, "gold_chunk_ids", None))) is not None:
        return rg
    if gold_docs:
        return [c for c, t in blocks if any(yds.doc_matches_gold(t, g) for g in gold_docs)]
    ans_lows = [a.strip().casefold() for a in gold_answers if a.strip()]
    return [c for c, t in blocks if any(a in t.casefold() for a in ans_lows)] if ans_lows else []


def _extract_source_titles(gold: dspy.Example) -> dict[int, str]:
    st: dict[int, str] = {}
    for attr in ("source_titles", "gold_source_titles"):
        raw_st = getattr(gold, attr, None)
        if isinstance(raw_st, Mapping):
            st.update({int(k): str(v) for k, v in raw_st.items()})
    return st


def _build_scout_eval_inputs(
    gold: dspy.Example, gold_docs: Sequence[str] | None, gold_answers: Sequence[str]
) -> tuple[list[yc.HydratedPassage], list[int], list[list[int]] | None, dict[int, str] | None]:
    blocks = extract_passage_blocks(str(getattr(gold, "passages", "") or ""))
    bmap, gd = dict(blocks), gold_docs or ()
    f_ids = [c for c, _ in blocks] if (rf := int_seq(getattr(gold, "fresh_ids", None))) is None else rf
    gold_cids = _extract_gold_chunk_ids(gold, blocks, gd, gold_answers)
    raw_groups = getattr(gold, "gold_doc_chunk_groups", None)
    gold_doc_groups = (
        [g for grp in raw_groups if (g := int_seq(grp)) is not None and bool(g)]
        if isinstance(raw_groups, Sequence) and not isinstance(raw_groups, (str, bytes))
        else None
    )
    st = _extract_source_titles(gold)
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
    merged = list(fresh_passages)
    seen = {hp.pointer.chunk_id for hp in merged}
    st: dict[int, str] = dict(source_titles) if source_titles is not None else {}
    for cid in ywiki.extract_observed_chunk_ids(pred):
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


def _early_scout_gate(gold: dspy.Example, pred: dspy.Prediction) -> tuple[ScoreWithFeedback | None, str]:
    term_reason = getattr(pred, "termination_reason", None)
    if term_reason not in (None, "submit", "forced_submit"):
        return score_feedback(0.0, f"Scout ReAct terminated without submit ({term_reason})."), ""
    raw_body: object = getattr(pred, "body", "")
    clean_body = raw_body.strip() if isinstance(raw_body, str) else ""
    if getattr(gold, "should_abstain", False):
        ok = clean_body.casefold() == "abstain"
        msg = (
            "Correctly abstained on insufficient grounded evidence."
            if ok
            else "Evidence insufficient; output 'ABSTAIN' in body."
        )
        return score_feedback(1.0 if ok else 0.0, msg), clean_body
    return None, clean_body


def _enforce_novelty_ids(
    gold: dspy.Example, gold_cids: Sequence[int], gold_doc_groups: Sequence[Sequence[int]] | None
) -> list[int] | None:
    raw_top5 = int_seq(getattr(gold, "pass1_top5_ids", None))
    if raw_top5 is None:
        return None
    top5_set = set(raw_top5)
    if any(c not in top5_set for c in gold_cids) or (gold_doc_groups is not None and len(gold_doc_groups) >= 2):
        return raw_top5
    return None


def _score_pass2_delta_if_applicable(
    conn: sqlite3.Connection,
    index: yret.RetrievalIndex,
    corpus_root: Path | None,
    embed_fn: yc.EmbedFn,
    *,
    query_str: str,
    gold_docs: Sequence[str] | None,
    gold_answers: Sequence[str],
    clean_slug: str,
    clean_pref: str,
    rendered_body: str,
    clean_kind: str,
    cited_ids: Sequence[int],
    wiki_root: Path | None,
    raw_root: Path | None,
    embedding_model: str | None,
    task_mode: str,
    qa_lm: Any,
    qa_artifact_path: Path | None,
    qa_max_iters: int,
    qa_artifact_state: dict[str, Any] | None,
    gold_cids: Sequence[int],
    pass1_cache: dict[str, PassEvalSnapshot] | None,
    cache_lock: threading.Lock | None,
    proxy_mean: float,
    size_ok: float,
    slug_ok: float,
    gold_f1: float,
) -> tuple[float, str] | None:
    if corpus_root is None or slug_ok <= 0.0 or not (bool(gold_docs) or qa_lm is not None):
        return None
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
        pass1_cache=pass1_cache,
        cache_lock=cache_lock,
    )
    return score_pass2_report(
        proxy_mean, size_ok, slug_ok, gold_f1, bool(gold_cids), rep, has_gold_docs=bool(gold_docs)
    )


def _prepare_metric_card_inputs(
    *,
    clean_slug: str,
    clean_pref: str,
    rendered_body: str,
    cited_ids: tuple[int, ...],
    pred: Any,
    gold: Any,
    eval_fresh: Sequence[Any],
    eval_titles: Mapping[int, str] | None,
    index: Any,
) -> tuple[float, str, list[int], list[str], list[str], str, str, int, str]:
    existing = {s.casefold() for s in ywiki.parse_csv_items(getattr(gold, "existing_slugs", ""))}
    slug_ok = 1.0 if clean_slug.casefold() not in existing else 0.0
    cited_body, _, _ = rendered_body.partition("\n\n## Aliases\n")
    inline_ids = yc.extract_inline_chunk_ids(rendered_body)
    surviving_alt = ywiki.filter_nonredundant_aliases(
        getattr(pred, "alt_labels", ""), f"{clean_pref}\n{cited_body}".casefold()
    )
    bridge_alt = [
        lbl for lbl in ywiki.parse_csv_items(getattr(pred, "alt_labels", "")) if lbl.casefold() != clean_pref.casefold()
    ]
    cited_source_titles = (
        "\n".join(t for cid in cited_ids if (t := eval_titles.get(cid)) is not None and bool(t))
        if eval_titles is not None
        else ""
    )
    query_str = str(getattr(gold, "query", None) or getattr(gold, "question", "") or "")
    card_md = ywiki.compile_scout_preview_markdown(
        clean_pref,
        rendered_body,
        cited_ids,
        eval_fresh,
        source_titles=eval_titles,
        index=index,
    )
    return (
        slug_ok,
        cited_body,
        inline_ids,
        surviving_alt,
        bridge_alt,
        cited_source_titles,
        query_str,
        len(card_md.encode()),
        yc.strip_wiki_sources_for_indexing(card_md),
    )


def _eval_abstain_prediction(
    gold: dspy.Example,
    gold_docs: Sequence[str] | None,
    gold_answers: Sequence[str],
    gold_doc_groups: Sequence[Sequence[int]] | None,
    *,
    index: yret.RetrievalIndex | None,
    conn: sqlite3.Connection | None,
    corpus_root: Path | None,
    embed_fn: yc.EmbedFn | None,
    wiki_root: Path | None,
    raw_root: Path | None,
    task_mode: str,
    qa_lm: Any,
    qa_artifact_path: Path | None,
    qa_max_iters: int,
    qa_artifact_state: dict[str, Any] | None,
    pass1_cache: dict[str, PassEvalSnapshot] | None,
    cache_lock: threading.Lock | None,
) -> ScoreWithFeedback:
    if (
        conn is not None
        and index is not None
        and corpus_root is not None
        and embed_fn is not None
        and (bool(gold_docs) or (qa_lm is not None and bool(gold_answers)))
    ):
        query_str = str(getattr(gold, "query", None) or getattr(gold, "question", "") or "")
        p1_recalls, _, _, p1_f1 = get_or_eval_pass1_snapshot(
            conn,
            index,
            corpus_root,
            embed_fn,
            query=query_str,
            gold_docs=gold_docs,
            gold_answers=gold_answers,
            base_wiki_root=wiki_root,
            raw_root=raw_root,
            task_mode=task_mode,
            qa_lm=qa_lm,
            qa_artifact_path=qa_artifact_path,
            qa_max_iters=qa_max_iters,
            qa_artifact_state=qa_artifact_state,
            pass1_cache=pass1_cache,
            cache_lock=cache_lock,
        )
        r5_ceil = (
            min(1.0, len(gold_doc_groups) / max(1, len(dict.fromkeys(gold_docs))))
            if gold_docs is not None and bool(gold_docs) and gold_doc_groups is not None and bool(gold_doc_groups)
            else 1.0
        )
        p1_has_gap = (bool(gold_docs) and p1_recalls["Recall@5"] + 1e-9 < r5_ceil) or (
            p1_f1 is not None and p1_f1 + 1e-9 < 1.0
        )
        if not p1_has_gap:
            return score_feedback(
                1.0, "Correctly abstained: Pass-1 top-5 already resolves the query without wiki bloat."
            )
        f1_note = f", F1={p1_f1:.2f}" if p1_f1 is not None else ""
        return score_feedback(
            0.0,
            f"Pass-1 had a gap (R@5={p1_recalls['Recall@5']:.2f}{f1_note}); "
            "do not abstain — dig via tools to bridge missing evidence.",
        )
    return score_feedback(
        0.0,
        "Do not abstain or repeat Pass-1 top-5 without bridging; cite >=1 chunk outside top-5 "
        "or bridge >=2 unconnected docs via tools.",
    )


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
    pass1_cache: dict[str, PassEvalSnapshot] | None = None,
) -> ScoreWithFeedback:
    """5-argument GEPA metric scoring SKOS cards via static bridge quality and Pass-1->Pass-2 overlay deltas."""
    _ = (trace, pred_name, pred_trace)
    early_res, clean_body = _early_scout_gate(gold, pred)
    if early_res is not None:
        return early_res

    gold_docs, gold_answers = extract_gold_strings(gold)
    fresh_passages, gold_cids, gold_doc_groups, source_titles = _build_scout_eval_inputs(gold, gold_docs, gold_answers)
    if clean_body.casefold() == "abstain":
        return _eval_abstain_prediction(
            gold,
            gold_docs,
            gold_answers,
            gold_doc_groups,
            index=index,
            conn=conn,
            corpus_root=corpus_root,
            embed_fn=embed_fn,
            wiki_root=wiki_root,
            raw_root=raw_root,
            task_mode=task_mode,
            qa_lm=qa_lm,
            qa_artifact_path=qa_artifact_path,
            qa_max_iters=qa_max_iters,
            qa_artifact_state=qa_artifact_state,
            pass1_cache=pass1_cache,
            cache_lock=cache_lock,
        )
    eval_fresh, eval_titles = _merge_scout_observed_passages(pred, fresh_passages, source_titles, index)
    max_bytes = min(int(getattr(gold, "chunk_size", 1000) or 1000), ywiki.SCOUT_MAX_BODY_BYTES)
    evaluated, reason = ywiki.evaluate_scout_prediction(
        pred,
        eval_fresh,
        source_titles=eval_titles,
        max_body_bytes=None,
        pass1_top5_ids=_enforce_novelty_ids(gold, gold_cids, gold_doc_groups),
        index=index,
    )
    if evaluated is None:
        abstain_msg = (
            "Do not abstain or repeat Pass-1 top-5 without bridging; cite >=1 chunk outside top-5 "
            "or bridge >=2 unconnected docs via tools."
        )
        return score_feedback(0.0, abstain_msg if reason == "abstain" else reason)

    if index is None or conn is None or embed_fn is None:
        raise yc.YawRuntimeError(
            "CONSISTENCY_ERROR", "scout_gepa_metric requires loaded RetrievalIndex, SQLite conn, and embed_fn."
        )

    clean_slug, clean_pref, rendered_body, clean_kind, cited_ids = evaluated
    (
        slug_ok,
        cited_body,
        inline_ids,
        surviving_alt,
        bridge_alt,
        cited_source_titles,
        query_str,
        card_bytes,
        index_card_md,
    ) = _prepare_metric_card_inputs(
        clean_slug=clean_slug,
        clean_pref=clean_pref,
        rendered_body=rendered_body,
        cited_ids=cited_ids,
        pred=pred,
        gold=gold,
        eval_fresh=eval_fresh,
        eval_titles=eval_titles,
        index=index,
    )

    query_capture = compute_query_capture(
        conn,
        index,
        embed_fn,
        query_str,
        clean_pref,
        index_card_md,
        task_mode=task_mode,
        query_cache=query_cache,
        cache_lock=cache_lock,
    )
    graph_hit, target_titles = scout_graph_edge_and_targets(
        index, gold_docs, eval_titles, gold_cids, cited_body, cited_source_titles
    )
    gold_f1 = compute_src_f1(inline_ids, gold_cids, gold_doc_groups)
    vocab_bridge = compute_shannon_vocab_bridge(
        conn, index, query_str, clean_pref, bridge_alt, gold_docs, gold_answers, eval_fresh, gold_cids
    )
    size_ok = min(1.0, max_bytes / max(1, card_bytes))
    utility = (query_capture * graph_hit * gold_f1 * vocab_bridge) ** 0.25
    score = min(1.0, max(0.0, utility * size_ok * slug_ok))
    feedback = scout_feedback_notes(
        query_capture=query_capture,
        graph_hit=graph_hit,
        vocab_bridge=vocab_bridge,
        src_f1=gold_f1,
        card_bytes=card_bytes,
        max_bytes=max_bytes,
        cited_body=cited_body,
        target_titles=target_titles,
        alt_labels=surviving_alt,
        inline_ids=inline_ids,
        gold_cids=gold_cids,
        gold_doc_groups=gold_doc_groups,
        slug_ok=slug_ok,
        clean_slug=clean_slug,
    )
    if (
        p2 := _score_pass2_delta_if_applicable(
            conn,
            index,
            corpus_root,
            embed_fn,
            query_str=query_str,
            gold_docs=gold_docs,
            gold_answers=gold_answers,
            clean_slug=clean_slug,
            clean_pref=clean_pref,
            rendered_body=rendered_body,
            clean_kind=clean_kind,
            cited_ids=cited_ids,
            wiki_root=wiki_root,
            raw_root=raw_root,
            embedding_model=embedding_model,
            task_mode=task_mode,
            qa_lm=qa_lm,
            qa_artifact_path=qa_artifact_path,
            qa_max_iters=qa_max_iters,
            qa_artifact_state=qa_artifact_state,
            gold_cids=gold_cids,
            pass1_cache=pass1_cache,
            cache_lock=cache_lock,
            proxy_mean=(query_capture + graph_hit + gold_f1 + vocab_bridge) / 4.0,
            size_ok=size_ok,
            slug_ok=slug_ok,
            gold_f1=gold_f1,
        )
    ) is not None:
        score, pass2_note = p2
        feedback = f"{pass2_note} {feedback}"
    return score_feedback(score, feedback)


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


def make_scout_gepa_metric(
    rt: yrt.YawRuntime,
    *,
    qa_lm: Any = None,
    qa_artifact_path: Path | None = None,
    qa_max_iters: int = 6,
) -> Callable[..., ScoreWithFeedback]:
    """Bind a thread-safe per-worker `?mode=ro` SQLite pool and caches into `scout_gepa_metric`."""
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
    pass1_cache: dict[str, PassEvalSnapshot] = {}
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
