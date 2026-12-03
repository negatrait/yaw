"""Isolated in-memory SQLite overlay evaluation for Scout Pass-1 -> Pass-2 retrieval and QA deltas."""

from __future__ import annotations

import contextlib
import shutil
import sqlite3
import tempfile
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaw.core as yc
import yaw.datasets as yds
import yaw.qa as yqa
import yaw.retrieval as yret
import yaw.runtime as yrt
import yaw.wiki as ywiki

if TYPE_CHECKING:
    import dspy
    import numpy as np
    from numpy.typing import NDArray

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
    fns = yrt.make_isolated_readonly_tools(conn, index, corpus_root, wiki_root, raw_root, embed_fn, task_mode)
    return list(yrt.build_dspy_tools(fns))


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
) -> tuple[tuple[ywiki.WikiCardSource, ...], dict[int, int], dict[str, str]]:
    ranked = [(cid, 1.0) for cid in dict.fromkeys(int(c) for c in cited_ids) if base_index.pos_of(cid) is not None]
    if not ranked:
        return (), {}, {}
    raw = yret.hydrate_chunk_ids(
        base_index, ranked, corpus_root, conn=base_conn, strict=False, wiki_root=base_wiki_root, raw_root=raw_root
    )
    fresh = [
        hp
        for hp in ywiki.verify_wiki_passages_freshness(raw, corpus_root, base_wiki_root, raw_root=raw_root)
        if (
            not hp.stale_on_disk
            and not yc.is_wiki_rel_path(hp.pointer.rel_posix_path)
            and not yc.is_raw_rel_path(hp.pointer.rel_posix_path)
        )
    ]
    return ywiki.build_wiki_card_sources(fresh, doc_titles=base_index.doc_titles)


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
    sources, source_chunk_map, source_titles = _resolve_overlay_sources(
        base_conn, base_index, cited_ids, corpus_root, base_wiki_root, raw_root
    )
    clean_slug = ywiki.validate_wiki_slug(slug)
    ywiki.write_wiki_card(
        overlay_wiki,
        clean_slug,
        pref_label,
        rendered_body,
        sources=sources,
        kind=kind,
        source_chunk_map=source_chunk_map,
        source_titles=source_titles,
    )
    card_text = ywiki.read_wiki_card(overlay_wiki, clean_slug)
    lines = yc.split_lf_lines(card_text)
    rel_path = yc.make_wiki_rel_path(f"{clean_slug}.md")
    fm_end = yc.leading_frontmatter_end(lines)
    sl = next((ln for ln in range(fm_end + 1, len(lines) + 1) if lines[ln - 1].strip()), 1) if fm_end > 0 else 1
    el = max(sl, len(lines))
    cs = sum(len(lines[i]) + 1 for i in range(sl - 1)) if sl > 1 else 0
    ce = len(card_text)
    chunk_body = card_text[cs:ce]
    _, source_hash = yret.verify_source_fingerprint(
        corpus_root, rel_path, sl, el, "", wiki_root=overlay_wiki, raw_root=raw_root
    )
    if fm_end > 0:
        _, fm_hash = yret.verify_source_fingerprint(
            corpus_root, rel_path, 1, fm_end, "", wiki_root=overlay_wiki, raw_root=raw_root
        )
        id_hash = f"{source_hash}:{fm_hash}"
    else:
        id_hash = source_hash
    cid = yc.compute_chunk_int_id(rel_path, sl, el, cs, ce, id_hash)
    index_body = yc.strip_wiki_sources_for_indexing(chunk_body)
    emb_raw = embed_fn([yc.format_doc_for_embedding(index_body, title=pref_label, task_mode=task_mode)])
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
            (cid, emb_f16, rel_path, source_hash, sl, el, cs, ce, sl, el, pref_label),
        )
        overlay_conn.execute(
            "INSERT OR REPLACE INTO chunk_fts(rowid, title, body) VALUES (?, ?, ?)",
            (cid, yret.normalize_fts_unicode61(pref_label), yret.normalize_fts_unicode61(index_body)),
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
    q_vec: NDArray[Any],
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
        pool_k=yret.recall_pool_k(20),
        embed_fn=embed_fn,
        corpus_root=corpus_root,
        wiki_root=wiki_root,
        raw_root=raw_root,
        embedding_task_mode=task_mode,
        include_wiki=False,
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


type PassEvalSnapshot = tuple[dict[str, float], dict[str, int | None], float | None, float | None]


def _eval_pass_snapshot(
    conn: sqlite3.Connection,
    index: yret.RetrievalIndex,
    q_vec: NDArray[np.float32],
    query: str,
    gold_docs: Sequence[str] | None,
    gold_answers: Sequence[str],
    *,
    corpus_root: Path,
    wiki_root: Path | None,
    raw_root: Path | None,
    embed_fn: yc.EmbedFn,
    task_mode: str,
    qa_lm: Any,
    qa_artifact_path: Path | None,
    qa_max_iters: int,
    qa_artifact_state: dict[str, Any] | None,
) -> PassEvalSnapshot:
    recalls, ranks = _eval_retrieval_top20(
        conn,
        index,
        q_vec,
        query,
        gold_docs,
        embed_fn=embed_fn,
        corpus_root=corpus_root,
        wiki_root=wiki_root,
        raw_root=raw_root,
        task_mode=task_mode,
    )
    em, f1 = (
        _eval_isolated_qa(
            conn,
            index,
            corpus_root,
            wiki_root,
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
    return recalls, ranks, em, f1


def get_or_eval_pass1_snapshot(
    base_conn: sqlite3.Connection,
    base_index: yret.RetrievalIndex,
    corpus_root: Path,
    embed_fn: yc.EmbedFn,
    *,
    query: str,
    gold_docs: Sequence[str] | None,
    gold_answers: Sequence[str],
    base_wiki_root: Path | None = None,
    raw_root: Path | None = None,
    task_mode: str = "distinct-titled",
    qa_lm: Any = None,
    qa_artifact_path: Path | None = None,
    qa_max_iters: int = 6,
    qa_artifact_state: dict[str, Any] | None = None,
    pass1_cache: dict[str, PassEvalSnapshot] | None = None,
    cache_lock: threading.Lock | None = None,
    q_vec: NDArray[np.float32] | None = None,
) -> PassEvalSnapshot:
    """Compute or fetch cached Pass-1 `(recalls, ranks, em, f1)` snapshot under `cache_lock`."""
    if pass1_cache is not None:
        with cache_lock if cache_lock is not None else contextlib.nullcontext():
            if (cached := pass1_cache.get(query)) is not None:
                return cached
    eff_q_vec = q_vec
    if eff_q_vec is None:
        q_raw = embed_fn([yc.format_query_for_embedding(query, task_mode)])
        eff_q_vec = yret.normalize_embedding_batch(
            q_raw, expected_rows=1, expected_dim=base_index.dim, label="Pass-1 query"
        )[0]
    p1 = _eval_pass_snapshot(
        base_conn,
        base_index,
        eff_q_vec,
        query,
        gold_docs,
        gold_answers,
        corpus_root=corpus_root,
        wiki_root=base_wiki_root,
        raw_root=raw_root,
        embed_fn=embed_fn,
        task_mode=task_mode,
        qa_lm=qa_lm,
        qa_artifact_path=qa_artifact_path,
        qa_max_iters=qa_max_iters,
        qa_artifact_state=qa_artifact_state,
    )
    if pass1_cache is not None:
        with cache_lock if cache_lock is not None else contextlib.nullcontext():
            return pass1_cache.setdefault(query, p1)
    return p1


def _build_pass2_report(
    p1: PassEvalSnapshot,
    p2: PassEvalSnapshot,
    *,
    gold_docs: Sequence[str] | None,
) -> Pass2DeltaReport:
    p1_recalls, p1_ranks, p1_em, p1_f1 = p1
    p2_recalls, p2_ranks, p2_em, p2_f1 = p2
    delta_recalls = {k: p2_recalls[k] - p1_recalls[k] for k in p1_recalls}
    evicted = sum(
        1 for g, r1 in p1_ranks.items() if r1 is not None and r1 <= 5 and ((r2 := p2_ranks.get(g)) is None or r2 > 5)
    )
    ret_lift = any(delta_recalls[k] > 1e-9 for k in delta_recalls)
    qa_lift = (p1_em is not None and p2_em is not None and p2_em > p1_em + 1e-9) or (
        p1_f1 is not None and p2_f1 is not None and p2_f1 > p1_f1 + 1e-9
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
        zero_lift_bloat=(bool(gold_docs) or (p1_f1 is not None and p2_f1 is not None)) and not ret_lift and not qa_lift,
    )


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
    pass1_cache: dict[str, PassEvalSnapshot] | None = None,
    cache_lock: threading.Lock | None = None,
) -> Pass2DeltaReport:
    """Insert a candidate wiki slip into an isolated overlay index and measure Pass-1 -> Pass-2 deltas."""
    q_raw = embed_fn([yc.format_query_for_embedding(query, task_mode)])
    q_vec = yret.normalize_embedding_batch(q_raw, expected_rows=1, expected_dim=base_index.dim, label="Pass-1 query")[0]

    p1 = get_or_eval_pass1_snapshot(
        base_conn,
        base_index,
        corpus_root,
        embed_fn,
        query=query,
        gold_docs=gold_docs,
        gold_answers=gold_answers,
        base_wiki_root=base_wiki_root,
        raw_root=raw_root,
        task_mode=task_mode,
        qa_lm=qa_lm,
        qa_artifact_path=qa_artifact_path,
        qa_max_iters=qa_max_iters,
        qa_artifact_state=qa_artifact_state,
        pass1_cache=pass1_cache,
        cache_lock=cache_lock,
        q_vec=q_vec,
    )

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
            p2 = _eval_pass_snapshot(
                overlay_conn,
                overlay_index,
                q_vec,
                query,
                gold_docs,
                gold_answers,
                corpus_root=corpus_root,
                wiki_root=overlay_wiki,
                raw_root=raw_root,
                embed_fn=embed_fn,
                task_mode=task_mode,
                qa_lm=qa_lm,
                qa_artifact_path=qa_artifact_path,
                qa_max_iters=qa_max_iters,
                qa_artifact_state=qa_artifact_state,
            )
        finally:
            overlay_conn.close()

    return _build_pass2_report(p1, p2, gold_docs=gold_docs)


def _format_pass2_summary(rep: Pass2DeltaReport, d_r5: float) -> tuple[str, bool]:
    summary = (
        f"P1->P2 R@5={rep.p1_recalls['Recall@5']:.2f}->{rep.p2_recalls['Recall@5']:.2f} ({d_r5:+.2f}), "
        f"R@20={rep.p2_recalls['Recall@20']:.2f}"
    )
    has_qa = rep.p1_f1 is not None and rep.p2_f1 is not None and rep.p1_em is not None and rep.p2_em is not None
    if not has_qa:
        return summary, False
    assert rep.p1_f1 is not None and rep.p2_f1 is not None and rep.p1_em is not None and rep.p2_em is not None
    summary += f", EM={rep.p1_em:.2f}->{rep.p2_em:.2f}, F1={rep.p1_f1:.2f}->{rep.p2_f1:.2f}"
    qa_regressed = (rep.p2_f1 + 1e-9 < rep.p1_f1 or rep.p2_em + 1e-9 < rep.p1_em) and d_r5 <= 1e-9
    return summary, qa_regressed


def score_pass2_report(
    proxy_mean: float,
    size_ok: float,
    slug_ok: float,
    gold_f1: float,
    has_gold_cids: bool,
    rep: Pass2DeltaReport,
    *,
    has_gold_docs: bool,
) -> tuple[float, str]:
    """Score a `Pass2DeltaReport` with eviction, QA regression, and zero-lift bloat gates."""
    d_r5 = rep.delta_recalls["Recall@5"]
    summary, qa_regressed = _format_pass2_summary(rep, d_r5)
    if rep.evicted_top5 > 0 or d_r5 < -1e-9:
        return 0.0, f"{summary}. Evicted {rep.evicted_top5} gold doc(s) from top-5; preserve Pass-1 ranks."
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
