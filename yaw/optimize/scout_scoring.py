"""Static Scout card scoring primitives: Shannon DF bridge, query capture, graph edges, and feedback."""

from __future__ import annotations

import math
import re
import sqlite3
import threading
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import yaw.core as yc
import yaw.retrieval as yret

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

_U61_TOK_RE = re.compile(r"[^\W_]+")


def scout_graph_edge_and_targets(
    index: yret.RetrievalIndex,
    gold_docs: Sequence[str] | None,
    source_titles: Mapping[int, str] | None,
    gold_chunk_ids: Sequence[int],
    cited_body: str,
    related_part: str,
) -> tuple[float, list[str]]:
    """Measure target H1 graph-edge recall across Scout card body and `skos:related` metadata."""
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


def compute_shannon_vocab_bridge(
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
    """Measure length-invariant Shannon DF vocabulary bridge from `clean_pref` + `alt_labels` to gold terms."""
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
        all_cos, _ = yret.compute_query_cosines_with_probed(index, q_hat, elig=corpus_mask, n_eff=int(corpus_pos.size))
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


def compute_query_capture(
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
    """Measure query-card Beta log-BF capture ratio against top-5 primary corpus chunks."""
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


def compute_src_f1(
    inline_ids: Sequence[int],
    gold_cids: Sequence[int],
    gold_doc_groups: Sequence[Sequence[int]] | None = None,
) -> float:
    """Compute document-group or chunk-level citation F1 for a Scout card."""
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


def _src_citation_feedback(
    inline_ids: Sequence[int], gold_cids: Sequence[int], gold_doc_groups: Sequence[Sequence[int]] | None
) -> list[str]:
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
    out: list[str] = []
    if missed_docs:
        out.append(f"Missed {missed_docs} gold document(s); dig with tools and cite their [chunk_id=<int>] markers.")
    elif not groups and (missing_cids := sorted(set(gold_cids) - cset)):
        out.append(f"Cite missing gold [chunk_id=<int>] markers ({missing_cids}).")
    if distractors:
        out.append(f"Remove distractor [chunk_id=<int>] citation(s) {distractors}.")
    return out


def scout_feedback_notes(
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
    """Format diagnostic reflective feedback for an evaluated Scout card prediction."""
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
        notes.extend(_src_citation_feedback(inline_ids, gold_cids, gold_doc_groups))
    if slug_ok == 0.0:
        notes.append(f"Choose a slug distinct from existing_slugs ({clean_slug!r} collides).")
    return " ".join(notes)
