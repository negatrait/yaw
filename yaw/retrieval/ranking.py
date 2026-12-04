"""Post-diffusion distinct-first pooling, real-space explanatory forest fitting, and SearchResult assembly."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from yaw.core import YawRuntimeError, is_wiki_rel_path
from yaw.retrieval.forest import ExplanatoryForest, extract_steered_pool_transitions, fit_explanatory_forest
from yaw.retrieval.pointers import dedup_ranked_positions
from yaw.retrieval.rescore import build_lex_incidence, extract_candidate_links
from yaw.retrieval.slip import sanitize_slip_label
from yaw.retrieval.types import DiffusionOperators, RetrievalIndex, SearchResult

_MAX_QUERY_GAP_TERMS = 6


def order_candidates_distinct_first(
    idx: RetrievalIndex,
    post: NDArray[np.float32],
    all_q_cos: NDArray[np.float32],
    pos_list: NDArray[np.intp] | Sequence[int],
) -> tuple[list[int], int]:
    """Order candidate positions by posterior descending with one representative per document first."""
    pos_arr = np.asarray(pos_list, dtype=np.intp)
    if pos_arr.size == 0:
        return [], 0
    ord_idx = np.lexsort((idx.chunk_ids[pos_arr], -all_q_cos[pos_arr], -post[pos_arr]))
    ordered = pos_arr[ord_idx].tolist()
    seen_docs: set[int] = set()
    first_pass: list[int] = []
    rest_pass: list[int] = []
    pidx = idx.path_idx
    for p in ordered:
        doc_id = int(pidx[p])
        if doc_id not in seen_docs:
            seen_docs.add(doc_id)
            first_pass.append(p)
        else:
            rest_pass.append(p)
    return first_pass + rest_pass, len(first_pass)


def order_rescore_candidates(
    idx: RetrievalIndex,
    post: NDArray[np.float32],
    all_q_cos: NDArray[np.float32],
    pos_list: NDArray[np.intp] | Sequence[int],
    m_pool: int = 0,
    d1_injected: Sequence[int] = (),
) -> tuple[list[int], int]:
    """Order `pos_list` distinct-first while keeping `d1_injected` inside the top `m_pool` window."""
    full_ord, n_dist = order_candidates_distinct_first(idx, post, all_q_cos, pos_list)
    if not d1_injected or m_pool <= 0 or m_pool >= len(full_ord):
        return full_ord, n_dist
    d1_set = frozenset(d1_injected)
    evicted = [p for p in full_ord[m_pool:] if p in d1_set]
    if not evicted:
        return full_ord, n_dist
    prefix_d1 = [p for p in full_ord[:m_pool] if p in d1_set]
    non_d1_keep = max(0, m_pool - len(prefix_d1) - len(evicted))
    kept_prefix: list[int] = []
    bumped: list[int] = []
    non_d1_seen = 0
    for p in full_ord[:m_pool]:
        if p in d1_set:
            kept_prefix.append(p)
        elif non_d1_seen < non_d1_keep:
            kept_prefix.append(p)
            non_d1_seen += 1
        else:
            bumped.append(p)
    tail = bumped + [p for p in full_ord[m_pool:] if p not in d1_set]
    return kept_prefix + evicted + tail, n_dist


def distinct_pool(
    idx: RetrievalIndex,
    post: NDArray[np.float32],
    all_q_cos: NDArray[np.float32],
    eligible: NDArray[np.bool_],
    rerank_k: int,
    n_eff: int,
) -> tuple[list[int], int]:
    """Select an over-fetched distinct-first candidate pool and diversification pool size `m_pool`."""
    all_elig = n_eff == idx.size
    elig_pos = np.arange(idx.size, dtype=np.intp) if all_elig else np.flatnonzero(eligible)
    n_elig_int = int(elig_pos.size)
    m_law = math.ceil(2.0 * math.log(float(n_eff) + 1.0))
    m_target = max(rerank_k, m_law)
    k_pool = min(n_elig_int, max(m_target * 8, 256))
    need_n = min(m_target, n_elig_int)
    post_e = post if all_elig else post[elig_pos]
    while k_pool < n_elig_int:
        sub_idx = np.argpartition(-post_e, k_pool - 1)[:k_pool]
        cands = sub_idx if all_elig else elig_pos[sub_idx]
        order, n_distinct_found = order_candidates_distinct_first(idx, post, all_q_cos, cands)
        p_cut = float(post_e[sub_idx].min())
        if need_n == 0 or (n_distinct_found >= need_n and float(post[order[need_n - 1]]) > p_cut):
            return order, min(n_distinct_found, m_law)
        k_pool = min(n_elig_int, k_pool * 4)
    order, n_distinct_found = order_candidates_distinct_first(idx, post, all_q_cos, elig_pos)
    return order, min(n_distinct_found, m_law)


def _build_monotonic_ranked(
    idx: RetrievalIndex,
    post: NDArray[np.float32],
    positions: Sequence[int],
) -> tuple[tuple[int, float], ...]:
    ranked_list: list[tuple[int, float]] = []
    prev_sc = math.inf
    for p in positions:
        raw_sc = float(post[p])
        sc = raw_sc if not ranked_list else min(prev_sc - 1e-9, raw_sc)
        prev_sc = sc
        ranked_list.append((int(idx.chunk_ids[p]), sc))
    return tuple(ranked_list)


def select_ranked_positions(
    idx: RetrievalIndex,
    post: NDArray[np.float32],
    order: Sequence[int],
    m_pool: int,
    rerank_k: int,
    *,
    q_hat: NDArray[np.float32],
    lex_features: Sequence[tuple[NDArray[np.int32], float]] = (),
    top_k: int | None = None,
    steered_ops: DiffusionOperators | None = None,
    vec_cache: Mapping[int, NDArray[np.float32]] | None = None,
    keff_vecs_by_pos: Mapping[int, NDArray[np.float32]] | None = None,
    include_wiki: bool = True,
) -> tuple[tuple[tuple[int, float], ...], int, ExplanatoryForest | None]:
    """Fit the canonical Sub+Superspace explanatory forest over `pool`, returning ranked pairs and forest output."""
    if not order or rerank_k <= 0 or m_pool <= 0:
        return (), 0, None
    pool_n = min(len(order), max(1, m_pool))
    pool = list(order[:pool_n])
    if not include_wiki and all(is_wiki_rel_path(idx.rel_path_at(p)) for p in pool):
        return _build_monotonic_ranked(idx, post, order[: min(rerank_k, len(order))]), 0, None
    if vec_cache is None or any(p not in vec_cache for p in pool):
        raise YawRuntimeError("CONSISTENCY_ERROR", "Missing dense pool vectors during select_ranked_positions.")
    v_dense = np.vstack([vec_cache[p] for p in pool]).astype(np.float32, copy=False)
    ops_use = steered_ops if steered_ops is not None else idx.diffusion_ops
    if ops_use is not None:
        w_cite, w_pmi, pmi_best_eid = extract_steered_pool_transitions(idx, ops_use, pool)
    else:
        w_cite = np.zeros((pool_n, pool_n), dtype=np.float64)
        w_pmi = np.zeros((pool_n, pool_n), dtype=np.float64)
        pmi_best_eid = np.full((pool_n, pool_n), -1, dtype=np.int32)
    root_idx = (
        0 if include_wiki else next((i for i, p in enumerate(pool) if not is_wiki_rel_path(idx.rel_path_at(p))), 0)
    )
    forest = fit_explanatory_forest(
        idx,
        q_hat,
        pool,
        post,
        v_dense,
        w_cite,
        w_pmi,
        pmi_best_eid,
        build_lex_incidence(pool, lex_features),
        top_k=top_k,
        keff_vecs_by_pos=keff_vecs_by_pos,
        include_wiki=include_wiki,
        root_idx=root_idx,
    )
    target = min(len(order), max(rerank_k, len(forest.selected_pos) + (3 if top_k is None else 0)))
    sel_set = set(forest.selected_pos)
    tail_pool = sorted(
        (p for p in order[: max(pool_n, target)] if p not in sel_set),
        key=lambda p: (-float(post[p]), int(idx.chunk_ids[p])),
    )
    selected_pos = [*forest.selected_pos, *tail_pool][:target]
    return _build_monotonic_ranked(idx, post, selected_pos), forest.explanatory_k, forest


def _filter_and_backfill_ranked(
    idx: RetrievalIndex,
    post: NDArray[np.float32],
    order: Sequence[int],
    ranked_out: tuple[tuple[int, float], ...],
    *,
    limit: int,
    include_wiki: bool,
) -> tuple[tuple[tuple[int, float], ...], tuple[tuple[int, int, float], ...]]:
    if include_wiki:
        return ranked_out, dedup_ranked_positions(idx, ranked_out, limit=limit, include_island=True)
    filtered: list[tuple[int, float]] = [
        (cid, sc)
        for cid, sc in ranked_out
        if (pos := idx.pos_of(cid)) is not None and not is_wiki_rel_path(idx.rel_path_at(pos))
    ]
    deduped = dedup_ranked_positions(idx, filtered, limit=limit, include_island=True)
    if len(deduped) < limit and len(order) > len(ranked_out):
        seen_cids = {cid for cid, _ in filtered}
        prev_sc = filtered[-1][1] if filtered else 1.0
        for p in order:
            if is_wiki_rel_path(idx.rel_path_at(p)):
                continue
            cid = int(idx.chunk_ids[p])
            if cid in seen_cids:
                continue
            sc = min(max(0.0, prev_sc - 1e-9), float(post[p]))
            filtered.append((cid, sc))
            seen_cids.add(cid)
            prev_sc = sc
            if len(filtered) >= limit:
                deduped = dedup_ranked_positions(idx, filtered, limit=limit, include_island=True)
                if len(deduped) >= limit:
                    break
        deduped = dedup_ranked_positions(idx, filtered, limit=limit, include_island=True)
    return tuple(filtered), deduped


def _resolve_top1_cosine(
    idx: RetrievalIndex,
    all_q_cos: NDArray[np.float32],
    eligible: NDArray[np.bool_],
    *,
    all_elig: bool,
    include_wiki: bool,
    top1_cosine: float | None,
) -> float:
    if top1_cosine is not None:
        return top1_cosine
    if include_wiki:
        return float(all_q_cos.max()) if all_elig else float(all_q_cos[eligible].max())
    prim = np.fromiter(
        (not is_wiki_rel_path(idx.rel_path_at(i)) for i in range(idx.size)), dtype=np.bool_, count=idx.size
    )
    if not all_elig:
        prim &= eligible
    return float(all_q_cos[prim].max()) if bool(prim.any()) else 0.0


def _partition_anchor_coverage(
    top_k_set: set[int],
    anchor_postings: Sequence[tuple[str, NDArray[np.int32]]],
) -> tuple[set[str], set[str], list[str]]:
    covered_terms: set[str] = set()
    covered_tokens: set[str] = set()
    uncovered_raw: list[str] = []
    for term, pts in anchor_postings:
        if pts.size == 0 or not (clean := sanitize_slip_label(term)):
            continue
        if any(int(p) in top_k_set for p in pts):
            covered_terms.add(clean)
            covered_tokens.update(clean.casefold().split())
        else:
            uncovered_raw.append(clean)
    return covered_terms, covered_tokens, uncovered_raw


def _extract_query_gaps(
    top_k_pos: Sequence[int],
    anchor_postings: Sequence[tuple[str, NDArray[np.int32]]],
    absent_terms: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    covered_terms, covered_tokens, uncovered_raw = _partition_anchor_coverage(set(top_k_pos), anchor_postings)
    uncovered_out: list[str] = []
    for clean in uncovered_raw:
        if clean not in covered_terms and clean not in uncovered_out:
            uncovered_out.append(clean)
            if len(uncovered_out) >= _MAX_QUERY_GAP_TERMS:
                break
    absent_out: list[str] = []
    for term in absent_terms:
        clean = sanitize_slip_label(term)
        if clean and clean not in covered_terms and clean.casefold() not in covered_tokens and clean not in absent_out:
            absent_out.append(clean)
            if len(absent_out) >= _MAX_QUERY_GAP_TERMS:
                break
    return tuple(uncovered_out), tuple(absent_out)


def _partition_top_and_next(
    idx: RetrievalIndex,
    deduped: tuple[tuple[int, int, float], ...],
    forest: ExplanatoryForest | None,
    eff_k: int,
    has_ranked: bool,
) -> tuple[tuple[tuple[int, int, float], ...], tuple[tuple[int, int, float], ...]]:
    if forest is not None and forest.saturated and has_ranked:
        selected_cids = {int(idx.chunk_ids[p]) for p in forest.selected_pos}
        if top_entries := tuple(e for e in deduped if e[1] in selected_cids)[:eff_k]:
            top_cids = {e[1] for e in top_entries}
            return top_entries, tuple(e for e in deduped if e[1] not in top_cids)[:3]
    return deduped[:eff_k], deduped[eff_k : eff_k + 3]


def _merge_forest_links(
    idx: RetrievalIndex,
    forest: ExplanatoryForest | None,
    top_k_pos: Sequence[int],
    next_pos: Sequence[int],
    *,
    post: NDArray[np.float32] | None = None,
) -> tuple[tuple[Literal["cite", "pmi"], int, int, str], ...]:
    base_links = extract_candidate_links(idx, top_k_pos, next_pos, post=post)
    if forest is None or not forest.forest_links:
        return base_links
    clean_forest: list[tuple[Literal["cite", "pmi"], int, int, str]] = []
    for kind, src, dst, raw_lbl in forest.forest_links:
        if kind == "cite":
            clean_forest.append((kind, src, dst, ""))
        elif clean := sanitize_slip_label(raw_lbl):
            clean_forest.append((kind, src, dst, clean))
    return tuple(dict.fromkeys([*clean_forest, *base_links]))


def build_search_result(
    idx: RetrievalIndex,
    post: NDArray[np.float32],
    all_q_cos: NDArray[np.float32],
    eligible: NDArray[np.bool_],
    order: Sequence[int],
    m_pool: int,
    *,
    top_k: int | None,
    rerank_k: int,
    n_eff: int,
    log_bf: float,
    q_hat: NDArray[np.float32],
    lex_features: Sequence[tuple[NDArray[np.int32], float]] = (),
    top1_cosine: float | None = None,
    include_wiki: bool = True,
    anchor_postings: Sequence[tuple[str, NDArray[np.int32]]] = (),
    absent_terms: Sequence[str] = (),
    steered_ops: DiffusionOperators | None = None,
    vec_cache: Mapping[int, NDArray[np.float32]] | None = None,
    keff_vecs_by_pos: Mapping[int, NDArray[np.float32]] | None = None,
) -> SearchResult:
    """Assemble `SearchResult` (`include_wiki=False` excludes wiki inside the forest) with query lexical gaps."""
    ranked_out, forest_k, forest = select_ranked_positions(
        idx,
        post,
        order,
        m_pool,
        rerank_k,
        q_hat=q_hat,
        lex_features=lex_features,
        top_k=top_k,
        steered_ops=steered_ops,
        vec_cache=vec_cache,
        keff_vecs_by_pos=keff_vecs_by_pos,
        include_wiki=include_wiki,
    )
    if forest is not None and ranked_out:
        eff_k = max(1, forest_k)
    elif top_k is not None:
        eff_k = top_k
    elif ranked_out:
        eff_k = min(m_pool, len(order))
    else:
        eff_k = 0
    if top_k is not None and eff_k > 0:
        eff_k = min(eff_k, top_k)
    effective_ranked, deduped = _filter_and_backfill_ranked(
        idx, post, order, ranked_out, limit=(eff_k + 3 if eff_k > 0 else 0), include_wiki=include_wiki
    )
    top_entries, next_entries = _partition_top_and_next(idx, deduped, forest, eff_k, bool(ranked_out))
    top_k_pos = [p for p, _, _ in top_entries]
    next_pos = [p for p, _, _ in next_entries]
    all_elig = n_eff == idx.size
    post_sum = float(post.sum()) if all_elig else float(post[eligible].sum())
    coverage = min(1.0, max(0.0, float(post[top_k_pos].sum() / max(post_sum, 1e-12)))) if top_k_pos else 0.0
    uncovered_out, absent_out = _extract_query_gaps(top_k_pos, anchor_postings, absent_terms)
    return SearchResult(
        ranked=effective_ranked,
        log_bf=log_bf,
        max_chunk_score=effective_ranked[0][1] if effective_ranked else 0.0,
        top1_cosine=_resolve_top1_cosine(
            idx, all_q_cos, eligible, all_elig=all_elig, include_wiki=include_wiki, top1_cosine=top1_cosine
        ),
        d_eff=idx.d_eff,
        n_candidates=len(effective_ranked),
        coverage=coverage,
        next_candidates=tuple((cid, sc) for _, cid, sc in next_entries),
        links=_merge_forest_links(idx, forest, top_k_pos, next_pos, post=post),
        uncovered_terms=uncovered_out,
        absent_terms=absent_out,
        explanatory_k=len(top_entries),
    )
