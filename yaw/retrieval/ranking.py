"""Post-diffusion distinct-first pooling, Bernoulli-KL Boolean-lattice reranking, and SearchResult assembly."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from yaw.core import is_wiki_rel_path
from yaw.retrieval.diffusion import rerank_boolean_lattice_with_telemetry
from yaw.retrieval.pointers import dedup_ranked_positions
from yaw.retrieval.rescore import build_lex_incidence, extract_candidate_links
from yaw.retrieval.types import RetrievalIndex, SearchResult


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


def _resolve_total_lex_cov_frac(
    selected_pos: Sequence[int],
    reranked_count: int,
    pool_lex_cov: float | None,
    pool_lex_weights: NDArray[np.float64],
    lex_features: Sequence[tuple[NDArray[np.int32], float]],
) -> float | None:
    if not lex_features:
        return None
    total_lex_nats = sum(w for pts, w in lex_features if pts.size > 0)
    if total_lex_nats <= 0.0:
        return None
    if len(selected_pos) > reranked_count:
        _, sel_weights = build_lex_incidence(selected_pos, lex_features)
        covered_nats = float(sel_weights.sum())
    elif pool_lex_weights.size > 0 and pool_lex_cov is not None:
        covered_nats = pool_lex_cov * float(pool_lex_weights.sum())
    else:
        covered_nats = 0.0
    return min(1.0, max(0.0, covered_nats / total_lex_nats))


def select_ranked_positions_with_telemetry(
    idx: RetrievalIndex,
    post: NDArray[np.float32],
    order: Sequence[int],
    m_pool: int,
    rerank_k: int,
    *,
    q_hat: NDArray[np.float32],
    t_path: float,
    lex_features: Sequence[tuple[NDArray[np.int32], float]] = (),
) -> tuple[tuple[tuple[int, float], ...], int, float | None, float | None]:
    """Run Boolean-lattice 1-bit + lexical set-cover pursuit, returning ranked pairs, count, and telemetry."""
    if not order or rerank_k <= 0:
        return (), 0, None, None
    pool_n = max(1, m_pool) if len(order) > 1 else 1
    pool = list(order[:pool_n])
    lex_mask, lex_weights = build_lex_incidence(pool, lex_features)
    reranked, alpha_rem_sq, pool_lex_cov = rerank_boolean_lattice_with_telemetry(
        idx,
        post,
        pool,
        q_hat=q_hat,
        top_k=rerank_k,
        t_path=t_path,
        lex_mask=lex_mask,
        lex_weights=lex_weights,
    )
    target = min(rerank_k, len(order))
    selected_pos = (
        reranked + list(order[pool_n : pool_n + (target - len(reranked))]) if len(reranked) < target else reranked
    )
    lex_cov_frac = _resolve_total_lex_cov_frac(selected_pos, len(reranked), pool_lex_cov, lex_weights, lex_features)

    ranked_list: list[tuple[int, float]] = []
    prev_sc = math.inf
    for p in selected_pos:
        raw_sc = float(post[p])
        sc = raw_sc if not ranked_list else min(prev_sc - 1e-9, raw_sc)
        prev_sc = sc
        ranked_list.append((int(idx.chunk_ids[p]), sc))
    return tuple(ranked_list), len(selected_pos), alpha_rem_sq, lex_cov_frac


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


def build_search_result(
    idx: RetrievalIndex,
    post: NDArray[np.float32],
    all_q_cos: NDArray[np.float32],
    eligible: NDArray[np.bool_],
    order: Sequence[int],
    m_pool: int,
    *,
    top_k: int,
    rerank_k: int,
    n_eff: int,
    log_bf: float,
    q_hat: NDArray[np.float32],
    t_path: float,
    lex_features: Sequence[tuple[NDArray[np.int32], float]] = (),
    alpha_rem_sq: float | None = None,
    lex_cov_frac: float | None = None,
    top1_cosine: float | None = None,
    include_wiki: bool = True,
) -> SearchResult:
    """Assemble `SearchResult` (`include_wiki=False` filters post-pursuit; `alpha_rem_sq` spans the full pool)."""
    ranked_out, _n_candidates, computed_alpha_rem_sq, computed_lex_cov_frac = select_ranked_positions_with_telemetry(
        idx,
        post,
        order,
        m_pool,
        rerank_k,
        q_hat=q_hat,
        t_path=t_path,
        lex_features=lex_features,
    )
    effective_ranked, deduped = _filter_and_backfill_ranked(
        idx, post, order, ranked_out, limit=top_k + 3, include_wiki=include_wiki
    )
    if not include_wiki and lex_cov_frac is None:
        eff_pos = [p for cid, _ in effective_ranked if (p := idx.pos_of(cid)) is not None]
        computed_lex_cov_frac = _resolve_total_lex_cov_frac(
            eff_pos, 0, None, np.zeros(0, dtype=np.float64), lex_features
        )
    top_entries = deduped[:top_k]
    next_entries = deduped[top_k : top_k + 3]
    top_k_pos = [p for p, _, _ in top_entries]
    next_pos = [p for p, _, _ in next_entries]
    all_elig = n_eff == idx.size
    post_sum = float(post.sum()) if all_elig else float(post[eligible].sum())
    coverage = min(1.0, max(0.0, float(post[top_k_pos].sum() / max(post_sum, 1e-12)))) if top_k_pos else 0.0
    next_candidates = tuple((cid, sc) for _, cid, sc in next_entries)
    links = extract_candidate_links(idx, top_k_pos, next_pos)
    top1_cos = _resolve_top1_cosine(
        idx, all_q_cos, eligible, all_elig=all_elig, include_wiki=include_wiki, top1_cosine=top1_cosine
    )
    return SearchResult(
        ranked=effective_ranked,
        log_bf=log_bf,
        max_chunk_score=effective_ranked[0][1] if effective_ranked else 0.0,
        top1_cosine=top1_cos,
        d_eff=idx.d_eff,
        n_candidates=len(effective_ranked),
        coverage=coverage,
        next_candidates=next_candidates,
        links=links,
        alpha_rem_sq=computed_alpha_rem_sq if alpha_rem_sq is None else alpha_rem_sq,
        lex_cov_frac=computed_lex_cov_frac if lex_cov_frac is None else lex_cov_frac,
    )
