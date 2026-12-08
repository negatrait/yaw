"""Frontier pooling, Boolean-lattice reranking, link extraction, gap attribution, and SearchResult assembly."""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from yaw.core import YawRuntimeError, is_wiki_rel_path
from yaw.retrieval.diffusion import fetch_point_vectors
from yaw.retrieval.geometry import rotate_vectors
from yaw.retrieval.pointers import chunk_dedup_span, dedup_ranked_positions
from yaw.retrieval.slip import sanitize_slip_label
from yaw.retrieval.types import (
    CitationGraph,
    RetrievalIndex,
    SearchResult,
    resolve_nonwiki_mask,
)

type _LinkTuple = tuple[Literal["cite", "pmi"], int, int, str]
type _F32 = NDArray[np.float32]
type _F64 = NDArray[np.float64]
type _I32 = NDArray[np.int32]
type _Bool = NDArray[np.bool_]

_MAX_QUERY_GAP_TERMS = 6
_ADAPTIVE_CUTOFF_CAP = 20


def select_frontier_positions(
    idx: RetrievalIndex,
    scores: _F32,
    elig_pos: NDArray[np.intp],
    k_take: int,
    *,
    all_elig: bool = False,
) -> list[int]:
    """Select top `k_take` eligible chunk positions deterministically (`score desc, chunk_id asc`)."""
    n_elig = int(elig_pos.size)
    if n_elig == 0 or k_take <= 0:
        return []
    if k_take >= n_elig:
        cand = elig_pos
    else:
        el_scores = scores if all_elig else scores[elig_pos]
        part = np.argpartition(-el_scores, k_take - 1)[:k_take]
        cut = float(el_scores[part].min())
        cand = elig_pos[el_scores >= cut]
    ord_idx = np.lexsort((idx.chunk_ids[cand], -scores[cand]))
    return [int(p) for p in cand[ord_idx[:k_take]].tolist()]


def select_distinct_or_top_frontier(
    idx: RetrievalIndex,
    scores: _F32,
    elig_pos: NDArray[np.intp],
    m_target: int,
    *,
    all_elig: bool = False,
) -> list[int]:
    """Select up to `m_target` eligible positions prioritizing one top chunk per document first."""
    n_elig = int(elig_pos.size)
    if n_elig == 0 or m_target <= 0:
        return []
    k_take = min(
        n_elig,
        max(
            m_target * max(2, math.ceil(0.5 * math.log(float(max(2, n_elig)) + 1.0))),
            math.ceil(2.0 * math.sqrt(float(n_elig))),
        ),
    )
    over = select_frontier_positions(idx, scores, elig_pos, k_take, all_elig=all_elig)
    seen_docs: set[int] = set()
    first_pass: list[int] = []
    rest_pass: list[int] = []
    pidx = idx.path_idx
    for p in over:
        d = int(pidx[p])
        if d not in seen_docs:
            seen_docs.add(d)
            first_pass.append(p)
        else:
            rest_pass.append(p)
    return (first_pass + rest_pass)[: min(m_target, n_elig)]


def order_candidates_distinct_first(
    idx: RetrievalIndex,
    post: _F32,
    all_q_cos: _F32,
    pos_list: NDArray[np.intp] | Sequence[int],
) -> tuple[list[int], int]:
    """Order candidate positions by `(post desc, cos desc, chunk_id asc)` with one chunk per doc first."""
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


def distinct_pool(
    idx: RetrievalIndex,
    post: _F32,
    all_q_cos: _F32,
    eligible: _Bool,
    rerank_k: int,
    n_eff: int,
) -> tuple[list[int], int]:
    """Partition `eligible` positions to guarantee `m_law` distinct documents in the Stage-III pool."""
    all_elig = bool(np.all(eligible))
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


def build_lex_incidence(pool: Sequence[int], lex_features: Sequence[tuple[_I32, float]]) -> tuple[_Bool, _F64]:
    """Build `(len(pool), n_active_features)` boolean lexical incidence matrix and feature weights."""
    if not pool or not lex_features:
        return np.zeros((len(pool), 0), dtype=np.bool_), np.zeros(0, dtype=np.float64)
    pool_i32 = np.asarray(pool, dtype=np.int32)
    cols: list[_Bool] = []
    weights: list[float] = []
    for pts, weight in lex_features:
        if pts.size > 0:
            ins = np.searchsorted(pts, pool_i32)
            hit = (ins < pts.size) & (pts[np.minimum(ins, pts.size - 1)] == pool_i32)
            if bool(hit.any()):
                cols.append(hit)
                weights.append(weight)
    if not cols:
        return np.zeros((len(pool), 0), dtype=np.bool_), np.zeros(0, dtype=np.float64)
    return np.column_stack(cols).astype(np.bool_, copy=False), np.asarray(weights, dtype=np.float64)


def compute_lattice_bern_kl_nats(m_signed: _F64, s_vec: _F64, cov_sem: _Bool, d_eff: float, dim: int) -> _F64:
    """Compute vectorized Bernoulli-KL semantic novelty gain in nats over uncovered rotated 1-bit signs."""
    uncov = ~cov_sem
    if not bool(uncov.any()):
        return np.zeros(m_signed.shape[0], dtype=np.float64)
    w_uncov = np.where(uncov, s_vec, 0.0)
    e_rem = float(w_uncov @ w_uncov)
    if e_rem <= 1e-12:
        return np.zeros(m_signed.shape[0], dtype=np.float64)
    pos_ex = np.maximum(0.0, m_signed @ w_uncov)
    return (2.0 * (pos_ex * pos_ex) / e_rem) * (d_eff / float(dim))


@dataclass(slots=True)
class _LexPursuitState:
    lex_b: _Bool
    lex_w: _F64
    total_lex: float
    uncov_nats: _F64
    lex_u64_arr: NDArray[np.uint64]
    active_mask: int
    cov_arr: _Bool | None
    saturated: bool
    cov_mask: int = 0
    cov_nats: float = 0.0


def _init_lex_pursuit(lex_mask: _Bool | None, lex_weights: _F64 | None) -> _LexPursuitState | None:
    if lex_mask is None or lex_weights is None or lex_weights.size == 0:
        return None
    lex_b, lex_w = np.asarray(lex_mask, dtype=np.bool_), np.asarray(lex_weights, dtype=np.float64)
    total_lex, n_feat = float(lex_w.sum()), lex_w.size
    uncov_nats = lex_b.astype(np.float64) @ lex_w
    if n_feat <= 64:
        lex_u64_arr = lex_b.astype(np.uint64) @ (np.uint64(1) << np.arange(n_feat, dtype=np.uint64))
        active_mask = int(np.bitwise_or.reduce(lex_u64_arr))
        return _LexPursuitState(lex_b, lex_w, total_lex, uncov_nats, lex_u64_arr, active_mask, None, active_mask == 0)
    return _LexPursuitState(
        lex_b, lex_w, total_lex, uncov_nats, np.zeros(0, dtype=np.uint64), 0, np.zeros(n_feat, dtype=np.bool_), False
    )


def _advance_lex_pursuit(state: _LexPursuitState, best: int, *, update_uncov: bool) -> None:
    if state.saturated:
        return
    if state.cov_arr is None:
        if not (newly := int(state.lex_u64_arr[best]) & ~state.cov_mask):
            return
        state.cov_mask |= newly
        state.saturated = state.cov_mask == state.active_mask
        tmp = newly
        while tmp:
            lsb = tmp & -tmp
            bit = lsb.bit_length() - 1
            w_b = float(state.lex_w[bit])
            state.cov_nats += w_b
            if update_uncov and not state.saturated:
                state.uncov_nats[state.lex_b[:, bit]] -= w_b
            tmp ^= lsb
        if update_uncov and not state.saturated:
            uncov_mask = np.uint64(state.active_mask & ~state.cov_mask)
            state.uncov_nats[(state.lex_u64_arr & uncov_mask) == 0] = 0.0
            np.maximum(0.0, state.uncov_nats, out=state.uncov_nats)
        return
    newly_mask = state.lex_b[best] & ~state.cov_arr
    if not bool(newly_mask.any()):
        return
    state.cov_arr |= newly_mask
    state.cov_nats += float(state.lex_w[newly_mask].sum())
    uncov = ~state.cov_arr
    state.saturated = not bool(uncov.any())
    if not state.saturated and update_uncov:
        state.uncov_nats = state.lex_b[:, uncov].astype(np.float64) @ state.lex_w[uncov]


def _select_best_candidate(gains: _F64, cids: NDArray[np.int64]) -> int:
    best = int(gains.argmax())
    max_gain = float(gains[best])
    if not math.isfinite(max_gain):
        raise YawRuntimeError("CONSISTENCY_ERROR", "Non-finite gain during rerank_boolean_lattice_with_telemetry.")
    if int(np.count_nonzero(gains == max_gain)) > 1:
        cands = np.flatnonzero(gains == max_gain)
        return int(cands[np.argmin(cids[cands])])
    return best


def _should_stop_adaptive(
    log_p_avail: _F64,
    lex_state: _LexPursuitState | None,
    active_sem_mask: _Bool | None,
    cov_sem: _Bool,
) -> bool:
    if not bool(np.isfinite(log_p_avail).any()):
        return True
    lex_sat = lex_state is None or bool(lex_state.saturated)
    if lex_sat and active_sem_mask is not None:
        return not bool(np.any(active_sem_mask & ~cov_sem))
    return False


def _prepare_lattice_pool(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    pool_list: list[int],
    cache: dict[int, _F32],
    *,
    strict: bool,
    lex_mask: _Bool | None,
    lex_weights: _F64 | None,
    lex_state: _LexPursuitState | None,
) -> tuple[list[int], _LexPursuitState | None]:
    fetch_point_vectors(conn, idx, pool_list, cache, strict=strict)
    if strict or all(p in cache for p in pool_list):
        return pool_list, lex_state
    avail_idx = [i for i, p in enumerate(pool_list) if p in cache]
    if not avail_idx:
        return [], lex_state
    next_pool = [pool_list[i] for i in avail_idx]
    next_lex = (
        _init_lex_pursuit(lex_mask[avail_idx], lex_weights)
        if lex_mask is not None and lex_weights is not None
        else lex_state
    )
    return next_pool, next_lex


def _seed_lattice_prefix(
    pool_list: list[int],
    k_sel: int,
    prefix_pos: Sequence[int],
    m_bool: _Bool,
    cov_sem: _Bool,
    log_p_avail: _F64,
    lex_state: _LexPursuitState | None,
) -> list[int]:
    if not prefix_pos:
        return []
    pos_to_i = {int(p): i for i, p in enumerate(pool_list)}
    selected: list[int] = []
    seen_i: set[int] = set()
    for p in prefix_pos:
        if (i := pos_to_i.get(int(p))) is None or i in seen_i:
            continue
        seen_i.add(i)
        log_p_avail[i] = -math.inf
        selected.append(int(pool_list[i]))
        cov_sem |= m_bool[i]
        more_steps = len(selected) < k_sel
        if lex_state is not None:
            _advance_lex_pursuit(lex_state, i, update_uncov=more_steps)
        if not more_steps:
            break
    return selected


def _run_lattice_pursuit_loop(
    pool_list: list[int],
    k_sel: int,
    m_bool: _Bool,
    m_signed: _F64,
    s_vec: _F64,
    cov_sem: _Bool,
    log_p_avail: _F64,
    cids: NDArray[np.int64],
    d_eff_f: float,
    dim: int,
    inv_t: float,
    lex_state: _LexPursuitState | None,
    active_sem_mask: _Bool | None,
    *,
    prefix_pos: Sequence[int] = (),
    adaptive_cutoff: bool,
) -> list[int]:
    m = len(pool_list)
    selected = _seed_lattice_prefix(pool_list, k_sel, prefix_pos, m_bool, cov_sem, log_p_avail, lex_state)
    i_part = np.empty(m, dtype=np.float64)
    gains = np.empty(m, dtype=np.float64)
    for step in range(len(selected), k_sel):
        if step == 0:
            best = 0
        else:
            if adaptive_cutoff and _should_stop_adaptive(log_p_avail, lex_state, active_sem_mask, cov_sem):
                break
            if not bool(np.isfinite(log_p_avail).any()):
                break
            if lex_state is not None and not lex_state.saturated:
                i_part[:] = lex_state.uncov_nats
            else:
                i_part.fill(0.0)
            i_part += compute_lattice_bern_kl_nats(m_signed, s_vec, cov_sem, d_eff_f, dim)
            np.multiply(i_part, inv_t, out=gains)
            gains += log_p_avail
            best = _select_best_candidate(gains, cids)

        log_p_avail[best] = -math.inf
        selected.append(int(pool_list[best]))
        cov_sem |= m_bool[best]
        more_steps = step + 1 < k_sel
        if lex_state is not None:
            _advance_lex_pursuit(lex_state, best, update_uncov=more_steps)
        if not more_steps:
            break
    return selected


# Stage-III E1e Boolean-lattice pursuit derives 1-bit signs purely in RAM from `<f2>` `v_pool`
# (rotated isotropically by `idx.rotator`), combining `uint64` lexical cover + Bernoulli-KL
# semantic novelty + `a_hyper * inv_t`. When `prefix_pos` is provided (from `run_sheaf_forest`),
# those explanatory consensus positions seed `selected` and covered bits before conditioned pursuit.
# Under `adaptive_cutoff=True` (`top_k=None`, `lat_full`), selection stops once every active lexical
# feature and reachable 1-bit sign in the pool is covered (capped at `_ADAPTIVE_CUTOFF_CAP = 20`).
def rerank_boolean_lattice_with_telemetry(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    post: _F32,
    pool: Sequence[int],
    cache: dict[int, _F32],
    *,
    q_hat: _F32,
    top_k: int,
    t_path: float,
    lex_mask: _Bool | None = None,
    lex_weights: _F64 | None = None,
    a_hyper: _F32 | None = None,
    prefix_pos: Sequence[int] = (),
    adaptive_cutoff: bool = False,
    strict: bool = True,
) -> tuple[list[int], float, float | None]:
    """Run Boolean-lattice 1-bit + lexical set-cover pursuit deriving 1-bit signs in RAM from `<f2>` `v_pool`."""
    if idx.rotator is None:
        raise YawRuntimeError("CONSISTENCY_ERROR", "RetrievalIndex missing orthogonal rotator.")
    q32 = np.asarray(q_hat, dtype=np.float32).ravel()
    if q32.shape[0] != idx.dim or not bool(np.all(np.isfinite(q32))):
        raise YawRuntimeError("CONSISTENCY_ERROR", "Non-finite query vector in rerank_boolean_lattice_with_telemetry.")
    q_rot = rotate_vectors(idx.rotator, q32)
    b_q, s_vec = q_rot >= 0.0, np.abs(q_rot).astype(np.float64)
    lex_state = _init_lex_pursuit(lex_mask, lex_weights)
    cov_sem = np.zeros(idx.dim, dtype=bool)
    raw_pool = list(pool)
    k_raw = min(_ADAPTIVE_CUTOFF_CAP, len(raw_pool)) if adaptive_cutoff else min(top_k, len(raw_pool))
    pool_list, lex_state = (
        _prepare_lattice_pool(
            conn,
            idx,
            raw_pool,
            cache,
            strict=strict,
            lex_mask=lex_mask,
            lex_weights=lex_weights,
            lex_state=lex_state,
        )
        if k_raw > 0
        else ([], lex_state)
    )
    k_sel = min(_ADAPTIVE_CUTOFF_CAP, len(pool_list)) if adaptive_cutoff else min(top_k, len(pool_list))
    if k_sel <= 0:
        has_lex = lex_state is not None and lex_state.total_lex > 0.0
        return [], float(s_vec @ s_vec), (0.0 if has_lex else None)

    pool_arr = np.asarray(pool_list, dtype=np.intp)
    v_pool = np.vstack([cache[p] for p in pool_list]).astype(np.float32, copy=False)
    b_pool = rotate_vectors(idx.rotator, v_pool) >= 0.0
    m_bool = b_pool == b_q[None, :]
    m_signed = m_bool.astype(np.float64) - 0.5
    inv_t = 1.0 / max(float(t_path), 1e-12)
    log_p_avail = np.log(np.maximum(post[pool_arr].astype(np.float64), 1e-30))
    if a_hyper is not None:
        log_p_avail = log_p_avail + a_hyper[pool_arr].astype(np.float64) * inv_t
    active_sem_mask = np.bitwise_or.reduce(m_bool, axis=0) if adaptive_cutoff else None
    selected = _run_lattice_pursuit_loop(
        pool_list,
        k_sel,
        m_bool,
        m_signed,
        s_vec,
        cov_sem,
        log_p_avail,
        idx.chunk_ids[pool_arr],
        float(idx.d_eff),
        idx.dim,
        inv_t,
        lex_state,
        active_sem_mask,
        prefix_pos=prefix_pos,
        adaptive_cutoff=adaptive_cutoff,
    )
    w_rem = s_vec[~cov_sem]
    alpha_rem_sq = float(w_rem @ w_rem)
    has_lex = lex_state is not None and lex_state.total_lex > 0.0
    cov_frac = min(1.0, max(0.0, lex_state.cov_nats / lex_state.total_lex)) if has_lex and lex_state else None
    return selected, alpha_rem_sq, cov_frac


def _backfill_ranked_entries(
    idx: RetrievalIndex,
    post: _F32,
    order: Sequence[int],
    base_ranked: Sequence[tuple[int, float]],
    base_deduped: Sequence[tuple[int, int, float]],
    *,
    need_dedup: int,
    include_wiki: bool,
) -> tuple[tuple[tuple[int, float], ...], tuple[tuple[int, int, float], ...]]:
    if len(base_deduped) >= need_dedup or not order:
        return tuple(base_ranked), tuple(base_deduped)
    entries = list(base_ranked)
    deduped = list(base_deduped)
    seen_cids = {cid for cid, _ in entries}
    seen_spans = {chunk_dedup_span(idx, p, include_island=True) for p, _, _ in deduped}
    prev_sc = entries[-1][1] if entries else 0.0
    for p in order:
        if not include_wiki and is_wiki_rel_path(idx.rel_path_at(p)):
            continue
        cid = int(idx.chunk_ids[p])
        if cid in seen_cids:
            continue
        sc = float(post[p]) if not entries else min(prev_sc - 1e-9, float(post[p]))
        entries.append((cid, sc))
        seen_cids.add(cid)
        prev_sc = sc
        span = chunk_dedup_span(idx, p, include_island=True)
        if span not in seen_spans:
            seen_spans.add(span)
            deduped.append((p, cid, sc))
            if len(deduped) >= need_dedup:
                break
    return tuple(entries), tuple(deduped)


def _filter_and_backfill_ranked(
    idx: RetrievalIndex,
    post: _F32,
    order: Sequence[int],
    ranked_out: tuple[tuple[int, float], ...],
    *,
    limit: int,
    include_wiki: bool,
) -> tuple[tuple[tuple[int, float], ...], tuple[tuple[int, int, float], ...]]:
    if include_wiki:
        return ranked_out, dedup_ranked_positions(idx, ranked_out, limit=limit, include_island=True)
    filtered = [
        (cid, sc)
        for cid, sc in ranked_out
        if (pos := idx.pos_of(cid)) is not None and not is_wiki_rel_path(idx.rel_path_at(pos))
    ]
    deduped = dedup_ranked_positions(idx, filtered, limit=limit, include_island=True)
    return _backfill_ranked_entries(idx, post, order, filtered, deduped, need_dedup=limit, include_wiki=False)


def _collect_next_entries(
    idx: RetrievalIndex,
    post: _F32,
    order: Sequence[int],
    effective_ranked: tuple[tuple[int, float], ...],
    deduped: tuple[tuple[int, int, float], ...],
    n_top: int,
    *,
    include_wiki: bool,
) -> tuple[tuple[int, int, float], ...]:
    if n_top <= 0:
        return ()
    tail = deduped[n_top : n_top + 3]
    if len(tail) >= 3:
        return tail
    _, ext_dedup = _backfill_ranked_entries(
        idx, post, order, effective_ranked, deduped, need_dedup=n_top + 3, include_wiki=include_wiki
    )
    return ext_dedup[n_top : n_top + 3]


def _best_doc_chunk_pos(cg: CitationGraph, doc_idx: int, scores: NDArray[np.float32] | None) -> int | None:
    if doc_idx < 0 or doc_idx + 1 >= int(cg.dc_indptr.size):
        return None
    start, end = int(cg.dc_indptr[doc_idx]), int(cg.dc_indptr[doc_idx + 1])
    if end <= start:
        return None
    positions = cg.dc_indices[start:end]
    if scores is None:
        return int(positions[0])
    valid = [int(p) for p in positions if 0 <= int(p) < int(scores.size)]
    return max(valid, key=lambda p: (float(scores[p]), -p)) if valid else int(positions[0])


def _collect_cite_links(
    idx: RetrievalIndex,
    cg: CitationGraph,
    top_k_pos: Sequence[int],
    cand_pos: Sequence[int],
    pos_to_cid: Mapping[int, int],
    pos_to_doc: Mapping[int, int],
    scores: NDArray[np.float32] | None,
) -> list[_LinkTuple]:
    doc_best: dict[int, int] = {}
    for p in cand_pos:
        doc_best.setdefault(pos_to_doc[p], p)
    top_wiki = {u for u in top_k_pos if is_wiki_rel_path(idx.rel_path_at(u))}
    seen: set[tuple[int, int]] = set()
    links: list[_LinkTuple] = []
    for u in cand_pos:
        src_doc, src_cid = pos_to_doc[u], pos_to_cid[u]
        for di in cg.fx[int(cg.fi[u]) : int(cg.fi[u + 1])].tolist():
            if di == src_doc:
                continue
            v = doc_best.get(di)
            if v is None and u in top_wiki:
                v = _best_doc_chunk_pos(cg, di, scores)
            if v is None or v == u:
                continue
            key = (src_cid, pos_to_cid.get(v, int(idx.chunk_ids[v])))
            if key not in seen:
                seen.add(key)
                links.append(("cite", key[0], key[1], ""))
    return links


def _pair_pmi_link(
    cg: CitationGraph,
    cand_pos: Sequence[int],
    terms_by_rank: Sequence[set[int]],
    pos_to_cid: Mapping[int, int],
    pos_to_doc: Mapping[int, int],
    rank_u: int,
    best_key: tuple[int, str, int, int] | None,
    best_link: _LinkTuple | None,
) -> tuple[tuple[int, str, int, int] | None, _LinkTuple | None]:
    u = cand_pos[rank_u]
    doc_u, terms_u = pos_to_doc[u], terms_by_rank[rank_u]
    for rank_v in range(rank_u + 1, len(cand_pos)):
        v = cand_pos[rank_v]
        if pos_to_doc[v] == doc_u:
            continue
        for eid in terms_u & terms_by_rank[rank_v]:
            if not (clean_term := sanitize_slip_label(cg.pmi_terms[eid])):
                continue
            cand_key = (int(cg.pmi_indptr[eid + 1] - cg.pmi_indptr[eid]), clean_term, rank_u, rank_v)
            if best_key is None or cand_key < best_key:
                best_key, best_link = cand_key, ("pmi", pos_to_cid[u], pos_to_cid[v], clean_term)
    return best_key, best_link


def find_rarest_pmi_link(
    cg: CitationGraph, cand_pos: Sequence[int], pos_to_cid: Mapping[int, int], pos_to_doc: Mapping[int, int]
) -> _LinkTuple | None:
    """Find the globally rarest cross-document PMI link among `cand_pos`."""
    if not cg.pmi_terms or cg.cpmi_indices.size == 0:
        return None
    terms_by_rank = [
        set(cg.cpmi_indices[int(cg.cpmi_indptr[u]) : int(cg.cpmi_indptr[u + 1])].tolist()) for u in cand_pos
    ]
    best_key: tuple[int, str, int, int] | None = None
    best_link: _LinkTuple | None = None
    for rank_u in range(len(cand_pos)):
        if terms_by_rank[rank_u]:
            best_key, best_link = _pair_pmi_link(
                cg, cand_pos, terms_by_rank, pos_to_cid, pos_to_doc, rank_u, best_key, best_link
            )
    return best_link


def _doc_sibling_pmi_link(idx: RetrievalIndex, cg: CitationGraph, cand_pos: Sequence[int]) -> _LinkTuple | None:
    if not cg.pmi_terms or cg.cpmi_indices.size == 0:
        return None
    docs = dict.fromkeys(int(idx.path_idx[p]) for p in cand_pos)
    sibs = [
        sib
        for d in docs
        if d + 1 < int(cg.dc_indptr.size)
        for sib in cg.dc_indices[int(cg.dc_indptr[d]) : int(cg.dc_indptr[d + 1])].tolist()
    ]
    exp_pos = list(dict.fromkeys([*cand_pos, *sibs]))
    if len(exp_pos) == len(cand_pos):
        return None
    return find_rarest_pmi_link(
        cg, exp_pos, {p: int(idx.chunk_ids[p]) for p in exp_pos}, {p: int(idx.path_idx[p]) for p in exp_pos}
    )


def extract_candidate_links(
    idx: RetrievalIndex,
    top_k_pos: Sequence[int],
    next_pos: Sequence[int],
    *,
    scores: NDArray[np.float32] | None = None,
) -> tuple[_LinkTuple, ...]:
    """Extract cross-document citation and rarest PMI links across top-k and next candidates."""
    cand_pos = [*top_k_pos, *next_pos]
    if len(cand_pos) < 2 or idx.citation_graph is None:
        return ()
    pos_to_cid = {p: int(idx.chunk_ids[p]) for p in cand_pos}
    pos_to_doc = {p: int(idx.path_idx[p]) for p in cand_pos}
    links = _collect_cite_links(idx, idx.citation_graph, top_k_pos, cand_pos, pos_to_cid, pos_to_doc, scores)
    if (pmi_link := find_rarest_pmi_link(idx.citation_graph, cand_pos, pos_to_cid, pos_to_doc)) is not None:
        links.append(pmi_link)
    elif not links and (sib_pmi := _doc_sibling_pmi_link(idx, idx.citation_graph, cand_pos)) is not None:
        links.append(sib_pmi)
    return tuple(links)


def resolve_top1_cosine(
    idx: RetrievalIndex,
    all_q_cos: NDArray[np.float32],
    eligible: NDArray[np.bool_],
    *,
    all_elig: bool,
    include_wiki: bool,
    top1_cosine: float | None,
) -> float:
    """Resolve the highest eligible (optionally non-wiki) cosine similarity."""
    if top1_cosine is not None:
        return top1_cosine
    if idx.size == 0:
        return 0.0
    if include_wiki:
        return float(all_q_cos.max()) if all_elig else float(all_q_cos[eligible].max())
    prim = resolve_nonwiki_mask(idx).copy()
    if not all_elig:
        prim &= eligible
    return float(all_q_cos[prim].max()) if bool(prim.any()) else 0.0


def _posting_hits_top_k(pts: NDArray[np.int32], tk: NDArray[np.int32]) -> bool:
    if tk.size == 0 or pts.size == 0:
        return False
    ins = np.searchsorted(pts, tk)
    return bool(np.any(pts[np.minimum(ins, pts.size - 1)] == tk))


def extract_query_gaps(
    top_k_pos: Sequence[int],
    anchor_postings: Sequence[tuple[str, NDArray[np.int32]]],
    absent_terms: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Compute bounded uncovered corpus terms and corpus-absent query terms against `top_k_pos`."""
    tk = np.asarray(top_k_pos, dtype=np.int32)
    covered_terms: set[str] = set()
    covered_tokens: set[str] = set()
    uncovered_raw: list[str] = []
    for term, pts in anchor_postings:
        if pts.size == 0 or not (clean := sanitize_slip_label(term)):
            continue
        if _posting_hits_top_k(pts, tk):
            covered_terms.add(clean)
            covered_tokens.update(clean.casefold().split())
        else:
            uncovered_raw.append(clean)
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


def assemble_search_result(
    idx: RetrievalIndex,
    elig: _Bool,
    n_eff: int,
    post: _F32,
    order: Sequence[int],
    selected_pos: Sequence[int],
    all_q_cos: _F32,
    log_bf: float,
    top1_cos: float | None,
    anchor_postings: Sequence[tuple[str, _I32]],
    absent_terms: Sequence[str],
    *,
    top_k: int | None,
    pool_k: int | None,
    include_wiki: bool,
) -> SearchResult:
    """Assemble strictly ranked `SearchResult` from diffused posterior and Boolean-lattice selection."""
    is_adapt = top_k is None
    eff_top_k = _ADAPTIVE_CUTOFF_CAP if top_k is None else int(top_k)
    target_lim = len(selected_pos) if is_adapt else eff_top_k + 3

    ranked_list: list[tuple[int, float]] = []
    prev_sc = math.inf
    for p in selected_pos:
        raw_sc = float(post[p])
        sc = raw_sc if not ranked_list else min(prev_sc - 1e-9, raw_sc)
        prev_sc = sc
        ranked_list.append((int(idx.chunk_ids[p]), sc))

    effective_ranked, deduped = _filter_and_backfill_ranked(
        idx, post, order, tuple(ranked_list), limit=target_lim, include_wiki=include_wiki
    )
    top_entries = deduped if is_adapt else deduped[:eff_top_k]
    next_entries = _collect_next_entries(
        idx,
        post,
        order,
        effective_ranked,
        deduped,
        len(top_entries),
        include_wiki=include_wiki,
    )
    top_k_pos = [p for p, _, _ in top_entries]
    next_pos = [p for p, _, _ in next_entries]
    elig_eff = elig if include_wiki else (elig & resolve_nonwiki_mask(idx))
    all_eff = bool(np.all(elig_eff))
    e_sum = float(post.sum()) if all_eff else float(post[elig_eff].sum())
    coverage = min(1.0, max(0.0, float(post[top_k_pos].sum() / max(e_sum, 1e-12)))) if top_k_pos else 0.0
    uncovered_out, absent_out = extract_query_gaps(top_k_pos, anchor_postings, absent_terms)

    returned_ranked = (
        tuple((cid, sc) for _, cid, sc in top_entries) if pool_k is None and top_k is not None else effective_ranked
    )
    return SearchResult(
        ranked=returned_ranked,
        log_bf=log_bf,
        max_chunk_score=returned_ranked[0][1] if returned_ranked else 0.0,
        top1_cosine=resolve_top1_cosine(
            idx, all_q_cos, elig, all_elig=(n_eff == idx.size), include_wiki=include_wiki, top1_cosine=top1_cos
        ),
        d_eff=idx.d_eff,
        n_candidates=len(returned_ranked),
        coverage=coverage,
        next_candidates=tuple((cid, sc) for _, cid, sc in next_entries),
        links=extract_candidate_links(idx, top_k_pos, next_pos, scores=post),
        uncovered_terms=uncovered_out,
        absent_terms=absent_out,
        explanatory_k=len(top_entries),
    )
