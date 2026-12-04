"""Evidence fusion, Hop-0 frontier sharpening, and Tier-0 search orchestration."""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Collection, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from yaw.core import ChunkPointer, EmbedFn, YawRuntimeError, is_wiki_rel_path, require_strict_int
from yaw.retrieval.db import norm_entity_text, snapshot_tx
from yaw.retrieval.diffusion import (
    apply_tangent_steer_ops,
    backfill_probed_cosines,
    compute_query_cosines_with_probed,
    diffuse_citation,
    fetch_point_vectors,
    prepare_query_vector,
)
from yaw.retrieval.fts_query import eligible_mask
from yaw.retrieval.lexical import extract_multilingual_anchors, extract_title_references
from yaw.retrieval.operators import build_diffusion_operators
from yaw.retrieval.pointers import fetch_chunk_pointers
from yaw.retrieval.rabitq import (
    compute_shannon_d_eff,
    eval_pos_beta_nats_lut,
    parametric_null_nats_vec,
    sigmoid,
    transform_vectors,
)
from yaw.retrieval.ranking import build_search_result, distinct_pool, order_rescore_candidates
from yaw.retrieval.rescore import (
    accumulate_lexical_nats,
    apply_keff_rescore_mass,
    extract_lexical_features,
    prepare_keff_plan,
    prune_inert_keff_candidates,
    shannon_keff,
)
from yaw.retrieval.types import TANGENT_COS_CLIP, DiffusionOperators, RetrievalIndex, SearchResult, SentenceRescorePlan

type _F32 = NDArray[np.float32]
type _F64 = NDArray[np.float64]
type _Bool = NDArray[np.bool_]


def _empty_result_check(idx: RetrievalIndex, q_emb: _F32, conn: sqlite3.Connection) -> SearchResult:
    q_chk = np.asarray(q_emb, dtype=np.float32).ravel()
    valid_q = q_chk.shape[0] == idx.dim and bool(np.all(np.isfinite(q_chk)))
    q_norm = float(np.linalg.norm(q_chk.astype(np.float64))) if valid_q else 0.0
    if not math.isfinite(q_norm) or q_norm <= 1e-12:
        raise YawRuntimeError("INVALID_INPUT", "Query embedding must match dim, be finite, and non-zero.")
    with snapshot_tx(conn, require_fts=True):
        pass
    return SearchResult((), -math.inf, 0.0, 0.0, idx.d_eff, 0)


def _validate_search_inputs(
    idx: RetrievalIndex,
    q_emb: _F32,
    conn: sqlite3.Connection | None,
    top_k: int | None,
    pool_k: int | None,
    path_glob: str | None,
    masked: Collection[str] | None,
    excl_cids: Sequence[int] | None,
) -> tuple[_Bool, list[int], int] | SearchResult:
    if top_k is not None:
        require_strict_int(top_k, "top_k", min_value=1)
    if pool_k is not None:
        require_strict_int(pool_k, "pool_k", min_value=1)
    if conn is None:
        raise YawRuntimeError("CONSISTENCY_ERROR", "search_index requires an active SQLite connection.")
    if idx.size == 0:
        return SearchResult((), -math.inf, 0.0, 0.0, idx.d_eff, 0)
    if idx.citation_graph is None or idx.diffusion_ops is None or idx.rotator is None:
        raise YawRuntimeError("CONSISTENCY_ERROR", "RetrievalIndex is missing CitationGraph or DiffusionOperators.")
    elig = eligible_mask(idx, path_glob=path_glob, masked_rel_paths=masked)
    excl_pos = [p for cid in (excl_cids or ()) if (p := idx.pos_of(int(cid))) is not None]
    if excl_pos:
        elig[excl_pos] = False
    n_eff = idx.size if (path_glob is None and not bool(masked) and not excl_pos) else int(np.sum(elig))
    return _empty_result_check(idx, q_emb, conn) if n_eff == 0 else (elig, excl_pos, n_eff)


def _select_frontier_positions(
    idx: RetrievalIndex, a0: _F32, elig_pos: NDArray[np.intp], m_f: int, *, all_elig: bool = False
) -> list[int]:
    a0_e = a0 if all_elig else a0[elig_pos]
    if m_f < int(elig_pos.size):
        cut = float(a0_e[np.argpartition(-a0_e, m_f - 1)[:m_f]].min())
        above = np.flatnonzero(a0_e > cut) if all_elig else elig_pos[a0_e > cut]
        tied = np.flatnonzero(a0_e == cut) if all_elig else elig_pos[a0_e == cut]
        cand_e = np.concatenate((above, tied[np.argsort(idx.chunk_ids[tied])[: m_f - int(above.size)]]))
    else:
        cand_e = elig_pos
    return list(map(int, cand_e[np.lexsort((idx.chunk_ids[cand_e], -a0[cand_e]))]))


def _sharpen_hop0_frontier(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    a0: _F32,
    q_hat: _F32,
    lex_n: _F64,
    elig: _Bool,
    n_eff: int,
    t_path: float,
    cache: dict[int, _F32],
    sem_n: _F64 | None = None,
    strict: bool = True,
) -> _F32:
    all_elig = n_eff == idx.size
    elig_pos = np.arange(idx.size, dtype=np.intp) if all_elig else np.flatnonzero(elig)
    if (m_f := min(64, max(5, math.ceil(math.sqrt(n_eff))), int(elig_pos.size))) <= 1:
        return a0
    f_pos = _select_frontier_positions(idx, a0, elig_pos, m_f, all_elig=all_elig)
    fetch_point_vectors(conn, idx, f_pos, cache, strict=strict)
    if not strict and len(f_pos := [p for p in f_pos if p in cache]) <= 1:
        return a0
    v_mat = np.vstack([cache[p] for p in f_pos]).astype(np.float32, copy=False)
    q_c = np.clip(v_mat.astype(np.float64) @ q_hat.astype(np.float64), -TANGENT_COS_CLIP, TANGENT_COS_CLIP)
    sem_f16 = parametric_null_nats_vec(np.maximum(0.0, q_c), idx.d_eff)
    v_til = transform_vectors(v_mat, np.mean(v_mat, axis=0))
    cor_c = np.maximum(
        0.0, np.clip(v_til.astype(np.float64) @ v_til[0].astype(np.float64), -TANGENT_COS_CLIP, TANGENT_COS_CLIP)
    )
    cor_nats = parametric_null_nats_vec(cor_c, compute_shannon_d_eff(v_til))
    cor_nats[0], pos_arr = 0.0, np.asarray(f_pos, dtype=np.intp)
    if sem_n is not None:
        sem_n[pos_arr] = sem_f16
    if (mass_f := float(a0[pos_arr].sum())) <= 1e-12:
        return a0
    ev_f = (sem_f16 + lex_n[pos_arr] + cor_nats) / t_path
    ex_f = np.exp(ev_f - float(ev_f.max()))
    a0_sharp = a0.copy()
    a0_sharp[pos_arr] = (ex_f / max(float(ex_f.sum()), 1e-12)).astype(np.float32) * mass_f
    return a0_sharp


def _apply_title_ref_noisy_or(
    ops: DiffusionOperators,
    post: _F32,
    q_trefs: list[tuple[str, tuple[int, ...], float, int]],
    sem_n: _F64,
    l_vec: _F32,
    el_f: _F32 | None,
    elig: _Bool,
    n_eff: int,
    t_path: float,
) -> _F32:
    if len(q_trefs) < 2:
        return post
    all_elig = el_f is None
    nrel, log_n1 = 1.0 - np.clip(post.astype(np.float64), 0.0, 1.0), math.log(n_eff + 1.0)
    for _, pt, _, _ in q_trefs:
        ept = list(pt) if all_elig else [p for p in pt if elig[p]]
        if not ept:
            continue
        wg = sigmoid(max(float(sem_n[p]) for p in ept) - log_n1)
        sc_g = np.array([sem_n[p] / t_path for p in ept], dtype=np.float64)
        ex_g = np.exp(sc_g - float(sc_g.max()))
        ag = np.zeros(post.size, dtype=np.float32)
        ag[ept] = (ex_g / max(float(ex_g.sum()), 1e-12)).astype(np.float32)
        nrel *= 1.0 - wg * np.clip(diffuse_citation(ops, ag, l_vec, el_f, n_eff).astype(np.float64), 0.0, 1.0)
    return (1.0 - nrel).astype(np.float32)


def _top1_probed_cosine(
    idx: RetrievalIndex, all_q_cos: _F32, probed_ids: NDArray[np.intp] | None, *, include_wiki: bool
) -> float | None:
    if probed_ids is None:
        return None
    if include_wiki:
        return float(all_q_cos[probed_ids].max()) if probed_ids.size > 0 else 0.0
    prim = [p for p in probed_ids.tolist() if not is_wiki_rel_path(idx.rel_path_at(p))]
    return float(all_q_cos[prim].max()) if prim else 0.0


_INTERNAL_ANCHOR_PREFIXES = ("pmi:", "decomp:", "cjk_pmi:", "stem:")


def _collect_anchor_postings(
    q_anch: Sequence[tuple[str, NDArray[np.int32]]],
    q_trefs: Sequence[tuple[str, tuple[int, ...], float, int]],
) -> tuple[tuple[str, NDArray[np.int32]], ...]:
    anchors = [(term, pts) for term, pts in q_anch if pts.size > 0 and not term.startswith(_INTERNAL_ANCHOR_PREFIXES)]
    anchors.extend((title, np.unique(np.asarray(pt, dtype=np.int32))) for title, pt, _, _ in q_trefs if pt)
    anchors.sort(key=lambda kv: (int(kv[1].size), kv[0]))
    return tuple(anchors)


def _score_query_evidence(
    idx: RetrievalIndex,
    q_emb: _F32,
    q_text: str,
    conn: sqlite3.Connection,
    elig: _Bool,
    excl_pos: list[int],
    n_eff: int,
    t_path: float,
    ops: DiffusionOperators,
    strict: bool = True,
    include_wiki: bool = True,
) -> tuple[
    _F32,
    _F32,
    _F32,
    _F32,
    float,
    float,
    dict[int, _F32],
    tuple[tuple[NDArray[np.int32], float], ...],
    float | None,
    tuple[tuple[str, NDArray[np.int32]], ...],
    tuple[str, ...],
    DiffusionOperators,
]:
    all_elig, d_b, d_q, cache = n_eff == idx.size, max(4, math.ceil(math.sqrt(n_eff))), max(8, n_eff // 2), {}
    with snapshot_tx(conn, require_fts=True):
        excl_mat = None
        if excl_pos:
            fetch_point_vectors(conn, idx, excl_pos, cache, strict=strict)
            if kept_excl := [p for p in excl_pos if p in cache]:
                excl_mat = np.vstack([cache[p] for p in kept_excl])
        q_hat = prepare_query_vector(idx, q_emb, exclude_vecs=excl_mat)
        all_q_cos, probed_ids = compute_query_cosines_with_probed(idx, q_hat, elig=elig, n_eff=n_eff)
        q_eff = norm_entity_text(q_text)
        absent_terms: list[str] = []
        q_anch = extract_multilingual_anchors(
            conn,
            idx,
            elig,
            q_eff,
            max_df_filter=d_q,
            all_eligible=all_elig,
            n_eff=n_eff,
            absent_out=absent_terms,
        )
        q_trefs = extract_title_references(q_eff, idx, conn, elig, n_eff, d_q, d_bridge=d_b, all_eligible=all_elig)
        anchor_postings = _collect_anchor_postings(q_anch, q_trefs)
        lex_feats = extract_lexical_features(n_eff, q_anch, q_trefs)
        if probed_ids is not None and lex_feats:
            probed_ids = backfill_probed_cosines(idx, q_hat, all_q_cos, probed_ids, lex_feats)
        top1_cos = _top1_probed_cosine(idx, all_q_cos, probed_ids, include_wiki=include_wiki)
        pos_cos = np.clip(all_q_cos.astype(np.float64), 0.0, TANGENT_COS_CLIP)
        if not all_elig:
            pos_cos[~elig] = 0.0
        sem_n = eval_pos_beta_nats_lut(pos_cos, idx.d_eff, idx.sem_beta_lut, idx.sem_beta_lut_diff, idx.sem_beta_scale)
        lex_n = accumulate_lexical_nats(idx.size, lex_feats)
        ev = (sem_n + lex_n) / t_path
        ev_max = float(ev.max()) if all_elig else float(ev[elig].max())
        ex = np.exp(ev - ev_max) if all_elig else np.where(elig, np.exp(ev - ev_max), 0.0)
        ex_sum = max(float(ex.sum()), 1e-12)
        a0 = _sharpen_hop0_frontier(
            conn, idx, (ex / ex_sum).astype(np.float32), q_hat, lex_n, elig, n_eff, t_path, cache, sem_n, strict
        )
    q_cos_in = all_q_cos if all_elig else np.where(elig, all_q_cos, np.float32(0.0))
    steered = apply_tangent_steer_ops(ops, q_cos_in, idx.d_eff, idx.size, t_path)
    el_f, sem_scaled = None if all_elig else elig.astype(np.float32), sem_n / t_path
    sem_scaled -= float(sem_scaled.max()) if all_elig else float(sem_scaled[elig].max())
    np.exp(sem_scaled, out=sem_scaled)
    if not all_elig:
        sem_scaled[~elig] = 0.0
    l_vec = sem_scaled.astype(np.float32)
    diffused = diffuse_citation(steered, a0, l_vec, el_f, n_eff)
    post = _apply_title_ref_noisy_or(steered, diffused, q_trefs, sem_n, l_vec, el_f, elig, n_eff, t_path)
    return (
        q_hat,
        a0,
        post,
        all_q_cos,
        ev_max,
        ex_sum,
        cache,
        lex_feats,
        top1_cos,
        anchor_postings,
        tuple(absent_terms),
        steered,
    )


def _compute_step1_residual(q_hat: _F32, basis_unit: _F32) -> tuple[_F32 | None, float]:
    q64 = np.asarray(q_hat, dtype=np.float64).ravel()
    b64 = np.asarray(basis_unit, dtype=np.float64).ravel()
    if (bn := float(np.linalg.norm(b64))) <= 1e-12:
        return None, 0.0
    b64 = b64 / bn
    q_res = q64 - float(np.dot(b64, q64)) * b64
    alpha1_sq = float(np.dot(q_res, q_res))
    if (rn := math.sqrt(max(0.0, alpha1_sq))) <= 1e-8:
        return None, 0.0
    return (q_res / rn).astype(np.float32), min(1.0, alpha1_sq)


def _top_k_step1_mask(
    idx: RetrievalIndex, post: _F32, values: _F64, avail_pos: NDArray[np.intp], k_take: int
) -> list[int]:
    vals = values[avail_pos]
    if k_take >= int(avail_pos.size):
        return list(map(int, avail_pos))
    cut = float(vals[np.argpartition(-vals, k_take - 1)[:k_take]].min())
    above = avail_pos[vals > cut]
    tied = avail_pos[vals == cut]
    tie_ord = np.lexsort((idx.chunk_ids[tied], -post[tied]))
    return list(map(int, np.concatenate((above, tied[tie_ord[: k_take - int(above.size)]]))))


def _select_step1_candidate_indices(
    idx: RetrievalIndex, post: _F32, r_cos: _F32, uncov_lex: _F64, avail: _Bool, n_avail: int
) -> NDArray[np.intp]:
    avail_pos = np.flatnonzero(avail)
    k_take = min(64, n_avail)
    cand_set: set[int] = set(_top_k_step1_mask(idx, post, r_cos.astype(np.float64), avail_pos, k_take))
    if float(uncov_lex[avail_pos].max()) > 0.0:
        cand_set.update(p for p in _top_k_step1_mask(idx, post, uncov_lex, avail_pos, k_take) if uncov_lex[p] > 0.0)
    return np.asarray(sorted(cand_set), dtype=np.intp)


def _inject_distinct_step1_cands(
    idx: RetrievalIndex,
    order: list[int],
    m_pool: int,
    cand_arr: NDArray[np.intp],
    sc: _F64,
    info_nats: _F64,
    score_floor: float,
    info_floor: float,
) -> tuple[list[int], int, tuple[int, ...]]:
    pool_prefix = order[:m_pool]
    seen_pos = set(pool_prefix)
    seen_docs = {int(idx.path_idx[p]) for p in pool_prefix}
    max_inject = max(1, m_pool)
    injected: list[int] = []
    for idx_i in np.lexsort((idx.chunk_ids[cand_arr], -sc)).tolist():
        if float(sc[idx_i]) < score_floor:
            break
        if float(info_nats[idx_i]) <= info_floor:
            continue
        p = int(cand_arr[idx_i])
        d_id = int(idx.path_idx[p])
        if p in seen_pos or d_id in seen_docs:
            continue
        seen_pos.add(p)
        seen_docs.add(d_id)
        injected.append(p)
        if len(injected) >= max_inject:
            break
    if not injected:
        return order, m_pool, ()
    inj_set = set(injected)
    aug_pool = pool_prefix + injected
    return aug_pool + [p for p in order[m_pool:] if p not in inj_set], len(aug_pool), tuple(injected)


def _uncovered_lex_vector(
    idx_size: int, p0: int, lex_features: Sequence[tuple[NDArray[np.int32], float]], eligible: _Bool, n_eff: int
) -> _F64:
    uncov = np.zeros(idx_size, dtype=np.float64)
    for pts, w in lex_features:
        if pts.size > 0 and not bool(np.any(pts == p0)):
            uncov[pts] += float(w)
    if n_eff < idx_size:
        uncov[~eligible] = 0.0
    return uncov


def _augment_pool_with_step1_residual(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    a0: _F32,
    post: _F32,
    q_hat: _F32,
    eligible: _Bool,
    n_eff: int,
    order: list[int],
    m_pool: int,
    t_path: float,
    cache: dict[int, _F32],
    lex_features: Sequence[tuple[NDArray[np.int32], float]],
    *,
    strict: bool,
) -> tuple[list[int], int, tuple[int, ...]]:
    """Run D1 `tv_diff_shift`-modulated State-1 residual transition over unseen distinct docs."""
    if m_pool <= 0 or not order or n_eff <= m_pool:
        return order, m_pool, ()
    a0_s, p_s = max(float(a0.sum()), 1e-12), max(float(post.sum()), 1e-12)
    tv_scale = min(1.0, float(np.abs(post.astype(np.float64) / p_s - a0.astype(np.float64) / a0_s).sum()))
    if tv_scale <= 1e-12:
        return order, m_pool, ()
    p0 = int(order[0])
    if p0 not in cache:
        fetch_point_vectors(conn, idx, [p0], cache, strict=strict)
    if (v0 := cache.get(p0)) is None:
        return order, m_pool, ()
    q_perp, alpha1_sq = _compute_step1_residual(q_hat, v0)
    alpha1_mod_sq = tv_scale * alpha1_sq
    if q_perp is None or alpha1_mod_sq <= 1e-12:
        return order, m_pool, ()
    avail = eligible.copy()
    avail[order[:m_pool]] = False
    if (n_avail := int(np.count_nonzero(avail))) == 0:
        return order, m_pool, ()
    r_cos, r_probed = compute_query_cosines_with_probed(idx, q_perp, elig=eligible, n_eff=n_eff)
    uncov_lex = _uncovered_lex_vector(idx.size, p0, lex_features, eligible, n_eff)
    cand_arr = _select_step1_candidate_indices(idx, post, r_cos, uncov_lex, avail, n_avail)
    if r_probed is not None and cand_arr.size > 0:
        backfill_probed_cosines(idx, q_perp, r_cos, r_probed, ((cand_arr.astype(np.int32), 1.0),))
    r_clip = np.clip(r_cos[cand_arr].astype(np.float64), 0.0, TANGENT_COS_CLIP)
    info_nats = uncov_lex[cand_arr] + alpha1_mod_sq * parametric_null_nats_vec(r_clip, max(2.0, idx.d_eff - 1.0))
    sc = np.log(np.maximum(post[cand_arr].astype(np.float64), 1e-30)) + info_nats / max(float(t_path), 1e-12)
    score_floor = math.log(max(float(post[order[m_pool - 1]]), 1e-30))
    return _inject_distinct_step1_cands(
        idx, order, m_pool, cand_arr, sc, info_nats, score_floor, math.log(float(n_eff))
    )


def _empty_keff(cand: list[int]) -> tuple[list[int], list[int], _F64, dict[int, ChunkPointer]]:
    return cand, [], np.zeros(0, dtype=np.float64), {}


def _kept_keff_with_pointers(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    cand: list[int],
    sub: list[int],
    kept_sub: list[int],
    i_sub: _F64,
    strict: bool,
) -> tuple[list[int], list[int], _F64, dict[int, ChunkPointer]]:
    kept_idx, ptr_by_pos = {p: k for k, p in enumerate(sub)}, fetch_chunk_pointers(conn, idx, cand, strict=strict)
    if not strict:
        kept_sub = [p for p in kept_sub if p in ptr_by_pos]
    if len(kept_sub) <= 1:
        return _empty_keff(cand)
    return cand, kept_sub, np.asarray([i_sub[kept_idx[p]] for p in kept_sub], dtype=np.float64), ptr_by_pos


def _select_keff_candidates(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    q_hat: _F32,
    a0: _F32,
    post: _F32,
    order: list[int],
    m_pool: int,
    top_k: int,
    rerank_k: int,
    t_path: float,
    cache: dict[int, _F32],
    has_corpus: bool,
    strict: bool,
    d1_injected: Collection[int] = (),
) -> tuple[list[int], list[int], _F64, dict[int, ChunkPointer]]:
    cand = order[: min(max(top_k, m_pool), len(order))] if has_corpus and len(order) > 1 else []
    k_eff = shannon_keff(post, cand) if cand else 0
    sub = cand[:k_eff] if k_eff > 1 else []
    if not sub:
        return _empty_keff(cand)
    fetch_point_vectors(conn, idx, sub, cache, strict=strict)
    if not strict:
        sub = [p for p in sub if p in cache]
        if len(sub) <= 1:
            return _empty_keff(cand)
    v_sub = np.vstack([cache[p] for p in sub]).astype(np.float32, copy=False)
    cos_sub = np.maximum(0.0, np.clip(v_sub.astype(np.float64) @ q_hat.astype(np.float64), -1.0, 1.0))
    i_sub = parametric_null_nats_vec(cos_sub, idx.d_eff)
    kept_sub = prune_inert_keff_candidates(
        idx,
        post=post,
        a0=a0,
        cand=cand,
        sub=sub,
        i_chunk=i_sub,
        t_path=t_path,
        k_win=max(top_k + 3, m_pool, rerank_k),
        d1_injected=d1_injected,
    )
    if not kept_sub:
        return _empty_keff(cand)
    return _kept_keff_with_pointers(conn, idx, cand, sub, kept_sub, i_sub, strict)


def _fetch_and_prune_pool_vectors(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    order: list[int],
    m_pool: int,
    cand: list[int],
    kept_sub: list[int],
    vec_cache: dict[int, _F32],
    *,
    strict: bool,
) -> tuple[list[int], int, list[int], list[int]]:
    pool_fetch = list(dict.fromkeys([*order[:m_pool], *cand]))
    if not pool_fetch:
        return order, m_pool, cand, kept_sub
    fetch_point_vectors(conn, idx, pool_fetch, vec_cache, strict=strict)
    if strict:
        return order, m_pool, cand, kept_sub
    kept_pool = [p for p in order[:m_pool] if p in vec_cache]
    return (
        kept_pool + order[m_pool:],
        len(kept_pool),
        [p for p in cand if p in vec_cache],
        [p for p in kept_sub if p in vec_cache],
    )


def prepare_search_rescore(
    idx: RetrievalIndex,
    query_embedding: NDArray[np.float32],
    *,
    query_text: str = "",
    conn: sqlite3.Connection | None = None,
    top_k: int | None = None,
    pool_k: int | None = None,
    path_glob: str | None = None,
    masked_rel_paths: Collection[str] | None = None,
    exclude_chunk_ids: Sequence[int] | None = None,
    corpus_root: Path | str | None = None,
    wiki_root: Path | str | None = None,
    raw_root: Path | str | None = None,
    embedding_task_mode: str = "distinct-titled",
    strict: bool = True,
    include_wiki: bool = True,
) -> SearchResult | SentenceRescorePlan:
    """Run L4f + L4c diffusion and return a SentenceRescorePlan when k_eff > 1, else final SearchResult."""
    validated = _validate_search_inputs(
        idx, query_embedding, conn, top_k, pool_k, path_glob, masked_rel_paths, exclude_chunk_ids
    )
    if isinstance(validated, SearchResult):
        return validated
    assert conn is not None and idx.citation_graph is not None and idx.diffusion_ops is not None
    eligible, excl_pos, n_eff = validated
    ops = (
        idx.diffusion_ops
        if n_eff == idx.size
        else build_diffusion_operators(
            idx.citation_graph,
            idx.path_idx,
            codes=idx.codes,
            dim=idx.dim,
            d_eff=idx.d_eff,
            eligible=eligible,
            base_ops=idx.diffusion_ops,
        )
    )
    t_path = math.sqrt(max(1.0, idx.d_eff) / max(1.0, math.log(float(n_eff) + 1.0)))
    m_law = math.ceil(2.0 * math.log(float(n_eff) + 1.0))
    eff_top_k = m_law if top_k is None else top_k
    rerank_k = pool_k if pool_k is not None else eff_top_k
    with snapshot_tx(conn, require_fts=True):
        (
            q_hat,
            a0,
            post,
            all_q_cos,
            ev_max,
            ex_sum,
            vec_cache,
            lex_features,
            top1_cos,
            anchor_postings,
            absent_terms,
            steered,
        ) = _score_query_evidence(
            idx,
            query_embedding,
            query_text,
            conn,
            eligible,
            excl_pos,
            n_eff,
            t_path,
            ops,
            strict=strict,
            include_wiki=include_wiki,
        )
        log_bf = float(ev_max + math.log(ex_sum) - math.log(float(n_eff)))
        order, m_pool = distinct_pool(idx, post, all_q_cos, eligible, rerank_k, n_eff)
        order, m_pool, d1_injected = _augment_pool_with_step1_residual(
            conn, idx, a0, post, q_hat, eligible, n_eff, order, m_pool, t_path, vec_cache, lex_features, strict=strict
        )
        cand, kept_sub, i_chunk, ptr_by_pos = _select_keff_candidates(
            conn,
            idx,
            q_hat,
            a0,
            post,
            order,
            m_pool,
            eff_top_k,
            rerank_k,
            t_path,
            vec_cache,
            corpus_root is not None,
            strict,
            d1_injected=d1_injected,
        )
        order, m_pool, cand, kept_sub = _fetch_and_prune_pool_vectors(
            conn, idx, order, m_pool, cand, kept_sub, vec_cache, strict=strict
        )
    if kept_sub and corpus_root is not None:
        plan = prepare_keff_plan(
            idx,
            q_hat,
            a0,
            post,
            all_q_cos,
            eligible,
            order,
            cand,
            kept_sub,
            i_chunk,
            ptr_by_pos,
            corpus_root,
            wiki_root,
            raw_root,
            embedding_task_mode,
            m_pool,
            top_k,
            rerank_k,
            n_eff,
            t_path,
            log_bf,
            lex_features,
            top1_cosine=top1_cos,
            include_wiki=include_wiki,
            d1_injected=d1_injected,
            anchor_postings=anchor_postings,
            absent_terms=absent_terms,
            steered_ops=steered,
            vec_cache=vec_cache,
        )
        if plan is not None:
            if plan.formatted_sentences:
                return plan
            return finalize_search_rescore(idx, plan, np.zeros((0, idx.dim), dtype=np.float32))
    return build_search_result(
        idx,
        post,
        all_q_cos,
        eligible,
        order,
        m_pool,
        top_k=top_k,
        rerank_k=rerank_k,
        n_eff=n_eff,
        log_bf=log_bf,
        q_hat=q_hat,
        lex_features=lex_features,
        top1_cosine=top1_cos,
        include_wiki=include_wiki,
        anchor_postings=anchor_postings,
        absent_terms=absent_terms,
        steered_ops=steered,
        vec_cache=vec_cache,
    )


def finalize_search_rescore(
    idx: RetrievalIndex, plan: SentenceRescorePlan, sentence_embeddings: NDArray[np.float32] | Sequence[Sequence[float]]
) -> SearchResult:
    """Apply Bonferroni sentence MaxSim mass-conserving Hop-0 update and fit the explanatory forest."""
    keff_vecs: dict[int, _F32] = {}
    post_s = apply_keff_rescore_mass(idx, plan, sentence_embeddings, keff_vecs_out=keff_vecs)
    cand_ord, _ = order_rescore_candidates(idx, post_s, plan.all_q_cos, plan.cand, plan.m_pool, plan.d1_injected)
    new_order = cand_ord + list(plan.order[len(plan.cand) :])
    return build_search_result(
        idx,
        post_s,
        plan.all_q_cos,
        plan.eligible,
        new_order,
        min(plan.m_pool, len(cand_ord)),
        top_k=plan.top_k,
        rerank_k=plan.rerank_k,
        n_eff=plan.n_eff,
        log_bf=plan.log_bf,
        q_hat=plan.q_hat,
        lex_features=plan.lex_features,
        top1_cosine=plan.top1_cosine,
        include_wiki=plan.include_wiki,
        anchor_postings=plan.anchor_postings,
        absent_terms=plan.absent_terms,
        steered_ops=plan.steered_ops,
        vec_cache=plan.vec_cache,
        keff_vecs_by_pos=keff_vecs,
    )


def search_index(
    idx: RetrievalIndex,
    query_embedding: NDArray[np.float32],
    *,
    query_text: str = "",
    conn: sqlite3.Connection | None = None,
    top_k: int | None = None,
    pool_k: int | None = None,
    path_glob: str | None = None,
    masked_rel_paths: Collection[str] | None = None,
    exclude_chunk_ids: Sequence[int] | None = None,
    embed_fn: EmbedFn | None = None,
    corpus_root: Path | str | None = None,
    wiki_root: Path | str | None = None,
    raw_root: Path | str | None = None,
    embedding_task_mode: str = "distinct-titled",
    strict: bool = True,
    include_wiki: bool = True,
) -> SearchResult:
    """Run Tier-0 retrieval with Hop-0 sharpening, D1 residual injection, Keff MaxSim, and explanatory forest fit."""
    prepared = prepare_search_rescore(
        idx,
        query_embedding,
        query_text=query_text,
        conn=conn,
        top_k=top_k,
        pool_k=pool_k,
        path_glob=path_glob,
        masked_rel_paths=masked_rel_paths,
        exclude_chunk_ids=exclude_chunk_ids,
        corpus_root=corpus_root if embed_fn is not None else None,
        wiki_root=wiki_root,
        raw_root=raw_root,
        embedding_task_mode=embedding_task_mode,
        strict=strict,
        include_wiki=include_wiki,
    )
    if isinstance(prepared, SearchResult):
        return prepared
    assert embed_fn is not None
    sent_vecs = embed_fn(list(prepared.formatted_sentences))
    return finalize_search_rescore(idx, prepared, sent_vecs)
