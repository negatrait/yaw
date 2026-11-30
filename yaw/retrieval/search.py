"""Evidence fusion, Hop-0 frontier sharpening, search orchestration, and neighbor expansion."""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from yaw.core import ChunkPointer, EmbedFn, YawRuntimeError, is_raw_rel_path, is_wiki_rel_path, require_strict_int

from .db import norm_entity_text, snapshot_tx
from .diffusion import (
    apply_tangent_steer_ops,
    compute_all_query_cosines,
    diffuse_citation,
    fetch_point_vectors,
    prepare_query_vector,
    rerank_twospace_orth,
)
from .graph import build_diffusion_operators
from .hydration import dedup_ranked_positions, fetch_chunk_pointers, hydrate_passage
from .lexical import eligible_mask, extract_multilingual_anchors, extract_title_references, lexical_search
from .rabitq import (
    compute_shannon_d_eff,
    eval_pos_beta_nats_lut,
    parametric_null_nats_vec,
    sigmoid,
    transform_vectors,
    unpack_1bit_signed,
)
from .rescore import (
    apply_keff_rescore_mass,
    extract_candidate_links,
    hydrate_keff_sentences,
    prune_inert_keff_candidates,
    resolve_roots,
    shannon_keff,
)
from .types import (
    CACHE_LOCK,
    TANGENT_COS_CLIP,
    DiffusionOperators,
    RetrievalIndex,
    SearchResult,
    SentenceRescorePlan,
)


def _validate_search_inputs(
    idx: RetrievalIndex,
    query_embedding: NDArray[np.float32],
    conn: sqlite3.Connection | None,
    top_k: int,
    pool_k: int | None,
    path_glob: str | None,
    masked_rel_paths: Collection[str] | None,
    exclude_chunk_ids: Sequence[int] | None,
) -> tuple[NDArray[np.bool_], list[int], int] | SearchResult:
    require_strict_int(top_k, "top_k", min_value=1)
    if pool_k is not None:
        require_strict_int(pool_k, "pool_k", min_value=1)
    if conn is None:
        raise YawRuntimeError("CONSISTENCY_ERROR", "search_index requires an active SQLite connection.")
    if idx.size == 0:
        return SearchResult((), -math.inf, 0.0, 0.0, idx.d_eff, 0)
    if idx.citation_graph is None or idx.diffusion_ops is None or idx.rotator is None:
        raise YawRuntimeError("CONSISTENCY_ERROR", "RetrievalIndex is missing CitationGraph or DiffusionOperators.")

    eligible = eligible_mask(idx, path_glob=path_glob, masked_rel_paths=masked_rel_paths)
    excl_pos: list[int] = []
    if exclude_chunk_ids is not None:
        for cid in exclude_chunk_ids:
            if (p := idx.pos_of(int(cid))) is not None:
                eligible[p] = False
                excl_pos.append(p)

    n_eff = idx.size if (path_glob is None and not bool(masked_rel_paths) and not excl_pos) else int(np.sum(eligible))
    if n_eff == 0:
        q_chk = np.asarray(query_embedding, dtype=np.float32).ravel()
        if q_chk.shape[0] != idx.dim or float(np.linalg.norm(q_chk)) <= 1e-12 or not np.all(np.isfinite(q_chk)):
            raise YawRuntimeError("INVALID_INPUT", "Query embedding must match dim, be finite, and non-zero.")
        with snapshot_tx(conn, require_fts=True):
            pass
        return SearchResult((), -math.inf, 0.0, 0.0, idx.d_eff, 0)
    return eligible, excl_pos, n_eff


def _apply_title_ref_noisy_or(
    idx: RetrievalIndex,
    ops: DiffusionOperators,
    post: NDArray[np.float32],
    q_trefs: list[tuple[str, tuple[int, ...], float, int]],
    sem_n: NDArray[np.float64],
    l_vec: NDArray[np.float32],
    el_f: NDArray[np.float32] | None,
    eligible: NDArray[np.bool_],
    n_eff: int,
    t_path: float,
) -> NDArray[np.float32]:
    if len(q_trefs) < 2:
        return post
    all_elig = el_f is None
    nrel = 1.0 - np.clip(post.astype(np.float64), 0.0, 1.0)
    log_n1 = math.log(float(n_eff) + 1.0)
    for _, pt, _, _ in q_trefs:
        ept = list(pt) if all_elig else [p for p in pt if eligible[p]]
        if not ept:
            continue
        wg = sigmoid(max(float(sem_n[p]) for p in ept) - log_n1)
        sc_g = np.array([sem_n[p] / t_path for p in ept], dtype=np.float64)
        ex_g = np.exp(sc_g - float(sc_g.max()))
        ex_g /= max(float(ex_g.sum()), 1e-12)
        ag = np.zeros(idx.size, dtype=np.float32)
        for k_p, p in enumerate(ept):
            ag[p] = float(ex_g[k_p])
        pg = diffuse_citation(ops, ag, l_vec, el_f, n_eff)
        nrel *= 1.0 - wg * np.clip(pg.astype(np.float64), 0.0, 1.0)
    return (1.0 - nrel).astype(np.float32)


def _select_frontier_positions(
    idx: RetrievalIndex,
    a0: NDArray[np.float32],
    elig_pos: NDArray[np.intp],
    m_f: int,
    *,
    all_elig: bool = False,
) -> list[int]:
    a0_e = a0 if all_elig else a0[elig_pos]
    if m_f < int(elig_pos.size):
        sub_e = np.argpartition(-a0_e, m_f - 1)[:m_f]
        cut = float(a0_e[sub_e].min())
        above = np.flatnonzero(a0_e > cut) if all_elig else elig_pos[a0_e > cut]
        tied_pos = np.flatnonzero(a0_e == cut) if all_elig else elig_pos[a0_e == cut]
        tied = tied_pos[np.argsort(idx.chunk_ids[tied_pos])[: m_f - int(above.size)]]
        cand_e = np.concatenate((above, tied))
    else:
        cand_e = elig_pos
    return list(map(int, cand_e[np.lexsort((idx.chunk_ids[cand_e], -a0[cand_e]))]))


def _sharpen_hop0_frontier(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    a0: NDArray[np.float32],
    q_hat: NDArray[np.float32],
    lex_n: NDArray[np.float64],
    eligible: NDArray[np.bool_],
    n_eff: int,
    t_path: float,
    vec_cache: dict[int, NDArray[np.float32]],
    *,
    sem_n: NDArray[np.float64] | None = None,
    strict: bool = True,
) -> NDArray[np.float32]:
    all_elig = n_eff == idx.size
    elig_pos = np.arange(idx.size, dtype=np.intp) if all_elig else np.flatnonzero(eligible)
    m_f = min(20, max(5, math.ceil(2.0 * math.log(float(n_eff) + 1.0))), int(elig_pos.size))
    if m_f <= 1:
        return a0
    f_pos = _select_frontier_positions(idx, a0, elig_pos, m_f, all_elig=all_elig)
    fetch_point_vectors(conn, idx, f_pos, vec_cache, strict=strict)
    if not strict:
        f_pos = [p for p in f_pos if p in vec_cache]
        if len(f_pos) <= 1:
            return a0
    v_mat = np.vstack([vec_cache[p] for p in f_pos]).astype(np.float32, copy=False)
    q_c = np.clip(v_mat.astype(np.float64) @ q_hat.astype(np.float64), -TANGENT_COS_CLIP, TANGENT_COS_CLIP)
    sem_f16 = parametric_null_nats_vec(np.maximum(0.0, q_c), idx.d_eff)
    mu = np.mean(v_mat, axis=0)
    v_til = transform_vectors(v_mat, mu)
    d_pool = compute_shannon_d_eff(v_til)
    v_til64 = v_til.astype(np.float64)
    ctil = np.clip(v_til64 @ v_til64[0], -TANGENT_COS_CLIP, TANGENT_COS_CLIP)
    cor_nats = parametric_null_nats_vec(np.maximum(0.0, ctil), d_pool)
    cor_nats[0] = 0.0
    pos_arr = np.asarray(f_pos, dtype=np.intp)
    if sem_n is not None:
        sem_n[pos_arr] = sem_f16
    mass_f = float(a0[pos_arr].sum())
    if mass_f <= 1e-12:
        return a0
    ev_f = (sem_f16 + lex_n[pos_arr] + cor_nats) / t_path
    ex_f = np.exp(ev_f - float(ev_f.max()))
    a0_sharp = a0.copy()
    a0_sharp[pos_arr] = (ex_f / max(float(ex_f.sum()), 1e-12)).astype(np.float32) * mass_f
    return a0_sharp


def _extract_lexical_features(
    n_eff: int,
    q_anchors: Sequence[tuple[str, NDArray[np.int32]]],
    q_trefs: Sequence[tuple[str, tuple[int, ...], float, int]],
) -> tuple[tuple[NDArray[np.int32], float], ...]:
    num = float(n_eff) + 1.0
    features: list[tuple[NDArray[np.int32], float]] = []
    for _, pts in q_anchors:
        if pts.size > 0:
            features.append((pts, math.log(num / (float(pts.size) + 0.5))))
    for _, pt, _, _ in q_trefs:
        if pt:
            features.append((np.unique(np.asarray(pt, dtype=np.int32)), math.log(num / (float(len(pt)) + 0.5))))
    return tuple(features)


def _accumulate_lexical_nats(
    size: int,
    lex_features: Sequence[tuple[NDArray[np.int32], float]],
) -> NDArray[np.float64]:
    lex_n = np.zeros(size, dtype=np.float64)
    for pts, weight in lex_features:
        lex_n[pts] += weight
    return lex_n


def _restrict_lex_features(
    positions: Sequence[int],
    lex_features: Sequence[tuple[NDArray[np.int32], float]],
) -> tuple[tuple[NDArray[np.int32], float], ...]:
    if not positions or not lex_features:
        return ()
    pos_sorted = np.sort(np.asarray(positions, dtype=np.int32))
    restricted: list[tuple[NDArray[np.int32], float]] = []
    for pts, weight in lex_features:
        if pts.size == 0:
            continue
        ins = np.searchsorted(pts, pos_sorted)
        hit = pos_sorted[(ins < pts.size) & (pts[np.minimum(ins, pts.size - 1)] == pos_sorted)]
        if hit.size > 0:
            restricted.append((hit, weight))
    return tuple(restricted)


def _build_lex_incidence(
    pool: Sequence[int],
    lex_features: Sequence[tuple[NDArray[np.int32], float]],
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    if not pool or not lex_features:
        return np.zeros((len(pool), 0), dtype=np.bool_), np.zeros(0, dtype=np.float64)
    pool_i32 = np.asarray(pool, dtype=np.int32)
    cols: list[NDArray[np.bool_]] = []
    weights: list[float] = []
    for pts, weight in lex_features:
        if pts.size == 0:
            continue
        ins = np.searchsorted(pts, pool_i32)
        hit = (ins < pts.size) & (pts[np.minimum(ins, pts.size - 1)] == pool_i32)
        if bool(hit.any()):
            cols.append(hit)
            weights.append(weight)
    if not cols:
        return np.zeros((len(pool), 0), dtype=np.bool_), np.zeros(0, dtype=np.float64)
    return np.column_stack(cols).astype(np.bool_, copy=False), np.asarray(weights, dtype=np.float64)


def _score_query_evidence(
    idx: RetrievalIndex,
    query_embedding: NDArray[np.float32],
    query_text: str,
    conn: sqlite3.Connection,
    eligible: NDArray[np.bool_],
    excl_pos: list[int],
    n_eff: int,
    t_path: float,
    ops: DiffusionOperators,
    *,
    strict: bool = True,
) -> tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    float,
    float,
    dict[int, NDArray[np.float32]],
    tuple[tuple[NDArray[np.int32], float], ...],
]:
    all_elig = n_eff == idx.size
    d_bridge = max(4, math.ceil(math.sqrt(n_eff)))
    d_query = max(8, n_eff // 2)
    vec_cache: dict[int, NDArray[np.float32]] = {}

    with snapshot_tx(conn, require_fts=True):
        if excl_pos:
            fetch_point_vectors(conn, idx, excl_pos, vec_cache, strict=strict)
            kept_excl = [p for p in excl_pos if p in vec_cache]
            excl_mat = np.vstack([vec_cache[p] for p in kept_excl]) if kept_excl else None
        else:
            excl_mat = None
        q_hat = prepare_query_vector(idx, query_embedding, exclude_vecs=excl_mat)
        all_q_cos = compute_all_query_cosines(idx, q_hat)
        q_eff = norm_entity_text(query_text)
        q_anchors = extract_multilingual_anchors(
            conn, idx, eligible, q_eff, max_df_filter=d_query, all_eligible=all_elig, n_eff=n_eff
        )
        q_trefs = extract_title_references(
            q_eff,
            idx,
            conn,
            eligible,
            n_eff,
            d_query,
            d_bridge,
            all_eligible=all_elig,
        )

        pos_cos = np.clip(all_q_cos.astype(np.float64), 0.0, TANGENT_COS_CLIP)
        if not all_elig:
            pos_cos[~eligible] = 0.0
        sem_n = eval_pos_beta_nats_lut(pos_cos, idx.d_eff, idx.sem_beta_lut, idx.sem_beta_lut_diff, idx.sem_beta_scale)
        lex_features = _extract_lexical_features(n_eff, q_anchors, q_trefs)
        lex_n = _accumulate_lexical_nats(idx.size, lex_features)

        ev = sem_n + lex_n
        ev /= t_path
        if all_elig:
            ev_max = float(ev.max())
            ex = np.exp(ev - ev_max)
        else:
            ev_max = float(ev[eligible].max())
            ex = np.where(eligible, np.exp(ev - ev_max), 0.0)
        ex_sum = max(float(ex.sum()), 1e-12)
        a0 = (ex / ex_sum).astype(np.float32)
        a0 = _sharpen_hop0_frontier(
            conn, idx, a0, q_hat, lex_n, eligible, n_eff, t_path, vec_cache, sem_n=sem_n, strict=strict
        )

    steered_ops = apply_tangent_steer_ops(
        ops,
        all_q_cos if all_elig else np.where(eligible, all_q_cos, np.float32(0.0)),
        idx.d_eff,
        idx.size,
        t_path,
    )
    el_f = None if all_elig else eligible.astype(np.float32)
    sem_scaled = sem_n / t_path
    mx_sem = float(sem_scaled.max()) if all_elig else float(sem_scaled[eligible].max())
    sem_scaled -= mx_sem
    np.exp(sem_scaled, out=sem_scaled)
    if not all_elig:
        sem_scaled[~eligible] = 0.0
    l_vec = sem_scaled.astype(np.float32)
    post = diffuse_citation(steered_ops, a0, l_vec, el_f, n_eff)
    post = _apply_title_ref_noisy_or(idx, steered_ops, post, q_trefs, sem_n, l_vec, el_f, eligible, n_eff, t_path)
    return q_hat, a0, post, all_q_cos, ev_max, ex_sum, vec_cache, lex_features


def _order_candidates_distinct_first(
    idx: RetrievalIndex,
    post: NDArray[np.float32],
    all_q_cos: NDArray[np.float32],
    pos_list: NDArray[np.intp] | Sequence[int],
) -> tuple[list[int], int]:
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


def _distinct_pool(
    idx: RetrievalIndex,
    post: NDArray[np.float32],
    all_q_cos: NDArray[np.float32],
    eligible: NDArray[np.bool_],
    dpp_k: int,
    n_eff: int,
) -> tuple[list[int], int]:
    all_elig = n_eff == idx.size
    elig_pos = np.arange(idx.size, dtype=np.intp) if all_elig else np.flatnonzero(eligible)
    n_elig_int = int(elig_pos.size)
    m_law = math.ceil(2.0 * math.log(float(n_eff) + 1.0))
    m_target = max(dpp_k, m_law)
    k_pool = min(n_elig_int, max(m_target * 8, 256))
    need_n = min(m_target, n_elig_int)
    post_e = post if all_elig else post[elig_pos]
    while k_pool < n_elig_int:
        sub_idx = np.argpartition(-post_e, k_pool - 1)[:k_pool]
        cands = sub_idx if all_elig else elig_pos[sub_idx]
        order, n_distinct_found = _order_candidates_distinct_first(idx, post, all_q_cos, cands)
        p_cut = float(post_e[sub_idx].min())
        if need_n == 0 or (n_distinct_found >= need_n and float(post[order[need_n - 1]]) > p_cut):
            return order, min(n_distinct_found, m_law)
        k_pool = min(n_elig_int, k_pool * 4)
    order, n_distinct_found = _order_candidates_distinct_first(idx, post, all_q_cos, elig_pos)
    return order, min(n_distinct_found, m_law)


def _stack_cached_or_1bit_vecs(
    idx: RetrievalIndex,
    positions: Sequence[int],
    vec_map: Mapping[int, NDArray[np.float32]] | None,
) -> NDArray[np.float32]:
    if not positions:
        return np.zeros((0, idx.dim), dtype=np.float32)
    if vec_map is None:
        return unpack_1bit_signed(idx.codes, list(positions), idx.dim)
    missing = [p for p in positions if p not in vec_map]
    if not missing:
        return np.vstack([vec_map[p] for p in positions]).astype(np.float32, copy=False)
    fallback = dict(zip(missing, unpack_1bit_signed(idx.codes, missing, idx.dim), strict=True))
    return np.vstack([vec_map[p] if p in vec_map else fallback[p] for p in positions]).astype(np.float32, copy=False)


def _select_ranked_positions(
    idx: RetrievalIndex,
    post: NDArray[np.float32],
    order: Sequence[int],
    m_pool: int,
    dpp_k: int,
    *,
    q_hat: NDArray[np.float32],
    t_path: float,
    vec_map: Mapping[int, NDArray[np.float32]] | None = None,
    lex_features: Sequence[tuple[NDArray[np.int32], float]] = (),
) -> tuple[tuple[tuple[int, float], ...], int]:
    if len(order) > 1:
        pool = list(order[:m_pool])
        if len(pool) <= 1 or dpp_k <= 1:
            reranked = pool[: min(dpp_k, len(pool))]
        else:
            v_pool = _stack_cached_or_1bit_vecs(idx, pool, vec_map)
            lex_mask, lex_weights = _build_lex_incidence(pool, lex_features)
            reranked = rerank_twospace_orth(
                idx,
                post,
                pool,
                q_hat=q_hat,
                v_pool=v_pool,
                top_k=dpp_k,
                t_path=t_path,
                lex_mask=lex_mask,
                lex_weights=lex_weights,
            )
        target = min(dpp_k, len(order))
        if len(reranked) < target:
            reranked = reranked + list(order[m_pool : m_pool + (target - len(reranked))])
        selected_pos = reranked
    else:
        selected_pos = list(order[: min(dpp_k, len(order))])

    ranked_list: list[tuple[int, float]] = []
    prev_sc = math.inf
    for p in selected_pos:
        raw_sc = float(post[p])
        sc = raw_sc if not ranked_list else min(prev_sc - 1e-9, raw_sc)
        prev_sc = sc
        ranked_list.append((int(idx.chunk_ids[p]), sc))
    return tuple(ranked_list), len(selected_pos)


def _build_search_result(
    idx: RetrievalIndex,
    post: NDArray[np.float32],
    all_q_cos: NDArray[np.float32],
    eligible: NDArray[np.bool_],
    order: Sequence[int],
    m_pool: int,
    *,
    top_k: int,
    dpp_k: int,
    n_eff: int,
    log_bf: float,
    q_hat: NDArray[np.float32],
    t_path: float,
    vec_map: Mapping[int, NDArray[np.float32]] | None = None,
    lex_features: Sequence[tuple[NDArray[np.int32], float]] = (),
) -> SearchResult:
    ranked_out, n_candidates = _select_ranked_positions(
        idx,
        post,
        order,
        m_pool,
        dpp_k,
        q_hat=q_hat,
        t_path=t_path,
        vec_map=vec_map,
        lex_features=lex_features,
    )
    deduped = dedup_ranked_positions(idx, ranked_out, limit=top_k + 3, include_island=True)
    top_entries = deduped[:top_k]
    next_entries = deduped[top_k : top_k + 3]
    top_k_pos = [p for p, _, _ in top_entries]
    next_pos = [p for p, _, _ in next_entries]
    all_elig = n_eff == idx.size
    post_sum = float(post.sum()) if all_elig else float(post[eligible].sum())
    coverage = min(1.0, max(0.0, float(post[top_k_pos].sum() / max(post_sum, 1e-12)))) if top_k_pos else 0.0
    next_candidates = tuple((cid, sc) for _, cid, sc in next_entries)
    links = extract_candidate_links(idx, top_k_pos, next_pos)
    top1_cos = float(all_q_cos.max()) if all_elig else float(all_q_cos[eligible].max())
    return SearchResult(
        ranked=ranked_out,
        log_bf=log_bf,
        max_chunk_score=ranked_out[0][1] if ranked_out else 0.0,
        top1_cosine=top1_cos,
        d_eff=idx.d_eff,
        n_candidates=n_candidates,
        coverage=coverage,
        next_candidates=next_candidates,
        links=links,
    )


def _lookup_cached_sentences(
    idx: RetrievalIndex,
    kept_sub: Sequence[int],
    ptr_by_pos: Mapping[int, ChunkPointer],
) -> dict[int, NDArray[np.float16]]:
    cached: dict[int, NDArray[np.float16]] = {}
    with CACHE_LOCK:
        for p in kept_sub:
            if (ptr := ptr_by_pos.get(p)) is None:
                continue
            if (mat_f16 := idx.sent_vec_cache.get((int(ptr.chunk_id), ptr.source_hash))) is not None:
                cached[p] = mat_f16
    return cached


def _prepare_keff_plan(
    idx: RetrievalIndex,
    *,
    q_hat: NDArray[np.float32],
    a0: NDArray[np.float32],
    post: NDArray[np.float32],
    all_q_cos: NDArray[np.float32],
    eligible: NDArray[np.bool_],
    order: list[int],
    cand: list[int],
    kept_sub: list[int],
    i_chunk: NDArray[np.float64],
    ptr_by_pos: Mapping[int, ChunkPointer],
    vec_cache: dict[int, NDArray[np.float32]],
    corpus_root: Path | str,
    wiki_root: Path | str | None,
    raw_root: Path | str | None,
    embedding_task_mode: str,
    m_pool: int,
    top_k: int,
    dpp_k: int,
    n_eff: int,
    t_path: float,
    log_bf: float,
    lex_features: Sequence[tuple[NDArray[np.int32], float]] = (),
) -> SearchResult | SentenceRescorePlan:
    cached_sent_vecs = _lookup_cached_sentences(idx, kept_sub, ptr_by_pos)
    hydrated_files: dict[str, tuple[Path, str, list[str]] | None] = {}
    sent_offsets, formatted_sentences = hydrate_keff_sentences(
        idx,
        kept_sub,
        ptr_by_pos,
        corpus_root,
        wiki_root,
        embedding_task_mode,
        raw_root=raw_root,
        file_cache=hydrated_files,
        cached_positions=cached_sent_vecs,
    )
    if formatted_sentences or cached_sent_vecs:
        cand_vecs = _stack_cached_or_1bit_vecs(idx, cand, vec_cache)
        plan = SentenceRescorePlan(
            q_hat=q_hat,
            a0=a0,
            post=post,
            all_q_cos=all_q_cos,
            eligible=eligible,
            order=tuple(order),
            cand=tuple(cand),
            sub=tuple(kept_sub),
            i_chunk=i_chunk,
            sent_offsets=sent_offsets,
            formatted_sentences=formatted_sentences,
            m_pool=m_pool,
            top_k=top_k,
            dpp_k=dpp_k,
            n_eff=n_eff,
            t_path=t_path,
            log_bf=log_bf,
            cand_vecs=cand_vecs,
            ptr_by_pos=ptr_by_pos,
            hydrated_files=hydrated_files,
            cached_sent_vecs=cached_sent_vecs,
            lex_features=_restrict_lex_features(cand, lex_features),
        )
        return (
            plan
            if formatted_sentences
            else finalize_search_rescore(idx, plan, np.zeros((0, idx.dim), dtype=np.float32))
        )
    return _build_search_result(
        idx,
        post,
        all_q_cos,
        eligible,
        order,
        m_pool,
        top_k=top_k,
        dpp_k=dpp_k,
        n_eff=n_eff,
        log_bf=log_bf,
        q_hat=q_hat,
        t_path=t_path,
        vec_map=vec_cache,
        lex_features=lex_features,
    )


def prepare_search_rescore(
    idx: RetrievalIndex,
    query_embedding: NDArray[np.float32],
    *,
    query_text: str = "",
    conn: sqlite3.Connection | None = None,
    top_k: int = 10,
    pool_k: int | None = None,
    path_glob: str | None = None,
    masked_rel_paths: Collection[str] | None = None,
    exclude_chunk_ids: Sequence[int] | None = None,
    corpus_root: Path | str | None = None,
    wiki_root: Path | str | None = None,
    raw_root: Path | str | None = None,
    embedding_task_mode: str = "distinct-titled",
    strict: bool = True,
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
    dpp_k = pool_k if pool_k is not None else top_k
    kept_sub: list[int] = []
    i_chunk = np.zeros(0, dtype=np.float64)
    ptr_by_pos: dict[int, ChunkPointer] = {}
    with snapshot_tx(conn, require_fts=True):
        q_hat, a0, post, all_q_cos, ev_max, ex_sum, vec_cache, lex_features = _score_query_evidence(
            idx, query_embedding, query_text, conn, eligible, excl_pos, n_eff, t_path, ops, strict=strict
        )
        log_bf = float(ev_max + math.log(ex_sum) - math.log(float(n_eff)))
        order, m_pool = _distinct_pool(idx, post, all_q_cos, eligible, dpp_k, n_eff)
        cand = order[: min(max(top_k, m_pool), len(order))] if corpus_root is not None and len(order) > 1 else []
        k_eff = shannon_keff(post, cand) if cand else 0
        sub = cand[:k_eff] if k_eff > 1 else []
        if sub:
            fetch_point_vectors(conn, idx, cand, vec_cache, strict=strict)
            if not strict:
                sub = [p for p in sub if p in vec_cache]
            if len(sub) > 1:
                v_sub = np.vstack([vec_cache[p] for p in sub]).astype(np.float32, copy=False)
                c_sub = np.clip(v_sub.astype(np.float64) @ q_hat.astype(np.float64), -1.0, 1.0)
                i_sub = parametric_null_nats_vec(np.maximum(0.0, c_sub), idx.d_eff)
                kept_sub = prune_inert_keff_candidates(
                    idx,
                    post=post,
                    a0=a0,
                    cand=cand,
                    sub=sub,
                    i_chunk=i_sub,
                    t_path=t_path,
                    k_win=max(top_k + 3, m_pool, dpp_k),
                )
                if kept_sub:
                    kept_idx = {p: k for k, p in enumerate(sub)}
                    ptr_by_pos = fetch_chunk_pointers(conn, idx, cand, strict=strict)
                    if not strict:
                        kept_sub = [p for p in kept_sub if p in ptr_by_pos]
                    if len(kept_sub) > 1:
                        i_chunk = np.asarray([i_sub[kept_idx[p]] for p in kept_sub], dtype=np.float64)
                    else:
                        kept_sub = []
        elif len(order) > 1 and m_pool > 1:
            fetch_point_vectors(conn, idx, order[:m_pool], vec_cache, strict=strict)
    if kept_sub and corpus_root is not None:
        return _prepare_keff_plan(
            idx,
            q_hat=q_hat,
            a0=a0,
            post=post,
            all_q_cos=all_q_cos,
            eligible=eligible,
            order=order,
            cand=cand,
            kept_sub=kept_sub,
            i_chunk=i_chunk,
            ptr_by_pos=ptr_by_pos,
            vec_cache=vec_cache,
            corpus_root=corpus_root,
            wiki_root=wiki_root,
            raw_root=raw_root,
            embedding_task_mode=embedding_task_mode,
            m_pool=m_pool,
            top_k=top_k,
            dpp_k=dpp_k,
            n_eff=n_eff,
            t_path=t_path,
            log_bf=log_bf,
            lex_features=lex_features,
        )
    return _build_search_result(
        idx,
        post,
        all_q_cos,
        eligible,
        order,
        m_pool,
        top_k=top_k,
        dpp_k=dpp_k,
        n_eff=n_eff,
        log_bf=log_bf,
        q_hat=q_hat,
        t_path=t_path,
        vec_map=vec_cache,
        lex_features=lex_features,
    )


def finalize_search_rescore(
    idx: RetrievalIndex,
    plan: SentenceRescorePlan,
    sentence_embeddings: NDArray[np.float32] | Sequence[Sequence[float]],
) -> SearchResult:
    """Apply Bonferroni sentence MaxSim mass-conserving Hop-0 update and two-space orth rerank over `plan`."""
    post_s = apply_keff_rescore_mass(idx, plan, sentence_embeddings)
    cand_ord, _ = _order_candidates_distinct_first(idx, post_s, plan.all_q_cos, plan.cand)
    new_order = cand_ord + list(plan.order[len(plan.cand) :])
    vec_map = (
        {p: plan.cand_vecs[i] for i, p in enumerate(plan.cand)}
        if plan.cand_vecs is not None and len(plan.cand) == plan.cand_vecs.shape[0]
        else None
    )
    return _build_search_result(
        idx,
        post_s,
        plan.all_q_cos,
        plan.eligible,
        new_order,
        min(plan.m_pool, len(cand_ord)),
        top_k=plan.top_k,
        dpp_k=plan.dpp_k,
        n_eff=plan.n_eff,
        log_bf=plan.log_bf,
        q_hat=plan.q_hat,
        t_path=plan.t_path,
        vec_map=vec_map,
        lex_features=plan.lex_features,
    )


def search_index(
    idx: RetrievalIndex,
    query_embedding: NDArray[np.float32],
    *,
    query_text: str = "",
    conn: sqlite3.Connection | None = None,
    top_k: int = 10,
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
) -> SearchResult:
    """Run M_EPIC4_KEFF retrieval: L4f <f2> frontier sharpening, L4c diffusion, Keff sentence MaxSim, and DPP."""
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
    )
    if isinstance(prepared, SearchResult):
        return prepared
    assert embed_fn is not None
    sent_vecs = np.asarray(embed_fn(list(prepared.formatted_sentences)), dtype=np.float32)
    return finalize_search_rescore(idx, prepared, sent_vecs)


def _validate_neighbor_inputs(
    idx: RetrievalIndex,
    chunk_id: int,
    conn: sqlite3.Connection | None,
    top_k: int,
    path_glob: str | None,
    masked_rel_paths: Collection[str] | None,
) -> tuple[int, NDArray[np.bool_], NDArray[np.intp]] | None:
    require_strict_int(chunk_id, "chunk_id")
    if (pos := idx.pos_of(chunk_id)) is None:
        raise YawRuntimeError("INVALID_INPUT", f"Unknown chunk_id={chunk_id}.")
    require_strict_int(top_k, "top_k", min_value=1)
    if conn is None:
        raise YawRuntimeError("CONSISTENCY_ERROR", "expand_citation_neighbors requires an active SQLite connection.")
    if idx.size <= 1:
        return None
    if idx.citation_graph is None or idx.diffusion_ops is None or idx.rotator is None:
        raise YawRuntimeError("CONSISTENCY_ERROR", "RetrievalIndex is missing CitationGraph or DiffusionOperators.")
    eligible = eligible_mask(idx, path_glob=path_glob, masked_rel_paths=masked_rel_paths)
    eligible[pos] = False
    elig_pos = np.flatnonzero(eligible)
    return (pos, eligible, elig_pos) if elig_pos.size else None


def expand_citation_neighbors(
    idx: RetrievalIndex,
    chunk_id: int,
    *,
    corpus_root: Path | str,
    wiki_root: Path | str | None = None,
    raw_root: Path | str | None = None,
    conn: sqlite3.Connection | None = None,
    top_k: int = 6,
    path_glob: str | None = None,
    masked_rel_paths: Collection[str] | None = None,
) -> list[tuple[int, float]]:
    """Expand isotropic 1-bit cosines, lexical IDF, tangent-steered citation diffusion, and AST-island nats."""
    validated = _validate_neighbor_inputs(idx, chunk_id, conn, top_k, path_glob, masked_rel_paths)
    if validated is None:
        return []
    assert conn is not None and idx.citation_graph is not None and idx.diffusion_ops is not None
    pos, eligible, elig_pos = validated

    c_root, w_root, r_root = resolve_roots(corpus_root, wiki_root, raw_root)
    vec_cache: dict[int, NDArray[np.float32]] = {}
    with snapshot_tx(conn, require_fts=True):
        src_ptr = fetch_chunk_pointers(conn, idx, [pos])[pos]
        fetch_point_vectors(conn, idx, [pos], vec_cache)
    src_hp = hydrate_passage(
        src_ptr,
        c_root,
        strict=True,
        path_cache=idx.resolved_path_cache,
        wiki_root=w_root,
        raw_root=r_root,
    )
    n_elig_total = int(elig_pos.size) + 1
    lex_cap = min(int(elig_pos.size), max(top_k, math.ceil(2.0 * math.log(float(n_elig_total) + 1.0))))
    with snapshot_tx(conn, require_fts=True):
        all_u_cos = compute_all_query_cosines(idx, vec_cache[pos])
        cos_scores = all_u_cos[elig_pos].astype(np.float64)
        lex_hits = lexical_search(
            idx,
            src_hp.text,
            conn,
            top_k=lex_cap,
            path_glob=path_glob,
            masked_rel_paths=masked_rel_paths,
            max_df_filter=max(8, n_elig_total // 2),
        )

    sem_nats = eval_pos_beta_nats_lut(
        np.clip(cos_scores.astype(np.float64), 0.0, TANGENT_COS_CLIP),
        idx.d_eff,
        idx.sem_beta_lut,
        idx.sem_beta_lut_diff,
        idx.sem_beta_scale,
    )
    scores = np.zeros(idx.size, dtype=np.float64)
    scores[elig_pos] = sem_nats
    for cid, lv in lex_hits:
        if (p := idx.pos_of(cid)) is not None and eligible[p]:
            scores[p] += float(lv)

    elig_with_src = eligible.copy()
    elig_with_src[pos] = True
    t_path = math.sqrt(max(1.0, idx.d_eff) / max(1.0, math.log(float(n_elig_total) + 1.0)))
    ops = (
        idx.diffusion_ops
        if int(elig_with_src.sum()) == idx.size
        else build_diffusion_operators(
            idx.citation_graph,
            idx.path_idx,
            codes=idx.codes,
            dim=idx.dim,
            d_eff=idx.d_eff,
            eligible=elig_with_src,
            base_ops=idx.diffusion_ops,
        )
    )
    ops = apply_tangent_steer_ops(ops, np.where(elig_with_src, all_u_cos, np.float32(0.0)), idx.d_eff, idx.size, t_path)
    sem_full = np.zeros(idx.size, dtype=np.float64)
    sem_full[elig_pos] = sem_nats
    sem_full[pos] = float(sem_nats.max()) if elig_pos.size > 0 else 0.0
    sem_scaled = sem_full / t_path
    mx_sem = float(sem_scaled[elig_with_src].max())
    l_vec = np.where(elig_with_src, np.exp(sem_scaled - mx_sem), 0.0).astype(np.float32)
    seed = np.zeros(idx.size, dtype=np.float32)
    seed[pos] = 1.0
    p_diff = diffuse_citation(ops, seed, l_vec, elig_with_src.astype(np.float32), n_elig_total)
    diff_pos = elig_pos[p_diff[elig_pos] > 0.0]
    if diff_pos.size:
        scores[diff_pos] += np.log1p(float(n_elig_total) * p_diff[diff_pos].astype(np.float64))

    is_pos, ie_pos = int(idx.ast_island_start[pos]), int(idx.ast_island_end[pos])
    if (is_pos, ie_pos) != (1, 1):
        same_island = elig_pos[
            (idx.path_idx[elig_pos] == idx.path_idx[pos])
            & (idx.ast_island_start[elig_pos] == is_pos)
            & (idx.ast_island_end[elig_pos] == ie_pos)
        ]
        if same_island.size:
            scores[same_island] += math.log(max(1.0, float(n_elig_total) / float(same_island.size + 1)))

    sc_e = scores[elig_pos]
    if top_k < int(elig_pos.size):
        cut = float(sc_e[np.argpartition(-sc_e, top_k - 1)[:top_k]].min())
        cand_e = elig_pos[sc_e >= cut]
    else:
        cand_e = elig_pos
    cand_e = cand_e[np.lexsort((idx.chunk_ids[cand_e], -all_u_cos[cand_e], -scores[cand_e]))[:top_k]]
    return list(zip(idx.chunk_ids[cand_e].tolist(), scores[cand_e].tolist(), strict=True))


@dataclass(frozen=True, slots=True)
class CounterfactualPass1:
    """Pass-1 query evidence, tangent-steered operators, and diffusion posterior for a counterfactual re-rank."""

    q_hat: NDArray[np.float32]
    steered_ops: DiffusionOperators
    a0: NDArray[np.float32]
    l_vec: NDArray[np.float32]
    post_1: NDArray[np.float32]
    q_anchors: tuple[tuple[str, NDArray[np.int32]], ...]
    t_path: float
    ev_max: float
    ex_sum: float
    d_query: int


def prepare_counterfactual_pass1(
    idx: RetrievalIndex, conn: sqlite3.Connection, query: str, query_embedding: NDArray[np.float32]
) -> CounterfactualPass1:
    """Compute unmasked Pass-1 Hop-0 evidence and tangent-steered citation diffusion for `query`."""
    if idx.size == 0 or idx.diffusion_ops is None:
        raise YawRuntimeError("CONSISTENCY_ERROR", "Counterfactual re-rank requires a non-empty diffusion index.")
    n = idx.size
    q_hat = prepare_query_vector(idx, query_embedding)
    all_q_cos = compute_all_query_cosines(idx, q_hat)
    t_path = math.sqrt(max(1.0, idx.d_eff) / max(1.0, math.log(float(n) + 1.0)))
    sem_n = eval_pos_beta_nats_lut(
        np.clip(all_q_cos.astype(np.float64), 0.0, TANGENT_COS_CLIP),
        idx.d_eff,
        idx.sem_beta_lut,
        idx.sem_beta_lut_diff,
        idx.sem_beta_scale,
    )
    eligible = np.ones(n, dtype=bool)
    d_query, d_bridge = max(8, n // 2), max(4, math.ceil(math.sqrt(n)))
    with snapshot_tx(conn, require_fts=True):
        q_eff = norm_entity_text(query)
        q_anchors = extract_multilingual_anchors(
            conn, idx, eligible, q_eff, max_df_filter=d_query, all_eligible=True, n_eff=n
        )
        q_trefs = extract_title_references(q_eff, idx, conn, eligible, n, d_query, d_bridge, all_eligible=True)
    lex_n = _accumulate_lexical_nats(n, _extract_lexical_features(n, q_anchors, q_trefs))
    ev = (sem_n + lex_n) / t_path
    ev_max = float(ev.max())
    ex = np.exp(ev - ev_max)
    ex_sum = max(float(ex.sum()), 1e-12)
    a0 = (ex / ex_sum).astype(np.float32)
    steered_ops = apply_tangent_steer_ops(idx.diffusion_ops, all_q_cos, idx.d_eff, n, t_path)
    sem_sc = sem_n / t_path
    l_vec = np.exp(sem_sc - float(sem_sc.max())).astype(np.float32)
    post_1 = diffuse_citation(steered_ops, a0, l_vec, None, n)
    return CounterfactualPass1(q_hat, steered_ops, a0, l_vec, post_1, tuple(q_anchors), t_path, ev_max, ex_sum, d_query)


def _primary_doc_order(idx: RetrievalIndex, post: NDArray[np.float32]) -> tuple[list[int], dict[int, float]]:
    best_by_doc: dict[int, float] = {}
    for pos in range(idx.size):
        rel = idx.rel_path_at(pos)
        if is_wiki_rel_path(rel) or is_raw_rel_path(rel):
            continue
        doc_id = int(idx.path_idx[pos])
        sc = float(post[pos])
        if sc > best_by_doc.get(doc_id, -1.0):
            best_by_doc[doc_id] = sc
    return sorted(best_by_doc, key=lambda d: (-best_by_doc[d], d)), best_by_doc


def _has_counterfactual_lift(
    idx: RetrievalIndex,
    pass1: CounterfactualPass1,
    post_2: NDArray[np.float32],
    cited_pos: Sequence[int],
) -> bool:
    p1_order, p1_scores = _primary_doc_order(idx, pass1.post_1)
    p2_order, p2_scores = _primary_doc_order(idx, post_2)
    if not p1_order or not p2_order:
        return True
    r1 = {d: i + 1 for i, d in enumerate(p1_order)}
    r2 = {d: i + 1 for i, d in enumerate(p2_order)}
    cited_docs = {int(idx.path_idx[p]) for p in cited_pos}
    has_lift = any(r2[d] < r1[d] for d in cited_docs if d in r1 and d in r2)
    if not has_lift and all(r1.get(d, 999) <= 5 for d in cited_docs):
        has_lift = all(r2.get(d, 999) <= 5 for d in cited_docs) and any(
            p2_scores.get(d, 0.0) > p1_scores.get(d, 0.0) for d in cited_docs
        )
    if not has_lift:
        return False
    p1_top5, p2_top5 = set(p1_order[:5]), set(p2_order[:5])
    return not any(
        0 < int(pts.size) <= pass1.d_query
        and any(int(idx.path_idx[p]) in p1_top5 for p in pts)
        and not any(int(idx.path_idx[p]) in p2_top5 for p in pts)
        for _, pts in pass1.q_anchors
    )


def eval_counterfactual_rerank(
    idx: RetrievalIndex,
    conn: sqlite3.Connection,
    query: str,
    title: str,
    body: str,
    cited_ids: Sequence[int],
    query_embedding: NDArray[np.float32],
    card_embedding: NDArray[np.float32],
) -> bool:
    """Return True iff injecting the card's Hop-0 mass lifts cited primary docs without evicting covered facets."""
    cited_pos = [
        p
        for cid in dict.fromkeys(cited_ids)
        if (p := idx.pos_of(int(cid))) is not None
        and not is_wiki_rel_path(idx.rel_path_at(p))
        and not is_raw_rel_path(idx.rel_path_at(p))
    ]
    if not cited_pos or idx.size == 0 or idx.citation_graph is None or idx.diffusion_ops is None:
        return True
    pass1 = prepare_counterfactual_pass1(idx, conn, query, query_embedding)
    w_hat = prepare_query_vector(idx, card_embedding)
    cos_w = float(np.clip(w_hat @ pass1.q_hat, 0.0, 1.0))
    sem_w = float(
        eval_pos_beta_nats_lut(
            np.array([cos_w], dtype=np.float64), idx.d_eff, idx.sem_beta_lut, idx.sem_beta_lut_diff, idx.sem_beta_scale
        )[0]
    )
    card_cf = f"{title}\n{body}".casefold()
    lex_w = sum(
        math.log((float(idx.size) + 1.0) / (float(pts.size) + 1.5))
        for label, pts in pass1.q_anchors
        if pts.size and label.split(":", 1)[-1] in card_cf
    )
    if sem_w + lex_w <= 0.0:
        return False
    w_ex = math.exp(min(50.0, (sem_w + lex_w) / pass1.t_path - pass1.ev_max))
    w_mass = w_ex / (pass1.ex_sum + w_ex)
    bridge_vec = np.zeros(idx.size, dtype=np.float32)
    for p in cited_pos:
        bridge_vec[p] = max(float(pass1.l_vec[p]), 1e-6)
    if (b_sum := float(bridge_vec.sum())) > 1e-12:
        bridge_vec /= b_sum
    a0_cf = ((1.0 - w_mass) * pass1.a0 + 0.5 * w_mass * bridge_vec).astype(np.float32)
    if (s_cf := float(a0_cf.sum())) > 1e-12:
        a0_cf /= s_cf
    post_2 = diffuse_citation(pass1.steered_ops, a0_cf, pass1.l_vec, None, idx.size)
    return _has_counterfactual_lift(idx, pass1, post_2, cited_pos)
