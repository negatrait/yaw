"""Evidence fusion, Hop-0 frontier sharpening, and Tier-0 search orchestration."""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Collection, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from yaw.core import ChunkPointer, EmbedFn, YawRuntimeError, require_strict_int
from yaw.retrieval.db import norm_entity_text, snapshot_tx
from yaw.retrieval.diffusion import (
    apply_tangent_steer_ops,
    compute_all_query_cosines,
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
from yaw.retrieval.ranking import (
    build_search_result,
    distinct_pool,
    order_candidates_distinct_first,
)
from yaw.retrieval.rescore import (
    accumulate_lexical_nats,
    apply_keff_rescore_mass,
    extract_lexical_features,
    prepare_keff_plan,
    prune_inert_keff_candidates,
    shannon_keff,
)
from yaw.retrieval.types import (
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
        if q_chk.shape[0] != idx.dim or not np.all(np.isfinite(q_chk)):
            raise YawRuntimeError("INVALID_INPUT", "Query embedding must match dim, be finite, and non-zero.")
        q_chk_norm = float(np.linalg.norm(q_chk.astype(np.float64)))
        if not math.isfinite(q_chk_norm) or q_chk_norm <= 1e-12:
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
        lex_features = extract_lexical_features(n_eff, q_anchors, q_trefs)
        lex_n = accumulate_lexical_nats(idx.size, lex_features)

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


def _resolve_keff_subpool(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    post: NDArray[np.float32],
    order: list[int],
    m_pool: int,
    top_k: int,
    vec_cache: dict[int, NDArray[np.float32]],
    corpus_root: Path | str | None,
    *,
    strict: bool,
) -> tuple[list[int], list[int]]:
    """Select the initial k_eff candidate subpool and warm point vector cache."""
    cand = order[: min(max(top_k, m_pool), len(order))] if corpus_root is not None and len(order) > 1 else []
    k_eff = shannon_keff(post, cand) if cand else 0
    sub = cand[:k_eff] if k_eff > 1 else []
    if not sub:
        if len(order) > 1 and m_pool > 1:
            fetch_point_vectors(conn, idx, order[:m_pool], vec_cache, strict=strict)
        return cand, []
    fetch_point_vectors(conn, idx, cand, vec_cache, strict=strict)
    if not strict:
        sub = [p for p in sub if p in vec_cache]
    return cand, (sub if len(sub) > 1 else [])


def _select_keff_candidates(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    q_hat: NDArray[np.float32],
    a0: NDArray[np.float32],
    post: NDArray[np.float32],
    order: list[int],
    m_pool: int,
    top_k: int,
    dpp_k: int,
    t_path: float,
    vec_cache: dict[int, NDArray[np.float32]],
    corpus_root: Path | str | None,
    *,
    strict: bool,
) -> tuple[list[int], list[int], NDArray[np.float64], dict[int, ChunkPointer]]:
    cand, sub = _resolve_keff_subpool(conn, idx, post, order, m_pool, top_k, vec_cache, corpus_root, strict=strict)
    if not sub:
        return cand, [], np.zeros(0, dtype=np.float64), {}
    v_sub = np.vstack([vec_cache[p] for p in sub]).astype(np.float32, copy=False)
    c_sub = np.clip(v_sub.astype(np.float64) @ q_hat.astype(np.float64), -1.0, 1.0)
    i_sub = parametric_null_nats_vec(np.maximum(0.0, c_sub), idx.d_eff)
    kept_sub = prune_inert_keff_candidates(
        idx, post=post, a0=a0, cand=cand, sub=sub, i_chunk=i_sub, t_path=t_path, k_win=max(top_k + 3, m_pool, dpp_k)
    )
    if not kept_sub:
        return cand, [], np.zeros(0, dtype=np.float64), {}
    kept_idx = {p: k for k, p in enumerate(sub)}
    ptr_by_pos = fetch_chunk_pointers(conn, idx, cand, strict=strict)
    if not strict:
        kept_sub = [p for p in kept_sub if p in ptr_by_pos]
    if len(kept_sub) <= 1:
        return cand, [], np.zeros(0, dtype=np.float64), {}
    i_chunk = np.asarray([i_sub[kept_idx[p]] for p in kept_sub], dtype=np.float64)
    return cand, kept_sub, i_chunk, ptr_by_pos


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
    with snapshot_tx(conn, require_fts=True):
        q_hat, a0, post, all_q_cos, ev_max, ex_sum, vec_cache, lex_features = _score_query_evidence(
            idx, query_embedding, query_text, conn, eligible, excl_pos, n_eff, t_path, ops, strict=strict
        )
        log_bf = float(ev_max + math.log(ex_sum) - math.log(float(n_eff)))
        order, m_pool = distinct_pool(idx, post, all_q_cos, eligible, dpp_k, n_eff)
        cand, kept_sub, i_chunk, ptr_by_pos = _select_keff_candidates(
            conn, idx, q_hat, a0, post, order, m_pool, top_k, dpp_k, t_path, vec_cache, corpus_root, strict=strict
        )
    if kept_sub and corpus_root is not None:
        plan = prepare_keff_plan(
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
        if plan is not None:
            return (
                plan
                if plan.formatted_sentences
                else finalize_search_rescore(idx, plan, np.zeros((0, idx.dim), dtype=np.float32))
            )
    return build_search_result(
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
    cand_ord, _ = order_candidates_distinct_first(idx, post_s, plan.all_q_cos, plan.cand)
    new_order = cand_ord + list(plan.order[len(plan.cand) :])
    vec_map = (
        {p: plan.cand_vecs[i] for i, p in enumerate(plan.cand)}
        if plan.cand_vecs is not None and len(plan.cand) == plan.cand_vecs.shape[0]
        else None
    )
    return build_search_result(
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
