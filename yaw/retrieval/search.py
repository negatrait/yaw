"""Evidence fusion, Hop-0 frontier sharpening, search orchestration, and neighbor expansion."""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Collection, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from yaw.core import EmbedFn, YawRuntimeError, require_strict_int

from .db import norm_entity_text, snapshot_tx
from .diffusion import (
    apply_tangent_steer_ops,
    compute_all_query_cosines,
    diffuse_citation,
    fetch_point_vectors,
    prepare_query_vector,
    rerank_dpp_1bit,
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
)
from .rescore import (
    apply_keff_rescore_mass,
    extract_candidate_links,
    hydrate_keff_sentences,
    resolve_roots,
    shannon_keff,
)
from .types import DiffusionOperators, RetrievalIndex, SearchResult, SentenceRescorePlan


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

    n_eff = int(np.sum(eligible))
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
    el_f: NDArray[np.float32],
    eligible: NDArray[np.bool_],
    n_eff: int,
    t_path: float,
) -> NDArray[np.float32]:
    if len(q_trefs) < 2:
        return post
    nrel = 1.0 - np.clip(post.astype(np.float64), 0.0, 1.0)
    log_n1 = math.log(float(n_eff) + 1.0)
    for _, pt, _, _ in q_trefs:
        ept = [p for p in pt if eligible[p]]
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
) -> list[int]:
    a0_e = a0[elig_pos]
    if m_f < int(elig_pos.size):
        sub_e = np.argpartition(-a0_e, m_f - 1)[:m_f]
        cut = float(a0_e[sub_e].min())
        above = elig_pos[a0_e > cut]
        tied_pos = elig_pos[a0_e == cut]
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
) -> NDArray[np.float32]:
    elig_pos = np.flatnonzero(eligible)
    m_f = min(20, max(5, math.ceil(2.0 * math.log(float(n_eff) + 1.0))), int(elig_pos.size))
    if m_f <= 1:
        return a0
    f_pos = _select_frontier_positions(idx, a0, elig_pos, m_f)
    fetch_point_vectors(conn, idx, f_pos, vec_cache)
    v_mat = np.vstack([vec_cache[p] for p in f_pos]).astype(np.float32, copy=False)
    q_c = np.clip(v_mat.astype(np.float64) @ q_hat.astype(np.float64), -1.0, 1.0)
    sem_f16 = parametric_null_nats_vec(np.maximum(0.0, q_c), idx.d_eff)
    mu = np.mean(v_mat, axis=0)
    v_til = transform_vectors(v_mat, mu)
    d_pool = compute_shannon_d_eff(v_til)
    v_til64 = v_til.astype(np.float64)
    ctil = np.clip(v_til64 @ v_til64[0], -1.0, 1.0)
    cor_nats = parametric_null_nats_vec(np.maximum(0.0, ctil), d_pool)
    cor_nats[0] = 0.0
    pos_arr = np.asarray(f_pos, dtype=np.intp)
    mass_f = float(a0[pos_arr].sum())
    if mass_f <= 1e-12:
        return a0
    ev_f = (sem_f16 + lex_n[pos_arr] + cor_nats) / t_path
    ex_f = np.exp(ev_f - float(ev_f.max()))
    a0_sharp = a0.copy()
    a0_sharp[pos_arr] = (ex_f / max(float(ex_f.sum()), 1e-12)).astype(np.float32) * mass_f
    return a0_sharp


def _accumulate_lexical_nats(
    size: int,
    n_eff: int,
    q_anchors: Sequence[tuple[str, set[int]]],
    q_trefs: Sequence[tuple[str, tuple[int, ...], float, int]],
) -> NDArray[np.float64]:
    lex_n = np.zeros(size, dtype=np.float64)
    for _, pts in q_anchors:
        if pts:
            idf_w = math.log((float(n_eff) + 1.0) / (float(len(pts)) + 0.5))
            lex_n[np.fromiter(pts, dtype=np.intp, count=len(pts))] += idf_w
    for _, pt, _, _ in q_trefs:
        if pt:
            w_t = math.log((float(n_eff) + 1.0) / (float(len(pt)) + 0.5))
            lex_n[np.asarray(pt, dtype=np.intp)] += w_t
    return lex_n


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
) -> tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    float,
    float,
    dict[int, NDArray[np.float32]],
]:
    all_elig = n_eff == idx.size
    d_bridge = max(4, math.ceil(math.sqrt(n_eff)))
    d_query = max(8, n_eff // 2)
    vec_cache: dict[int, NDArray[np.float32]] = {}

    with snapshot_tx(conn, require_fts=True):
        if excl_pos:
            fetch_point_vectors(conn, idx, excl_pos, vec_cache)
            excl_mat = np.vstack([vec_cache[p] for p in excl_pos])
        else:
            excl_mat = None
        q_hat = prepare_query_vector(idx, query_embedding, exclude_vecs=excl_mat)
        all_q_cos = compute_all_query_cosines(idx, q_hat)
        q_eff = norm_entity_text(query_text)
        q_anchors = extract_multilingual_anchors(conn, idx, eligible, q_eff, max_df_filter=d_query)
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

        pos_cos = all_q_cos.astype(np.float64)
        np.maximum(pos_cos, 0.0, out=pos_cos)
        if not all_elig:
            pos_cos[~eligible] = 0.0
        sem_n = eval_pos_beta_nats_lut(pos_cos, idx.d_eff, idx.sem_beta_lut, idx.sem_beta_lut_diff, idx.sem_beta_scale)
        lex_n = _accumulate_lexical_nats(idx.size, n_eff, q_anchors, q_trefs)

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
        a0 = _sharpen_hop0_frontier(conn, idx, a0, q_hat, lex_n, eligible, n_eff, t_path, vec_cache)

    steered_ops = apply_tangent_steer_ops(
        ops,
        all_q_cos if all_elig else np.where(eligible, all_q_cos, np.float32(0.0)),
        idx.d_eff,
        idx.size,
        t_path,
    )
    el_f = np.ones(idx.size, dtype=np.float32) if all_elig else eligible.astype(np.float32)
    sem_scaled = sem_n / t_path
    mx_sem = float(sem_scaled.max()) if all_elig else float(sem_scaled[eligible].max())
    sem_scaled -= mx_sem
    np.exp(sem_scaled, out=sem_scaled)
    if not all_elig:
        sem_scaled[~eligible] = 0.0
    l_vec = sem_scaled.astype(np.float32)
    post = diffuse_citation(steered_ops, a0, l_vec, el_f, n_eff)
    post = _apply_title_ref_noisy_or(idx, steered_ops, post, q_trefs, sem_n, l_vec, el_f, eligible, n_eff, t_path)
    return q_hat, a0, post, all_q_cos, ev_max, ex_sum, vec_cache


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
    elig_pos = np.flatnonzero(eligible)
    n_elig_int = int(elig_pos.size)
    m_law = math.ceil(2.0 * math.log(float(n_eff) + 1.0))
    m_target = max(dpp_k, m_law)
    k_pool = min(n_elig_int, max(m_target * 8, 256))
    if k_pool < n_elig_int:
        post_e = post[elig_pos]
        sub_idx = np.argpartition(-post_e, k_pool - 1)[:k_pool]
        order, n_distinct_found = _order_candidates_distinct_first(idx, post, all_q_cos, elig_pos[sub_idx])
        p_cut = float(post_e[sub_idx].min())
        need_n = min(m_target, n_elig_int)
        if need_n > 0 and (n_distinct_found < need_n or float(post[order[need_n - 1]]) <= p_cut):
            order, n_distinct_found = _order_candidates_distinct_first(idx, post, all_q_cos, elig_pos)
    else:
        order, n_distinct_found = _order_candidates_distinct_first(idx, post, all_q_cos, elig_pos)
    return order, min(n_distinct_found, m_law)


def _select_ranked_positions(
    idx: RetrievalIndex,
    post: NDArray[np.float32],
    order: Sequence[int],
    m_pool: int,
    dpp_k: int,
    n_eff: int,
) -> tuple[tuple[tuple[int, float], ...], int]:
    if len(order) > 1:
        pool = list(order[:m_pool])
        reranked = pool if m_pool <= 1 else rerank_dpp_1bit(idx, post, pool, top_k=dpp_k, n_eff=n_eff)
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
) -> SearchResult:
    ranked_out, n_candidates = _select_ranked_positions(idx, post, order, m_pool, dpp_k, n_eff)
    deduped = dedup_ranked_positions(idx, ranked_out, limit=top_k + 3, include_island=True)
    top_entries = deduped[:top_k]
    next_entries = deduped[top_k : top_k + 3]
    top_k_pos = [p for p, _, _ in top_entries]
    next_pos = [p for p, _, _ in next_entries]
    coverage = (
        min(1.0, max(0.0, float(post[top_k_pos].sum() / max(float(post[eligible].sum()), 1e-12)))) if top_k_pos else 0.0
    )
    next_candidates = tuple((cid, sc) for _, cid, sc in next_entries)
    links = extract_candidate_links(idx, top_k_pos, next_pos)
    return SearchResult(
        ranked=ranked_out,
        log_bf=log_bf,
        max_chunk_score=ranked_out[0][1] if ranked_out else 0.0,
        top1_cosine=float(all_q_cos[eligible].max()),
        d_eff=idx.d_eff,
        n_candidates=n_candidates,
        coverage=coverage,
        next_candidates=next_candidates,
        links=links,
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
        )
    )
    t_path = math.sqrt(max(1.0, idx.d_eff) / max(1.0, math.log(float(n_eff) + 1.0)))
    dpp_k = pool_k if pool_k is not None else top_k
    with snapshot_tx(conn, require_fts=True):
        q_hat, a0, post, all_q_cos, ev_max, ex_sum, vec_cache = _score_query_evidence(
            idx, query_embedding, query_text, conn, eligible, excl_pos, n_eff, t_path, ops
        )
        log_bf = float(ev_max + math.log(ex_sum) - math.log(float(n_eff)))
        order, m_pool = _distinct_pool(idx, post, all_q_cos, eligible, dpp_k, n_eff)
        cand = order[: min(max(top_k, m_pool), len(order))] if corpus_root is not None and len(order) > 1 else []
        k_eff = shannon_keff(post, cand) if cand else 0
        sub = cand[:k_eff] if k_eff > 1 else []
        if sub:
            fetch_point_vectors(conn, idx, sub, vec_cache)
            ptr_by_pos = fetch_chunk_pointers(conn, idx, sub)
        else:
            ptr_by_pos = {}
    if sub and corpus_root is not None:
        sent_offsets, formatted_sentences = hydrate_keff_sentences(
            idx, sub, ptr_by_pos, corpus_root, wiki_root, embedding_task_mode, raw_root=raw_root
        )
        if formatted_sentences:
            v_chunk = np.vstack([vec_cache[p] for p in sub]).astype(np.float32, copy=False)
            c_chunk = np.clip(v_chunk.astype(np.float64) @ q_hat.astype(np.float64), -1.0, 1.0)
            i_chunk = parametric_null_nats_vec(np.maximum(0.0, c_chunk), idx.d_eff)
            return SentenceRescorePlan(
                q_hat=q_hat,
                a0=a0,
                post=post,
                all_q_cos=all_q_cos,
                eligible=eligible,
                order=tuple(order),
                cand=tuple(cand),
                sub=tuple(sub),
                i_chunk=i_chunk,
                sent_offsets=sent_offsets,
                formatted_sentences=formatted_sentences,
                m_pool=m_pool,
                top_k=top_k,
                dpp_k=dpp_k,
                n_eff=n_eff,
                t_path=t_path,
                log_bf=log_bf,
            )
    return _build_search_result(
        idx, post, all_q_cos, eligible, order, m_pool, top_k=top_k, dpp_k=dpp_k, n_eff=n_eff, log_bf=log_bf
    )


def finalize_search_rescore(
    idx: RetrievalIndex,
    plan: SentenceRescorePlan,
    sentence_embeddings: NDArray[np.float32] | Sequence[Sequence[float]],
) -> SearchResult:
    """Apply Bonferroni sentence MaxSim mass-conserving Hop-0 update and 1-bit DPP over `plan`."""
    post_s = apply_keff_rescore_mass(idx, plan, sentence_embeddings)
    cand_ord, _ = _order_candidates_distinct_first(idx, post_s, plan.all_q_cos, plan.cand)
    new_order = cand_ord + list(plan.order[len(plan.cand) :])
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
            idx, src_hp.text, conn, top_k=lex_cap, path_glob=path_glob, masked_rel_paths=masked_rel_paths
        )

    sem_nats = eval_pos_beta_nats_lut(
        np.maximum(0.0, cos_scores), idx.d_eff, idx.sem_beta_lut, idx.sem_beta_lut_diff, idx.sem_beta_scale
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
