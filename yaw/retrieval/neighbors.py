"""Citation neighbor expansion and counterfactual Pass-1/Pass-2 wiki-card lift evaluation."""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from yaw.core import YawRuntimeError, is_raw_rel_path, is_wiki_rel_path, require_strict_int
from yaw.retrieval.db import norm_entity_text, snapshot_tx
from yaw.retrieval.diffusion import (
    apply_tangent_steer_ops,
    compute_all_query_cosines,
    diffuse_citation,
    fetch_point_vectors,
    prepare_query_vector,
)
from yaw.retrieval.fts_query import eligible_mask
from yaw.retrieval.hydration import hydrate_passage
from yaw.retrieval.lexical import extract_multilingual_anchors, extract_title_references, lexical_search
from yaw.retrieval.operators import build_diffusion_operators
from yaw.retrieval.pointers import fetch_chunk_pointers
from yaw.retrieval.rabitq import eval_pos_beta_nats_lut
from yaw.retrieval.rescore import accumulate_lexical_nats, extract_lexical_features, resolve_roots
from yaw.retrieval.types import TANGENT_COS_CLIP, DiffusionOperators, RetrievalIndex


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
    lex_n = accumulate_lexical_nats(n, extract_lexical_features(n, q_anchors, q_trefs))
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


def _cited_docs_lifted(
    cited_docs: set[int],
    p1_order: list[int],
    p2_order: list[int],
    p1_scores: dict[int, float],
    p2_scores: dict[int, float],
) -> bool:
    """Return True if any cited doc improved rank or held top-5 with higher posterior."""
    r1 = {d: i + 1 for i, d in enumerate(p1_order)}
    r2 = {d: i + 1 for i, d in enumerate(p2_order)}
    for d in cited_docs:
        if d in r1 and d in r2 and r2[d] < r1[d]:
            return True
    any_score_up = False
    for d in cited_docs:
        if r1.get(d, 999) > 5 or r2.get(d, 999) > 5:
            return False
        if p2_scores.get(d, 0.0) > p1_scores.get(d, 0.0):
            any_score_up = True
    return any_score_up


def _evicted_covered_anchor(
    idx: RetrievalIndex,
    pass1: CounterfactualPass1,
    p1_top5: set[int],
    p2_top5: set[int],
) -> bool:
    """Return True if any covered query anchor lost all docs from the top-5 set."""
    for _, pts in pass1.q_anchors:
        if not (0 < int(pts.size) <= pass1.d_query):
            continue
        doc_ids = {int(idx.path_idx[p]) for p in pts}
        if (doc_ids & p1_top5) and not (doc_ids & p2_top5):
            return True
    return False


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
    cited_docs = {int(idx.path_idx[p]) for p in cited_pos}
    if not _cited_docs_lifted(cited_docs, p1_order, p2_order, p1_scores, p2_scores):
        return False
    return not _evicted_covered_anchor(idx, pass1, set(p1_order[:5]), set(p2_order[:5]))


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
