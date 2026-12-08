"""Citation neighbor expansion and counterfactual Pass-1/Pass-2 wiki-card lift evaluation."""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from yaw.core import YawRuntimeError, is_raw_rel_path, is_wiki_rel_path, require_strict_int
from yaw.retrieval.db import norm_entity_text, snapshot_tx
from yaw.retrieval.diffusion import (
    apply_tangent_steer_ops,
    compute_exact_cosines,
    compute_stage1_cosines,
    diffuse_citation,
    fetch_point_vectors,
    prepare_query_vector,
)
from yaw.retrieval.fts_query import eligible_mask, fetch_vocab_docs, u61_vocab_key
from yaw.retrieval.geometry import eval_pos_beta_nats_lut, resolve_beta_luts
from yaw.retrieval.hydration import hydrate_passage, resolve_roots
from yaw.retrieval.lexical import (
    accumulate_lexical_nats,
    extract_lexical_features,
    extract_multilingual_anchors,
    extract_title_references,
    lexical_search,
)
from yaw.retrieval.operators import build_diffusion_operators
from yaw.retrieval.pointers import fetch_chunk_pointers
from yaw.retrieval.types import TANGENT_COS_CLIP, WORD_TOK_RE, DiffusionOperators, RetrievalIndex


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


def _diffuse_neighbor_scores(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    pos: int,
    eligible: NDArray[np.bool_],
    elig_pos: NDArray[np.intp],
    all_u_cos: NDArray[np.float32],
    lex_items: Sequence[tuple[int, float]],
    n_elig_total: int,
) -> NDArray[np.float64]:
    sem_lut, edge_lut = resolve_beta_luts(idx)
    t_path = math.sqrt(max(1.0, idx.d_eff) / max(1.0, math.log(float(n_elig_total) + 1.0)))
    cos_scores = np.clip(all_u_cos[elig_pos].astype(np.float64), 0.0, TANGENT_COS_CLIP)
    sem_nats = eval_pos_beta_nats_lut(cos_scores, idx.d_eff, *sem_lut)
    scores = np.zeros(idx.size, dtype=np.float64)
    scores[elig_pos] = sem_nats
    for p, lv in lex_items:
        scores[p] += lv

    elig_with_src = eligible.copy()
    elig_with_src[pos] = True
    assert idx.citation_graph is not None
    with snapshot_tx(conn, require_fts=True):
        ops = (
            idx.diffusion_ops
            if (idx.diffusion_ops is not None and int(elig_with_src.sum()) == idx.size)
            else build_diffusion_operators(
                idx.citation_graph,
                idx.path_idx,
                chunk_ids=idx.chunk_ids,
                conn=conn,
                mean_vec=idx.mean_vec,
                eligible=elig_with_src,
                base_ops=idx.diffusion_ops,
            )
        )
    steered_ops = apply_tangent_steer_ops(
        ops,
        np.where(elig_with_src, all_u_cos, np.float32(0.0)),
        idx.d_eff,
        idx.size,
        t_path,
        edge_lut=edge_lut,
    )
    sem_full = np.zeros(idx.size, dtype=np.float64)
    sem_full[elig_pos] = sem_nats
    sem_full[pos] = float(sem_nats.max()) if elig_pos.size > 0 else 0.0
    sem_scaled = sem_full / t_path
    sem_scaled -= float(sem_scaled[elig_with_src].max())
    l_vec = np.where(elig_with_src, np.exp(sem_scaled), 0.0).astype(np.float32)
    seed = np.zeros(idx.size, dtype=np.float32)
    seed[pos] = 1.0
    p_diff = diffuse_citation(steered_ops, seed, l_vec, elig_with_src.astype(np.float32), n_elig_total)
    diff_pos = elig_pos[p_diff[elig_pos] > 0.0]
    if diff_pos.size:
        scores[diff_pos] += np.log1p(float(n_elig_total) * p_diff[diff_pos].astype(np.float64))
    return scores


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
    """Expand exact `<f2>` / 4-bit IVF cosines, lexical IDF, Hilbert-steered diffusion, and AST-island nats."""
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
        src_ptr, c_root, strict=True, path_cache=idx.resolved_path_cache, wiki_root=w_root, raw_root=r_root
    )
    n_elig_total = int(elig_pos.size) + 1
    lex_cap = min(int(elig_pos.size), max(top_k, math.ceil(2.0 * math.log(float(n_elig_total) + 1.0))))
    with snapshot_tx(conn, require_fts=True):
        all_u_cos, probed_ids = compute_stage1_cosines(
            conn, idx, vec_cache[pos], vec_cache, elig=eligible, n_eff=int(elig_pos.size), strict=True
        )
        lex_hits = lexical_search(
            idx,
            src_hp.text,
            conn,
            top_k=lex_cap,
            path_glob=path_glob,
            masked_rel_paths=masked_rel_paths,
            max_df_filter=max(8, n_elig_total // 2),
        )
        lex_items = [(p, float(lv)) for cid, lv in lex_hits if (p := idx.pos_of(cid)) is not None and eligible[p]]
        if probed_ids is not None and (lex_items or idx.ivf_index is not None):
            exact_need = np.asarray(sorted({pos, *(p for p, _ in lex_items)}), dtype=np.intp)
            exact_u = compute_exact_cosines(conn, idx, vec_cache[pos], vec_cache, exact_need, strict=True)
            all_u_cos[exact_need] = exact_u[exact_need]

    scores = _diffuse_neighbor_scores(conn, idx, pos, eligible, elig_pos, all_u_cos, lex_items, n_elig_total)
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
    """Pass-1 query evidence, Beta-tangent-steered operators, and diffusion posterior for counterfactual re-rank."""

    q_hat: NDArray[np.float32]
    steered_ops: DiffusionOperators
    a0: NDArray[np.float32]
    l_vec: NDArray[np.float32]
    e_sup: NDArray[np.float32]
    post_1: NDArray[np.float32]
    q_anchors: tuple[tuple[str, NDArray[np.int32]], ...]
    absent_tokens: tuple[str, ...]
    e_sup_max: float
    d_query: int


def prepare_counterfactual_pass1(
    idx: RetrievalIndex, conn: sqlite3.Connection, query: str, query_embedding: NDArray[np.float32]
) -> CounterfactualPass1:
    """Compute unmasked Pass-1 Hop-0 evidence and Beta-tangent-steered citation diffusion for `query`."""
    if idx.size == 0 or idx.diffusion_ops is None:
        raise YawRuntimeError("CONSISTENCY_ERROR", "Counterfactual re-rank requires a non-empty diffusion index.")
    n = idx.size
    q_hat = prepare_query_vector(idx, query_embedding)
    eligible = np.ones(n, dtype=bool)
    d_query, d_bridge = max(8, n // 2), max(4, math.ceil(math.sqrt(n)))
    vec_cache: dict[int, NDArray[np.float32]] = {}
    with snapshot_tx(conn, require_fts=True):
        all_q_cos, _ = compute_stage1_cosines(conn, idx, q_hat, vec_cache, strict=True)
        q_eff = norm_entity_text(query)
        q_anchors = extract_multilingual_anchors(
            conn, idx, eligible, q_eff, max_df_filter=d_query, all_eligible=True, n_eff=n
        )
        q_trefs = extract_title_references(q_eff, idx, conn, eligible, n, d_query, d_bridge, all_eligible=True)
        raw_toks = list(dict.fromkeys(u61_vocab_key(t.lower()) for t in WORD_TOK_RE.findall(q_eff) if len(t) >= 2))
        if raw_toks:
            if not idx.vocab_terms:
                fetch_vocab_docs(conn, raw_toks, idx.vocab_doc_cache)
            dfs = {t: int(idx.vocab_doc_cache.get(t, 0)) for t in raw_toks}
            absent_tokens = tuple(t for t in raw_toks if dfs.get(t, 0) == 0)
        else:
            absent_tokens = ()
    sem_lut, edge_lut = resolve_beta_luts(idx)
    t_path = math.sqrt(max(1.0, idx.d_eff) / max(1.0, math.log(float(n) + 1.0)))
    lex_feats = extract_lexical_features(n, q_anchors, q_trefs)
    pos_cos = np.clip(all_q_cos.astype(np.float64), 0.0, TANGENT_COS_CLIP)
    sem_n = eval_pos_beta_nats_lut(pos_cos, idx.d_eff, *sem_lut)
    lex_n = accumulate_lexical_nats(n, lex_feats)
    e_sup_64 = sem_n + lex_n
    e_sup = e_sup_64.astype(np.float32)
    e_sup_max = max(float(e_sup.max()), 1e-12)
    ev = e_sup_64 / t_path
    ex = np.exp(ev - float(ev.max()))
    a0 = (ex / max(float(ex.sum()), 1e-12)).astype(np.float32)
    steered_ops = apply_tangent_steer_ops(idx.diffusion_ops, all_q_cos, idx.d_eff, n, t_path, edge_lut=edge_lut)
    sem_scaled = sem_n / t_path
    sem_scaled -= float(sem_scaled.max())
    l_vec = np.exp(sem_scaled).astype(np.float32)
    post_1 = diffuse_citation(steered_ops, a0, l_vec, None, n)
    return CounterfactualPass1(
        q_hat=q_hat,
        steered_ops=steered_ops,
        a0=a0,
        l_vec=l_vec,
        e_sup=e_sup,
        post_1=post_1,
        q_anchors=tuple(q_anchors),
        absent_tokens=absent_tokens,
        e_sup_max=e_sup_max,
        d_query=d_query,
    )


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
    cos_w = float(np.clip(w_hat @ pass1.q_hat, 0.0, TANGENT_COS_CLIP))
    sem_lut, _ = resolve_beta_luts(idx)
    sem_w = float(eval_pos_beta_nats_lut(np.array([cos_w], dtype=np.float64), idx.d_eff, *sem_lut)[0])
    card_cf = f"{title}\n{body}".casefold()
    card_toks = {u61_vocab_key(w.lower()) for w in WORD_TOK_RE.findall(card_cf)}
    lex_w = sum(
        math.log((float(idx.size) + 1.0) / (float(pts.size) + 1.5))
        for label, pts in pass1.q_anchors
        if pts.size and label.split(":", 1)[-1] in card_cf
    ) + sum(math.log((float(idx.size) + 2.0) / 1.5) for t in pass1.absent_tokens if t in card_toks)
    if sem_w + lex_w <= 0.0:
        return False
    e_card = sem_w + lex_w
    w_mass = e_card / (e_card + max(pass1.e_sup_max, 1e-12))
    bridge_vec = np.zeros(idx.size, dtype=np.float32)
    for p in cited_pos:
        bridge_vec[p] = max(float(pass1.e_sup[p]) + 1.0, 1.0)
    if (b_sum := float(bridge_vec.sum())) > 1e-12:
        bridge_vec /= b_sum
    a0_cf = ((1.0 - w_mass) * pass1.a0 + w_mass * bridge_vec).astype(np.float32)
    if (cf_sum := float(a0_cf.sum())) > 1e-12:
        a0_cf /= cf_sum
    post_2 = diffuse_citation(pass1.steered_ops, a0_cf, pass1.l_vec, None, idx.size)
    return _has_counterfactual_lift(idx, pass1, post_2, cited_pos)


@dataclass(frozen=True, slots=True)
class PmiCitationBlindspot:
    """Primary-corpus document pair sharing strong symmetric PMI weight with zero direct citation edges."""

    doc_a: str
    doc_b: str
    title_a: str
    title_b: str
    pmi_score: float
    seed_chunk_ids: tuple[int, ...]


def _build_wiki_bridge_maps(
    idx: RetrievalIndex,
    primary_doc_mask: NDArray[np.bool_],
    src_fwd: NDArray[np.int32],
    dst_fwd: NDArray[np.int32],
) -> tuple[dict[int, set[int]], dict[int, set[int]]]:
    wiki_doc_mask = np.array([is_wiki_rel_path(p) for p in idx.distinct_paths], dtype=bool)
    wiki_keep = wiki_doc_mask[src_fwd] & primary_doc_mask[dst_fwd]
    if not bool(np.any(wiki_keep)):
        return {}, {}
    wikis_by_primary: dict[int, set[int]] = {}
    targets_by_wiki: dict[int, set[int]] = {}
    for w_doc, p_doc in zip(src_fwd[wiki_keep].tolist(), dst_fwd[wiki_keep].tolist(), strict=True):
        wikis_by_primary.setdefault(p_doc, set()).add(w_doc)
        targets_by_wiki.setdefault(w_doc, set()).add(p_doc)
    return wikis_by_primary, targets_by_wiki


def _cited_primary_doc_pairs(
    idx: RetrievalIndex,
    primary_doc_mask: NDArray[np.bool_],
) -> tuple[set[int], dict[int, set[int]], dict[int, set[int]]]:
    cg = idx.citation_graph
    assert cg is not None
    nd = len(idx.distinct_paths)
    n = idx.size
    u_fwd = np.repeat(np.arange(n, dtype=np.int32), cg.fi[1:] - cg.fi[:-1])
    src_fwd = idx.path_idx[u_fwd].astype(np.int32, copy=False)
    dst_fwd = cg.fx.astype(np.int32, copy=False)
    wikis_by_primary, targets_by_wiki = _build_wiki_bridge_maps(idx, primary_doc_mask, src_fwd, dst_fwd)
    dst_rev = np.repeat(np.arange(nd, dtype=np.int32), cg.ri[1:] - cg.ri[:-1])
    src_rev = idx.path_idx[cg.rx].astype(np.int32, copy=False)
    src = np.concatenate((src_fwd, src_rev))
    dst = np.concatenate((dst_fwd, dst_rev))
    keep = (src != dst) & primary_doc_mask[src] & primary_doc_mask[dst]
    if not bool(np.any(keep)):
        return set(), wikis_by_primary, targets_by_wiki
    s_k, d_k = src[keep], dst[keep]
    lo = np.minimum(s_k, d_k).astype(np.int64)
    hi = np.maximum(s_k, d_k).astype(np.int64)
    direct_cited: set[int] = {int(v) for v in np.unique((lo << 32) | hi).tolist()}
    return direct_cited, wikis_by_primary, targets_by_wiki


def _doc_chunk_positions(idx: RetrievalIndex, d: int) -> NDArray[np.int32]:
    cg = idx.citation_graph
    assert cg is not None
    if cg.dc_indptr.size == len(idx.distinct_paths) + 1:
        return cg.dc_indices[int(cg.dc_indptr[d]) : int(cg.dc_indptr[d + 1])]
    return np.flatnonzero(idx.path_idx == d).astype(np.int32)


def _top_doc_seed_chunks(
    idx: RetrievalIndex,
    chunks: NDArray[np.int32],
    shared: set[int],
    idf_vec: NDArray[np.float64],
) -> list[int]:
    cg = idx.citation_graph
    assert cg is not None
    scored: list[tuple[float, int]] = []
    for u in chunks.tolist():
        u_terms = set(cg.cpmi_indices[int(cg.cpmi_indptr[u]) : int(cg.cpmi_indptr[u + 1])].tolist()) & shared
        if u_terms and (w := sum(float(idf_vec[t]) for t in u_terms)) > 0.0:
            scored.append((w, int(idx.chunk_ids[u])))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [cid for _, cid in scored[:2]]


def _extract_seed_chunk_ids(
    idx: RetrievalIndex,
    da: int,
    db: int,
    idf_vec: NDArray[np.float64],
) -> tuple[int, ...]:
    cg = idx.citation_graph
    assert cg is not None
    chunks_a = _doc_chunk_positions(idx, da)
    chunks_b = _doc_chunk_positions(idx, db)
    terms_a = {
        t
        for u in chunks_a.tolist()
        for t in cg.cpmi_indices[int(cg.cpmi_indptr[u]) : int(cg.cpmi_indptr[u + 1])].tolist()
    }
    terms_b = {
        t
        for u in chunks_b.tolist()
        for t in cg.cpmi_indices[int(cg.cpmi_indptr[u]) : int(cg.cpmi_indptr[u + 1])].tolist()
    }
    shared = terms_a & terms_b
    top_a = _top_doc_seed_chunks(idx, chunks_a, shared, idf_vec)
    top_b = _top_doc_seed_chunks(idx, chunks_b, shared, idf_vec)
    ordered: list[int] = []
    for k in range(2):
        for doc_list in (top_a, top_b):
            if k < len(doc_list) and doc_list[k] not in ordered:
                ordered.append(doc_list[k])
    return tuple(ordered)


def _compute_primary_doc_pmi_sim(
    idx: RetrievalIndex,
    primary_doc_mask: NDArray[np.bool_],
) -> tuple[sp.coo_array, NDArray[np.float64]] | None:
    cg = idx.citation_graph
    assert cg is not None
    prim_chunks = np.flatnonzero(primary_doc_mask[idx.path_idx]).astype(np.int32)
    n_prim_chunks = int(prim_chunks.size)
    if n_prim_chunks < 2:
        return None
    deg = cg.cpmi_indptr[prim_chunks + 1] - cg.cpmi_indptr[prim_chunks]
    nz_mask = deg > 0
    if not bool(np.any(nz_mask)):
        return None
    nz_chunks = prim_chunks[nz_mask]
    u_rep = np.repeat(nz_chunks, deg[nz_mask])
    t_rep = np.concatenate(
        [cg.cpmi_indices[int(cg.cpmi_indptr[u]) : int(cg.cpmi_indptr[u + 1])] for u in nz_chunks.tolist()]
    ).astype(np.int32, copy=False)
    n_pmi = len(cg.pmi_terms)
    df_prim = np.bincount(t_rep, minlength=n_pmi).astype(np.float64)
    idf_vec = np.where(
        df_prim >= 2.0,
        np.log((float(n_prim_chunks) + 1.0) / (df_prim + 0.5)) / np.maximum(df_prim, 1.0),
        0.0,
    )
    dt_keys = np.unique((idx.path_idx[u_rep].astype(np.int64) << 32) | t_rep.astype(np.int64))
    d_u = (dt_keys >> 32).astype(np.int32)
    t_u = (dt_keys & 0xFFFFFFFF).astype(np.int32)
    w_u = idf_vec[t_u]
    pos_w = w_u > 0.0
    if not bool(np.any(pos_w)):
        return None
    d_u, t_u, w_u = d_u[pos_w], t_u[pos_w], w_u[pos_w]
    nd = len(idx.distinct_paths)
    mat_w = sp.csr_array((w_u, (d_u, t_u)), shape=(nd, n_pmi), dtype=np.float64)
    mat_b = sp.csr_array((np.ones(d_u.size, dtype=np.float64), (d_u, t_u)), shape=(nd, n_pmi), dtype=np.float64)
    return (mat_w @ mat_b.T).tocoo(), idf_vec


def _resolve_doc_title(idx: RetrievalIndex, doc_idx: int, rel_path: str) -> str:
    cg = idx.citation_graph
    return idx.doc_titles.get(rel_path) or (
        cg.doc_titles[doc_idx] if cg is not None and doc_idx < len(cg.doc_titles) else ""
    )


def _norm_blindspot_title(title: str) -> str:
    return " ".join(norm_entity_text(title).casefold().split())


def _title_pair_key(na: str, nb: str) -> tuple[str, str]:
    return (na, nb) if na < nb else (nb, na)


def _select_deduped_blindspots(
    candidates: Sequence[tuple[float, str, str, int, int]],
    norm_titles: Sequence[str],
    targets_by_wiki: Mapping[int, set[int]],
    max_pairs: int,
) -> list[tuple[float, str, str, int, int]]:
    seen_title_pairs: set[tuple[str, str]] = set()
    for targets in targets_by_wiki.values():
        uniq_titles = sorted({nt for d in targets if (nt := norm_titles[d])})
        for i, ta in enumerate(uniq_titles[:-1]):
            for tb in uniq_titles[i + 1 :]:
                seen_title_pairs.add((ta, tb))
    selected: list[tuple[float, str, str, int, int]] = []
    for item in candidates:
        _, _, _, da, db = item
        na, nb = norm_titles[da], norm_titles[db]
        if na and nb:
            key = _title_pair_key(na, nb)
            if key in seen_title_pairs:
                continue
            seen_title_pairs.add(key)
        selected.append(item)
        if len(selected) >= max_pairs:
            break
    return selected


def _collect_blindspot_candidates(
    distinct_paths: Sequence[str],
    sim: sp.coo_array,
    upper: NDArray[np.bool_],
    norm_titles: Sequence[str],
    direct_cited: Collection[int],
    wikis_by_primary: Mapping[int, set[int]],
) -> list[tuple[float, str, str, int, int]]:
    candidates: list[tuple[float, str, str, int, int]] = []
    for d1, d2, sc in zip(
        sim.row[upper].astype(np.int32).tolist(),
        sim.col[upper].astype(np.int32).tolist(),
        sim.data[upper].astype(np.float64).tolist(),
        strict=True,
    ):
        if ((int(d1) << 32) | int(d2)) in direct_cited:
            continue
        if (
            (w1 := wikis_by_primary.get(d1)) is not None
            and (w2 := wikis_by_primary.get(d2)) is not None
            and not w1.isdisjoint(w2)
        ):
            continue
        if norm_titles[d1] and norm_titles[d1] == norm_titles[d2]:
            continue
        p1, p2 = distinct_paths[d1], distinct_paths[d2]
        da, db, doc_a, doc_b = (d2, d1, p2, p1) if p2 < p1 else (d1, d2, p1, p2)
        candidates.append((sc, doc_a, doc_b, da, db))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    return candidates


def find_pmi_citation_blindspots(idx: RetrievalIndex, *, max_pairs: int = 10) -> tuple[PmiCitationBlindspot, ...]:
    """Mine top distinct-title primary pairs with high symmetric PMI weight and no citation or wiki bridge."""
    require_strict_int(max_pairs, "max_pairs", min_value=1)
    cg = idx.citation_graph
    if idx.size == 0 or cg is None or not cg.pmi_terms or cg.pmi_indices.size == 0 or cg.cpmi_indices.size == 0:
        return ()
    primary_doc_mask = np.array(
        [not is_wiki_rel_path(p) and not is_raw_rel_path(p) for p in idx.distinct_paths], dtype=bool
    )
    if int(primary_doc_mask.sum()) < 2 or (sim_res := _compute_primary_doc_pmi_sim(idx, primary_doc_mask)) is None:
        return ()
    sim, idf_vec = sim_res
    upper = (sim.row < sim.col) & (sim.data > 0.0)
    if not bool(np.any(upper)):
        return ()

    titles = [_resolve_doc_title(idx, i, p) for i, p in enumerate(idx.distinct_paths)]
    norm_titles = [_norm_blindspot_title(t) for t in titles]
    direct_cited, wikis_by_primary, targets_by_wiki = _cited_primary_doc_pairs(idx, primary_doc_mask)
    candidates = _collect_blindspot_candidates(
        idx.distinct_paths, sim, upper, norm_titles, direct_cited, wikis_by_primary
    )
    selected = _select_deduped_blindspots(candidates, norm_titles, targets_by_wiki, max_pairs)
    return tuple(
        PmiCitationBlindspot(
            doc_a=doc_a,
            doc_b=doc_b,
            title_a=titles[da],
            title_b=titles[db],
            pmi_score=sc,
            seed_chunk_ids=_extract_seed_chunk_ids(idx, da, db, idf_vec),
        )
        for sc, doc_a, doc_b, da, db in selected
    )
