"""Frontier pooling, link extraction, query gap attribution, and SearchResult assembly."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from yaw.core import is_wiki_rel_path
from yaw.retrieval.forest import ExplanatoryForest
from yaw.retrieval.pointers import dedup_ranked_positions
from yaw.retrieval.slip import sanitize_slip_label
from yaw.retrieval.types import (
    RECALL_POOL_MIN,
    CitationGraph,
    RetrievalIndex,
    SearchResult,
    resolve_nonwiki_mask,
)

type _LinkTuple = tuple[Literal["cite", "pmi"], int, int, str]

_MAX_QUERY_GAP_TERMS = 6


def select_frontier_positions(
    idx: RetrievalIndex,
    scores: NDArray[np.float32],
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
    scores: NDArray[np.float32],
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


def merge_forest_links(
    idx: RetrievalIndex,
    forest: ExplanatoryForest | None,
    top_k_pos: Sequence[int],
    next_pos: Sequence[int],
    *,
    scores: NDArray[np.float32] | None = None,
) -> tuple[_LinkTuple, ...]:
    """Merge explanatory forest edges with direct citation/PMI candidate links."""
    base_links = extract_candidate_links(idx, top_k_pos, next_pos, scores=scores)
    if forest is None or not forest.forest_links:
        return base_links
    clean_forest: list[_LinkTuple] = []
    for kind, src, dst, raw_lbl in forest.forest_links:
        if kind == "cite":
            clean_forest.append((kind, src, dst, ""))
        elif clean := sanitize_slip_label(raw_lbl):
            clean_forest.append((kind, src, dst, clean))
    return tuple(dict.fromkeys([*clean_forest, *base_links]))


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


def _partition_top_and_next(
    idx: RetrievalIndex,
    deduped: tuple[tuple[int, int, float], ...],
    forest: ExplanatoryForest,
    eff_k: int,
    has_ranked: bool,
    *,
    top_k: int | None,
) -> tuple[tuple[tuple[int, int, float], ...], tuple[tuple[int, int, float], ...]]:
    if forest.saturated and has_ranked:
        selected_cids = {int(idx.chunk_ids[p]) for p in forest.selected_pos}
        if consensus := tuple(e for e in deduped if e[1] in selected_cids)[:eff_k]:
            if top_k is not None and len(consensus) < eff_k:
                top_cids = {e[1] for e in consensus}
                backfill = tuple(e for e in deduped if e[1] not in top_cids)[: eff_k - len(consensus)]
                top_entries = consensus + backfill
            else:
                top_entries = consensus
            top_cids = {e[1] for e in top_entries}
            return top_entries, tuple(e for e in deduped if e[1] not in top_cids)[:3]
    return deduped[:eff_k], deduped[eff_k : eff_k + 3]


def _select_ordered_positions(
    idx: RetrievalIndex,
    forest: ExplanatoryForest,
    comb_rank_field: NDArray[np.float32],
    elig: NDArray[np.bool_],
    n_eff: int,
    *,
    top_k: int | None,
    pool_k: int | None,
    include_wiki: bool,
) -> tuple[list[int], NDArray[np.bool_]]:
    elig_eff = elig
    if not include_wiki:
        elig_eff = elig & resolve_nonwiki_mask(idx)
    ordered_pos = [p for p in (*forest.selected_pos, *forest.tail_pos) if bool(elig_eff[p])]
    rerank_k = (
        int(pool_k)
        if pool_k is not None
        else (
            max(int(top_k), RECALL_POOL_MIN)
            if top_k is not None
            else max(20, math.ceil(6.0 * math.log(float(n_eff) + 1.0)))
        )
    )
    target_len = max(rerank_k, len(forest.selected_pos) + (3 if pool_k is None else 0))
    if len(ordered_pos) < target_len:
        seen_pos = set(ordered_pos)
        elig_arr = np.flatnonzero(elig_eff)
        need = min(target_len + max(4, math.ceil(math.log(float(n_eff) + 1.0))), int(elig_arr.size))
        for p in select_distinct_or_top_frontier(idx, comb_rank_field, elig_arr, need, all_elig=False):
            if p not in seen_pos:
                ordered_pos.append(p)
                seen_pos.add(p)
                if len(ordered_pos) >= target_len:
                    break
    return ordered_pos[:target_len], elig_eff


def _build_ranked_pairs(
    idx: RetrievalIndex, ordered_pos: Sequence[int], sup_field_norm: NDArray[np.float32]
) -> tuple[tuple[int, float], ...]:
    ranked_list: list[tuple[int, float]] = []
    prev_sc = math.inf
    for p in ordered_pos:
        raw_sc = float(sup_field_norm[p])
        sc = raw_sc if not ranked_list else min(prev_sc - 1e-9, raw_sc)
        prev_sc = sc
        ranked_list.append((int(idx.chunk_ids[p]), sc))
    return tuple(ranked_list)


def assemble_search_result(
    idx: RetrievalIndex,
    elig: NDArray[np.bool_],
    n_eff: int,
    e_sup_up: NDArray[np.float32],
    sup_field_norm: NDArray[np.float32],
    comb_rank_field: NDArray[np.float32],
    q_cos_up: NDArray[np.float32],
    top1_cos: float | None,
    anchor_postings: Sequence[tuple[str, NDArray[np.int32]]],
    absent_terms: Sequence[str],
    forest: ExplanatoryForest,
    *,
    top_k: int | None,
    pool_k: int | None,
    include_wiki: bool,
) -> SearchResult:
    """Assemble strictly ranked `SearchResult` from HRSS-BF explanatory forest and superspace fields."""
    ordered_pos, elig_eff = _select_ordered_positions(
        idx,
        forest,
        comb_rank_field,
        elig,
        n_eff,
        top_k=top_k,
        pool_k=pool_k,
        include_wiki=include_wiki,
    )
    effective_ranked = _build_ranked_pairs(idx, ordered_pos, sup_field_norm)
    if not effective_ranked:
        eff_k = 0
    elif top_k is not None:
        eff_k = min(len(effective_ranked), top_k)
    else:
        eff_k = max(1, forest.explanatory_k)

    deduped = dedup_ranked_positions(idx, effective_ranked, limit=(eff_k + 3 if eff_k > 0 else 0), include_island=True)
    top_entries, next_entries = _partition_top_and_next(
        idx, deduped, forest, eff_k, bool(effective_ranked), top_k=top_k
    )
    top_k_pos = [p for p, _, _ in top_entries]
    next_pos = [p for p, _, _ in next_entries]
    all_eff = bool(np.all(elig_eff))
    e_sum = float(sup_field_norm.sum()) if all_eff else float(sup_field_norm[elig_eff].sum())
    coverage = min(1.0, max(0.0, float(sup_field_norm[top_k_pos].sum() / max(e_sum, 1e-12)))) if top_k_pos else 0.0
    uncovered_out, absent_out = extract_query_gaps(top_k_pos, anchor_postings, absent_terms)

    e_sup_max = (
        float(e_sup_up.max()) if all_eff else (float(e_sup_up[elig_eff].max()) if bool(np.any(elig_eff)) else 0.0)
    )
    n_denom = n_eff if all_eff else max(1, int(np.count_nonzero(elig_eff)))
    log_bf = e_sup_max - math.log(float(max(1, n_denom)))
    returned_ranked = (
        tuple((cid, sc) for _, cid, sc in top_entries) if pool_k is None and top_k is not None else effective_ranked
    )
    return SearchResult(
        ranked=returned_ranked,
        log_bf=log_bf,
        max_chunk_score=returned_ranked[0][1] if returned_ranked else 0.0,
        top1_cosine=resolve_top1_cosine(
            idx, q_cos_up, elig, all_elig=(n_eff == idx.size), include_wiki=include_wiki, top1_cosine=top1_cos
        ),
        d_eff=idx.d_eff,
        n_candidates=len(returned_ranked),
        coverage=coverage,
        next_candidates=tuple((cid, sc) for _, cid, sc in next_entries),
        links=merge_forest_links(idx, forest, top_k_pos, next_pos, scores=sup_field_norm),
        uncovered_terms=uncovered_out,
        absent_terms=absent_out,
        explanatory_k=len(top_entries),
    )
