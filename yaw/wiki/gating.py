"""Query-time Scout queuing gates and Pass-1 citation novelty verification."""

from __future__ import annotations

import math
import re
from collections.abc import Collection, Mapping, Sequence

from yaw.core import HydratedPassage, is_raw_rel_path, is_wiki_rel_path
from yaw.retrieval import CACHE_LOCK, CitationGraph, RetrievalIndex, SearchResult, u61_vocab_key

_FACET_TOK_RE = re.compile(r"[^\W_]+")


def is_fresh_passage(passage: HydratedPassage) -> bool:
    """Return True when a hydrated passage is fresh on disk and contains non-whitespace text."""
    return not passage.stale_on_disk and bool(passage.text.strip())


def _is_primary_corpus_rel(rel_path: str) -> bool:
    return bool(rel_path) and not is_wiki_rel_path(rel_path) and not is_raw_rel_path(rel_path)


def _doc_citation_neighbors(cg: CitationGraph, doc_idx: int) -> set[int]:
    if doc_idx < 0 or doc_idx + 1 >= int(cg.dc_indptr.size):
        return set()
    out: set[int] = set()
    c_start, c_end = int(cg.dc_indptr[doc_idx]), int(cg.dc_indptr[doc_idx + 1])
    for pos_val in cg.dc_indices[c_start:c_end]:
        u = int(pos_val)
        if u >= 0 and u + 1 < int(cg.fi.size):
            f_start, f_end = int(cg.fi[u]), int(cg.fi[u + 1])
            for target_doc in cg.fx[f_start:f_end]:
                out.add(int(target_doc))
    return out


def _docs_have_unconnected_pair(cg: CitationGraph, doc_indices: Sequence[int]) -> bool:
    neighbors = {d: _doc_citation_neighbors(cg, d) for d in doc_indices}
    for idx, d_a in enumerate(doc_indices):
        for d_b in doc_indices[idx + 1 :]:
            if d_b not in neighbors[d_a] and d_a not in neighbors[d_b]:
                return True
    return False


def passes_scout_novelty_gate(
    cited_ids: Sequence[int],
    pass1_top5_ids: Collection[int],
    *,
    index: RetrievalIndex | None = None,
    chunk_rel_paths: Mapping[int, str] | None = None,
    citation_graph: CitationGraph | None = None,
) -> bool:
    """Return True iff cited chunks include >=1 primary chunk outside Pass-1 top-5 or bridge >=2 unconnected docs."""
    if not cited_ids:
        return False
    top5_set = frozenset(int(cid) for cid in pass1_top5_ids)
    cg = citation_graph if citation_graph is not None else (index.citation_graph if index is not None else None)
    primary_doc_keys: dict[int | str, None] = {}
    primary_doc_indices: list[int] = []
    seen_doc_idx: set[int] = set()

    for raw_cid in dict.fromkeys(int(cid) for cid in cited_ids):
        doc_idx: int | None = None
        rel_path: str | None = None
        if index is not None and (pos := index.pos_of(raw_cid)) is not None:
            doc_idx = int(index.path_idx[pos])
            rel_path = index.rel_path_at(pos)
        elif chunk_rel_paths is not None:
            rel_path = chunk_rel_paths.get(raw_cid)
        if rel_path is None or not _is_primary_corpus_rel(rel_path):
            continue
        if raw_cid not in top5_set:
            return True
        key: int | str = doc_idx if doc_idx is not None else rel_path
        primary_doc_keys.setdefault(key, None)
        if doc_idx is not None and doc_idx not in seen_doc_idx:
            seen_doc_idx.add(doc_idx)
            primary_doc_indices.append(doc_idx)

    if len(primary_doc_keys) < 2:
        return False
    if cg is None or len(primary_doc_indices) < 2:
        return True
    return _docs_have_unconnected_pair(cg, primary_doc_indices)


def _extract_facet_tokens(text: str) -> tuple[str, ...]:
    toks: dict[str, None] = {}
    for tok in _FACET_TOK_RE.findall(u61_vocab_key(text.casefold())):
        if len(tok) >= 2 or not tok.isascii():
            toks.setdefault(tok, None)
    return tuple(toks)


def _has_query_facet_deficit(
    query: str,
    index: RetrievalIndex,
    passages: Sequence[HydratedPassage],
) -> bool:
    q_tokens = _extract_facet_tokens(query)
    if not q_tokens or index.size <= 0:
        return False
    covered = set(_extract_facet_tokens(" ".join(hp.text for hp in passages if is_fresh_passage(hp))))
    with CACHE_LOCK:
        dfs = {tok: int(index.vocab_doc_cache.get(tok, 0)) for tok in q_tokens}
    n_docs = float(max(1, index.size))
    total_bits = 0.0
    missing_bits = 0.0
    for tok, df in dfs.items():
        if df <= 0 or df >= index.size:
            continue
        w_bits = math.log2((n_docs + 1.0) / (float(df) + 0.5))
        total_bits += w_bits
        if tok not in covered:
            missing_bits += w_bits
    return total_bits > 0.0 and (missing_bits >= (1.0 / math.e) * total_bits or missing_bits >= 1.0)


def _has_tail_dispersion_miss(search_result: SearchResult, passages: Sequence[HydratedPassage]) -> bool:
    top20 = [(cid, max(0.0, float(sc))) for cid, sc in search_result.ranked[:20] if sc > 0.0]
    k_top = max(5, len(passages))
    if top20:
        tot_mass = sum(sc for _, sc in top20)
        if tot_mass > 1e-12:
            ent = -sum((p := sc / tot_mass) * math.log(p) for _, sc in top20 if sc / tot_mass > 1e-15)
            k_eff_20 = math.exp(ent)
            tail_share = sum(sc for _, sc in top20[k_top:]) / tot_mass
            if len(top20) > k_top and (k_eff_20 > float(k_top) or tail_share >= 1.0 / math.e):
                return True
    if search_result.coverage < 0.5 and search_result.next_candidates:
        fresh_scores = [max(0.0, hp.score) for hp in passages if is_fresh_passage(hp)]
        top_mean = sum(fresh_scores) / max(1, len(fresh_scores))
        max_next = max((sc for _, sc in search_result.next_candidates), default=0.0)
        return top_mean <= 0.0 or max_next >= (1.0 / math.e) * top_mean
    return False


def should_queue_scout(
    search_result: SearchResult | None,
    passages: Sequence[HydratedPassage],
    *,
    query: str = "",
    index: RetrievalIndex | None = None,
) -> bool:
    """Return True when recall has stale wiki cards, weak certainty, facet IDF deficit, or tail dispersion."""
    if search_result is None or not any(is_fresh_passage(hp) for hp in passages):
        return False
    if any(hp.stale_on_disk and hp.pointer.provenance == "wiki" for hp in passages):
        return True
    if any(is_fresh_passage(hp) and hp.pointer.provenance == "wiki" for hp in passages):
        return False
    if not math.isfinite(search_result.log_bf) or search_result.log_bf <= math.log(2.0):
        return True
    if search_result.top1_cosine < 1.0 / math.sqrt(max(2.0, search_result.d_eff)):
        return True
    if query and index is not None and _has_query_facet_deficit(query, index, passages):
        return True
    return _has_tail_dispersion_miss(search_result, passages)
