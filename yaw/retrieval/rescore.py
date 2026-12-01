"""Keff sentence splitting, hydration, lexical feature planning, Bonferroni MaxSim mass update, and link extraction."""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from yaw.core import ChunkPointer, format_doc_for_embedding
from yaw.retrieval.hydration import hydrate_passage
from yaw.retrieval.rabitq import (
    normalize_embedding_batch,
    parametric_null_nats_vec,
    transform_vectors,
    unpack_1bit_signed,
)
from yaw.retrieval.slip import sanitize_slip_label
from yaw.retrieval.types import (
    CACHE_LOCK,
    SENT_SPLIT_RE,
    CitationGraph,
    RetrievalIndex,
    SentenceRescorePlan,
    trim_fifo_cache,
)


def _merge_short_sentences(pieces: Sequence[str]) -> list[str]:
    merged: list[str] = []
    carry = ""
    for piece in pieces:
        cur = f"{carry} {piece}".strip() if carry else piece
        if len(cur) < 20:
            if merged:
                merged[-1] = f"{merged[-1]} {cur}"
                carry = ""
            else:
                carry = cur
        else:
            merged.append(cur)
            carry = ""
    if carry:
        if merged:
            merged[-1] = f"{merged[-1]} {carry}"
        else:
            merged.append(carry)
    return merged


def split_chunk_sentences(raw_text: str) -> list[str]:
    """Split a chunk slice into title-trimmed sentences merged up to 32 segments."""
    txt = raw_text.strip()
    if not txt:
        return [" "]
    body = txt
    if "\n" in txt:
        head, rest = txt.split("\n", 1)
        if head.startswith("# ") and rest.strip():
            body = rest.strip()
    pieces = [s.strip() for s in SENT_SPLIT_RE.split(body) if s.strip()]
    merged = _merge_short_sentences(pieces)
    return [*merged[:31], " ".join(merged[31:])] if len(merged) > 32 else merged


def shannon_keff(post: NDArray[np.float32], cand: Sequence[int]) -> int:
    """Compute effective Shannon candidate pool size ceil(exp(H(p))) over `cand`."""
    if len(cand) <= 1:
        return len(cand)
    p_pool = post[list(cand)].astype(np.float64)
    s = float(p_pool.sum())
    if s <= 1e-12:
        return 1
    p_norm = p_pool / s
    h_p = -float(np.sum(np.where(p_norm > 1e-15, p_norm * np.log(np.maximum(p_norm, 1e-15)), 0.0)))
    return min(len(cand), max(1, int(math.ceil(math.exp(h_p)))))


def _resolve_opt_root(root: Path | str | None) -> Path | None:
    if root is None:
        return None
    return root if isinstance(root, Path) and root.is_absolute() else Path(root).resolve()


def resolve_roots(
    corpus_root: Path | str,
    wiki_root: Path | str | None,
    raw_root: Path | str | None = None,
) -> tuple[Path, Path | None, Path | None]:
    """Resolve `corpus_root` and optional `wiki_root`/`raw_root` to absolute `Path` instances."""
    c_root = corpus_root if isinstance(corpus_root, Path) and corpus_root.is_absolute() else Path(corpus_root).resolve()
    return c_root, _resolve_opt_root(wiki_root), _resolve_opt_root(raw_root)


def extract_lexical_features(
    n_eff: int,
    q_anchors: Sequence[tuple[str, NDArray[np.int32]]],
    q_trefs: Sequence[tuple[str, tuple[int, ...], float, int]],
) -> tuple[tuple[NDArray[np.int32], float], ...]:
    """Convert FTS anchor and title-reference hits into `(sorted_positions, rsj_nats)` features."""
    num = float(n_eff) + 1.0
    features: list[tuple[NDArray[np.int32], float]] = []
    for _, pts in q_anchors:
        if pts.size > 0:
            features.append((pts, math.log(num / (float(pts.size) + 0.5))))
    for _, pt, _, _ in q_trefs:
        if pt:
            features.append((np.unique(np.asarray(pt, dtype=np.int32)), math.log(num / (float(len(pt)) + 0.5))))
    return tuple(features)


def accumulate_lexical_nats(
    size: int,
    lex_features: Sequence[tuple[NDArray[np.int32], float]],
) -> NDArray[np.float64]:
    """Sum per-feature RSJ nats into a dense vector of length `size`."""
    lex_n = np.zeros(size, dtype=np.float64)
    for pts, weight in lex_features:
        lex_n[pts] += weight
    return lex_n


def restrict_lex_features(
    positions: Sequence[int],
    lex_features: Sequence[tuple[NDArray[np.int32], float]],
) -> tuple[tuple[NDArray[np.int32], float], ...]:
    """Restrict lexical feature position arrays to sorted intersections within `positions`."""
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


def build_lex_incidence(
    pool: Sequence[int],
    lex_features: Sequence[tuple[NDArray[np.int32], float]],
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """Build a `(len(pool), n_active_features)` boolean incidence matrix and RSJ weight vector."""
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


def stack_cached_or_1bit_vecs(
    idx: RetrievalIndex,
    positions: Sequence[int],
    vec_map: Mapping[int, NDArray[np.float32]] | None,
) -> NDArray[np.float32]:
    """Stack exact `<f2>` cached vectors for `positions`, unpacking 1-bit codes for uncached entries."""
    if not positions:
        return np.zeros((0, idx.dim), dtype=np.float32)
    if vec_map is None:
        return unpack_1bit_signed(idx.codes, list(positions), idx.dim)
    missing = [p for p in positions if p not in vec_map]
    if not missing:
        return np.vstack([vec_map[p] for p in positions]).astype(np.float32, copy=False)
    fallback = dict(zip(missing, unpack_1bit_signed(idx.codes, missing, idx.dim), strict=True))
    return np.vstack([vec_map[p] if p in vec_map else fallback[p] for p in positions]).astype(np.float32, copy=False)


def hydrate_keff_sentences(
    idx: RetrievalIndex,
    sub: Sequence[int],
    ptr_by_pos: Mapping[int, ChunkPointer],
    corpus_root: Path | str,
    wiki_root: Path | str | None,
    embedding_task_mode: str,
    raw_root: Path | str | None = None,
    *,
    file_cache: dict[str, tuple[Path, str, list[str]] | None] | None = None,
    cached_positions: Collection[int] = (),
) -> tuple[tuple[int, ...], tuple[str, ...]]:
    """Hydrate and format multi-sentence slices for uncached Keff candidates from disk."""
    c_root, w_root, r_root = resolve_roots(corpus_root, wiki_root, raw_root)
    local_cache: dict[str, tuple[Path, str, list[str]] | None] = {} if file_cache is None else file_cache
    formatted: list[str] = []
    offsets: list[int] = [0]
    for p in sub:
        if p in cached_positions or (ptr := ptr_by_pos.get(p)) is None:
            offsets.append(len(formatted))
            continue
        hp = hydrate_passage(
            ptr,
            c_root,
            score=1.0,
            prepend_title=False,
            file_cache=local_cache,
            path_cache=idx.resolved_path_cache,
            wiki_root=w_root,
            raw_root=r_root,
        )
        if not hp.stale_on_disk and hp.text.strip():
            sents = split_chunk_sentences(hp.text)
            if len(sents) > 1:
                doc_title = idx.doc_titles.get(ptr.rel_posix_path, ptr.title)
                formatted.extend(
                    format_doc_for_embedding(s, title=doc_title, task_mode=embedding_task_mode) for s in sents
                )
        offsets.append(len(formatted))
    return tuple(offsets), tuple(formatted)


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


def prepare_keff_plan(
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
) -> SentenceRescorePlan | None:
    """Hydrate uncached multi-sentence candidates and assemble a `SentenceRescorePlan`, or return `None`."""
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
    if not formatted_sentences and not cached_sent_vecs:
        return None
    cand_vecs = stack_cached_or_1bit_vecs(idx, cand, vec_cache)
    return SentenceRescorePlan(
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
        lex_features=restrict_lex_features(cand, lex_features),
    )


def prune_inert_keff_candidates(
    idx: RetrievalIndex,
    *,
    post: NDArray[np.float32],
    a0: NDArray[np.float32],
    cand: Sequence[int],
    sub: Sequence[int],
    i_chunk: NDArray[np.float64],
    t_path: float,
    k_win: int,
) -> list[int]:
    """Prune provably rank-inert low-a0_sub candidates via exact Hop-0 mass conservation bounds."""
    if len(sub) <= 1:
        return []
    sub_arr = np.asarray(sub, dtype=np.intp)
    a0_sub = a0[sub_arr].astype(np.float64)
    m_a0 = float(a0_sub.sum())
    if m_a0 <= 1e-12:
        return []

    sub_set = set(sub)
    doc_best_lb: dict[int, float] = {}
    for v in cand:
        lb_v = max(0.0, float(post[v]) - 0.5 * float(a0[v])) if v in sub_set else float(post[v])
        doc_v = int(idx.path_idx[v])
        if lb_v > doc_best_lb.get(doc_v, -1.0):
            doc_best_lb[doc_v] = lb_v
    k_win_eff = min(len(cand), max(1, k_win))
    has_doc_cutoff = len(doc_best_lb) >= k_win_eff
    doc_cutoff = sorted(doc_best_lb.values(), reverse=True)[k_win_eff - 1] if has_doc_cutoff else 0.0

    i_max = float(parametric_null_nats_vec(np.array([1.0], dtype=np.float64), idx.d_eff)[0])
    inv_t = 1.0 / max(float(t_path), 1e-12)
    kept: list[int] = []
    for k, u in enumerate(sub):
        a0_u = float(a0_sub[k])
        rem_a0 = m_a0 - a0_u
        if rem_a0 <= 1e-30:
            a0_max_k = m_a0
        else:
            delta_ub = max(0.0, i_max - float(i_chunk[k]))
            log_ratio = math.log(max(a0_u, 1e-30)) + delta_ub * inv_t - math.log(rem_a0)
            frac = 1.0 if log_ratio >= 50.0 else (0.0 if log_ratio <= -50.0 else 1.0 / (1.0 + math.exp(-log_ratio)))
            a0_max_k = m_a0 * frac
        post_ub_u = max(0.0, float(post[u]) - 0.5 * a0_u) + 0.5 * a0_max_k
        if has_doc_cutoff and a0_max_k <= 1e-7 * m_a0 and post_ub_u < doc_cutoff:
            continue
        kept.append(u)
    return kept if len(kept) > 1 else []


def validate_sentence_embeddings(
    raw_embeddings: NDArray[np.float32] | Sequence[Sequence[float]],
    expected_rows: int,
    dim: int,
    mean_vec: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Normalize and center sentence embeddings for Keff rescore evaluation."""
    raw_unit = normalize_embedding_batch(
        raw_embeddings,
        expected_rows=expected_rows,
        expected_dim=dim,
        label="Sentence embeddings",
    )
    return transform_vectors(raw_unit, mean_vec)


def apply_keff_rescore_mass(
    idx: RetrievalIndex,
    plan: SentenceRescorePlan,
    sentence_embeddings: NDArray[np.float32] | Sequence[Sequence[float]],
) -> NDArray[np.float32]:
    """Compute Bonferroni sentence MaxSim mass-conserving Hop-0 posterior vector over `plan`."""
    unit_sents = validate_sentence_embeddings(sentence_embeddings, len(plan.formatted_sentences), idx.dim, idx.mean_vec)
    n_sub = len(plan.sub)
    all_c = unit_sents @ plan.q_hat if unit_sents.shape[0] > 0 else np.zeros(0, dtype=np.float32)
    c_arr = np.zeros(n_sub, dtype=np.float64)
    log_lens = np.zeros(n_sub, dtype=np.float64)
    has_sent = np.zeros(n_sub, dtype=bool)
    new_cached: list[tuple[tuple[int, str], NDArray[np.float16]]] = []
    for k, p in enumerate(plan.sub):
        if (cached_mat := plan.cached_sent_vecs.get(p)) is not None:
            if cached_mat.shape[0] > 0:
                has_sent[k] = True
                c_arr[k] = max(0.0, float((cached_mat.astype(np.float32, copy=False) @ plan.q_hat).max()))
                log_lens[k] = math.log(float(cached_mat.shape[0]))
            continue
        s0, s1 = plan.sent_offsets[k], plan.sent_offsets[k + 1]
        if s1 > s0:
            has_sent[k] = True
            c_arr[k] = max(0.0, float(all_c[s0:s1].max()))
            log_lens[k] = math.log(float(s1 - s0))
            if (ptr := plan.ptr_by_pos.get(p)) is not None:
                new_cached.append(((int(ptr.chunk_id), ptr.source_hash), unit_sents[s0:s1].astype("<f2", copy=True)))
    if new_cached:
        with CACHE_LOCK:
            for cache_key, mat_f16 in new_cached:
                idx.sent_vec_cache[cache_key] = mat_f16
            trim_fifo_cache(idx.sent_vec_cache)
    raw_n = parametric_null_nats_vec(c_arr, idx.d_eff)
    i_sent = np.maximum(0.0, raw_n - log_lens)
    delta_sent = np.where(has_sent, np.maximum(0.0, i_sent - plan.i_chunk), 0.0)

    sub_arr = np.asarray(plan.sub, dtype=np.intp)
    a0_sub = plan.a0[sub_arr].astype(np.float64)
    m_a0 = float(a0_sub.sum())
    if m_a0 > 1e-12:
        logits_s = np.log(np.maximum(a0_sub, 1e-30)) + delta_sent / plan.t_path
        ex_s = np.exp(logits_s - float(logits_s.max()))
        a0_sent = (ex_s / max(float(ex_s.sum()), 1e-12)) * m_a0
    else:
        a0_sent = a0_sub
    diff_part = np.maximum(0.0, plan.post[sub_arr].astype(np.float64) - 0.5 * a0_sub)
    post_s = plan.post.copy()
    post_s[sub_arr] = (diff_part + 0.5 * a0_sent).astype(np.float32)
    return post_s


def _collect_cite_links(
    cg: CitationGraph,
    cand_pos: Sequence[int],
    pos_to_cid: Mapping[int, int],
    pos_to_doc: Mapping[int, int],
) -> list[tuple[Literal["cite", "pmi"], int, int, str]]:
    doc_best_pos: dict[int, int] = {}
    for p in cand_pos:
        doc_best_pos.setdefault(pos_to_doc[p], p)
    seen_cites: set[tuple[int, int]] = set()
    cite_links: list[tuple[Literal["cite", "pmi"], int, int, str]] = []
    for u in cand_pos:
        src_doc = pos_to_doc[u]
        src_cid = pos_to_cid[u]
        for di in cg.fx[int(cg.fi[u]) : int(cg.fi[u + 1])].tolist():
            v = doc_best_pos.get(di)
            if di == src_doc or v is None or v == u:
                continue
            dst_cid = pos_to_cid[v]
            if (src_cid, dst_cid) not in seen_cites:
                seen_cites.add((src_cid, dst_cid))
                cite_links.append(("cite", src_cid, dst_cid, ""))
    return cite_links


def find_rarest_pmi_link(
    cg: CitationGraph,
    cand_pos: Sequence[int],
    pos_to_cid: Mapping[int, int],
    pos_to_doc: Mapping[int, int],
) -> tuple[Literal["cite", "pmi"], int, int, str] | None:
    """Find the globally rarest cross-document PMI link among `cand_pos`."""
    if not cg.pmi_terms or cg.cpmi_indices.size == 0:
        return None
    terms_by_rank = [
        set(cg.cpmi_indices[int(cg.cpmi_indptr[u]) : int(cg.cpmi_indptr[u + 1])].tolist()) for u in cand_pos
    ]
    best_key: tuple[int, str, int, int] | None = None
    best_link: tuple[Literal["cite", "pmi"], int, int, str] | None = None
    for rank_u, u in enumerate(cand_pos):
        terms_u = terms_by_rank[rank_u]
        if not terms_u:
            continue
        doc_u = pos_to_doc[u]
        for rank_v in range(rank_u + 1, len(cand_pos)):
            v = cand_pos[rank_v]
            if pos_to_doc[v] == doc_u:
                continue
            for eid in terms_u & terms_by_rank[rank_v]:
                clean_term = sanitize_slip_label(cg.pmi_terms[eid])
                if not clean_term:
                    continue
                cand_key = (int(cg.pmi_indptr[eid + 1] - cg.pmi_indptr[eid]), clean_term, rank_u, rank_v)
                if best_key is None or cand_key < best_key:
                    best_key = cand_key
                    best_link = ("pmi", pos_to_cid[u], pos_to_cid[v], clean_term)
    return best_link


def extract_candidate_links(
    idx: RetrievalIndex,
    top_k_pos: Sequence[int],
    next_pos: Sequence[int],
) -> tuple[tuple[Literal["cite", "pmi"], int, int, str], ...]:
    """Extract cross-document citation and rarest PMI links across top-k and next candidates."""
    cand_pos = [*top_k_pos, *next_pos]
    if len(cand_pos) < 2 or idx.citation_graph is None:
        return ()
    pos_to_cid = {p: int(idx.chunk_ids[p]) for p in cand_pos}
    pos_to_doc = {p: int(idx.path_idx[p]) for p in cand_pos}
    links = _collect_cite_links(idx.citation_graph, cand_pos, pos_to_cid, pos_to_doc)
    if (pmi_link := find_rarest_pmi_link(idx.citation_graph, cand_pos, pos_to_cid, pos_to_doc)) is not None:
        links.append(pmi_link)
    return tuple(links)
