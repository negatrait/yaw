"""Keff sentence splitting, hydration, lexical feature planning, Bonferroni MaxSim mass update, and link extraction."""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import nnls

from yaw.core import (
    ChunkPointer,
    format_doc_for_embedding,
    is_wiki_rel_path,
    strip_wiki_sources_for_indexing,
)
from yaw.retrieval.hydration import hydrate_passage
from yaw.retrieval.rabitq import (
    normalize_embedding_batch,
    parametric_null_nats_vec,
    transform_vectors,
)
from yaw.retrieval.slip import sanitize_slip_label
from yaw.retrieval.types import (
    CACHE_LOCK,
    SENT_SPLIT_RE,
    CitationGraph,
    DiffusionOperators,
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
                merged[-1], carry = f"{merged[-1]} {cur}", ""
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
    corpus_root: Path | str, wiki_root: Path | str | None, raw_root: Path | str | None = None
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
    features = [(pts, math.log(num / (float(pts.size) + 0.5))) for _, pts in q_anchors if pts.size > 0]
    features.extend(
        (np.unique(np.asarray(pt, dtype=np.int32)), math.log(num / (float(len(pt)) + 0.5)))
        for _, pt, _, _ in q_trefs
        if pt
    )
    return tuple(features)


def accumulate_lexical_nats(size: int, lex_features: Sequence[tuple[NDArray[np.int32], float]]) -> NDArray[np.float64]:
    """Sum per-feature RSJ nats into a dense vector of length `size`."""
    lex_n = np.zeros(size, dtype=np.float64)
    for pts, weight in lex_features:
        lex_n[pts] += weight
    return lex_n


def restrict_lex_features(
    positions: Sequence[int], lex_features: Sequence[tuple[NDArray[np.int32], float]]
) -> tuple[tuple[NDArray[np.int32], float], ...]:
    """Restrict lexical feature position arrays to sorted intersections within `positions`."""
    if not positions or not lex_features:
        return ()
    pos_sorted = np.sort(np.asarray(positions, dtype=np.int32))
    restricted: list[tuple[NDArray[np.int32], float]] = []
    for pts, weight in lex_features:
        if pts.size > 0:
            ins = np.searchsorted(pts, pos_sorted)
            hit = pos_sorted[(ins < pts.size) & (pts[np.minimum(ins, pts.size - 1)] == pos_sorted)]
            if hit.size > 0:
                restricted.append((hit, weight))
    return tuple(restricted)


def build_lex_incidence(
    pool: Sequence[int], lex_features: Sequence[tuple[NDArray[np.int32], float]]
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """Build a `(len(pool), n_active_features)` boolean incidence matrix and RSJ weight vector."""
    if not pool or not lex_features:
        return np.zeros((len(pool), 0), dtype=np.bool_), np.zeros(0, dtype=np.float64)
    pool_i32 = np.asarray(pool, dtype=np.int32)
    cols: list[NDArray[np.bool_]] = []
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
            sent_text = strip_wiki_sources_for_indexing(hp.text) if is_wiki_rel_path(ptr.rel_posix_path) else hp.text
            sents = split_chunk_sentences(sent_text)
            if len(sents) > 1:
                doc_title = idx.doc_titles.get(ptr.rel_posix_path, ptr.title)
                formatted.extend(
                    format_doc_for_embedding(s, title=doc_title, task_mode=embedding_task_mode) for s in sents
                )
        offsets.append(len(formatted))
    return tuple(offsets), tuple(formatted)


def _lookup_cached_sentences(
    idx: RetrievalIndex, kept_sub: Sequence[int], ptr_by_pos: Mapping[int, ChunkPointer]
) -> dict[int, NDArray[np.float16]]:
    cached: dict[int, NDArray[np.float16]] = {}
    with CACHE_LOCK:
        for p in kept_sub:
            if (ptr := ptr_by_pos.get(p)) is not None and (
                mat_f16 := idx.sent_vec_cache.get((int(ptr.chunk_id), ptr.source_hash))
            ) is not None:
                cached[p] = mat_f16
    return cached


def _eval_cached_sent_max(mat_f16: NDArray[np.float16], q_hat: NDArray[np.float32]) -> tuple[float, float]:
    return max(0.0, float((mat_f16.astype(np.float32, copy=False) @ q_hat).max())), math.log(float(mat_f16.shape[0]))


def compute_keff_delta_bounds(
    idx: RetrievalIndex,
    sub: Sequence[int],
    i_chunk: NDArray[np.float64],
    sent_offsets: Sequence[int],
    cached_sent_vecs: Mapping[int, NDArray[np.float16]],
    q_hat: NDArray[np.float32],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return exact `(delta_lo, delta_hi)` Keff surprisal gain intervals over `sub`."""
    n_sub = len(sub)
    delta_lo, delta_hi = np.zeros(n_sub, dtype=np.float64), np.zeros(n_sub, dtype=np.float64)
    if n_sub == 0:
        return delta_lo, delta_hi
    i_max = float(parametric_null_nats_vec(np.array([1.0], dtype=np.float64), idx.d_eff)[0])
    c_cached: list[tuple[int, float, float]] = []
    for k, p in enumerate(sub):
        if (cached_mat := cached_sent_vecs.get(p)) is not None:
            if cached_mat.shape[0] > 0:
                c_val, log_len = _eval_cached_sent_max(cached_mat, q_hat)
                c_cached.append((k, c_val, log_len))
        elif (n_s := sent_offsets[k + 1] - sent_offsets[k]) > 1:
            delta_hi[k] = max(0.0, max(0.0, i_max - math.log(float(n_s))) - float(i_chunk[k]))
    if c_cached:
        nats = parametric_null_nats_vec(np.array([c for _, c, _ in c_cached], dtype=np.float64), idx.d_eff)
        for (k, _, log_len), raw_n in zip(c_cached, nats, strict=True):
            delta_lo[k] = delta_hi[k] = max(0.0, max(0.0, float(raw_n) - log_len) - float(i_chunk[k]))
    return delta_lo, delta_hi


def compute_keff_post_bounds(
    post: NDArray[np.float32],
    a0: NDArray[np.float32],
    sub: Sequence[int],
    t_path: float,
    delta_lo: NDArray[np.float64],
    delta_hi: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute exact mass-conserving `(post_lb, post_ub, a_lb, a_ub)` intervals over `sub`."""
    sub_arr = np.asarray(sub, dtype=np.intp)
    a0_sub = a0[sub_arr].astype(np.float64)
    m_a0 = float(a0_sub.sum())
    if m_a0 <= 1e-12:
        p_sub = post[sub_arr].astype(np.float64)
        return p_sub, p_sub.copy(), a0_sub, a0_sub.copy()
    inv_t = 1.0 / max(float(t_path), 1e-12)
    log_a = np.log(np.maximum(a0_sub, 1e-30))
    l_lo, l_hi = log_a + delta_lo * inv_t, log_a + delta_hi * inv_t
    l_max = float(l_hi.max())
    w_lo, w_hi = np.exp(l_lo - l_max), np.exp(l_hi - l_max)
    sum_lo, sum_hi = float(w_lo.sum()), float(w_hi.sum())
    d_ub, d_lb = w_hi + np.maximum(0.0, sum_lo - w_lo), w_lo + np.maximum(0.0, sum_hi - w_hi)
    a_ub = m_a0 * np.where(d_ub > 0.0, w_hi / np.where(d_ub > 0.0, d_ub, 1.0), 0.0)
    a_lb = m_a0 * np.where(d_lb > 0.0, w_lo / np.where(d_lb > 0.0, d_lb, 1.0), 0.0)
    diff_part = np.maximum(0.0, post[sub_arr].astype(np.float64) - 0.5 * a0_sub)
    return diff_part + 0.5 * a_lb, diff_part + 0.5 * a_ub, a_lb, a_ub


def collapse_offsets(
    sent_offsets: Sequence[int], formatted_sentences: Sequence[str], skip_indices: Collection[int]
) -> tuple[tuple[int, ...], tuple[str, ...]]:
    """Omit sentences for `skip_indices` while preserving `sent_offsets` length and candidate slots."""
    if not skip_indices:
        return tuple(sent_offsets), tuple(formatted_sentences)
    new_fmt: list[str] = []
    new_off: list[int] = [0]
    for k in range(len(sent_offsets) - 1):
        if k not in skip_indices and sent_offsets[k + 1] > sent_offsets[k]:
            new_fmt.extend(formatted_sentences[sent_offsets[k] : sent_offsets[k + 1]])
        new_off.append(len(new_fmt))
    return tuple(new_off), tuple(new_fmt)


def _inert_keff_mask(
    idx: RetrievalIndex,
    post: NDArray[np.float32],
    a0: NDArray[np.float32],
    cand: Sequence[int],
    sub: Sequence[int],
    t_path: float,
    d_lo: NDArray[np.float64],
    d_hi: NDArray[np.float64],
    k_win: int,
    d1_injected: Collection[int] = (),
) -> NDArray[np.bool_]:
    m_a0 = float(a0[np.asarray(sub, dtype=np.intp)].sum())
    if m_a0 <= 1e-12:
        return np.ones(len(sub), dtype=bool)
    p_lb, p_ub, _, a_ub = compute_keff_post_bounds(post, a0, sub, t_path, d_lo, d_hi)
    sub_idx = {u: k for k, u in enumerate(sub)}
    doc_best: dict[int, float] = {}
    for v in cand:
        lb_v = float(p_lb[sub_idx[v]]) if v in sub_idx else float(post[v])
        doc_v = int(idx.path_idx[v])
        if lb_v > doc_best.get(doc_v, -1.0):
            doc_best[doc_v] = lb_v
    k_eff = min(len(cand), max(1, k_win))
    if len(doc_best) < k_eff:
        return np.zeros(len(sub), dtype=bool)
    doc_cut = sorted(doc_best.values(), reverse=True)[k_eff - 1]
    inert = (a_ub <= 1e-7 * m_a0) & (p_ub < doc_cut)
    if d1_injected:
        d1_set = frozenset(d1_injected)
        inert &= np.array([u not in d1_set for u in sub], dtype=bool)
    return inert


def prepare_keff_plan(
    idx: RetrievalIndex,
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
    corpus_root: Path | str,
    wiki_root: Path | str | None,
    raw_root: Path | str | None,
    embedding_task_mode: str,
    m_pool: int,
    top_k: int | None,
    rerank_k: int,
    n_eff: int,
    t_path: float,
    log_bf: float,
    lex_features: Sequence[tuple[NDArray[np.int32], float]] = (),
    top1_cosine: float | None = None,
    include_wiki: bool = True,
    d1_injected: tuple[int, ...] = (),
    anchor_postings: Sequence[tuple[str, NDArray[np.int32]]] = (),
    absent_terms: Sequence[str] = (),
    steered_ops: DiffusionOperators | None = None,
    vec_cache: Mapping[int, NDArray[np.float32]] | None = None,
) -> SentenceRescorePlan | None:
    """Hydrate uncached multi-sentence candidates, prune inert sentences, and assemble `SentenceRescorePlan`."""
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
    d_lo, d_hi = compute_keff_delta_bounds(idx, kept_sub, i_chunk, sent_offsets, cached_sent_vecs, q_hat)
    eff_top_k = m_pool if top_k is None else top_k
    inert = _inert_keff_mask(
        idx, post, a0, cand, kept_sub, t_path, d_lo, d_hi, max(eff_top_k + 3, m_pool, rerank_k), d1_injected
    )
    skip_k = {
        k for k in range(len(kept_sub)) if sent_offsets[k + 1] > sent_offsets[k] and (d_hi[k] <= 1e-12 or inert[k])
    }
    sent_offsets, formatted_sentences = collapse_offsets(sent_offsets, formatted_sentences, skip_k)
    if not formatted_sentences and not cached_sent_vecs:
        return None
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
        rerank_k=rerank_k,
        n_eff=n_eff,
        t_path=t_path,
        log_bf=log_bf,
        ptr_by_pos=ptr_by_pos,
        hydrated_files=hydrated_files,
        cached_sent_vecs=cached_sent_vecs,
        lex_features=restrict_lex_features(cand, lex_features),
        top1_cosine=top1_cosine,
        include_wiki=include_wiki,
        d1_injected=d1_injected,
        anchor_postings=tuple(anchor_postings),
        absent_terms=tuple(absent_terms),
        steered_ops=steered_ops,
        vec_cache=dict(vec_cache) if vec_cache is not None else {},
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
    d1_injected: Collection[int] = (),
) -> list[int]:
    """Prune provably rank-inert low-a0_sub candidates via exact Hop-0 mass conservation bounds."""
    if len(sub) <= 1 or float(a0[np.asarray(sub, dtype=np.intp)].sum()) <= 1e-12:
        return []
    i_max = float(parametric_null_nats_vec(np.array([1.0], dtype=np.float64), idx.d_eff)[0])
    d_lo, d_hi = np.zeros(len(sub), dtype=np.float64), np.maximum(0.0, i_max - i_chunk)
    inert = _inert_keff_mask(idx, post, a0, cand, sub, t_path, d_lo, d_hi, k_win, d1_injected)
    kept = [u for k, u in enumerate(sub) if not inert[k]]
    return kept if len(kept) > 1 else []


def validate_sentence_embeddings(
    raw_embeddings: NDArray[np.float32] | Sequence[Sequence[float]],
    expected_rows: int,
    dim: int,
    mean_vec: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Normalize and center sentence embeddings for Keff rescore evaluation."""
    raw_unit = normalize_embedding_batch(
        raw_embeddings, expected_rows=expected_rows, expected_dim=dim, label="Sentence embeddings"
    )
    return transform_vectors(raw_unit, mean_vec)


def _bonferroni_deltas(
    c_arr: NDArray[np.float64], log_lens: NDArray[np.float64], i_chunk: NDArray[np.float64], d_eff: float
) -> NDArray[np.float64]:
    raw_n = parametric_null_nats_vec(c_arr, d_eff)
    return np.maximum(0.0, np.maximum(0.0, raw_n - log_lens) - i_chunk)


def _record_conical_keff_vec(
    s_u: NDArray[np.float32], q64: NDArray[np.float64], pos: int, out: dict[int, NDArray[np.float32]]
) -> None:
    if s_u.shape[0] < 2:
        return
    s64 = s_u.astype(np.float64, copy=False)
    w_s, _ = nnls(s64.T, q64)
    if float(w_s.sum()) <= 1e-8:
        return
    v_comb = s64.T @ w_s
    if (vn := float(np.linalg.norm(v_comb))) > 1e-12:
        out[pos] = (v_comb / vn).astype(np.float32)


def apply_keff_rescore_mass(
    idx: RetrievalIndex,
    plan: SentenceRescorePlan,
    sentence_embeddings: NDArray[np.float32] | Sequence[Sequence[float]],
    *,
    keff_vecs_out: dict[int, NDArray[np.float32]] | None = None,
) -> NDArray[np.float32]:
    """Compute Bonferroni sentence MaxSim mass-conserving Hop-0 posterior vector over `plan`."""
    unit_sents = validate_sentence_embeddings(sentence_embeddings, len(plan.formatted_sentences), idx.dim, idx.mean_vec)
    n_sub = len(plan.sub)
    all_c = unit_sents @ plan.q_hat if unit_sents.shape[0] > 0 else np.zeros(0, dtype=np.float32)
    q64 = plan.q_hat.astype(np.float64, copy=False) if keff_vecs_out is not None else np.zeros(0, dtype=np.float64)
    c_arr, log_lens = np.zeros(n_sub, dtype=np.float64), np.zeros(n_sub, dtype=np.float64)
    has_sent = np.zeros(n_sub, dtype=bool)
    new_cached: list[tuple[tuple[int, str], NDArray[np.float16]]] = []
    for k, p in enumerate(plan.sub):
        if (cached_mat := plan.cached_sent_vecs.get(p)) is not None:
            if cached_mat.shape[0] > 0:
                has_sent[k] = True
                mat_f32 = cached_mat.astype(np.float32, copy=False)
                c_arr[k] = max(0.0, float((mat_f32 @ plan.q_hat).max()))
                log_lens[k] = math.log(float(cached_mat.shape[0]))
                if keff_vecs_out is not None:
                    _record_conical_keff_vec(mat_f32, q64, p, keff_vecs_out)
            continue
        s0, s1 = plan.sent_offsets[k], plan.sent_offsets[k + 1]
        if s1 > s0:
            has_sent[k] = True
            c_arr[k] = max(0.0, float(all_c[s0:s1].max()))
            log_lens[k] = math.log(float(s1 - s0))
            if keff_vecs_out is not None:
                _record_conical_keff_vec(unit_sents[s0:s1], q64, p, keff_vecs_out)
            if (ptr := plan.ptr_by_pos.get(p)) is not None:
                new_cached.append(((int(ptr.chunk_id), ptr.source_hash), unit_sents[s0:s1].astype("<f2", copy=True)))
    if new_cached:
        with CACHE_LOCK:
            for cache_key, mat_f16 in new_cached:
                idx.sent_vec_cache[cache_key] = mat_f16
            trim_fifo_cache(idx.sent_vec_cache)
    delta_sent = np.where(has_sent, _bonferroni_deltas(c_arr, log_lens, plan.i_chunk, idx.d_eff), 0.0)
    post_sub, _, _, _ = compute_keff_post_bounds(plan.post, plan.a0, plan.sub, plan.t_path, delta_sent, delta_sent)
    post_s = plan.post.copy()
    post_s[np.asarray(plan.sub, dtype=np.intp)] = post_sub.astype(np.float32)
    return post_s


def _best_doc_chunk_pos(cg: CitationGraph, doc_idx: int, post: NDArray[np.float32] | None) -> int | None:
    if doc_idx < 0 or doc_idx + 1 >= int(cg.dc_indptr.size):
        return None
    start, end = int(cg.dc_indptr[doc_idx]), int(cg.dc_indptr[doc_idx + 1])
    if end <= start:
        return None
    positions = cg.dc_indices[start:end]
    if post is None:
        return int(positions[0])
    valid = [int(p) for p in positions if 0 <= int(p) < int(post.size)]
    return max(valid, key=lambda p: (float(post[p]), -p)) if valid else int(positions[0])


def _collect_cite_links(
    idx: RetrievalIndex,
    cg: CitationGraph,
    top_k_pos: Sequence[int],
    cand_pos: Sequence[int],
    pos_to_cid: Mapping[int, int],
    pos_to_doc: Mapping[int, int],
    post: NDArray[np.float32] | None,
) -> list[tuple[Literal["cite", "pmi"], int, int, str]]:
    doc_best: dict[int, int] = {}
    for p in cand_pos:
        doc_best.setdefault(pos_to_doc[p], p)
    top_wiki = {u for u in top_k_pos if is_wiki_rel_path(idx.rel_path_at(u))}
    seen: set[tuple[int, int]] = set()
    links: list[tuple[Literal["cite", "pmi"], int, int, str]] = []
    for u in cand_pos:
        src_doc, src_cid = pos_to_doc[u], pos_to_cid[u]
        for di in cg.fx[int(cg.fi[u]) : int(cg.fi[u + 1])].tolist():
            if di == src_doc:
                continue
            v = doc_best.get(di)
            if v is None and u in top_wiki:
                v = _best_doc_chunk_pos(cg, di, post)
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
    best_link: tuple[Literal["cite", "pmi"], int, int, str] | None,
) -> tuple[tuple[int, str, int, int] | None, tuple[Literal["cite", "pmi"], int, int, str] | None]:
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
) -> tuple[Literal["cite", "pmi"], int, int, str] | None:
    """Find the globally rarest cross-document PMI link among `cand_pos`."""
    if not cg.pmi_terms or cg.cpmi_indices.size == 0:
        return None
    terms_by_rank = [
        set(cg.cpmi_indices[int(cg.cpmi_indptr[u]) : int(cg.cpmi_indptr[u + 1])].tolist()) for u in cand_pos
    ]
    best_key: tuple[int, str, int, int] | None = None
    best_link: tuple[Literal["cite", "pmi"], int, int, str] | None = None
    for rank_u in range(len(cand_pos)):
        if terms_by_rank[rank_u]:
            best_key, best_link = _pair_pmi_link(
                cg, cand_pos, terms_by_rank, pos_to_cid, pos_to_doc, rank_u, best_key, best_link
            )
    return best_link


def extract_candidate_links(
    idx: RetrievalIndex,
    top_k_pos: Sequence[int],
    next_pos: Sequence[int],
    *,
    post: NDArray[np.float32] | None = None,
) -> tuple[tuple[Literal["cite", "pmi"], int, int, str], ...]:
    """Extract cross-document citation and rarest PMI links across top-k and next candidates."""
    cand_pos = [*top_k_pos, *next_pos]
    if len(cand_pos) < 2 or idx.citation_graph is None:
        return ()
    pos_to_cid = {p: int(idx.chunk_ids[p]) for p in cand_pos}
    pos_to_doc = {p: int(idx.path_idx[p]) for p in cand_pos}
    links = _collect_cite_links(idx, idx.citation_graph, top_k_pos, cand_pos, pos_to_cid, pos_to_doc, post)
    if (pmi_link := find_rarest_pmi_link(idx.citation_graph, cand_pos, pos_to_cid, pos_to_doc)) is not None:
        links.append(pmi_link)
    return tuple(links)
