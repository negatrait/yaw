"""Keff sentence splitting, hydration, lexical feature planning, Bonferroni MaxSim mass update, and link extraction."""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from yaw.core import ChunkPointer, EmbedFn, format_doc_for_embedding
from yaw.retrieval.hydration import hydrate_passage
from yaw.retrieval.rabitq import (
    compute_shannon_d_eff,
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


def stack_cached_or_1bit_vecs(
    idx: RetrievalIndex, positions: Sequence[int], vec_map: Mapping[int, NDArray[np.float32]] | None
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
    return (a_ub <= 1e-7 * m_a0) & (p_ub < doc_cut)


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
    top1_cosine: float | None = None,
    include_wiki: bool = True,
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
    inert = _inert_keff_mask(idx, post, a0, cand, kept_sub, t_path, d_lo, d_hi, max(top_k + 3, m_pool, dpp_k))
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
        dpp_k=dpp_k,
        n_eff=n_eff,
        t_path=t_path,
        log_bf=log_bf,
        cand_vecs=stack_cached_or_1bit_vecs(idx, cand, vec_cache),
        ptr_by_pos=ptr_by_pos,
        hydrated_files=hydrated_files,
        cached_sent_vecs=cached_sent_vecs,
        lex_features=restrict_lex_features(cand, lex_features),
        top1_cosine=top1_cosine,
        include_wiki=include_wiki,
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
    if len(sub) <= 1 or float(a0[np.asarray(sub, dtype=np.intp)].sum()) <= 1e-12:
        return []
    i_max = float(parametric_null_nats_vec(np.array([1.0], dtype=np.float64), idx.d_eff)[0])
    d_lo, d_hi = np.zeros(len(sub), dtype=np.float64), np.maximum(0.0, i_max - i_chunk)
    inert = _inert_keff_mask(idx, post, a0, cand, sub, t_path, d_lo, d_hi, k_win)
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


def apply_keff_rescore_mass(
    idx: RetrievalIndex, plan: SentenceRescorePlan, sentence_embeddings: NDArray[np.float32] | Sequence[Sequence[float]]
) -> NDArray[np.float32]:
    """Compute Bonferroni sentence MaxSim mass-conserving Hop-0 posterior vector over `plan`."""
    unit_sents = validate_sentence_embeddings(sentence_embeddings, len(plan.formatted_sentences), idx.dim, idx.mean_vec)
    n_sub = len(plan.sub)
    all_c = unit_sents @ plan.q_hat if unit_sents.shape[0] > 0 else np.zeros(0, dtype=np.float32)
    c_arr, log_lens = np.zeros(n_sub, dtype=np.float64), np.zeros(n_sub, dtype=np.float64)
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
    delta_sent = np.where(has_sent, _bonferroni_deltas(c_arr, log_lens, plan.i_chunk, idx.d_eff), 0.0)
    post_sub, _, _, _ = compute_keff_post_bounds(plan.post, plan.a0, plan.sub, plan.t_path, delta_sent, delta_sent)
    post_s = plan.post.copy()
    post_s[np.asarray(plan.sub, dtype=np.intp)] = post_sub.astype(np.float32)
    return post_s


def _collect_cite_links(
    cg: CitationGraph, cand_pos: Sequence[int], pos_to_cid: Mapping[int, int], pos_to_doc: Mapping[int, int]
) -> list[tuple[Literal["cite", "pmi"], int, int, str]]:
    doc_best: dict[int, int] = {}
    for p in cand_pos:
        doc_best.setdefault(pos_to_doc[p], p)
    seen: set[tuple[int, int]] = set()
    links: list[tuple[Literal["cite", "pmi"], int, int, str]] = []
    for u in cand_pos:
        src_doc, src_cid = pos_to_doc[u], pos_to_cid[u]
        for di in cg.fx[int(cg.fi[u]) : int(cg.fi[u + 1])].tolist():
            if di != src_doc and (v := doc_best.get(di)) is not None and v != u:
                key = (src_cid, pos_to_cid[v])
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
    idx: RetrievalIndex, top_k_pos: Sequence[int], next_pos: Sequence[int]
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


def plan_vec_map(plan: SentenceRescorePlan) -> dict[int, NDArray[np.float32]] | None:
    """Return cached candidate vector map `{pos: vec}` when `plan.cand_vecs` aligns with `plan.cand`."""
    if plan.cand_vecs is not None and len(plan.cand) == plan.cand_vecs.shape[0]:
        return {p: plan.cand_vecs[i] for i, p in enumerate(plan.cand)}
    return None


@dataclass(frozen=True, slots=True)
class _KeffCoupledBox:
    post_cur: NDArray[np.float32]
    d_all: NDArray[np.float64]
    m_a0: float
    sub_pos: dict[int, int]
    l_lo: NDArray[np.float64]
    l_hi: NDArray[np.float64]
    top3_lo: tuple[int, ...]
    top3_hi: tuple[int, ...]


def _build_keff_coupled_box(
    plan: SentenceRescorePlan, delta_lo: NDArray[np.float64], delta_hi: NDArray[np.float64]
) -> _KeffCoupledBox:
    sub_arr = np.asarray(plan.sub, dtype=np.intp)
    d_all = plan.post.astype(np.float64, copy=True)
    post_cur = plan.post.copy()
    if sub_arr.size == 0:
        empty = np.zeros(0, dtype=np.float64)
        return _KeffCoupledBox(post_cur, d_all, 0.0, {}, empty, empty, (), ())
    a0_sub = plan.a0[sub_arr].astype(np.float64)
    m_a0 = float(a0_sub.sum())
    d_sub = np.maximum(0.0, d_all[sub_arr] - 0.5 * a0_sub)
    d_all[sub_arr] = d_sub
    if m_a0 <= 1e-12:
        empty = np.zeros(0, dtype=np.float64)
        return _KeffCoupledBox(post_cur, d_all, 0.0, {}, empty, empty, (), ())
    inv_t = 1.0 / max(float(plan.t_path), 1e-12)
    log_a = np.log(np.maximum(a0_sub, 1e-30))
    l_lo, l_hi = log_a + delta_lo * inv_t, log_a + delta_hi * inv_t
    # Shift current posterior ONLY by l_lo.max() so large l_hi never underflows l_lo.
    w_cur = np.exp(l_lo - float(l_lo.max()))
    post_cur[sub_arr] = (d_sub + 0.5 * m_a0 * (w_cur / float(w_cur.sum()))).astype(np.float32)
    return _KeffCoupledBox(
        post_cur=post_cur,
        d_all=d_all,
        m_a0=m_a0,
        sub_pos={u: k for k, u in enumerate(plan.sub)},
        l_lo=l_lo,
        l_hi=l_hi,
        top3_lo=tuple(int(i) for i in np.argsort(l_lo)[::-1][:3]),
        top3_hi=tuple(int(i) for i in np.argsort(l_hi)[::-1][:3]),
    )


def _z_rest_shifted(
    l_rest: NDArray[np.float64], top3: tuple[int, ...], ka: int | None, kb: int | None, m_base: float
) -> tuple[float, float]:
    m_rest = next((float(l_rest[t]) for t in top3 if t != ka and t != kb), -math.inf)
    m_denom = max(m_base, m_rest)
    if m_rest <= -math.inf:
        return 0.0, m_denom
    mask = np.ones(l_rest.size, dtype=bool)
    if ka is not None:
        mask[ka] = False
    if kb is not None:
        mask[kb] = False
    return float(np.exp(l_rest[mask] - m_denom).sum()), m_denom


def _min_single_post(box: _KeffCoupledBox, a: int) -> float:
    da = float(box.d_all[a])
    if box.m_a0 <= 1e-12 or (ka := box.sub_pos.get(a)) is None:
        return da
    la = float(box.l_lo[ka])
    z_rest, m_denom = _z_rest_shifted(box.l_hi, box.top3_hi, ka, None, la)
    wa = math.exp(la - m_denom)
    return da + 0.5 * box.m_a0 * (wa / (wa + z_rest))


def _min_post_diff(box: _KeffCoupledBox, a: int, b: int, log_r: float = 0.0) -> float:
    """Return exact global minimum of `post[a] - exp(log_r) * post[b]` in locally shifted log-space."""
    if log_r > 700.0:
        return -math.inf
    r_mult = 1.0 if log_r == 0.0 else math.exp(log_r)
    ka, kb = box.sub_pos.get(a), box.sub_pos.get(b)
    da, db = float(box.d_all[a]), float(box.d_all[b])
    if box.m_a0 <= 1e-12 or (ka is None and kb is None):
        return da - r_mult * (max(db, 1e-30) if log_r != 0.0 else db)
    la = float(box.l_lo[ka]) if ka is not None else -math.inf
    lb = float(box.l_hi[kb]) if kb is not None else -math.inf
    use_max_rest = (kb is None) or (ka is not None and la >= lb + log_r)
    l_rest = box.l_hi if use_max_rest else box.l_lo
    z_rest, m_denom = _z_rest_shifted(l_rest, box.top3_hi if use_max_rest else box.top3_lo, ka, kb, max(la, lb))
    if kb is not None and (lb + log_r - m_denom) > 700.0:
        return -math.inf
    wa = math.exp(la - m_denom) if ka is not None else 0.0
    wb = math.exp(lb - m_denom) if kb is not None else 0.0
    r_wb = math.exp(lb + log_r - m_denom) if kb is not None else 0.0
    return (da - r_mult * db) + 0.5 * box.m_a0 * ((wa - r_wb) / (wa + wb + z_rest))


def _prioritize_keff_candidates(
    idx: RetrievalIndex, plan: SentenceRescorePlan
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[int]]:
    u_idx = [k for k in range(len(plan.sub)) if plan.sent_offsets[k + 1] > plan.sent_offsets[k]]
    d_lo, d_hi = compute_keff_delta_bounds(
        idx, plan.sub, plan.i_chunk, plan.sent_offsets, plan.cached_sent_vecs, plan.q_hat
    )
    box = _build_keff_coupled_box(plan, d_lo, d_hi)
    cand_set = set(plan.cand)

    def _overlaps(k: int) -> bool:
        pv = plan.sub[k]
        return (
            pv in cand_set
            and len(plan.cand) > 1
            and any(
                u != pv and _min_post_diff(box, pv, u) <= 1e-6 and _min_post_diff(box, u, pv) <= 1e-6 for u in plan.cand
            )
        )

    return (
        d_lo,
        d_hi,
        sorted(u_idx, key=lambda k: (0 if _overlaps(k) else 1, -float(box.post_cur[plan.sub[k]]), -float(d_hi[k]), k)),
    )


def _embed_lazy_keff_batch(
    idx: RetrievalIndex,
    plan: SentenceRescorePlan,
    batch_k: Sequence[int],
    embed_fn: EmbedFn,
    d_lo: NDArray[np.float64],
    d_hi: NDArray[np.float64],
    raw_vecs: dict[int, NDArray[np.float32]],
) -> None:
    texts = [s for k in batch_k for s in plan.formatted_sentences[plan.sent_offsets[k] : plan.sent_offsets[k + 1]]]
    raw_b = np.asarray(embed_fn(texts), dtype=np.float32)
    unit_b = validate_sentence_embeddings(raw_b, len(texts), idx.dim, idx.mean_vec)
    all_c = unit_b @ plan.q_hat if texts else np.zeros(0, dtype=np.float32)
    off, c_vals, log_lens = 0, [], []
    for k in batch_k:
        n_s = plan.sent_offsets[k + 1] - plan.sent_offsets[k]
        raw_vecs[k] = raw_b[off : off + n_s]
        c_vals.append(max(0.0, float(all_c[off : off + n_s].max())) if n_s > 0 else 0.0)
        log_lens.append(math.log(float(max(1, n_s))))
        off += n_s
    b_arr = np.asarray(batch_k, dtype=np.intp)
    d_lo[b_arr] = d_hi[b_arr] = _bonferroni_deltas(
        np.asarray(c_vals, dtype=np.float64), np.asarray(log_lens, dtype=np.float64), plan.i_chunk[b_arr], idx.d_eff
    )


def _all_pairs_locked(
    winners: Sequence[int],
    losers: Sequence[int],
    sub_set: set[int],
    lb: Mapping[int, float] | None,
    ub: Mapping[int, float] | None,
    box: _KeffCoupledBox | None,
) -> bool:
    for a in winners:
        for b in losers:
            if a == b or (a not in sub_set and b not in sub_set):
                continue
            ok = (
                _min_post_diff(box, a, b) > 1e-6
                if box is not None
                else (lb is not None and ub is not None and lb[a] > ub[b] + 1e-6)
            )
            if not ok:
                return False
    return True


def _tail_order_locked(
    cand_ord: Sequence[int],
    pool_n: int,
    target: int,
    sub_set: set[int],
    lb: Mapping[int, float] | None,
    ub: Mapping[int, float] | None,
    box: _KeffCoupledBox | None,
) -> bool:
    if target <= pool_n:
        return True
    for i in range(pool_n, target - 1):
        if not _all_pairs_locked((cand_ord[i],), (cand_ord[i + 1],), sub_set, lb, ub, box):
            return False
    return _all_pairs_locked(cand_ord[pool_n:target], cand_ord[target:], sub_set, lb, ub, box)


def _pool_order_locked(
    idx: RetrievalIndex,
    cand_ord: Sequence[int],
    n_dist: int,
    pool_n: int,
    target: int,
    by_doc: Mapping[int, list[int]],
    sub_set: set[int],
    lb: Mapping[int, float] | None,
    ub: Mapping[int, float] | None,
    box: _KeffCoupledBox | None,
) -> bool:
    first_pass = cand_ord[:n_dist]
    n_win_docs = n_dist if (pool_n > n_dist or target > n_dist) else pool_n
    for p in first_pass[:n_win_docs]:
        if not _all_pairs_locked((p,), by_doc[int(idx.path_idx[p])], sub_set, lb, ub, box):
            return False
    if pool_n <= n_dist:
        losers: list[int] = []
        for loser in first_pass[pool_n:]:
            losers.extend(by_doc[int(idx.path_idx[loser])])
        return _all_pairs_locked(cand_ord[1:pool_n], losers, sub_set, lb, ub, box)
    return _all_pairs_locked(cand_ord[n_dist:pool_n], cand_ord[pool_n:], sub_set, lb, ub, box)


def is_cand_order_locked(
    idx: RetrievalIndex,
    plan: SentenceRescorePlan,
    cand_ord: Sequence[int],
    n_dist: int,
    lb: Mapping[int, float] | None = None,
    ub: Mapping[int, float] | None = None,
    *,
    box: _KeffCoupledBox | None = None,
) -> bool:
    """Return True only when `#1` anchor, unordered `pool[:m_pool]` set, and any ordered tail cannot swap."""
    if len(cand_ord) <= 1:
        return True
    sub_set = set(plan.sub)
    if not _all_pairs_locked((cand_ord[0],), cand_ord[1:], sub_set, lb, ub, box):
        return False
    if plan.dpp_k <= 1:
        return True
    by_doc: dict[int, list[int]] = {}
    for p in plan.cand:
        by_doc.setdefault(int(idx.path_idx[p]), []).append(p)
    pool_n, target = min(len(cand_ord), max(1, plan.m_pool)), min(len(cand_ord), plan.dpp_k)
    if not _pool_order_locked(idx, cand_ord, n_dist, pool_n, target, by_doc, sub_set, lb, ub, box):
        return False
    return _tail_order_locked(cand_ord, pool_n, target, sub_set, lb, ub, box)


def _step_orth_gains(
    g_mat: NDArray[np.float64],
    c_vec: NDArray[np.float64],
    alpha2: float,
    diags: NDArray[np.float64],
    i_cor: NDArray[np.float64],
    lex_b: NDArray[np.bool_],
    lex_w: NDArray[np.float64],
    cov: NDArray[np.bool_] | None,
    d_eff: float,
    n_q: int,
    inv_t: float,
) -> NDArray[np.float64]:
    r_i, alpha = np.sqrt(np.clip(np.diag(g_mat), 0.0, 1.0)), math.sqrt(max(0.0, alpha2))
    rho_p = np.zeros(r_i.size, dtype=np.float64)
    if alpha > 1e-8 and np.any(valid := r_i > 1e-6):
        rho_p[valid] = np.clip(c_vec[valid] / (np.maximum(r_i[valid], 1e-12) * alpha), 0.0, 1.0)
    i_part = alpha2 * parametric_null_nats_vec(rho_p, max(2.0, d_eff - float(n_q)))
    if cov is not None and bool((uncov := ~cov).any()):
        i_part = i_part + (lex_b[:, uncov].astype(np.float64) @ lex_w[uncov])
    return np.maximum(np.clip(diags, 0.0, 1.0) * i_cor, i_part) * inv_t


def _pick_locked_rerank_candidate(
    avail: NDArray[np.bool_],
    orth: NDArray[np.float64],
    log_cur: NDArray[np.float64],
    pool: Sequence[int],
    box: _KeffCoupledBox,
    cids: NDArray[np.int64],
) -> int | None:
    cur_g = np.where(avail, log_cur + orth, -np.inf)
    cands = np.flatnonzero(cur_g == float(cur_g.max()))
    best = int(cands[0]) if cands.size == 1 else int(cands[np.argmin(cids[cands])])
    best_pos = int(pool[best])
    min_best = _min_single_post(box, best_pos)
    for o in np.flatnonzero(avail).tolist():
        if o == best:
            continue
        log_r = float(orth[o] - orth[best] + 1e-6)
        if _min_post_diff(box, best_pos, int(pool[o]), log_r=log_r) <= 0.0:
            return None
        if log_r > 0.0 and (log_r > 700.0 or min_best <= math.exp(log_r) * 1e-30):
            return None
    return best


def _advance_rerank_state(
    best: int,
    gram: NDArray[np.float64],
    chol: NDArray[np.float64],
    diags: NDArray[np.float64],
    n_cols: int,
    g_mat: NDArray[np.float64],
    c_vec: NDArray[np.float64],
    alpha2: float,
    n_q: int,
    lex_b: NDArray[np.bool_],
    cov: NDArray[np.bool_] | None,
) -> tuple[NDArray[np.float64], int, NDArray[np.float64], NDArray[np.float64], float, int]:
    if diags[best] > 1e-14:
        proj = chol[:, :n_cols] @ chol[best, :n_cols] if n_cols > 0 else 0.0
        col = (gram[:, best] - proj) / math.sqrt(float(diags[best]))
        chol[:, n_cols], diags, n_cols = col, np.maximum(0.0, diags - col * col), n_cols + 1
    if (r_best := math.sqrt(max(0.0, float(g_mat[best, best])))) > 1e-8:
        u, gamma = g_mat[:, best] / r_best, float(c_vec[best]) / r_best
        g_mat, c_vec = g_mat - np.outer(u, u), c_vec - gamma * u
        alpha2, n_q = max(0.0, alpha2 - gamma * gamma), n_q + 1
    if cov is not None:
        cov |= lex_b[best]
    return diags, n_cols, g_mat, c_vec, alpha2, n_q


def _certify_rerank_box(
    idx: RetrievalIndex, plan: SentenceRescorePlan, pool: Sequence[int], box: _KeffCoupledBox
) -> bool:
    if (k_sel := min(plan.dpp_k, len(pool))) <= 1:
        return True
    m, pool_arr = len(pool), np.asarray(pool, dtype=np.intp)
    v_f32 = stack_cached_or_1bit_vecs(idx, pool, plan_vec_map(plan))
    v_64, q64 = v_f32.astype(np.float64), np.asarray(plan.q_hat, dtype=np.float64).ravel()
    g_mat, c_vec, alpha2, n_q = v_64 @ v_64.T, v_64 @ q64, float(q64 @ q64), 0
    x_bar = unpack_1bit_signed(idx.codes, pool, idx.dim).astype(np.float64)
    gram, diags, chol, n_cols = x_bar @ x_bar.T, np.ones(m, dtype=np.float64), np.zeros((m, k_sel), dtype=np.float64), 0
    v_til = transform_vectors(v_f32, np.mean(v_f32, axis=0))
    cor_c = np.maximum(0.0, np.clip(v_til.astype(np.float64) @ v_til[0].astype(np.float64), -1.0, 1.0))
    i_cor = parametric_null_nats_vec(cor_c, compute_shannon_d_eff(v_til))
    i_cor[0] = 0.0
    lex_b, lex_w = build_lex_incidence(pool, plan.lex_features)
    cov = np.zeros(lex_w.size, dtype=bool) if lex_w.size > 0 else None
    inv_t, cids, avail = 1.0 / max(float(plan.t_path), 1e-12), idx.chunk_ids[pool_arr], np.ones(m, dtype=bool)
    log_cur = np.log(np.maximum(box.post_cur[pool_arr].astype(np.float64), 1e-30))
    for step in range(k_sel):
        if step == 0:
            best = 0
        else:
            orth = _step_orth_gains(g_mat, c_vec, alpha2, diags, i_cor, lex_b, lex_w, cov, float(idx.d_eff), n_q, inv_t)
            picked = _pick_locked_rerank_candidate(avail, orth, log_cur, pool, box, cids)
            if picked is None:
                return False
            best = picked
        avail[best] = False
        if step + 1 >= k_sel:
            break
        diags, n_cols, g_mat, c_vec, alpha2, n_q = _advance_rerank_state(
            best, gram, chol, diags, n_cols, g_mat, c_vec, alpha2, n_q, lex_b, cov
        )
    return True


def _certify_keff_skip_box(
    idx: RetrievalIndex,
    plan: SentenceRescorePlan,
    delta_lo: NDArray[np.float64],
    delta_hi: NDArray[np.float64],
    order_fn: Callable[
        [RetrievalIndex, NDArray[np.float32], NDArray[np.float32], Sequence[int]], tuple[list[int], int]
    ],
) -> bool:
    if not bool(np.any(delta_hi > delta_lo + 1e-12)):
        return True
    box = _build_keff_coupled_box(plan, delta_lo, delta_hi)
    cand_ord, n_dist = order_fn(idx, box.post_cur, plan.all_q_cos, plan.cand)
    return is_cand_order_locked(idx, plan, cand_ord, n_dist, box=box) and _certify_rerank_box(
        idx, plan, cand_ord[: min(plan.m_pool, len(cand_ord))], box
    )


def _find_lazy_batch(
    idx: RetrievalIndex,
    plan: SentenceRescorePlan,
    rem: list[int],
    d_lo: NDArray[np.float64],
    d_hi: NDArray[np.float64],
    order_fn: Callable[
        [RetrievalIndex, NDArray[np.float32], NDArray[np.float32], Sequence[int]], tuple[list[int], int]
    ],
) -> list[int]:
    for b in range(1, len(rem)):
        opt_hi = d_hi.copy()
        opt_hi[rem[:b]] = d_lo[rem[:b]]
        if _certify_keff_skip_box(idx, plan, d_lo, opt_hi, order_fn):
            return rem[:b]
    return rem if plan.dpp_k >= len(plan.cand) else rem[: max(1, min(len(rem) // 2, plan.dpp_k))]


def resolve_lazy_keff_embeddings(
    idx: RetrievalIndex,
    plan: SentenceRescorePlan,
    embed_fn: EmbedFn,
    order_fn: Callable[
        [RetrievalIndex, NDArray[np.float32], NDArray[np.float32], Sequence[int]], tuple[list[int], int]
    ],
) -> tuple[SentenceRescorePlan, NDArray[np.float32]]:
    """Incrementally embed priority Keff candidates until remaining unembedded box is rank-invariant."""
    d_lo, d_hi, rem = _prioritize_keff_candidates(idx, plan)
    raw_vecs: dict[int, NDArray[np.float32]] = {}
    while rem and not _certify_keff_skip_box(idx, plan, d_lo, d_hi, order_fn):
        batch_k = _find_lazy_batch(idx, plan, rem, d_lo, d_hi, order_fn)
        _embed_lazy_keff_batch(idx, plan, batch_k, embed_fn, d_lo, d_hi, raw_vecs)
        rem = [k for k in rem if k not in raw_vecs]
    if rem:
        new_off, new_fmt = collapse_offsets(plan.sent_offsets, plan.formatted_sentences, set(rem))
        plan = replace(plan, sent_offsets=new_off, formatted_sentences=new_fmt)
    mats = [raw_vecs[k] for k in range(len(plan.sub)) if k in raw_vecs]
    comb = np.vstack(mats).astype(np.float32, copy=False) if mats else np.zeros((0, idx.dim), dtype=np.float32)
    return plan, comb
