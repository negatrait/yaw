"""Single-snapshot 4-bit IVF retrieval with Beta-tail surprisal, tangent diffusion, and Boolean-lattice pursuit."""

from __future__ import annotations

import atexit
import math
import re
import sqlite3
from collections.abc import Collection, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from yaw.core import ChunkPointer, YawRuntimeError, require_strict_int
from yaw.retrieval.db import norm_entity_text, snapshot_tx
from yaw.retrieval.diffusion import (
    apply_tangent_steer_ops,
    compute_ray_cosines,
    compute_stage1_cosines,
    diffuse_citation,
    fetch_point_vectors,
    prepare_query_vector,
)
from yaw.retrieval.fts_query import eligible_mask, fts_quote, lru_match_postings, u61_vocab_key
from yaw.retrieval.geometry import (
    compute_shannon_d_eff,
    eval_pos_beta_nats_lut,
    parametric_null_nats_vec,
    resolve_beta_luts,
    sigmoid,
    transform_vectors,
)
from yaw.retrieval.hydration import FileCache, hydrate_passage, resolve_roots, warm_file_cache
from yaw.retrieval.lexical import (
    accumulate_lexical_nats,
    collect_anchor_postings,
    extract_lexical_features,
    extract_multilingual_anchors,
    extract_query_span_features,
    extract_title_references,
)
from yaw.retrieval.operators import build_diffusion_operators
from yaw.retrieval.pointers import fetch_chunk_pointers
from yaw.retrieval.ranking import (
    assemble_search_result,
    build_lex_incidence,
    distinct_pool,
    rerank_boolean_lattice_with_telemetry,
    select_distinct_or_top_frontier,
    select_frontier_positions,
)
from yaw.retrieval.types import (
    CACHE_LOCK,
    IVF_MIN_CHUNKS,
    TANGENT_COS_CLIP,
    WORD_TOK_RE,
    DiffusionOperators,
    RetrievalIndex,
    SearchResult,
    resolve_nonwiki_mask,
)

type _F32 = NDArray[np.float32]
type _F64 = NDArray[np.float64]
type _I32 = NDArray[np.int32]
type _Bool = NDArray[np.bool_]

_HAS_UPPER_OR_DIGIT_RE = re.compile(r"[A-Z0-9_]")
_IO_EXECUTOR: list[ThreadPoolExecutor] = []
_ADAPTIVE_TOP_K_FALLBACK = 20


@dataclass(frozen=True, slots=True)
class Stage1LexPrep:
    """Precomputed Stage-1 lexical and diffusion-operator artifacts for async query overlap."""

    index_token: tuple[int, int, int]
    n_eff: int
    all_elig: bool
    q_eff: str
    ops: DiffusionOperators
    absent_terms: tuple[str, ...]
    anchor_postings: tuple[tuple[str, _I32], ...]
    q_trefs: tuple[tuple[str, tuple[int, ...], float, int], ...]
    lex_feats: tuple[tuple[_I32, float], ...]
    lex_n: _F64


def _index_token(idx: RetrievalIndex) -> tuple[int, int, int]:
    return (id(idx), id(idx.chunk_ids), id(idx.mean_vec))


def _get_io_executor() -> ThreadPoolExecutor:
    with CACHE_LOCK:
        if not _IO_EXECUTOR:
            pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="yaw-io")
            _IO_EXECUTOR.append(pool)
            atexit.register(pool.shutdown, wait=False)
        return _IO_EXECUTOR[0]


def _score_seed_token(
    tok: str, q_toks: set[str], prop_nouns: frozenset[str], has_up_dig: Any
) -> tuple[str, int] | None:
    if len(tok) < 3:
        return None
    if tok.isascii() and tok.isalpha() and tok.islower():
        if tok in q_toks:
            return None
        return (tok, 3) if tok in prop_nouns else ((tok, 1) if len(tok) >= 4 else None)
    low = tok.lower()
    vkey = low if low.isascii() else u61_vocab_key(low)
    if vkey in q_toks:
        return None
    if low in prop_nouns:
        return vkey, 3
    if has_up_dig(tok) is not None:
        return vkey, 2
    return (vkey, 1) if len(tok) >= 4 else None


def _extract_hyper_candidates(
    idx: RetrievalIndex,
    seed_pos: Sequence[int],
    ptr_cache: dict[int, ChunkPointer],
    file_cache: FileCache,
    q_eff: str,
    k_edge: int,
    corpus_root: Path,
    wiki_root: Path | None,
    raw_root: Path | None,
) -> list[str]:
    q_toks = {u61_vocab_key(t.lower()) for t in WORD_TOK_RE.findall(q_eff)}
    prop_nouns = idx.citation_graph.prop_nouns if idx.citation_graph is not None else frozenset()
    cand_info: dict[str, tuple[int, set[int], int]] = {}
    seen_order = 0
    has_up_dig = _HAS_UPPER_OR_DIGIT_RE.search
    for p in seed_pos:
        if (ptr := ptr_cache.get(p)) is None:
            continue
        hp = hydrate_passage(
            ptr,
            corpus_root,
            strict=False,
            prepend_title=True,
            file_cache=file_cache,
            path_cache=idx.resolved_path_cache,
            wiki_root=wiki_root,
            raw_root=raw_root,
        )
        if hp.stale_on_disk or not hp.text:
            continue
        doc_id = int(idx.path_idx[p])
        for tok in WORD_TOK_RE.findall(hp.text):
            if (scored := _score_seed_token(tok, q_toks, prop_nouns, has_up_dig)) is None:
                continue
            vkey, prio = scored
            if (prev := cand_info.get(vkey)) is None:
                cand_info[vkey] = (prio, {doc_id}, seen_order)
                seen_order += 1
            elif prio > prev[0]:
                prev[1].add(doc_id)
                cand_info[vkey] = (prio, prev[1], prev[2])
            else:
                prev[1].add(doc_id)
    if not cand_info:
        return []
    return [
        vk
        for vk, _ in sorted(cand_info.items(), key=lambda kv: (-kv[1][0], -len(kv[1][1]), kv[1][2]))[
            : max(32, 4 * k_edge)
        ]
    ]


# _extract_hyper_candidates caps the pool at max(32, 4*k_edge) by (-prio, -seed_doc_count, seen_order),
# then this step intentionally picks the rarest k_edge terms (df_v ASC, 2 <= df <= d_b).
def _resolve_hyper_vocab_df(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    top_cands: list[str],
    d_b: int,
    k_edge: int,
) -> list[tuple[str, int]]:
    if idx.vocab_terms:
        with CACHE_LOCK:
            matched = [(df_v, vk) for vk in top_cands if 2 <= (df_v := idx.vocab_doc_cache.get(vk, 0)) <= d_b]
        matched.sort()
        return [(vk, df_v) for df_v, vk in matched[:k_edge]]
    ph = ",".join("?" for _ in top_cands)
    rows = conn.execute(
        f"SELECT term, doc FROM main.chunk_vocab WHERE term IN ({ph}) AND doc >= 2 AND doc <= ? "
        "ORDER BY doc ASC, term ASC LIMIT ?",
        (*top_cands, d_b, k_edge),
    ).fetchall()
    return [(str(t), max(2, int(df_v))) for t, df_v in rows]


def _accumulate_hyper_edges(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    vocab_rows: Sequence[tuple[str, int]],
    f0_arr: _I32,
    seed_pos: Sequence[int],
    q_cos_up: _F32,
    elig: _Bool,
    all_elig: bool,
    n_eff: int,
) -> _F32:
    f0_plus = np.asarray(sorted(set(f0_arr.tolist()) | set(seed_pos)), dtype=np.int32)
    a_hyper_sq = np.zeros(idx.size, dtype=np.float64)
    has_edge = False
    pidx = idx.path_idx
    for t_str, df_i in vocab_rows:
        pts, truncated = lru_match_postings(
            conn, idx, elig, fts_quote(t_str), idx.hyper_postings_cache, all_eligible=all_elig
        )
        if truncated or pts.size < 2 or (w_k := math.log((float(n_eff) + 1.0) / (float(df_i) + 0.5))) <= 0.0:
            continue
        ins = np.searchsorted(f0_plus, pts)
        hm = (ins < f0_plus.size) & (f0_plus[np.minimum(ins, f0_plus.size - 1)] == pts)
        if not bool(hm.any()) or (s_k := max(0.0, float(q_cos_up[pts[hm]].max()))) <= 0.0:
            continue
        seed_docs = {int(d) for d in pidx[pts[hm]].tolist()}
        amp_sq = w_k * (s_k * s_k)
        if len(seed_docs) == 1:
            sole_doc = next(iter(seed_docs))
            if (cross := pts[pidx[pts] != sole_doc]).size > 0:
                a_hyper_sq[cross] += amp_sq
                has_edge = True
        else:
            a_hyper_sq[pts] += amp_sq
            has_edge = True
    if not has_edge:
        return np.zeros(idx.size, dtype=np.float32)
    return np.sqrt(a_hyper_sq).astype(np.float32)


def _select_hyper_seed_pos(
    idx: RetrievalIndex,
    e_sup_0: _F64,
    elig_idx_arr: NDArray[np.intp],
    all_elig_nw: bool,
    n_eff: int,
) -> list[int]:
    if elig_idx_arr.size == 0:
        return []
    k_seed = min(int(elig_idx_arr.size), max(4, math.ceil(math.log(max(2, n_eff) + 1.0))))
    return select_distinct_or_top_frontier(idx, e_sup_0.astype(np.float32), elig_idx_arr, k_seed, all_elig=all_elig_nw)


def _dispatch_seed_prefetch(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    e_sup_0: _F64,
    elig_idx_arr: NDArray[np.intp],
    all_elig_nw: bool,
    n_eff: int,
    *,
    c_root: Path | None,
    w_root: Path | None,
    r_root: Path | None,
    strict: bool,
    local_file_cache: FileCache,
    local_ptr_cache: dict[int, ChunkPointer],
) -> tuple[list[int], Future[FileCache] | None]:
    if c_root is None or elig_idx_arr.size == 0:
        return [], None
    seed_pos = _select_hyper_seed_pos(idx, e_sup_0, elig_idx_arr, all_elig_nw, n_eff)
    if not seed_pos:
        return [], None
    if missing_ptr := [p for p in seed_pos if p not in local_ptr_cache]:
        local_ptr_cache.update(fetch_chunk_pointers(conn, idx, missing_ptr, strict=strict))
    uncached_rels = list(
        dict.fromkeys(
            ptr.rel_posix_path
            for p in seed_pos
            if (ptr := local_ptr_cache.get(p)) is not None and ptr.rel_posix_path not in local_file_cache
        )
    )
    if not uncached_rels:
        return seed_pos, None
    fut = _get_io_executor().submit(
        warm_file_cache,
        uncached_rels,
        c_root,
        {},
        path_cache=idx.resolved_path_cache,
        wiki_root=w_root,
        raw_root=r_root,
    )
    return seed_pos, fut


def _extract_dynamic_hyperedges(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    file_cache: FileCache,
    ptr_cache: dict[int, ChunkPointer],
    q_eff: str,
    q_cos_up: _F32,
    e_sup_0: _F64,
    f0_pos: Sequence[int],
    elig_nw: _Bool,
    elig_idx_arr: NDArray[np.intp],
    all_elig_nw: bool,
    n_eff: int,
    *,
    corpus_root: Path | None,
    wiki_root: Path | None,
    raw_root: Path | None,
    strict: bool,
    seed_pos: Sequence[int] | None = None,
) -> _F32:
    if corpus_root is None or elig_idx_arr.size == 0:
        return np.zeros(idx.size, dtype=np.float32)
    resolved_seeds = (
        _select_hyper_seed_pos(idx, e_sup_0, elig_idx_arr, all_elig_nw, n_eff) if seed_pos is None else list(seed_pos)
    )
    if not resolved_seeds:
        return np.zeros(idx.size, dtype=np.float32)
    if missing_ptr := [p for p in resolved_seeds if p not in ptr_cache]:
        ptr_cache.update(fetch_chunk_pointers(conn, idx, missing_ptr, strict=strict))
    ln_n = math.log(max(2, n_eff) + 1.0)
    k_edge = max(4, math.ceil(2.0 * ln_n))
    if not (
        top_cands := _extract_hyper_candidates(
            idx, resolved_seeds, ptr_cache, file_cache, q_eff, k_edge, corpus_root, wiki_root, raw_root
        )
    ):
        return np.zeros(idx.size, dtype=np.float32)
    d_b = max(4, math.ceil(math.sqrt(max(4, n_eff))))
    vocab_rows = _resolve_hyper_vocab_df(conn, idx, top_cands, d_b, k_edge)
    if not vocab_rows:
        return np.zeros(idx.size, dtype=np.float32)
    return _accumulate_hyper_edges(
        conn,
        idx,
        vocab_rows,
        np.asarray(f0_pos, dtype=np.int32),
        resolved_seeds,
        q_cos_up,
        elig_nw,
        all_elig_nw,
        n_eff,
    )


def _validate_search_inputs(
    idx: RetrievalIndex,
    conn: sqlite3.Connection | None,
    top_k: int | None,
    pool_k: int | None,
    path_glob: str | None,
    masked_rel_paths: Collection[str] | None,
    exclude_chunk_ids: Collection[int] | None,
) -> tuple[int | None, _Bool, list[int], int] | None:
    if top_k is not None:
        require_strict_int(top_k, "top_k", min_value=1)
    eff_pool_k = None if pool_k is None else require_strict_int(pool_k, "pool_k", min_value=1)
    if conn is None:
        raise YawRuntimeError("CONSISTENCY_ERROR", "search_index requires an active SQLite connection.")
    if idx.size == 0:
        return None
    elig = eligible_mask(idx, path_glob=path_glob, masked_rel_paths=masked_rel_paths)
    excl_pos: list[int] = []
    if exclude_chunk_ids is not None:
        for cid in exclude_chunk_ids:
            require_strict_int(cid, "exclude_chunk_id")
            if (p := idx.pos_of(cid)) is not None:
                elig[p] = False
                excl_pos.append(p)
    n_eff = int(np.count_nonzero(elig))
    return None if n_eff == 0 else (eff_pool_k, elig, excl_pos, n_eff)


def _extract_raw_facets(idx: RetrievalIndex, facet_q_vecs: Sequence[_F32] | _F32) -> list[_F32]:
    if isinstance(facet_q_vecs, np.ndarray):
        if facet_q_vecs.ndim == 1:
            return [facet_q_vecs] if facet_q_vecs.size > 0 else []
        if facet_q_vecs.ndim == 2:
            if int(facet_q_vecs.shape[1]) != idx.dim:
                raise YawRuntimeError(
                    "INVALID_INPUT", f"Facet embedding dim {facet_q_vecs.shape[1]} != index dim {idx.dim}"
                )
            return [facet_q_vecs[r] for r in range(facet_q_vecs.shape[0])]
        raise YawRuntimeError("INVALID_INPUT", f"Expected 1D or 2D facet_q_vecs, got ndim={facet_q_vecs.ndim}")
    if isinstance(facet_q_vecs, Sequence) and not isinstance(facet_q_vecs, (str, bytes)):
        return [np.asarray(fv, dtype=np.float32).ravel() for fv in facet_q_vecs]
    raise YawRuntimeError("INVALID_INPUT", "facet_q_vecs must be a sequence or array of embedding vectors.")


def _prepare_score_rays(
    idx: RetrievalIndex,
    q_hat: _F32,
    facet_q_vecs: Sequence[_F32] | _F32 | None,
    excl_mat: _F32 | None,
) -> _F32:
    if facet_q_vecs is None or not (raw_facets := _extract_raw_facets(idx, facet_q_vecs)):
        return q_hat
    facet_hats = [
        prepare_query_vector(idx, np.asarray(fv, dtype=np.float32).ravel(), exclude_vecs=excl_mat) for fv in raw_facets
    ]
    return np.ascontiguousarray(np.vstack([q_hat, *facet_hats]), dtype=np.float32)


def _score_exact_rays(u: _F32, score_rays: _F32) -> _F32:
    if score_rays.ndim == 1:
        return (u @ score_rays).astype(np.float32, copy=False)
    return (u @ score_rays.T).max(axis=1).astype(np.float32, copy=False)


def _resolve_tx_ops(
    conn: sqlite3.Connection, idx: RetrievalIndex, elig_eff: _Bool, all_elig_eff: bool
) -> DiffusionOperators:
    if idx.citation_graph is None or idx.diffusion_ops is None:
        raise YawRuntimeError("CONSISTENCY_ERROR", "Missing graph/diffusion index on non-empty RetrievalIndex.")
    if all_elig_eff:
        return idx.diffusion_ops
    return build_diffusion_operators(
        idx.citation_graph,
        idx.path_idx,
        chunk_ids=idx.chunk_ids,
        conn=conn,
        mean_vec=idx.mean_vec,
        eligible=elig_eff,
        base_ops=idx.diffusion_ops,
    )


def _resolve_scored_top1_cos(
    q_cos_up: _F32, probed_ids: NDArray[np.intp] | None, f0_pos: Sequence[int], elig_nw: _Bool
) -> float | None:
    best: float | None = None
    if probed_ids is not None and probed_ids.size > 0:
        cand = probed_ids[elig_nw[probed_ids]]
        if cand.size > 0:
            best = float(q_cos_up[cand].max())
    if f0_pos:
        f0_arr = np.asarray(f0_pos, dtype=np.intp)
        f0_nw = f0_arr[elig_nw[f0_arr]]
        if f0_nw.size > 0:
            f0_max = float(q_cos_up[f0_nw].max())
            best = f0_max if best is None else max(best, f0_max)
    return best


def _backfill_lex_cosines(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    score_rays: _F32,
    all_q_cos: _F32,
    probed_ids: NDArray[np.intp] | None,
    lex_n: _F64,
    elig: _Bool,
    n_eff: int,
    all_elig: bool,
    vec_cache: dict[int, _F32],
    strict: bool,
) -> None:
    if (
        idx.ivf_index is None
        or n_eff < IVF_MIN_CHUNKS
        or probed_ids is None
        or probed_ids.size >= n_eff
        or not bool(np.any(lex_n > 0.0))
    ):
        return
    lex_sel = lex_n.copy()
    if not all_elig:
        lex_sel[~elig] = 0.0
    if probed_ids.size > 0:
        lex_sel[probed_ids] = 0.0
    cand = np.flatnonzero(lex_sel > 0.0)
    if cand.size == 0:
        return
    cap_lex = max(32, 2 * math.ceil(math.sqrt(n_eff)))
    if cand.size > cap_lex:
        scores_c = lex_sel[cand]
        part = np.argpartition(-scores_c, cap_lex - 1)[:cap_lex]
        cut = float(scores_c[part].min())
        tied = cand[scores_c >= cut]
        ord_idx = np.lexsort((idx.chunk_ids[tied], -lex_sel[tied]))
        cand = tied[ord_idx[:cap_lex]]
    cand_list = cand.tolist()
    if missing := [p for p in cand_list if p not in vec_cache]:
        fetch_point_vectors(conn, idx, missing, vec_cache, strict=strict)
    if not (avail := [p for p in cand_list if p in vec_cache]):
        return
    u_lex = np.vstack([vec_cache[p] for p in avail]).astype(np.float32, copy=False)
    all_q_cos[np.asarray(avail, dtype=np.intp)] = np.clip(
        _score_exact_rays(u_lex, score_rays), -TANGENT_COS_CLIP, TANGENT_COS_CLIP
    )


def _extract_stage1_lexical(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    query_text: str,
    elig: _Bool,
    n_eff: int,
    all_elig: bool,
) -> tuple[
    str,
    tuple[str, ...],
    tuple[tuple[str, _I32], ...],
    tuple[tuple[str, tuple[int, ...], float, int], ...],
    tuple[tuple[_I32, float], ...],
    _F64,
]:
    d_b, d_q, q_eff = max(4, math.ceil(math.sqrt(n_eff))), max(8, n_eff // 2), norm_entity_text(query_text)
    absent_terms: list[str] = []
    q_anch = extract_multilingual_anchors(
        conn, idx, elig, q_eff, max_df_filter=d_q, all_eligible=all_elig, n_eff=n_eff, absent_out=absent_terms
    )
    q_trefs = tuple(extract_title_references(q_eff, idx, conn, elig, n_eff, d_q, d_bridge=d_b, all_eligible=all_elig))
    anchor_postings = collect_anchor_postings(q_anch, q_trefs)
    base_lex_feats = extract_lexical_features(n_eff, q_anch, q_trefs)
    lex_n = accumulate_lexical_nats(idx.size, base_lex_feats)
    # F1a adjacent 2-word FTS5 phrases + NEAR/8 conditional excess IDF sharpen Stage-I `lex_n`
    # while keeping `base_lex_feats` free of multi-word span double-counting for D1 and E1e.
    if span_feats := extract_query_span_features(conn, idx, elig, all_elig, n_eff, q_eff, d_b):
        lex_n = lex_n + accumulate_lexical_nats(idx.size, span_feats)
    return q_eff, tuple(absent_terms), anchor_postings, q_trefs, base_lex_feats, lex_n


def _append_tref_speculative_seeds(
    spec_pos: list[int],
    pidx: NDArray[np.uint32],
    q_trefs: Sequence[tuple[str, tuple[int, ...], float, int]],
    elig_nw: _Bool,
    all_elig_nw: bool,
    k_seed: int,
) -> list[int]:
    seen_spec = set(spec_pos)
    seen_docs = {int(pidx[p]) for p in spec_pos}
    tref_overflow: list[int] = []
    for _, pts, _, _ in q_trefs:
        for tp in pts:
            if (not all_elig_nw and not bool(elig_nw[tp])) or tp in seen_spec:
                continue
            seen_spec.add(tp)
            doc_i = int(pidx[tp])
            if doc_i not in seen_docs:
                seen_docs.add(doc_i)
                spec_pos.append(tp)
                if len(spec_pos) >= k_seed:
                    return spec_pos
            else:
                tref_overflow.append(tp)
    if (remaining := k_seed - len(spec_pos)) > 0:
        spec_pos.extend(tref_overflow[:remaining])
    return spec_pos


def _select_speculative_lex_seeds(
    idx: RetrievalIndex,
    lex_n: _F64,
    q_trefs: Sequence[tuple[str, tuple[int, ...], float, int]],
    n_eff: int,
    *,
    include_wiki: bool,
) -> list[int]:
    elig_nw = np.ones(idx.size, dtype=bool) if include_wiki else resolve_nonwiki_mask(idx)
    all_elig_nw = bool(np.all(elig_nw))
    elig_idx_arr = np.arange(idx.size, dtype=np.intp) if all_elig_nw else np.flatnonzero(elig_nw)
    n_eff_nw = int(elig_idx_arr.size)
    if n_eff_nw == 0:
        return []
    k_seed = min(n_eff_nw, max(4, math.ceil(math.log(max(2, n_eff) + 1.0))))
    nz_elig = elig_idx_arr[lex_n[elig_idx_arr] > 0.0]
    spec_pos = (
        select_distinct_or_top_frontier(
            idx, lex_n.astype(np.float32), nz_elig, min(k_seed, int(nz_elig.size)), all_elig=False
        )
        if nz_elig.size > 0
        else []
    )
    if len(spec_pos) >= k_seed or not q_trefs:
        return spec_pos[:k_seed]
    return _append_tref_speculative_seeds(spec_pos, idx.path_idx, q_trefs, elig_nw, all_elig_nw, k_seed)


def prepare_stage1_lex(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    query_text: str,
    *,
    include_wiki: bool = True,
    corpus_root: Path | str | None = None,
    wiki_root: Path | str | None = None,
    raw_root: Path | str | None = None,
    strict: bool = False,
    file_cache: FileCache | None = None,
    ptr_cache: dict[int, ChunkPointer] | None = None,
) -> Stage1LexPrep:
    """Precompute Stage-1 operators, lexical + F1a span features, and speculative seed hydration."""
    if idx.size <= 0:
        raise ValueError("prepare_stage1_lex requires a non-empty RetrievalIndex.")
    with snapshot_tx(conn, require_fts=True):
        elig = np.ones(idx.size, dtype=bool)
        n_eff = idx.size
        ops = _resolve_tx_ops(conn, idx, elig, True)
        q_eff, absent_terms, anchor_postings, q_trefs, lex_feats, lex_n = _extract_stage1_lexical(
            conn, idx, query_text, elig, n_eff, True
        )
        spec_pos = _select_speculative_lex_seeds(idx, lex_n, q_trefs, n_eff, include_wiki=include_wiki)
        if (
            corpus_root is not None
            and ptr_cache is not None
            and spec_pos
            and (missing_ptr := [p for p in spec_pos if p not in ptr_cache])
        ):
            ptr_cache.update(fetch_chunk_pointers(conn, idx, missing_ptr, strict=strict))
    if corpus_root is not None and file_cache is not None and ptr_cache is not None and bool(ptr_cache):
        c_root, w_root, r_root = resolve_roots(corpus_root, wiki_root, raw_root)
        warm_file_cache(
            (ptr.rel_posix_path for ptr in ptr_cache.values()),
            c_root,
            file_cache,
            path_cache=idx.resolved_path_cache,
            wiki_root=w_root,
            raw_root=r_root,
        )
    return Stage1LexPrep(
        index_token=_index_token(idx),
        n_eff=n_eff,
        all_elig=True,
        q_eff=q_eff,
        ops=ops,
        absent_terms=absent_terms,
        anchor_postings=anchor_postings,
        q_trefs=q_trefs,
        lex_feats=lex_feats,
        lex_n=lex_n,
    )


# H0a64 frontier sharpening: hydrate exact `<f2>` vectors for top `m_f <= 64` Hop-0 candidates,
# recompute exact Beta-tail surprisal, and boost inter-chunk frontier coherence `cor_nats` relative
# to the frontier leader before Stage-II diffusion.
def _sharpen_hop0_frontier(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    a0: _F32,
    score_rays: _F32,
    lex_n: _F64,
    elig: _Bool,
    n_eff: int,
    t_path: float,
    cache: dict[int, _F32],
    sem_n: _F64,
    q_cos_up: _F32 | None = None,
    *,
    strict: bool = True,
) -> tuple[_F32, list[int]]:
    all_elig = n_eff == idx.size
    elig_pos = np.arange(idx.size, dtype=np.intp) if all_elig else np.flatnonzero(elig)
    if (m_f := min(64, max(5, math.ceil(math.sqrt(n_eff))), int(elig_pos.size))) <= 1:
        return a0, []
    f_pos = select_frontier_positions(idx, a0, elig_pos, m_f, all_elig=all_elig)
    fetch_point_vectors(conn, idx, f_pos, cache, strict=strict)
    if not strict and not all(p in cache for p in f_pos):
        f_pos = [p for p in f_pos if p in cache]
        if len(f_pos) <= 1:
            return a0, f_pos
    v_mat = np.vstack([cache[p] for p in f_pos]).astype(np.float32, copy=False)
    q_c = np.clip(_score_exact_rays(v_mat, score_rays).astype(np.float64), -TANGENT_COS_CLIP, TANGENT_COS_CLIP)
    sem_f16 = parametric_null_nats_vec(np.maximum(0.0, q_c), idx.d_eff)
    v_til = transform_vectors(v_mat, np.mean(v_mat, axis=0))
    cor_c = np.maximum(
        0.0, np.clip(v_til.astype(np.float64) @ v_til[0].astype(np.float64), -TANGENT_COS_CLIP, TANGENT_COS_CLIP)
    )
    cor_nats = parametric_null_nats_vec(cor_c, compute_shannon_d_eff(v_til))
    cor_nats[0] = 0.0
    pos_arr = np.asarray(f_pos, dtype=np.intp)
    sem_n[pos_arr] = sem_f16
    if q_cos_up is not None:
        q_cos_up[pos_arr] = q_c.astype(np.float32, copy=False)
    if (mass_f := float(a0[pos_arr].sum())) <= 1e-12:
        return a0, f_pos
    ev_f = (sem_f16 + lex_n[pos_arr] + cor_nats) / t_path
    ex_f = np.exp(ev_f - float(ev_f.max()))
    a0_sharp = a0.copy()
    a0_sharp[pos_arr] = (ex_f / max(float(ex_f.sum()), 1e-12)).astype(np.float32) * mass_f
    return a0_sharp, f_pos


# L4c Noisy-OR title-packet combination: when >= 2 verified query title references match,
# diffuse each entity's local semantic packet independently and fuse via `1 - prod_g (1 - w_g * p_g)`.
def _apply_title_ref_noisy_or(
    ops: DiffusionOperators,
    post: _F32,
    q_trefs: Sequence[tuple[str, tuple[int, ...], float, int]],
    sem_n: _F64,
    l_vec: _F32,
    el_f: _F32 | None,
    elig: _Bool,
    n_eff: int,
    t_path: float,
) -> _F32:
    if len(q_trefs) < 2:
        return post
    all_elig = el_f is None
    nrel = 1.0 - np.clip(post.astype(np.float64), 0.0, 1.0)
    log_n1 = math.log(n_eff + 1.0)
    for _, pt, _, _ in q_trefs:
        ept = list(pt) if all_elig else [p for p in pt if elig[p]]
        if not ept:
            continue
        wg = sigmoid(max(float(sem_n[p]) for p in ept) - log_n1)
        sc_g = np.array([sem_n[p] / t_path for p in ept], dtype=np.float64)
        ex_g = np.exp(sc_g - float(sc_g.max()))
        ag = np.zeros(post.size, dtype=np.float32)
        ag[ept] = (ex_g / max(float(ex_g.sum()), 1e-12)).astype(np.float32)
        nrel *= 1.0 - wg * np.clip(diffuse_citation(ops, ag, l_vec, el_f, n_eff).astype(np.float64), 0.0, 1.0)
    return (1.0 - nrel).astype(np.float32)


def _compute_step1_residual(q_hat: _F32, basis_unit: _F32) -> tuple[_F32 | None, float]:
    q64 = np.asarray(q_hat, dtype=np.float64).ravel()
    b64 = np.asarray(basis_unit, dtype=np.float64).ravel()
    if (bn := float(np.linalg.norm(b64))) <= 1e-12:
        return None, 0.0
    b64 = b64 / bn
    q_res = q64 - float(np.dot(b64, q64)) * b64
    alpha1_sq = float(np.dot(q_res, q_res))
    if (rn := math.sqrt(max(0.0, alpha1_sq))) <= 1e-8:
        return None, 0.0
    return (q_res / rn).astype(np.float32), min(1.0, alpha1_sq)


def _top_k_step1_mask(
    idx: RetrievalIndex, post: _F32, values: _F64, avail_pos: NDArray[np.intp], k_take: int
) -> list[int]:
    vals = values[avail_pos]
    if k_take >= int(avail_pos.size):
        return list(map(int, avail_pos))
    cut = float(vals[np.argpartition(-vals, k_take - 1)[:k_take]].min())
    above = avail_pos[vals > cut]
    tied = avail_pos[vals == cut]
    tie_ord = np.lexsort((idx.chunk_ids[tied], -post[tied]))
    return list(map(int, np.concatenate((above, tied[tie_ord[: k_take - int(above.size)]]))))


def _select_step1_candidate_indices(
    idx: RetrievalIndex, post: _F32, r_cos: _F32, uncov_lex: _F64, avail: _Bool, n_avail: int
) -> NDArray[np.intp]:
    avail_pos = np.flatnonzero(avail)
    k_take = min(64, n_avail)
    cand_set: set[int] = set(_top_k_step1_mask(idx, post, r_cos.astype(np.float64), avail_pos, k_take))
    if float(uncov_lex[avail_pos].max()) > 0.0:
        cand_set.update(p for p in _top_k_step1_mask(idx, post, uncov_lex, avail_pos, k_take) if uncov_lex[p] > 0.0)
    return np.asarray(sorted(cand_set), dtype=np.intp)


def _inject_distinct_step1_cands(
    idx: RetrievalIndex,
    order: list[int],
    m_pool: int,
    cand_arr: NDArray[np.intp],
    sc: _F64,
    info_nats: _F64,
    score_floor: float,
    info_floor: float,
) -> tuple[list[int], int]:
    pool_prefix = order[:m_pool]
    seen_pos = set(pool_prefix)
    seen_docs = {int(idx.path_idx[p]) for p in pool_prefix}
    max_inject = max(1, m_pool)
    injected: list[int] = []
    for idx_i in np.lexsort((idx.chunk_ids[cand_arr], -sc)).tolist():
        if float(sc[idx_i]) < score_floor:
            break
        if float(info_nats[idx_i]) <= info_floor:
            continue
        p = int(cand_arr[idx_i])
        d_id = int(idx.path_idx[p])
        if p in seen_pos or d_id in seen_docs:
            continue
        seen_pos.add(p)
        seen_docs.add(d_id)
        injected.append(p)
        if len(injected) >= max_inject:
            break
    if not injected:
        return order, m_pool
    inj_set = set(injected)
    aug_pool = pool_prefix + injected
    return aug_pool + [p for p in order[m_pool:] if p not in inj_set], len(aug_pool)


def _uncovered_lex_vector(
    idx_size: int, p0: int, lex_features: Sequence[tuple[_I32, float]], eligible: _Bool, n_eff: int
) -> _F64:
    uncov = np.zeros(idx_size, dtype=np.float64)
    for pts, w in lex_features:
        if pts.size > 0 and not bool(np.any(pts == p0)):
            uncov[pts] += float(w)
    if n_eff < idx_size:
        uncov[~eligible] = 0.0
    return uncov


# D1 orthogonal residual ray (`q_perp` orthogonal to rank-0 vector `v0`): modulated by Stage-II
# total-variation diffusion shift `tv_scale`, rescues secondary multi-hop/multi-aspect docs whose
# signal lies orthogonal to the primary match before Stage-III Boolean-lattice pursuit.
def _augment_pool_with_step1_residual(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    a0: _F32,
    post: _F32,
    q_hat: _F32,
    eligible: _Bool,
    n_eff: int,
    order: list[int],
    m_pool: int,
    t_path: float,
    cache: dict[int, _F32],
    lex_features: Sequence[tuple[_I32, float]],
    *,
    strict: bool = True,
) -> tuple[list[int], int]:
    if m_pool <= 0 or not order or n_eff <= m_pool:
        return order, m_pool
    a0_s, p_s = max(float(a0.sum()), 1e-12), max(float(post.sum()), 1e-12)
    tv_scale = min(1.0, float(np.abs(post.astype(np.float64) / p_s - a0.astype(np.float64) / a0_s).sum()))
    if tv_scale <= 1e-12:
        return order, m_pool
    p0 = int(order[0])
    if p0 not in cache:
        fetch_point_vectors(conn, idx, [p0], cache, strict=strict)
    if (v0 := cache.get(p0)) is None:
        return order, m_pool
    q_perp, alpha1_sq = _compute_step1_residual(q_hat, v0)
    alpha1_mod_sq = tv_scale * alpha1_sq
    if q_perp is None or alpha1_mod_sq <= 1e-12:
        return order, m_pool
    avail = eligible.copy()
    avail[order[:m_pool]] = False
    if (n_avail := int(np.count_nonzero(avail))) == 0:
        return order, m_pool
    r_cos = compute_ray_cosines(conn, idx, q_perp[None, :], cache, elig=eligible, n_eff=n_eff, strict=strict)[0]
    uncov_lex = _uncovered_lex_vector(idx.size, p0, lex_features, eligible, n_eff)
    cand_arr = _select_step1_candidate_indices(idx, post, r_cos, uncov_lex, avail, n_avail)
    if cand_arr.size > 0:
        zero_cands = cand_arr[r_cos[cand_arr] == 0.0].tolist()
        if zero_cands:
            fetch_point_vectors(conn, idx, zero_cands, cache, strict=strict)
            avail_zero = [p for p in zero_cands if p in cache] if not strict else zero_cands
            if avail_zero:
                v_z = np.vstack([cache[p] for p in avail_zero]).astype(np.float32, copy=False)
                r_cos[np.asarray(avail_zero, dtype=np.intp)] = np.clip(
                    (v_z @ q_perp).astype(np.float32, copy=False), -1.0, 1.0
                )
    r_clip = np.clip(r_cos[cand_arr].astype(np.float64), 0.0, TANGENT_COS_CLIP)
    info_nats = uncov_lex[cand_arr] + alpha1_mod_sq * parametric_null_nats_vec(r_clip, max(2.0, idx.d_eff - 1.0))
    sc = np.log(np.maximum(post[cand_arr].astype(np.float64), 1e-30)) + info_nats / max(float(t_path), 1e-12)
    score_floor = math.log(max(float(post[order[m_pool - 1]]), 1e-30))
    return _inject_distinct_step1_cands(
        idx, order, m_pool, cand_arr, sc, info_nats, score_floor, math.log(float(n_eff))
    )


# H_hyper non-evicting pool expansion: append top unseen distinct-doc dynamic-hyperedge hits to
# `order[:m_pool]` without displacing any Stage-II/D1 candidate before Stage-III `a_hyper * inv_t`.
def _apply_hyper_pool_boost(
    idx: RetrievalIndex,
    post: _F32,
    order: list[int],
    m_pool: int,
    a_hyper: _F32,
    elig_nw: _Bool,
    n_eff: int,
    t_path: float,
) -> tuple[list[int], int]:
    if float(a_hyper.max()) <= 1e-9 or m_pool <= 0 or not order:
        return order, m_pool
    pool_prefix = order[:m_pool]
    seen_pos = set(pool_prefix)
    seen_docs = {int(idx.path_idx[p]) for p in pool_prefix}
    k_hyp = max(4, math.ceil(math.log(float(n_eff) + 1.0)))
    cand_pos = np.flatnonzero(elig_nw & (a_hyper > 1e-9))
    if cand_pos.size == 0:
        return order, m_pool
    inv_t = 1.0 / max(float(t_path), 1e-12)
    sc = np.log(np.maximum(post[cand_pos].astype(np.float64), 1e-30)) + a_hyper[cand_pos].astype(np.float64) * inv_t
    injected: list[int] = []
    for idx_i in np.lexsort((idx.chunk_ids[cand_pos], -sc)).tolist():
        p = int(cand_pos[idx_i])
        d_id = int(idx.path_idx[p])
        if p in seen_pos or d_id in seen_docs:
            continue
        seen_pos.add(p)
        seen_docs.add(d_id)
        injected.append(p)
        if len(injected) >= k_hyp:
            break
    if not injected:
        return order, m_pool
    inj_set = set(injected)
    aug_pool = pool_prefix + injected
    return aug_pool + [p for p in order[m_pool:] if p not in inj_set], len(aug_pool)


def _compute_log_bf(
    ev: _F64,
    elig: _Bool,
    elig_nw: _Bool,
    n_eff: int,
    ev_max: float,
    ex_sum: float,
) -> float:
    if elig_nw is elig:
        return float(ev_max + math.log(ex_sum) - math.log(float(n_eff)))
    all_elig_nw = bool(np.all(elig_nw))
    n_eff_nw = ev.size if all_elig_nw else int(np.count_nonzero(elig_nw))
    if n_eff_nw == 0:
        return -math.inf
    if all_elig_nw:
        return float(ev_max + math.log(ex_sum) - math.log(float(n_eff_nw)))
    ev_nw = ev[elig_nw]
    ev_max_nw = float(ev_nw.max())
    ex_sum_nw = max(float(np.exp(ev_nw - ev_max_nw).sum()), 1e-12)
    return float(ev_max_nw + math.log(ex_sum_nw) - math.log(float(n_eff_nw)))


def _run_stage1_evidence(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    q_raw: _F32,
    query_text: str,
    elig: _Bool,
    excl_pos: Sequence[int],
    n_eff: int,
    elig_nw: _Bool,
    all_elig: bool,
    vec_cache: dict[int, _F32],
    strict: bool,
    *,
    lex_prep: Stage1LexPrep | None = None,
    facet_q_vecs: Sequence[_F32] | _F32 | None = None,
) -> tuple[Any, ...]:
    if (
        lex_prep is not None
        and lex_prep.index_token == _index_token(idx)
        and lex_prep.all_elig
        and all_elig
        and lex_prep.n_eff == n_eff
        and lex_prep.q_eff == norm_entity_text(query_text)
    ):
        ops = lex_prep.ops
        q_eff = lex_prep.q_eff
        absent_terms = lex_prep.absent_terms
        anchor_postings = lex_prep.anchor_postings
        q_trefs = lex_prep.q_trefs
        base_lex_feats = lex_prep.lex_feats
        lex_n = lex_prep.lex_n
    else:
        ops = _resolve_tx_ops(conn, idx, elig, all_elig)
        q_eff, absent_terms, anchor_postings, q_trefs, base_lex_feats, lex_n = _extract_stage1_lexical(
            conn, idx, query_text, elig, n_eff, all_elig
        )

    excl_mat = None
    if excl_pos:
        fetch_point_vectors(conn, idx, excl_pos, vec_cache, strict=strict)
        if kept_excl := [p for p in excl_pos if p in vec_cache]:
            excl_mat = np.vstack([vec_cache[p] for p in kept_excl])
    q_hat = prepare_query_vector(idx, q_raw, exclude_vecs=excl_mat)
    score_rays = _prepare_score_rays(idx, q_hat, facet_q_vecs, excl_mat)
    all_q_cos, probed_ids = compute_stage1_cosines(
        conn, idx, score_rays, vec_cache, elig=elig, n_eff=n_eff, strict=strict
    )
    _backfill_lex_cosines(conn, idx, score_rays, all_q_cos, probed_ids, lex_n, elig, n_eff, all_elig, vec_cache, strict)

    sem_lut, edge_lut = resolve_beta_luts(idx)
    pos_cos = np.clip(all_q_cos.astype(np.float64), 0.0, TANGENT_COS_CLIP)
    if not all_elig:
        pos_cos[~elig] = 0.0
        lex_n = lex_n.copy()
        lex_n[~elig] = 0.0
    # Beta-tail null surprisal `-ln I_{1-c^2}((d_eff-1)/2, 1/2)` converts clipped cosines into nats.
    sem_n = eval_pos_beta_nats_lut(pos_cos, idx.d_eff, *sem_lut)
    e_sup_0 = sem_n + lex_n
    t_path = math.sqrt(max(1.0, idx.d_eff) / max(1.0, math.log(float(n_eff) + 1.0)))
    ev = e_sup_0 / t_path
    ev_max = float(ev.max()) if all_elig else float(ev[elig].max())
    ex = np.exp(ev - ev_max) if all_elig else np.where(elig, np.exp(ev - ev_max), 0.0)
    ex_sum = max(float(ex.sum()), 1e-12)
    log_bf = _compute_log_bf(ev, elig, elig_nw, n_eff, ev_max, ex_sum)

    q_cos_up = all_q_cos.copy()
    a0, f0_pos = _sharpen_hop0_frontier(
        conn,
        idx,
        (ex / ex_sum).astype(np.float32),
        score_rays,
        lex_n,
        elig,
        n_eff,
        t_path,
        vec_cache,
        sem_n,
        q_cos_up,
        strict=strict,
    )
    top1_cos = _resolve_scored_top1_cos(q_cos_up, probed_ids, f0_pos, elig_nw)
    return (
        ops,
        edge_lut,
        q_hat,
        q_eff,
        absent_terms,
        anchor_postings,
        q_trefs,
        base_lex_feats,
        sem_n,
        e_sup_0,
        a0,
        f0_pos,
        all_q_cos,
        q_cos_up,
        t_path,
        log_bf,
        top1_cos,
    )


def _score_and_transport_search(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    q_raw: _F32,
    query_text: str,
    elig: _Bool,
    excl_pos: Sequence[int],
    n_eff: int,
    *,
    rerank_k: int,
    include_wiki: bool,
    c_root: Path | None,
    w_root: Path | None,
    r_root: Path | None,
    strict: bool,
    vec_cache: dict[int, _F32],
    local_file_cache: FileCache,
    local_ptr_cache: dict[int, ChunkPointer],
    lex_prep: Stage1LexPrep | None = None,
    facet_q_vecs: Sequence[_F32] | _F32 | None = None,
) -> tuple[Any, ...]:
    all_elig = n_eff == idx.size
    nonwiki_mask = resolve_nonwiki_mask(idx)
    elig_nw = elig if include_wiki else (elig & nonwiki_mask)
    all_elig_nw = bool(np.all(elig_nw))
    elig_idx_arr = np.arange(idx.size, dtype=np.intp) if all_elig_nw else np.flatnonzero(elig_nw)
    n_eff_nw = int(elig_idx_arr.size)

    with snapshot_tx(conn, require_fts=True):
        (
            ops,
            edge_lut,
            q_hat,
            q_eff,
            absent_terms,
            anchor_postings,
            q_trefs,
            base_lex_feats,
            sem_n,
            e_sup_0,
            a0,
            f0_pos,
            all_q_cos,
            q_cos_up,
            t_path,
            log_bf,
            top1_cos,
        ) = _run_stage1_evidence(
            conn,
            idx,
            q_raw,
            query_text,
            elig,
            excl_pos,
            n_eff,
            elig_nw,
            all_elig,
            vec_cache,
            strict,
            lex_prep=lex_prep,
            facet_q_vecs=facet_q_vecs,
        )
        seed_pos, prefetch_fut = _dispatch_seed_prefetch(
            conn,
            idx,
            e_sup_0,
            elig_idx_arr,
            all_elig_nw,
            n_eff,
            c_root=c_root,
            w_root=w_root,
            r_root=r_root,
            strict=strict,
            local_file_cache=local_file_cache,
            local_ptr_cache=local_ptr_cache,
        )
        try:
            # Wiki bridge cards stay active inside `elig` during Stage-II diffusion so their
            # citations still relay posterior mass to primary documents when `include_wiki=False`.
            q_cos_in = all_q_cos if all_elig else np.where(elig, all_q_cos, np.float32(0.0))
            steered = apply_tangent_steer_ops(ops, q_cos_in, idx.d_eff, idx.size, t_path, edge_lut=edge_lut)
            el_f = None if all_elig else elig.astype(np.float32)
            sem_scaled = sem_n / t_path
            sem_scaled -= float(sem_scaled.max()) if all_elig else float(sem_scaled[elig].max())
            np.exp(sem_scaled, out=sem_scaled)
            if not all_elig:
                sem_scaled[~elig] = 0.0
            l_vec = sem_scaled.astype(np.float32)
            diffused = diffuse_citation(steered, a0, l_vec, el_f, n_eff)
            post = _apply_title_ref_noisy_or(steered, diffused, q_trefs, sem_n, l_vec, el_f, elig, n_eff, t_path)

            order, m_pool = distinct_pool(idx, post, all_q_cos, elig_nw, rerank_k, n_eff_nw)
            order, m_pool = _augment_pool_with_step1_residual(
                conn,
                idx,
                a0,
                post,
                q_hat,
                elig_nw,
                n_eff_nw,
                order,
                m_pool,
                t_path,
                vec_cache,
                base_lex_feats,
                strict=strict,
            )
        except BaseException:
            if prefetch_fut is not None:
                prefetch_fut.cancel()
                wait((prefetch_fut,))
            raise
        if prefetch_fut is not None:
            local_file_cache.update(prefetch_fut.result())

        a_hyper = _extract_dynamic_hyperedges(
            conn,
            idx,
            local_file_cache,
            local_ptr_cache,
            q_eff,
            q_cos_up,
            e_sup_0,
            f0_pos,
            elig_nw,
            elig_idx_arr,
            all_elig_nw,
            n_eff,
            corpus_root=c_root,
            wiki_root=w_root,
            raw_root=r_root,
            strict=strict,
            seed_pos=seed_pos,
        )
        if not all_elig_nw:
            a_hyper[~elig_nw] = 0.0
        order, m_pool = _apply_hyper_pool_boost(idx, post, order, m_pool, a_hyper, elig_nw, n_eff, t_path)

    return (
        q_hat,
        all_q_cos,
        base_lex_feats,
        post,
        order,
        m_pool,
        a_hyper,
        t_path,
        log_bf,
        top1_cos,
        anchor_postings,
        absent_terms,
    )


def search_index(
    idx: RetrievalIndex,
    query_embedding: _F32 | Sequence[float],
    *,
    query_text: str = "",
    conn: sqlite3.Connection | None = None,
    top_k: int | None = None,
    pool_k: int | None = None,
    path_glob: str | None = None,
    masked_rel_paths: Collection[str] | None = None,
    exclude_chunk_ids: Collection[int] | None = None,
    corpus_root: Path | str | None = None,
    wiki_root: Path | str | None = None,
    raw_root: Path | str | None = None,
    strict: bool = True,
    include_wiki: bool = True,
    file_cache: FileCache | None = None,
    ptr_cache: dict[int, ChunkPointer] | None = None,
    lex_prep: Stage1LexPrep | None = None,
    facet_q_vecs: Sequence[_F32] | _F32 | None = None,
) -> SearchResult:
    """Execute single-snapshot 4-bit IVF, Beta-tangent diffusion, and E1e Boolean-lattice retrieval."""
    validated = _validate_search_inputs(idx, conn, top_k, pool_k, path_glob, masked_rel_paths, exclude_chunk_ids)
    q_raw = np.asarray(query_embedding, dtype=np.float32).ravel()
    if validated is None:
        if idx.size > 0:
            q_hat = prepare_query_vector(idx, q_raw)
            _prepare_score_rays(idx, q_hat, facet_q_vecs, None)
        return SearchResult((), -math.inf, 0.0, 0.0, idx.d_eff, 0)
    eff_pool_k, elig, excl_pos, n_eff = validated
    if not include_wiki and not bool(np.any(elig & resolve_nonwiki_mask(idx))):
        q_hat = prepare_query_vector(idx, q_raw)
        _prepare_score_rays(idx, q_hat, facet_q_vecs, None)
        return SearchResult((), -math.inf, 0.0, 0.0, idx.d_eff, 0)
    assert conn is not None

    eff_top_k = _ADAPTIVE_TOP_K_FALLBACK if top_k is None else int(top_k)
    rerank_k = eff_pool_k if eff_pool_k is not None else eff_top_k
    c_root, w_root, r_root = (
        resolve_roots(corpus_root, wiki_root, raw_root) if corpus_root is not None else (None, None, None)
    )
    vec_cache: dict[int, _F32] = {}
    (
        q_hat,
        all_q_cos,
        base_lex_feats,
        post,
        order,
        m_pool,
        a_hyper,
        t_path,
        log_bf,
        top1_cos,
        anchor_postings,
        absent_terms,
    ) = _score_and_transport_search(
        conn,
        idx,
        q_raw,
        query_text,
        elig,
        excl_pos,
        n_eff,
        rerank_k=rerank_k,
        include_wiki=include_wiki,
        c_root=c_root,
        w_root=w_root,
        r_root=r_root,
        strict=strict,
        vec_cache=vec_cache,
        local_file_cache={} if file_cache is None else file_cache,
        local_ptr_cache={} if ptr_cache is None else ptr_cache,
        lex_prep=lex_prep,
        facet_q_vecs=facet_q_vecs,
    )

    pool_n = max(1, m_pool) if len(order) > 1 else 1
    pool = list(order[:pool_n])
    lex_mask, lex_weights = build_lex_incidence(pool, base_lex_feats)
    is_adapt = top_k is None
    with snapshot_tx(conn, require_fts=False):
        reranked, _, _ = rerank_boolean_lattice_with_telemetry(
            conn,
            idx,
            post,
            pool,
            vec_cache,
            q_hat=q_hat,
            top_k=rerank_k,
            t_path=t_path,
            lex_mask=lex_mask,
            lex_weights=lex_weights,
            a_hyper=a_hyper,
            adaptive_cutoff=is_adapt,
            strict=strict,
        )

    if is_adapt:
        selected_pos = reranked
    else:
        target = min(rerank_k, len(order))
        selected_pos = (
            reranked + list(order[pool_n : pool_n + (target - len(reranked))]) if len(reranked) < target else reranked
        )

    return assemble_search_result(
        idx,
        elig,
        n_eff,
        post,
        order,
        selected_pos,
        all_q_cos,
        log_bf,
        top1_cos,
        anchor_postings,
        absent_terms,
        top_k=top_k,
        pool_k=eff_pool_k,
        include_wiki=include_wiki,
    )
