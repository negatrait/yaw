"""HRSS-BF single-snapshot retrieval search with 4-bit IVF, multi-ray pursuit, and H_hyper."""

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
    apply_hilbert_steer_ops,
    compute_ray_cosines,
    compute_stage1_cosines,
    fetch_point_vectors,
    prepare_query_vector,
    transport_superspace_matrix,
)
from yaw.retrieval.forest import fit_explanatory_forest
from yaw.retrieval.fts_query import eligible_mask, fts_quote, lru_match_postings, u61_vocab_key
from yaw.retrieval.geometry import (
    compute_shannon_d_eff,
    hilbert_proj_nats,
    transform_vectors,
)
from yaw.retrieval.hydration import FileCache, hydrate_passage, resolve_roots, warm_file_cache
from yaw.retrieval.lexical import (
    accumulate_lexical_nats,
    collect_anchor_postings,
    extract_lexical_features,
    extract_multilingual_anchors,
    extract_title_references,
    sorted_pos_intersection,
)
from yaw.retrieval.operators import build_diffusion_operators
from yaw.retrieval.pointers import fetch_chunk_pointers
from yaw.retrieval.ranking import (
    assemble_search_result,
    select_distinct_or_top_frontier,
    select_frontier_positions,
)
from yaw.retrieval.types import (
    CACHE_LOCK,
    INV_E,
    IVF_MIN_CHUNKS,
    TANGENT_COS_CLIP,
    WORD_TOK_RE,
    CitationGraph,
    DiffusionOperators,
    HyperEdge,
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


def _select_seed_and_1hop_positions(
    idx: RetrievalIndex,
    e_sup_0: _F64,
    elig: _Bool,
    n_eff: int,
    all_elig: bool,
) -> list[int]:
    elig_pos = np.arange(idx.size, dtype=np.intp) if all_elig else np.flatnonzero(elig)
    if elig_pos.size == 0:
        return []
    m_0 = min(int(elig_pos.size), max(4, math.ceil(4.0 * math.log(n_eff + 1.0))))
    f0_seeds = select_frontier_positions(idx, e_sup_0.astype(np.float32), elig_pos, m_0, all_elig=all_elig)
    cg = idx.citation_graph
    if cg is None or not f0_seeds:
        return f0_seeds
    k_nb = max(4, math.ceil(math.log(n_eff + 1.0)))
    nb_set = set(f0_seeds)
    fi, fx, dc_ptr, dc_idx = cg.fi, cg.fx, cg.dc_indptr, cg.dc_indices
    for u_pos in f0_seeds[:k_nb]:
        added = 0
        for doc_d in fx[int(fi[u_pos]) : int(fi[u_pos + 1])].tolist():
            d_int = int(doc_d)
            for nb_pos in dc_idx[int(dc_ptr[d_int]) : int(dc_ptr[d_int + 1])].tolist():
                nb_int = int(nb_pos)
                if (all_elig or bool(elig[nb_int])) and nb_int not in nb_set:
                    nb_set.add(nb_int)
                    added += 1
                    if added >= k_nb:
                        break
            if added >= k_nb:
                break
    return sorted(nb_set)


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
# then this step intentionally picks the rarest k_edge terms (df_v ASC, 2 <= df <= d_b): sorting by
# prio/seed_count/idf or using 2-word FTS5 bigrams displaced rare bridges and hurt recall (Sprint P4a).
def _resolve_hyper_vocab_df(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    top_cands: list[str],
    d_b: int,
    k_edge: int,
) -> list[tuple[str, int]]:
    if idx.vocab_terms:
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
) -> tuple[_F32, tuple[HyperEdge, ...]]:
    f0_plus = np.asarray(sorted(set(f0_arr.tolist()) | set(seed_pos)), dtype=np.int32)
    a_hyper_sq = np.zeros(idx.size, dtype=np.float64)
    edges_out: list[HyperEdge] = []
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
        edges_out.append((t_str, pts, w_k, s_k))
        seed_docs = {int(d) for d in pidx[pts[hm]].tolist()}
        amp_sq = w_k * (s_k * s_k)
        if len(seed_docs) == 1:
            sole_doc = next(iter(seed_docs))
            if (cross := pts[pidx[pts] != sole_doc]).size > 0:
                a_hyper_sq[cross] += amp_sq
        else:
            a_hyper_sq[pts] += amp_sq
    if not edges_out:
        return np.zeros(idx.size, dtype=np.float32), ()
    return np.sqrt(a_hyper_sq).astype(np.float32), tuple(edges_out)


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
) -> tuple[_F32, tuple[HyperEdge, ...]]:
    if corpus_root is None or elig_idx_arr.size == 0:
        return np.zeros(idx.size, dtype=np.float32), ()
    resolved_seeds = (
        _select_hyper_seed_pos(idx, e_sup_0, elig_idx_arr, all_elig_nw, n_eff) if seed_pos is None else list(seed_pos)
    )
    if not resolved_seeds:
        return np.zeros(idx.size, dtype=np.float32), ()
    if missing_ptr := [p for p in resolved_seeds if p not in ptr_cache]:
        ptr_cache.update(fetch_chunk_pointers(conn, idx, missing_ptr, strict=strict))
    ln_n = math.log(max(2, n_eff) + 1.0)
    k_edge = max(4, math.ceil(2.0 * ln_n))
    if not (
        top_cands := _extract_hyper_candidates(
            idx, resolved_seeds, ptr_cache, file_cache, q_eff, k_edge, corpus_root, wiki_root, raw_root
        )
    ):
        return np.zeros(idx.size, dtype=np.float32), ()
    d_b = max(4, math.ceil(math.sqrt(max(4, n_eff))))
    vocab_rows = _resolve_hyper_vocab_df(conn, idx, top_cands, d_b, k_edge)
    if not vocab_rows:
        return np.zeros(idx.size, dtype=np.float32), ()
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


def _index_f0_anchors(
    f0_pos: Sequence[int], lex_feats: Sequence[tuple[_I32, float]]
) -> list[tuple[list[int], _I32, float]]:
    f0_i32 = np.asarray(f0_pos, dtype=np.int32)
    f0_ord = np.argsort(f0_i32)
    f0_sorted = f0_i32[f0_ord]
    return [(sorted_pos_intersection(pts, f0_sorted, f0_ord).tolist(), pts, float(w_a)) for pts, w_a in lex_feats]


def _mark_covered_f0_anchors(
    anc_f0: Sequence[tuple[list[int], _I32, float]],
    covered_anc: set[int],
    u_star: int,
) -> None:
    for a_i, (_, pts_arr, _) in enumerate(anc_f0):
        if a_i not in covered_anc and pts_arr.size > 0:
            ins = int(np.searchsorted(pts_arr, u_star))
            if ins < pts_arr.size and int(pts_arr[ins]) == u_star:
                covered_anc.add(a_i)


def _build_ray_pursuit_seeds(
    idx: RetrievalIndex,
    f0_pos: Sequence[int],
    f0_arr: NDArray[np.intp],
    u_f0: _F32,
    q_hat: _F32,
    lex_feats: Sequence[tuple[_I32, float]],
    h_hops: int,
    ln_n: float,
) -> tuple[list[int], list[float], list[_F32], set[int], _F64]:
    ray_seeds: list[int] = []
    ray_energies: list[float] = []
    ray_vecs_u: list[_F32] = []
    covered_anc: set[int] = set()
    q_rem = q_hat.astype(np.float64).copy()
    if not f0_pos:
        return ray_seeds, ray_energies, ray_vecs_u, covered_anc, q_rem

    anc_f0 = _index_f0_anchors(f0_pos, lex_feats)
    seen_docs: set[int] = set()
    f0_docs = idx.path_idx[f0_arr]
    u_f0_64 = u_f0.astype(np.float64)
    for r_step in range(h_hops):
        rn = math.sqrt(float(q_rem @ q_rem))
        c_rem = (u_f0_64 @ (q_rem / max(rn, 1e-8))) * rn if rn > 1e-6 else np.zeros(len(f0_pos))
        e_rem = 0.5 * float(idx.d_eff) * np.square(np.maximum(0.0, c_rem))
        for a_i, (hf0, _, w_a) in enumerate(anc_f0):
            if a_i not in covered_anc and hf0:
                e_rem[hf0] += w_a
        for idx_f in range(len(f0_pos)):
            if int(f0_docs[idx_f]) in seen_docs:
                e_rem[idx_f] = -1e12
        bf = int(e_rem.argmax())
        if r_step > 0 and float(e_rem[bf]) < ln_n:
            break
        u_star = int(f0_pos[bf])
        ray_seeds.append(u_star)
        ray_energies.append(float(e_rem[bf]))
        seen_docs.add(int(f0_docs[bf]))
        us = u_f0_64[bf]
        q_rem -= float(q_rem @ us) * us
        ray_vecs_u.append(u_f0[bf])
        _mark_covered_f0_anchors(anc_f0, covered_anc, u_star)
    return ray_seeds, ray_energies, ray_vecs_u, covered_anc, q_rem


def _build_single_ray(
    q_hat: _F32,
    us_f: _F32,
    u_star: int,
    e_sup_up: _F32,
    f0_arr: NDArray[np.intp],
    u_f0: _F32,
    n_size: int,
) -> tuple[_F32, float, _F32]:
    qc_raw = q_hat - np.float32(float(np.dot(q_hat, us_f))) * us_f
    qcn = float(np.linalg.norm(qc_raw))
    qc_unit = (qc_raw / np.float32(qcn)) if qcn > 1e-6 else q_hat
    pkt = np.zeros(n_size, dtype=np.float32)
    if f0_arr.size > 0:
        sim_r = np.maximum(0.0, u_f0 @ us_f)
        if bool((mask_r := sim_r > np.float32(INV_E)).any()):
            f_sel = f0_arr[mask_r]
            sr = sim_r[mask_r]
            pkt[f_sel] = (sr * sr * sr) * e_sup_up[f_sel]
    pkt[u_star] = max(float(pkt[u_star]), 1.0, float(e_sup_up[u_star]))
    if (pkt_nrm := float(np.linalg.norm(pkt))) > 1e-12:
        pkt /= np.float32(pkt_nrm)
    return qc_unit, min(1.0, qcn * qcn), pkt


def _build_rays_and_gates(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    q_hat: _F32,
    e_sup_up: _F32,
    lex_n_f32: _F32,
    psi_glob: _F32,
    f0_arr: NDArray[np.intp],
    u_f0: _F32,
    ray_seeds: Sequence[int],
    ray_vecs_u: Sequence[_F32],
    tref_packets: Sequence[tuple[NDArray[np.intp], float]],
    elig: _Bool,
    n_eff: int,
    vec_cache: dict[int, _F32],
    strict: bool,
    qr_rem_f32: _F32 | None = None,
) -> tuple[_F32, _F32, _F32 | None]:
    n_rays = len(ray_seeds)
    n_tref = len(tref_packets)
    n_size = idx.size
    psi_0 = np.zeros((n_size, 1 + n_rays + n_tref), dtype=np.float32)
    gate_mat = np.empty((n_size, 1 + n_rays + n_tref), dtype=np.float32)
    psi_0[:, 0] = psi_glob
    gate_mat[:, 0] = np.float32(1.0) + e_sup_up
    for t_i, (pts, _) in enumerate(tref_packets):
        vals = np.maximum(e_sup_up[pts], np.float32(1e-3))
        psi_0[pts, 1 + n_rays + t_i] = vals / np.float32(max(float(np.linalg.norm(vals)), 1e-12))
        gate_mat[:, 1 + n_rays + t_i] = gate_mat[:, 0]
    if n_rays == 0 and qr_rem_f32 is None:
        return psi_0, gate_mat, None

    qc_units: list[_F32] = []
    alpha_r2s: list[float] = []
    for r_i, u_star in enumerate(ray_seeds):
        qc_u, alpha_r2, pkt = _build_single_ray(q_hat, ray_vecs_u[r_i], u_star, e_sup_up, f0_arr, u_f0, n_size)
        qc_units.append(qc_u)
        alpha_r2s.append(alpha_r2)
        psi_0[:, r_i + 1] = pkt

    if qr_rem_f32 is not None:
        qc_units.append(qr_rem_f32)
    q_batch = np.ascontiguousarray(np.vstack(qc_units), dtype=np.float32)
    cos_mat = compute_ray_cosines(conn, idx, q_batch, vec_cache, elig=elig, n_eff=n_eff, strict=strict)
    np.maximum(cos_mat, np.float32(0.0), out=cos_mat)
    if f0_arr.size > 0:
        cos_mat[:, f0_arr] = np.maximum(np.float32(0.0), (u_f0 @ q_batch.T).T)
    if n_rays > 0:
        base_gate = np.float32(1.0) + lex_n_f32
        scales = np.asarray(alpha_r2s, dtype=np.float64)
        gate_mat[:, 1 : 1 + n_rays] = base_gate[:, None] + (
            hilbert_proj_nats(cos_mat[:n_rays].T, idx.d_eff) * scales[None, :]
        ).astype(np.float32)
    c_unc = cos_mat[-1] if qr_rem_f32 is not None else None
    return psi_0, gate_mat, c_unc


def _compute_comb_rank_field(
    e_sup_up: _F32,
    e_max: float,
    sup_field_norm: _F32,
    wiki_bridged: _Bool,
    e_wiki_rel: _F64,
    wiki_hit: _Bool,
    *,
    include_wiki: bool,
) -> _F32:
    sfn_rel = sup_field_norm / max(float(sup_field_norm.max()), 1e-9)
    base_e = e_sup_up / e_max
    base_comb = ((np.float32(2.0) * base_e + sfn_rel) / np.float32(3.0)).astype(np.float32)
    if include_wiki:
        if bool(wiki_bridged.any()) and bool(wiki_hit.any()):
            wiki_floor = float(base_comb[wiki_hit].min()) * (1.0 - 1e-6)
            return np.where(wiki_bridged, np.minimum(base_comb, np.float32(wiki_floor)), base_comb)
        return base_comb
    if bool(wiki_bridged.any()):
        eff_e = np.where(wiki_bridged, np.maximum(base_e, e_wiki_rel), base_e)
        return ((np.float32(2.0) * eff_e + sfn_rel) / np.float32(3.0)).astype(np.float32)
    return base_comb


def _wiki_bridge_targets(
    idx: RetrievalIndex,
    steered: DiffusionOperators,
    e_sup_up: _F32,
    nonwiki_mask: _Bool,
    wiki_hit: _Bool,
    elig_nw: _Bool,
) -> tuple[_Bool, _F64]:
    n = idx.size
    empty_mask = np.zeros(n, dtype=bool)
    empty_rel = np.zeros(n, dtype=np.float64)
    if steered.edge_f_rows is None or steered.edge_f_cols is None or not bool(wiki_hit.any()):
        return empty_mask, empty_rel
    row_mask = wiki_hit[steered.edge_f_rows]
    if not bool(row_mask.any()):
        return empty_mask, empty_rel
    nd = max(len(idx.distinct_paths), 1)
    doc_wiki_e = np.zeros(nd, dtype=np.float64)
    np.maximum.at(doc_wiki_e, steered.edge_f_cols[row_mask], e_sup_up[steered.edge_f_rows[row_mask]])
    chunk_wiki_e = doc_wiki_e[idx.path_idx]
    bridge_mask = elig_nw & nonwiki_mask & (chunk_wiki_e > 0.0)
    return bridge_mask, (chunk_wiki_e / max(float(e_sup_up.max()), 1.0))


def _combine_ray_fields(
    idx: RetrievalIndex,
    psi_acc: _F32,
    ray_seeds: Sequence[int],
    ray_energies: Sequence[float],
    tref_packets: Sequence[tuple[NDArray[np.intp], float]],
    e_max: float,
    ln_n: float,
    q_cos_up: _F32,
    lex_n: _F64,
    elig_nw: _Bool,
    all_elig_nw: bool,
    wiki_bridged: _Bool,
) -> _F32:
    p0_peak = max(float(psi_acc[:, 0].max()), 1e-9)
    scaled_cols = [psi_acc[:, 0]]
    cg = idx.citation_graph
    n_rays = len(ray_seeds)
    for r_i, u_star in enumerate(ray_seeds):
        col_c = psi_acc[:, r_i + 1].copy()
        pk_full = float(col_c.max())
        doc_star = int(idx.path_idx[u_star])
        if cg is not None:
            sibs = cg.dc_indices[int(cg.dc_indptr[doc_star]) : int(cg.dc_indptr[doc_star + 1])]
            col_c[sibs] = np.float32(0.0)
        else:
            col_c[u_star] = np.float32(0.0)
        ray_wt = min(1.0, max(0.0, ray_energies[r_i] / e_max))
        if pk_full > 1e-9 and ray_wt > 1e-6:
            scaled_cols.append(np.float32(INV_E * ray_wt * (p0_peak / pk_full)) * col_c)
    for t_i, (_, e_t) in enumerate(tref_packets):
        col_t = psi_acc[:, 1 + n_rays + t_i]
        if (pk_t := float(col_t.max())) > 1e-9 and e_t > 1e-6:
            w_t = e_t / (e_t + ln_n)
            scaled_cols.append(np.float32(w_t * (p0_peak / pk_t)) * col_t)
    sup_field_norm = np.sqrt(np.sum(np.square(np.column_stack(scaled_cols)), axis=1)).astype(np.float32)
    gate_sem_lex = np.where((q_cos_up > 0.0) | (lex_n > 0.0) | wiki_bridged, np.float32(1.0), np.float32(INV_E))
    sup_field_norm *= gate_sem_lex
    if not all_elig_nw:
        sup_field_norm[~elig_nw] = 0.0
    return sup_field_norm


def _append_uncovered_ray_pool(
    idx: RetrievalIndex,
    c_unc: _F32 | None,
    q_rem_nrm: float,
    covered_anc: set[int],
    lex_feats: Sequence[tuple[_I32, float]],
    elig_nw: _Bool,
    elig_idx_arr: NDArray[np.intp],
    all_elig_nw: bool,
    h_hops: int,
    ln_n: float,
    pool_list: list[int],
    pool_seen: set[int],
) -> None:
    if c_unc is None or q_rem_nrm <= INV_E or elig_idx_arr.size == 0:
        return
    if not all_elig_nw:
        c_unc = c_unc.copy()
        c_unc[~elig_nw] = 0.0
    alpha_rem2 = min(1.0, q_rem_nrm * q_rem_nrm)
    e_unc = alpha_rem2 * hilbert_proj_nats(c_unc, idx.d_eff)
    for a_i, (pts, w_a) in enumerate(lex_feats):
        if a_i not in covered_anc:
            e_unc[pts] += float(w_a)
    if float(e_unc.max()) <= ln_n:
        return
    for bu in select_frontier_positions(idx, e_unc.astype(np.float32), elig_idx_arr, h_hops, all_elig=all_elig_nw):
        if bu not in pool_seen and float(e_unc[bu]) > ln_n:
            pool_list.append(bu)
            pool_seen.add(bu)


def _collect_tref_top_positions(
    q_trefs: Sequence[tuple[str, tuple[int, ...], float, int]],
    e_scores: _F64 | _F32,
    elig_mask: _Bool,
    all_elig: bool,
    *,
    per_entity: int = 1,
) -> list[int]:
    out: list[int] = []
    seen: set[int] = set()
    for _, pos_tuple, _, _ in q_trefs:
        pts_ok = [p for p in pos_tuple if all_elig or bool(elig_mask[p])]
        if not pts_ok:
            continue
        if per_entity == 1:
            best_p = max(pts_ok, key=lambda p: float(e_scores[p]))
            if best_p not in seen:
                out.append(best_p)
                seen.add(best_p)
        else:
            pts_ok.sort(key=lambda p: float(e_scores[p]), reverse=True)
            for p in pts_ok[:per_entity]:
                if p not in seen:
                    out.append(p)
                    seen.add(p)
    return out


def _build_tref_packets(
    q_trefs: Sequence[tuple[str, tuple[int, ...], float, int]],
    e_sup_up: _F32,
    elig_nw: _Bool,
    all_elig_nw: bool,
) -> list[tuple[NDArray[np.intp], float]]:
    if len(q_trefs) < 2:
        return []
    packets: list[tuple[NDArray[np.intp], float]] = []
    for _, pos_tuple, _, _ in q_trefs:
        if pts_list := [p for p in pos_tuple if all_elig_nw or bool(elig_nw[p])]:
            pts = np.asarray(pts_list, dtype=np.intp)
            packets.append((pts, float(e_sup_up[pts].max())))
    return packets


def _build_superspace_pool(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    comb_rank_field: _F32,
    psi_acc: _F32,
    a_hyper: _F32,
    e_sup_up: _F32,
    q_trefs: Sequence[tuple[str, tuple[int, ...], float, int]],
    c_unc: _F32 | None,
    q_rem_nrm: float,
    covered_anc: set[int],
    ray_seeds: Sequence[int],
    lex_feats: Sequence[tuple[_I32, float]],
    elig_nw: _Bool,
    elig_idx_arr: NDArray[np.intp],
    all_elig_nw: bool,
    m_sup: int,
    h_hops: int,
    ln_n: float,
    vec_cache: dict[int, _F32],
    strict: bool,
) -> list[int]:
    pool_list = select_distinct_or_top_frontier(idx, comb_rank_field, elig_idx_arr, m_sup, all_elig=all_elig_nw)
    pool_seen = set(pool_list)
    for u_star in ray_seeds:
        if u_star not in pool_seen:
            pool_list.append(u_star)
            pool_seen.add(u_star)
    if len(q_trefs) >= 2:
        for tp in _collect_tref_top_positions(q_trefs, e_sup_up, elig_nw, all_elig_nw, per_entity=1):
            if tp not in pool_seen:
                pool_list.append(tp)
                pool_seen.add(tp)
    _append_uncovered_ray_pool(
        idx,
        c_unc,
        q_rem_nrm,
        covered_anc,
        lex_feats,
        elig_nw,
        elig_idx_arr,
        all_elig_nw,
        h_hops,
        ln_n,
        pool_list,
        pool_seen,
    )
    k_ray_pool = max(h_hops, math.ceil(ln_n))
    for col_i in range(1, psi_acc.shape[1]):
        for bu in select_distinct_or_top_frontier(
            idx, psi_acc[:, col_i], elig_idx_arr, k_ray_pool, all_elig=all_elig_nw
        ):
            if bu not in pool_seen and float(psi_acc[bu, col_i]) > 0.0:
                pool_list.append(bu)
                pool_seen.add(bu)
    if float(a_hyper.max()) > 1e-9:
        for bu in select_distinct_or_top_frontier(
            idx, a_hyper, elig_idx_arr, max(4, math.ceil(ln_n)), all_elig=all_elig_nw
        ):
            if bu not in pool_seen and float(a_hyper[bu]) > 0.0:
                pool_list.append(bu)
                pool_seen.add(bu)
    cap_pool = min(int(elig_idx_arr.size), m_sup + max(8, math.ceil(2.0 * ln_n)))
    superspace_pool = pool_list[:cap_pool]
    fetch_point_vectors(conn, idx, superspace_pool, vec_cache, strict=strict)
    return [p for p in superspace_pool if p in vec_cache]


def _validate_search_inputs(
    idx: RetrievalIndex,
    conn: sqlite3.Connection | None,
    top_k: int | None,
    pool_k: int | None,
    path_glob: str | None,
    masked_rel_paths: Collection[str] | None,
    exclude_chunk_ids: Collection[int] | None,
) -> tuple[int | None, NDArray[np.bool_], list[int], int] | None:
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


def _upgrade_f0_sem_cosines(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    score_rays: _F32,
    all_q_cos: _F32,
    e_sem_0: _F64,
    e_sup_0: _F64,
    lex_n: _F64,
    q_trefs: Sequence[tuple[str, tuple[int, ...], float, int]],
    elig: _Bool,
    elig_nw: _Bool,
    n_eff: int,
    all_elig: bool,
    all_elig_nw: bool,
    vec_cache: dict[int, _F32],
    strict: bool,
) -> tuple[list[int], NDArray[np.intp], _F32, _F32, _F32]:
    e_sem_up = e_sem_0.copy()
    q_cos_up = all_q_cos.copy()
    f0_pos = _select_seed_and_1hop_positions(idx, e_sup_0, elig_nw, n_eff, all_elig_nw)
    if len(q_trefs) >= 2:
        f0_seen = set(f0_pos)
        for tp in _collect_tref_top_positions(q_trefs, e_sup_0, elig_nw, all_elig_nw, per_entity=1):
            if tp not in f0_seen:
                f0_pos.append(tp)
                f0_seen.add(tp)
    if f0_pos:
        fetch_point_vectors(conn, idx, f0_pos, vec_cache, strict=strict)
        f0_pos = [p for p in f0_pos if p in vec_cache]
    if f0_pos:
        f0_arr = np.asarray(f0_pos, dtype=np.intp)
        u_f0 = np.vstack([vec_cache[p] for p in f0_pos]).astype(np.float32, copy=False)
        c_f0 = np.clip(_score_exact_rays(u_f0, score_rays), -TANGENT_COS_CLIP, TANGENT_COS_CLIP)
        q_cos_up[f0_arr] = c_f0
        e_sem_up[f0_arr] = hilbert_proj_nats(c_f0, idx.d_eff)
    else:
        f0_arr = np.zeros(0, dtype=np.intp)
        u_f0 = np.zeros((0, idx.dim), dtype=np.float32)
    if not all_elig:
        q_cos_up[~elig] = 0.0
        e_sem_up[~elig] = 0.0
    e_sup_up = (e_sem_up + lex_n).astype(np.float32)
    return f0_pos, f0_arr, u_f0, q_cos_up, e_sup_up


def _collect_1b_neighbor_positions(
    cg: CitationGraph,
    f0_pos: Sequence[int],
    probed_set: set[int],
    elig: _Bool,
    all_elig: bool,
    cap_per_doc: int,
) -> tuple[list[int], set[int]]:
    need_pos: list[int] = []
    need_seen: set[int] = set()
    visited_docs: set[int] = set()
    fi, fx, dc_ptr, dc_idx = cg.fi, cg.fx, cg.dc_indptr, cg.dc_indices
    for u_pos in f0_pos:
        for d_doc in fx[int(fi[u_pos]) : int(fi[u_pos + 1])].tolist():
            d_int = int(d_doc)
            if d_int in visited_docs:
                continue
            visited_docs.add(d_int)
            added = 0
            for nb in dc_idx[int(dc_ptr[d_int]) : int(dc_ptr[d_int + 1])].tolist():
                nb_int = int(nb)
                if (all_elig or bool(elig[nb_int])) and nb_int not in probed_set and nb_int not in need_seen:
                    need_pos.append(nb_int)
                    need_seen.add(nb_int)
                    added += 1
                    if added >= cap_per_doc:
                        break
    return need_pos, need_seen


def _backfill_steer_cosines(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    score_rays: _F32,
    q_cos_up: _F32,
    probed_ids: NDArray[np.intp] | None,
    f0_pos: Sequence[int],
    q_trefs: Sequence[tuple[str, tuple[int, ...], float, int]],
    elig: _Bool,
    n_eff: int,
    all_elig: bool,
    vec_cache: dict[int, _F32],
    strict: bool,
) -> _F32:
    cg = idx.citation_graph
    if idx.ivf_index is None or n_eff < IVF_MIN_CHUNKS or cg is None:
        return q_cos_up
    if probed_ids is not None and probed_ids.size >= n_eff:
        return q_cos_up
    probed_set = set(probed_ids.tolist()) if probed_ids is not None else set()
    cap_per_doc = max(2, math.ceil(0.5 * math.log(max(2, n_eff) + 1.0)))
    need_pos, need_seen = _collect_1b_neighbor_positions(cg, f0_pos, probed_set, elig, all_elig, cap_per_doc)
    for p in _collect_tref_top_positions(q_trefs, q_cos_up, elig, all_elig, per_entity=2):
        if p not in probed_set and p not in need_seen:
            need_pos.append(p)
            need_seen.add(p)
    if not need_pos:
        return q_cos_up
    if missing := [p for p in need_pos if p not in vec_cache]:
        fetch_point_vectors(conn, idx, missing, vec_cache, strict=strict)
    avail = [p for p in need_pos if p in vec_cache]
    if not avail:
        return q_cos_up
    q_cos_steer = q_cos_up.copy()
    u_bf = np.vstack([vec_cache[p] for p in avail]).astype(np.float32, copy=False)
    q_cos_steer[np.asarray(avail, dtype=np.intp)] = np.clip(
        _score_exact_rays(u_bf, score_rays), -TANGENT_COS_CLIP, TANGENT_COS_CLIP
    )
    return q_cos_steer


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


def _compute_post_upgrade_top1_cos(
    q_cos_up: _F32, probed_ids: NDArray[np.intp] | None, f0_arr: NDArray[np.intp], elig_nw: _Bool
) -> float | None:
    best: float | None = None
    if probed_ids is not None and probed_ids.size > 0:
        cand = probed_ids[elig_nw[probed_ids]]
        if cand.size > 0:
            best = float(q_cos_up[cand].max())
    if f0_arr.size > 0:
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
    lex_feats = extract_lexical_features(n_eff, q_anch, q_trefs)
    lex_n = accumulate_lexical_nats(idx.size, lex_feats)
    return q_eff, tuple(absent_terms), anchor_postings, q_trefs, lex_feats, lex_n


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
    """Precompute Stage-1 operators, lexical features, and speculative NTFS seed hydration."""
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
    all_elig_nw: bool,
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
        lex_feats = lex_prep.lex_feats
        lex_n = lex_prep.lex_n
    else:
        ops = _resolve_tx_ops(conn, idx, elig, all_elig)
        q_eff, absent_terms, anchor_postings, q_trefs, lex_feats, lex_n = _extract_stage1_lexical(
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
    e_sem_0 = hilbert_proj_nats(all_q_cos, idx.d_eff)
    if not all_elig:
        e_sem_0[~elig] = 0.0
        lex_n = lex_n.copy()
        lex_n[~elig] = 0.0
    e_sup_0 = e_sem_0 + lex_n
    f0_pos, f0_arr, u_f0, q_cos_up, e_sup_up = _upgrade_f0_sem_cosines(
        conn,
        idx,
        score_rays,
        all_q_cos,
        e_sem_0,
        e_sup_0,
        lex_n,
        q_trefs,
        elig,
        elig_nw,
        n_eff,
        all_elig,
        all_elig_nw,
        vec_cache,
        strict,
    )
    q_cos_steer = _backfill_steer_cosines(
        conn, idx, score_rays, q_cos_up, probed_ids, f0_pos, q_trefs, elig, n_eff, all_elig, vec_cache, strict
    )
    top1_cos = _compute_post_upgrade_top1_cos(q_cos_up, probed_ids, f0_arr, elig_nw)
    return (
        ops,
        q_hat,
        q_eff,
        absent_terms,
        anchor_postings,
        q_trefs,
        lex_feats,
        lex_n,
        e_sup_0,
        f0_pos,
        f0_arr,
        u_f0,
        q_cos_up,
        q_cos_steer,
        e_sup_up,
        top1_cos,
    )


def _build_h1b_psi_glob(
    e_sup_up: _F32,
    f0_arr: NDArray[np.intp],
    u_f0: _F32,
    elig: _Bool,
    elig_nw: _Bool,
    elig_idx_arr: NDArray[np.intp],
    all_elig: bool,
    all_elig_nw: bool,
) -> tuple[_F32, float]:
    e_max = max(float(e_sup_up.max() if all_elig_nw else (e_sup_up[elig_nw].max() if elig_idx_arr.size else 0.0)), 1.0)
    e_glob_src = e_sup_up.astype(np.float64)
    if f0_arr.size > 1:
        v_til = transform_vectors(u_f0, np.mean(u_f0, axis=0))
        d_pool = compute_shannon_d_eff(v_til)
        top_f0 = int(e_sup_up[f0_arr].argmax())
        cor_c = np.maximum(
            0.0,
            np.clip(v_til.astype(np.float64) @ v_til[top_f0].astype(np.float64), -TANGENT_COS_CLIP, TANGENT_COS_CLIP),
        )
        e_cor_f0 = hilbert_proj_nats(cor_c, d_pool)
        e_cor_f0[top_f0] = 0.0
        e_glob_src = e_glob_src.copy()
        e_glob_src[f0_arr] += e_cor_f0
    e_gmax = max(
        float(e_glob_src.max() if all_elig_nw else (e_glob_src[elig_nw].max() if elig_idx_arr.size else 0.0)),
        1.0,
    )
    psi_glob = np.square(np.maximum(0.0, e_glob_src / e_gmax)).astype(np.float32)
    if not all_elig:
        psi_glob[~elig] = 0.0
    if (glob_nrm := float(np.linalg.norm(psi_glob))) > 1e-12:
        psi_glob /= np.float32(glob_nrm)
    return psi_glob, e_max


def _build_gate_base(gate_mat: _F32, e_sup_up: _F32, e_max: float, n_rays: int, has_tref: bool) -> _F32:
    gate_base = np.empty_like(gate_mat)
    g0_b = ((np.float32(1.0) + e_sup_up) / np.float32(1.0 + e_max)).astype(np.float32)
    gate_base[:, 0] = g0_b
    if has_tref:
        gate_base[:, 1 + n_rays :] = g0_b[:, None]
    if n_rays > 0:
        gm_r = gate_mat[:, 1 : 1 + n_rays]
        gm_max = np.maximum(gm_r.max(axis=0), np.float32(1.0))
        gate_base[:, 1 : 1 + n_rays] = gm_r / gm_max[None, :]
    return gate_base


def _run_stage2_diffusion(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    ops: DiffusionOperators,
    q_hat: _F32,
    q_cos_up: _F32,
    q_cos_steer: _F32,
    e_sup_up: _F32,
    lex_n: _F64,
    q_trefs: Sequence[tuple[str, tuple[int, ...], float, int]],
    lex_feats: Sequence[tuple[_I32, float]],
    f0_pos: Sequence[int],
    f0_arr: NDArray[np.intp],
    u_f0: _F32,
    elig: _Bool,
    elig_nw: _Bool,
    elig_idx_arr: NDArray[np.intp],
    nonwiki_mask: _Bool,
    all_elig: bool,
    all_elig_nw: bool,
    n_eff: int,
    h_hops: int,
    ln_n: float,
    vec_cache: dict[int, _F32],
    *,
    include_wiki: bool,
    strict: bool,
) -> tuple[DiffusionOperators, _F32, _F32, _F32, Sequence[int], _F32 | None, float, set[int]]:
    # Wiki bridge cards must remain active in Stage II diffusion even when include_wiki=False
    # so citations from wiki bridges still lift target primary documents before Stage III filtering.
    steered = apply_hilbert_steer_ops(ops, q_cos_steer, idx.d_eff, idx.size)
    psi_glob, e_max = _build_h1b_psi_glob(e_sup_up, f0_arr, u_f0, elig, elig_nw, elig_idx_arr, all_elig, all_elig_nw)

    ray_seeds, ray_energies, ray_vecs_u, covered_anc, q_rem = _build_ray_pursuit_seeds(
        idx, f0_pos, f0_arr, u_f0, q_hat, lex_feats, h_hops, ln_n
    )
    tref_packets = _build_tref_packets(q_trefs, e_sup_up, elig_nw, all_elig_nw)
    q_rem_nrm = math.sqrt(float(q_rem @ q_rem))
    qr_rem_f32 = (q_rem / q_rem_nrm).astype(np.float32) if q_rem_nrm > INV_E and elig_idx_arr.size > 0 else None
    psi_0, gate_mat, c_unc = _build_rays_and_gates(
        conn,
        idx,
        q_hat,
        e_sup_up,
        lex_n.astype(np.float32),
        psi_glob,
        f0_arr,
        u_f0,
        ray_seeds,
        ray_vecs_u,
        tref_packets,
        elig,
        n_eff,
        vec_cache,
        strict,
        qr_rem_f32=qr_rem_f32,
    )
    gate_base = _build_gate_base(gate_mat, e_sup_up, e_max, len(ray_seeds), bool(tref_packets))
    el_f = None if all_elig else elig.astype(np.float32)
    psi_acc = transport_superspace_matrix(steered, psi_0, gate_base, el_f, n_eff, n_rays=len(ray_seeds))
    wiki_hit = (~nonwiki_mask) & elig & (e_sup_up > 0.0)
    wiki_bridged, e_wiki_rel = _wiki_bridge_targets(idx, steered, e_sup_up, nonwiki_mask, wiki_hit, elig_nw)
    sup_field_norm = _combine_ray_fields(
        idx,
        psi_acc,
        ray_seeds,
        ray_energies,
        tref_packets,
        e_max,
        ln_n,
        q_cos_up,
        lex_n,
        elig_nw,
        all_elig_nw,
        wiki_bridged,
    )
    comb_rank_field = _compute_comb_rank_field(
        e_sup_up,
        e_max,
        sup_field_norm,
        wiki_bridged,
        e_wiki_rel,
        wiki_hit,
        include_wiki=include_wiki,
    )
    return (
        steered,
        psi_acc,
        sup_field_norm,
        comb_rank_field,
        ray_seeds,
        c_unc,
        q_rem_nrm,
        covered_anc,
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
    n_eff_nw = max(1, int(elig_idx_arr.size))

    with snapshot_tx(conn, require_fts=True):
        (
            ops,
            q_hat,
            q_eff,
            absent_terms,
            anchor_postings,
            q_trefs,
            lex_feats,
            lex_n,
            e_sup_0,
            f0_pos,
            f0_arr,
            u_f0,
            q_cos_up,
            q_cos_steer,
            e_sup_up,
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
            all_elig_nw,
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
        ln_n = math.log(n_eff + 1.0)
        h_hops = max(2, int(math.ceil(math.log(max(math.e, ln_n)))))
        try:
            (
                steered,
                psi_acc,
                sup_field_norm,
                comb_rank_field,
                ray_seeds,
                c_unc,
                q_rem_nrm,
                covered_anc,
            ) = _run_stage2_diffusion(
                conn,
                idx,
                ops,
                q_hat,
                q_cos_up,
                q_cos_steer,
                e_sup_up,
                lex_n,
                q_trefs,
                lex_feats,
                f0_pos,
                f0_arr,
                u_f0,
                elig,
                elig_nw,
                elig_idx_arr,
                nonwiki_mask,
                all_elig,
                all_elig_nw,
                n_eff,
                h_hops,
                ln_n,
                vec_cache,
                include_wiki=include_wiki,
                strict=strict,
            )
        except BaseException:
            if prefetch_fut is not None:
                prefetch_fut.cancel()
                wait((prefetch_fut,))
            raise
        if prefetch_fut is not None:
            local_file_cache.update(prefetch_fut.result())
        # Hop-0 seeds (e_sup_0) and post-diffusion placement remain load-bearing: P4a Stage-II seeds
        # (comb_rank_field/c_unc) and P4c Stage-II hyperedge CSR transport traded localized R@2 gains
        # for dev_joined/wiki30 R@5 and top_none AllGold regressions.
        a_hyper, hyper_edges = _extract_dynamic_hyperedges(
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

        ln_nw = math.log(n_eff_nw + 1.0)
        m_sup = min(int(elig_idx_arr.size), max(4, int(math.ceil(4.0 * ln_nw))))
        superspace_pool = _build_superspace_pool(
            conn,
            idx,
            comb_rank_field,
            psi_acc,
            a_hyper,
            e_sup_up,
            q_trefs,
            c_unc,
            q_rem_nrm,
            covered_anc,
            ray_seeds,
            lex_feats,
            elig_nw,
            elig_idx_arr,
            all_elig_nw,
            m_sup,
            h_hops,
            ln_nw,
            vec_cache,
            strict,
        )
    return (
        q_hat,
        steered,
        lex_feats,
        sup_field_norm,
        comb_rank_field,
        hyper_edges,
        e_sup_up,
        q_cos_up,
        top1_cos,
        anchor_postings,
        absent_terms,
        superspace_pool,
        n_eff_nw,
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
    """Execute full single-snapshot HRSS-BF + H_hyper retrieval over `idx`."""
    validated = _validate_search_inputs(idx, conn, top_k, pool_k, path_glob, masked_rel_paths, exclude_chunk_ids)
    q_raw = np.asarray(query_embedding, dtype=np.float32).ravel()
    if validated is None:
        if idx.size > 0:
            q_hat = prepare_query_vector(idx, q_raw)
            _prepare_score_rays(idx, q_hat, facet_q_vecs, None)
        return SearchResult((), -math.inf, 0.0, 0.0, idx.d_eff, 0)
    eff_pool_k, elig, excl_pos, n_eff = validated
    assert conn is not None

    c_root, w_root, r_root = (
        resolve_roots(corpus_root, wiki_root, raw_root) if corpus_root is not None else (None, None, None)
    )
    vec_cache: dict[int, _F32] = {}
    (
        q_hat,
        steered,
        lex_feats,
        sup_field_norm,
        comb_rank_field,
        hyper_edges,
        e_sup_up,
        q_cos_up,
        top1_cos,
        anchor_postings,
        absent_terms,
        superspace_pool,
        n_eff_nw,
    ) = _score_and_transport_search(
        conn,
        idx,
        q_raw,
        query_text,
        elig,
        excl_pos,
        n_eff,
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
    forest = fit_explanatory_forest(
        idx,
        superspace_pool,
        q_hat,
        vec_cache,
        lex_feats,
        steered,
        n_eff=n_eff_nw,
        sup_field_norm=sup_field_norm,
        comb_rank_field=comb_rank_field,
        hyper_edges=hyper_edges,
        top_k=top_k,
        include_wiki=include_wiki,
    )
    return assemble_search_result(
        idx,
        elig,
        n_eff,
        e_sup_up,
        sup_field_norm,
        comb_rank_field,
        q_cos_up,
        top1_cos,
        anchor_postings,
        absent_terms,
        forest,
        top_k=top_k,
        pool_k=eff_pool_k,
        include_wiki=include_wiki,
    )
