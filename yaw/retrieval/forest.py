"""HRSS-BF Real-Sub-Superspace 14-tree AG(3,2) Conical NNLS Forest and Kron Conductance."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from yaw.core import YawRuntimeError
from yaw.retrieval.geometry import hilbert_proj_nats, rotate_vectors
from yaw.retrieval.lexical import sorted_pos_intersection
from yaw.retrieval.slip import sanitize_slip_label
from yaw.retrieval.types import (
    INV_E,
    TANGENT_COS_CLIP,
    DiffusionOperators,
    HyperEdge,
    RetrievalIndex,
    resolve_doc_out_deg,
    resolve_nonwiki_mask,
)

type _F32 = NDArray[np.float32]
type _F64 = NDArray[np.float64]
type _I32 = NDArray[np.int32]
type _Bool = NDArray[np.bool_]
type _LinkTuple = tuple[Literal["cite", "pmi"], int, int, str]

_SUBSAMPLE_FRAC = 1.0 - INV_E

# Symmetric 14-tree Affine Biplane AG(3, 2): 7 Walsh half-spaces paired with exact antithetic complements.
_AG32_BIPLANE_14 = np.array(
    [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [0, 1, 4, 5],
        [2, 3, 6, 7],
        [0, 1, 6, 7],
        [2, 3, 4, 5],
        [0, 2, 4, 6],
        [1, 3, 5, 7],
        [0, 2, 5, 7],
        [1, 3, 4, 6],
        [0, 3, 4, 7],
        [1, 2, 5, 6],
        [0, 3, 5, 6],
        [1, 2, 4, 7],
    ],
    dtype=np.intp,
)
_BIPLANE_2OF4 = np.array([[0, 1], [2, 3], [0, 2], [1, 3], [0, 3], [1, 2]], dtype=np.intp)
_BIPLANE_1OF2 = np.array([[0], [1]], dtype=np.intp)
_SINGLE_BUCKET = np.array([[0]], dtype=np.intp)


@dataclass(frozen=True, slots=True)
class ExplanatoryForest:
    """Arbitrary-n consensus explanatory graph and ranked tail produced by HRSS-BF forest pursuit."""

    selected_pos: tuple[int, ...]
    explanatory_k: int
    saturated: bool
    forest_links: tuple[_LinkTuple, ...]
    tail_pos: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _ForestContext:
    m: int
    n_eff_val: int
    d_eff_val: float
    tau_null: float
    ln_n: float
    b_cnt: int
    masks: NDArray[np.intp]
    scale_ib: float
    slice_arr: NDArray[np.intp]
    s_ord: NDArray[np.intp]
    s_sorted: _I32
    elig_mask_local: _Bool
    elig_local: list[int]
    doc_arr: _I32
    same_doc: _Bool
    u_ctx: _F32
    e_comb_norm: _F64
    active_anc: list[tuple[list[int], _Bool, int, float]]
    no_new_lex: _Bool | None


def _bucket_config(dim_n: int) -> tuple[int, NDArray[np.intp], float]:
    if dim_n >= 8:
        return 8, _AG32_BIPLANE_14, 2.0
    if dim_n >= 4:
        return 4, _BIPLANE_2OF4, 2.0
    if dim_n >= 2:
        return 2, _BIPLANE_1OF2, 2.0
    return 1, _SINGLE_BUCKET, 1.0


def _solve_3x3_spd(g: _F64, c: _F64) -> tuple[bool, _F64 | None]:
    a00, a01, a02 = float(g[0, 0]), float(g[0, 1]), float(g[0, 2])
    a11, a12, a22 = float(g[1, 1]), float(g[1, 2]), float(g[2, 2])
    if a00 <= 1e-14 or (a00 * a11 - a01 * a01) <= 1e-14:
        return False, None
    m00 = a11 * a22 - a12 * a12
    m01 = a01 * a22 - a12 * a02
    m02 = a01 * a12 - a11 * a02
    det = a00 * m00 - a01 * m01 + a02 * m02
    if det <= 1e-14:
        return False, None
    c0, c1, c2 = float(c[0]), float(c[1]), float(c[2])
    inv_det = 1.0 / det
    x0 = (c0 * m00 - c1 * m01 + c2 * m02) * inv_det
    x1 = (-c0 * m01 + c1 * (a00 * a22 - a02 * a02) - c2 * (a00 * a12 - a01 * a02)) * inv_det
    x2 = (c0 * m02 - c1 * (a00 * a12 - a01 * a02) + c2 * (a00 * a11 - a01 * a01)) * inv_det
    if x0 >= 0.0 and x1 >= 0.0 and x2 >= 0.0:
        return True, np.array([x0, x1, x2], dtype=np.float64)
    return True, None


def _fnnls_inner_update(
    g_spd: _F64,
    c_vec: _F64,
    w: _F64,
    passive: _Bool,
    max_iter: int,
) -> None:
    for _ in range(max_iter):
        p_idx = np.flatnonzero(passive)
        if p_idx.size == 0:
            break
        s_p = np.linalg.solve(g_spd[np.ix_(p_idx, p_idx)], c_vec[p_idx])
        if float(s_p.min()) > 0.0:
            w.fill(0.0)
            w[p_idx] = s_p
            break
        alpha = math.inf
        for loc_i, p_i in enumerate(p_idx):
            if s_p[loc_i] <= 0.0:
                denom = w[p_i] - s_p[loc_i]
                ratio = w[p_i] / denom if denom > 0.0 else 0.0
                alpha = min(alpha, ratio)
        if not math.isfinite(alpha):
            break
        w[p_idx] += alpha * (s_p - w[p_idx])
        for p_i in p_idx:
            if w[p_i] <= 1e-14:
                w[p_i] = 0.0
                passive[p_i] = False


def _fnnls_spd(g_spd: _F64, c_vec: _F64) -> _F64:
    k = g_spd.shape[0]
    w = np.zeros(k, dtype=np.float64)
    if float(c_vec.max()) <= 0.0:
        return w
    passive = np.zeros(k, dtype=bool)
    neg_grad = c_vec.copy()
    max_iter = 5 * k + 10
    for _ in range(max_iter):
        masked_grad = np.where(~passive, neg_grad, -math.inf)
        best_t = int(masked_grad.argmax())
        if float(masked_grad[best_t]) <= 1e-12:
            break
        passive[best_t] = True
        _fnnls_inner_update(g_spd, c_vec, w, passive, max_iter)
        neg_grad = c_vec - g_spd @ w
    return w


def _solve_k_ge3_nnls(g_reg: _F64, c_vec: _F64, k: int) -> _F64:
    if k == 3:
        is_spd, w3 = _solve_3x3_spd(g_reg, c_vec)
        if w3 is not None:
            return w3
        if is_spd:
            return _fnnls_spd(g_reg, c_vec)
    try:
        _ = np.linalg.cholesky(g_reg)
        w_unc = np.linalg.solve(g_reg, c_vec)
        return w_unc if float(w_unc.min()) >= 0.0 else _fnnls_spd(g_reg, c_vec)
    except np.linalg.LinAlgError:
        evals, evecs = np.linalg.eigh(g_reg)
        evals = np.maximum(evals, 1e-6)
        g_spd = (evecs * evals) @ evecs.T
        return _fnnls_spd(0.5 * (g_spd + g_spd.T), c_vec)


def solve_gram_nnls_fast(g_mat: _F64, c_vec: _F64) -> _F64:
    """Solve small SPD-regularized Gram NNLS via closed form (`k<=3`) or active-set KKT FNNLS."""
    k = g_mat.shape[0]
    if k == 0:
        return np.zeros(0, dtype=np.float64)
    g_reg = g_mat.copy()
    g_reg.flat[:: k + 1] += 1e-8
    if k == 1:
        return np.array([max(0.0, float(c_vec[0]) / max(float(g_reg[0, 0]), 1e-12))], dtype=np.float64)
    if k == 2:
        a, b, c = float(g_reg[0, 0]), float(g_reg[0, 1]), float(g_reg[1, 1])
        det = a * c - b * b
        c0, c1 = float(c_vec[0]), float(c_vec[1])
        if det > 1e-12:
            w0, w1 = (c * c0 - b * c1) / det, (a * c1 - b * c0) / det
            if w0 >= 0.0 and w1 >= 0.0:
                return np.array([w0, w1], dtype=np.float64)
            w0_b, w1_b = max(0.0, c0 / a), max(0.0, c1 / c)
            obj0 = 0.5 * a * w0_b * w0_b - c0 * w0_b
            obj1 = 0.5 * c * w1_b * w1_b - c1 * w1_b
            return np.array([w0_b, 0.0], dtype=np.float64) if obj0 <= obj1 else np.array([0.0, w1_b], dtype=np.float64)
    return _solve_k_ge3_nnls(g_reg, c_vec, k)


def _accum_fwd_cite(
    ops: DiffusionOperators,
    s_sorted: _I32,
    s_ord: NDArray[np.intp],
    inv_m_s: _F64,
    doc_to_idx: Mapping[int, list[int]],
    inv_dsz_s: Sequence[float],
    w_cite: _F64,
) -> None:
    assert ops.m_fwd_t is not None
    mf_ptr, mf_idx, mf_dat = ops.m_fwd_t.indptr, ops.m_fwd_t.indices, ops.m_fwd_t.data
    for d, targets in doc_to_idx.items():
        r0, r1 = int(mf_ptr[d]), int(mf_ptr[d + 1])
        if r1 <= r0:
            continue
        c_slice = mf_idx[r0:r1]
        df_val = r1 - r0
        ins = np.searchsorted(c_slice, s_sorted)
        hit_m = (ins < df_val) & (c_slice[np.minimum(ins, df_val - 1)] == s_sorted)
        if not bool(hit_m.any()):
            continue
        hit_locs = s_ord[hit_m]
        hit_vals = mf_dat[r0 + ins[hit_m]]
        for i, val in zip(hit_locs.tolist(), hit_vals.astype(float).tolist(), strict=True):
            im_i = float(inv_m_s[i])
            if im_i <= 0.0:
                continue
            wf = im_i * val
            for j in targets:
                w_cite[i, j] += wf * inv_dsz_s[j]


def _extract_cite_transitions(
    ops: DiffusionOperators,
    slice_pos: Sequence[int],
    s_arr: NDArray[np.intp],
    inv_m_s: _F64,
    doc_to_idx: Mapping[int, list[int]],
    w_cite: _F64,
) -> None:
    if ops.d_own is None or ops.m_fwd_t is None or ops.r_rev is None:
        return
    if ops.edge_fwd_indptr is None or ops.edge_f_cols is None:
        return
    d_own_ptr, d_own_dat = ops.d_own.indptr, ops.d_own.data
    inv_dsz_s = [
        float(d_own_dat[int(d_own_ptr[v])]) if int(d_own_ptr[v + 1]) > int(d_own_ptr[v]) else 0.0 for v in slice_pos
    ]
    s_i32 = s_arr.astype(np.int32)
    s_ord = np.argsort(s_i32)
    _accum_fwd_cite(ops, s_i32[s_ord], s_ord, inv_m_s, doc_to_idx, inv_dsz_s, w_cite)
    r_sub = ops.r_rev[s_arr, :]
    rr_ptr, rr_idx, rr_dat = r_sub.indptr, r_sub.indices, r_sub.data
    for j in range(len(slice_pos)):
        for k in range(int(rr_ptr[j]), int(rr_ptr[j + 1])):
            if (srcs := doc_to_idx.get(int(rr_idx[k]))) is not None:
                wr = float(rr_dat[k])
                for i in srcs:
                    w_cite[i, j] += float(inv_m_s[i]) * wr


def _accum_pmi_eid(
    eid: int,
    members: Sequence[tuple[int, float]],
    c2p_ptr: _I32,
    c2p_idx: _I32,
    c2p_dat: _F32,
    s_i32: _I32,
    s_pos_ok: _Bool,
    pmi_sc_s: _F64,
    doc_arr: _I32,
    w_pmi: _F64,
    best_df: _I32,
    pmi_best_eid: _I32,
) -> None:
    if not (src_locs := [j for j, _ in members if s_pos_ok[j]]):
        return
    r0, r1 = int(c2p_ptr[eid]), int(c2p_ptr[eid + 1])
    df_val = r1 - r0
    c_slice = c2p_idx[r0:r1]
    src_idx = np.asarray(src_locs, dtype=np.intp)
    src_pos = s_i32[src_idx]
    ins = np.searchsorted(c_slice, src_pos)
    hit_m = (ins < df_val) & (c_slice[np.minimum(ins, df_val - 1)] == src_pos)
    if not bool(hit_m.any()):
        return
    hit_locs = src_idx[hit_m]
    hit_cvals = c2p_dat[r0 + ins[hit_m]]
    srcs = list(zip(hit_locs.tolist(), hit_cvals.astype(float).tolist(), strict=True))
    for j, p_val in members:
        doc_j = int(doc_arr[j])
        for i, c_val in srcs:
            if i != j and int(doc_arr[i]) != doc_j:
                w_pmi[i, j] += float(pmi_sc_s[i]) * p_val * c_val
                if df_val < int(best_df[i, j]):
                    best_df[i, j] = df_val
                    pmi_best_eid[i, j] = eid


def _extract_pmi_transitions(
    ops: DiffusionOperators,
    slice_pos: Sequence[int],
    s_arr: NDArray[np.intp],
    doc_arr: _I32,
    inv_m_s: _F64,
    w_pmi: _F64,
    pmi_best_eid: _I32,
) -> None:
    if ops.p2c is None or ops.c2p_t is None or ops.pmi_scale is None:
        return
    p2c_ptr, p2c_idx, p2c_dat = ops.p2c.indptr, ops.p2c.indices, ops.p2c.data
    c2p_ptr, c2p_idx, c2p_dat = ops.c2p_t.indptr, ops.c2p_t.indices, ops.c2p_t.data
    pmi_sc_s = inv_m_s * ops.pmi_scale[s_arr].astype(np.float64)
    eid_members: dict[int, list[tuple[int, float]]] = {}
    for j, v in enumerate(slice_pos):
        for k in range(int(p2c_ptr[v]), int(p2c_ptr[v + 1])):
            eid_members.setdefault(int(p2c_idx[k]), []).append((j, float(p2c_dat[k])))

    s_i32 = s_arr.astype(np.int32)
    s_pos_ok = pmi_sc_s > 0.0
    best_df = np.full(w_pmi.shape, np.iinfo(np.int32).max, dtype=np.int32)
    for eid, members in eid_members.items():
        if len(members) >= 2:
            d0 = int(doc_arr[members[0][0]])
            if any(int(doc_arr[j]) != d0 for j, _ in members[1:]):
                _accum_pmi_eid(
                    eid,
                    members,
                    c2p_ptr,
                    c2p_idx,
                    c2p_dat,
                    s_i32,
                    s_pos_ok,
                    pmi_sc_s,
                    doc_arr,
                    w_pmi,
                    best_df,
                    pmi_best_eid,
                )


def extract_steered_pool_transitions(
    ops: DiffusionOperators,
    slice_pos: Sequence[int],
    doc_arr: _I32,
) -> tuple[_F64, _F64, _I32]:
    """Extract dense `(m, m)` citation and PMI transitions across `slice_pos` using steered operators."""
    m = len(slice_pos)
    if m == 0:
        return np.zeros((0, 0), dtype=np.float64), np.zeros((0, 0), dtype=np.float64), np.zeros((0, 0), dtype=np.int32)
    s_arr = np.asarray(slice_pos, dtype=np.intp)
    inv_m_s = ops.inv_m[s_arr].astype(np.float64)
    w_cite = np.zeros((m, m), dtype=np.float64)
    w_pmi = np.zeros((m, m), dtype=np.float64)
    pmi_best_eid = np.full((m, m), -1, dtype=np.int32)
    doc_to_idx: dict[int, list[int]] = {}
    for i in range(m):
        doc_to_idx.setdefault(int(doc_arr[i]), []).append(i)
    _extract_cite_transitions(ops, slice_pos, s_arr, inv_m_s, doc_to_idx, w_cite)
    _extract_pmi_transitions(ops, slice_pos, s_arr, doc_arr, inv_m_s, w_pmi, pmi_best_eid)
    return w_cite, w_pmi, pmi_best_eid


def _collect_mid_doc_targets(
    fi: _I32,
    fx: _I32,
    dc_ptr: _I32,
    dc_idx: _I32,
    doc_out_deg: _I32,
    in_pool_doc: _Bool,
    d_mid: int,
    max_hub: int,
) -> tuple[float, list[int]] | None:
    c0, c1 = int(dc_ptr[d_mid]), int(dc_ptr[d_mid + 1])
    if c1 <= c0 or (c1 - c0) > max_hub:
        return None
    out_total = int(doc_out_deg[d_mid])
    if out_total <= 0 or out_total > max_hub:
        return None
    dst_docs: list[int] = []
    for mc_idx in range(c0, c1):
        mc = int(dc_idx[mc_idx])
        for f_k in range(int(fi[mc]), int(fi[mc + 1])):
            d_dst = int(fx[f_k])
            if in_pool_doc[d_dst]:
                dst_docs.append(d_dst)
    return (0.5 / math.sqrt(float(out_total)), dst_docs) if dst_docs else None


def _add_kron_2hop_targets(
    a_kron: _F64,
    i_u: int,
    doc_u: int,
    inv_deg: float,
    dst_docs: Sequence[int],
    doc_to_local: Mapping[int, Sequence[int]],
) -> None:
    for d_dst in dst_docs:
        if d_dst == doc_u:
            continue
        targets = doc_to_local[d_dst]
        w_step = inv_deg / float(len(targets))
        for j_t in targets:
            a_kron[i_u, j_t] += w_step
            a_kron[j_t, i_u] += w_step


def _extract_kron_2hop_matrix(
    idx: RetrievalIndex,
    slice_pos: Sequence[int],
    doc_arr: _I32,
    doc_out_deg: _I32,
) -> _F64:
    m = len(slice_pos)
    a_2hop = np.zeros((m, m), dtype=np.float64)
    cg = idx.citation_graph
    if cg is None or m <= 1:
        return a_2hop

    nd = len(cg.dc_indptr) - 1
    in_pool_doc = np.zeros(nd, dtype=bool)
    doc_to_local: dict[int, list[int]] = {}
    for loc_i in range(m):
        d = int(doc_arr[loc_i])
        in_pool_doc[d] = True
        doc_to_local.setdefault(d, []).append(loc_i)

    fi, fx = cg.fi, cg.fx
    dc_ptr, dc_idx = cg.dc_indptr, cg.dc_indices
    max_hub = max(8, int(math.ceil(math.sqrt(max(1, nd)))))
    mid_cache: dict[int, tuple[float, list[int]] | None] = {}
    for i_u, pos_u in enumerate(slice_pos):
        doc_u = int(doc_arr[i_u])
        u0, u1 = int(fi[pos_u]), int(fi[pos_u + 1])
        inv_sqrt_deg_u = 1.0 / math.sqrt(float(max(1, u1 - u0)))
        for k_e in range(u0, u1):
            d_mid = int(fx[k_e])
            if in_pool_doc[d_mid]:
                continue
            if d_mid not in mid_cache:
                mid_cache[d_mid] = _collect_mid_doc_targets(
                    fi, fx, dc_ptr, dc_idx, doc_out_deg, in_pool_doc, d_mid, max_hub
                )
            if (cached := mid_cache[d_mid]) is not None:
                _add_kron_2hop_targets(a_2hop, i_u, doc_u, cached[0] * inv_sqrt_deg_u, cached[1], doc_to_local)
    return a_2hop


def _extract_kron_dual(
    idx: RetrievalIndex,
    slice_pos: Sequence[int],
    w_cite: _F64,
    w_pmi: _F64,
    doc_arr: _I32,
    doc_out_deg: _I32,
) -> tuple[_F64, _F64]:
    """Compute both combined `(w_cite + w_pmi)` and cite-only Kron conductance sharing the 2-hop Schur traversal."""
    a_2hop = _extract_kron_2hop_matrix(idx, slice_pos, doc_arr, doc_out_deg)
    w_all = w_cite + w_pmi
    ak_all = 0.5 * (w_all + w_all.T) + a_2hop
    ak_cite = 0.5 * (w_cite + w_cite.T) + a_2hop
    np.fill_diagonal(ak_all, 0.0)
    np.fill_diagonal(ak_cite, 0.0)
    return np.clip(ak_all, 0.0, 1.0), np.clip(ak_cite, 0.0, 1.0)


def _build_pool_lex_and_comb(
    idx: RetrievalIndex,
    slice_arr: NDArray[np.intp],
    m: int,
    e_sem_f16: _F64,
    lex_feats: Sequence[tuple[_I32, float]],
    sup_field_norm: _F32 | None,
    comb_rank_field: _F32 | None,
) -> tuple[NDArray[np.intp], _I32, list[tuple[list[int], _Bool, int, float]], _Bool | None, _F64]:
    s_i32 = slice_arr.astype(np.int32)
    s_ord = np.argsort(s_i32)
    s_sorted = s_i32[s_ord]
    e_lex_pool = np.zeros(m, dtype=np.float64)
    active_anc: list[tuple[list[int], _Bool, int, float]] = []
    for pts, w_idf in lex_feats:
        if pts.size > 0 and w_idf > 0.0 and (hits_arr := sorted_pos_intersection(pts, s_sorted, s_ord)).size > 0:
            mask_h = np.zeros(m, dtype=bool)
            mask_h[hits_arr] = True
            active_anc.append((sorted(hits_arr.tolist()), mask_h, int(pts.size), float(w_idf)))
            e_lex_pool[hits_arr] += float(w_idf)

    no_new_lex: _Bool | None = None
    if active_anc:
        anc_hit_m = np.vstack([mh for _, mh, _, _ in active_anc])
        no_new_lex = ~((~anc_hit_m[:, :, None]) & anc_hit_m[:, None, :]).any(axis=0)

    e_base_pool = e_sem_f16 + e_lex_pool
    e_base_max = max(float(e_base_pool.max()), 1e-8)
    if comb_rank_field is not None and comb_rank_field.shape[0] == idx.size:
        e_comb_norm = comb_rank_field[slice_arr].astype(np.float64)
    elif sup_field_norm is not None and sup_field_norm.shape[0] == idx.size:
        sfn_pool = sup_field_norm[slice_arr].astype(np.float64)
        sfn_norm = sfn_pool / max(float(sfn_pool.max()), 1e-8)
        e_comb_norm = (2.0 * (e_base_pool / e_base_max) + sfn_norm) / 3.0
    else:
        e_comb_norm = e_base_pool / e_base_max
    return s_ord, s_sorted, active_anc, no_new_lex, e_comb_norm


def _build_forest_context(
    idx: RetrievalIndex,
    slice_pos: Sequence[int],
    q_hat: _F32,
    vec_cache: Mapping[int, _F32],
    lex_feats: Sequence[tuple[_I32, float]],
    *,
    n_eff: int,
    sup_field_norm: _F32 | None,
    comb_rank_field: _F32 | None,
    include_wiki: bool,
    nonwiki_mask: _Bool,
) -> _ForestContext:
    m = len(slice_pos)
    b_cnt, masks, scale_ib = _bucket_config(idx.dim)
    d_eff_val = max(2.0, float(idx.d_eff))
    slice_arr = np.asarray(slice_pos, dtype=np.intp)
    if include_wiki:
        elig_mask_local = np.ones(m, dtype=bool)
        elig_local = list(range(m))
    else:
        elig_mask_local = nonwiki_mask[slice_arr]
        elig_local = np.flatnonzero(elig_mask_local).tolist()
        if not elig_local:
            elig_local = list(range(m))
            elig_mask_local = np.ones(m, dtype=bool)

    u_ctx = np.vstack([vec_cache[int(p)] for p in slice_pos]).astype(np.float32, copy=False)
    if not bool(np.all(np.isfinite(u_ctx))):
        raise YawRuntimeError("CONSISTENCY_ERROR", "Non-finite pool vectors during fit_explanatory_forest.")
    cos_f16_pool = np.clip((u_ctx @ q_hat).astype(np.float64), -TANGENT_COS_CLIP, TANGENT_COS_CLIP)
    e_sem_f16 = hilbert_proj_nats(cos_f16_pool, d_eff_val)

    s_ord, s_sorted, active_anc, no_new_lex, e_comb_norm = _build_pool_lex_and_comb(
        idx, slice_arr, m, e_sem_f16, lex_feats, sup_field_norm, comb_rank_field
    )
    doc_arr = idx.path_idx[slice_arr].astype(np.int32)
    same_doc = doc_arr[:, None] == doc_arr[None, :]
    return _ForestContext(
        m=m,
        n_eff_val=n_eff,
        d_eff_val=d_eff_val,
        tau_null=1.0 / math.sqrt(d_eff_val),
        ln_n=math.log(float(n_eff) + 1.0),
        b_cnt=b_cnt,
        masks=masks,
        scale_ib=scale_ib,
        slice_arr=slice_arr,
        s_ord=s_ord,
        s_sorted=s_sorted,
        elig_mask_local=elig_mask_local,
        elig_local=elig_local,
        doc_arr=doc_arr,
        same_doc=same_doc,
        u_ctx=u_ctx,
        e_comb_norm=e_comb_norm,
        active_anc=active_anc,
        no_new_lex=no_new_lex,
    )


def _extract_hyper_pool_edges(
    hyper_edges: Sequence[HyperEdge],
    ctx: _ForestContext,
) -> tuple[list[tuple[str, list[int], float, float]], _F64]:
    m = ctx.m
    a_hyper_pool = np.zeros((m, m), dtype=np.float64)
    if not hyper_edges:
        return [], a_hyper_pool
    hyper_pool_edges: list[tuple[str, list[int], float, float]] = []
    for t_h, pts_h, w_h, s_h in hyper_edges:
        if (hits_h := sorted_pos_intersection(pts_h, ctx.s_sorted, ctx.s_ord)).size == 0:
            continue
        if len({int(d) for d in ctx.doc_arr[hits_h].tolist()}) >= 2:
            hyper_pool_edges.append((t_h, sorted(hits_h.tolist()), w_h, s_h))
            w_edge = min(1.0, (w_h / ctx.ln_n) * (s_h * s_h))
            a_hyper_pool[hits_h[:, None], hits_h] += w_edge
    np.fill_diagonal(a_hyper_pool, 0.0)
    a_hyper_pool = np.where(ctx.same_doc, 0.0, np.clip(a_hyper_pool, 0.0, 1.0))
    return hyper_pool_edges, a_hyper_pool


# Dense z/s (40.2% mean weight across 228 dev Q) carry the 8-block AG(3,2) OOB CV substrate (d_b=96
# dims/block for D=768). Global Parseval SNR (sum(0)) beats per-block 96-dim SNR (lower variance;
# P5a/P5c falsified), and binary ddk sheaf erasure keeps moderate-conductance multi-hop bridges
# that continuous ddk weights eroded (Stage 4 falsification).
def _build_f5_z_channels(
    idx: RetrievalIndex,
    ctx: _ForestContext,
    q32: _F32,
    tree_arr: NDArray[np.intp],
    ddk: _F64,
    head_d: int,
    d_b: int,
    min_mt: int,
) -> tuple[_F64, _F64, _F64, _F64, float, float, float, float, _F64]:
    assert idx.rotator is not None
    mt, b_cnt = len(tree_arr), ctx.b_cnt
    rot_all = rotate_vectors(idx.rotator, np.vstack([q32[None, :], ctx.u_ctx[tree_arr]]))
    q_rot, z_ctx = rot_all[0], rot_all[1:]

    zc_b32 = z_ctx[:, :head_d].reshape(mt, b_cnt, d_b).transpose(1, 0, 2)
    qb_v32 = q_rot[:head_d].reshape(b_cnt, d_b)
    qbn2 = np.maximum(np.sum(qb_v32 * qb_v32, axis=1), 1e-12).astype(np.float64)
    gz_p = (zc_b32 @ zc_b32.transpose(0, 2, 1)).astype(np.float64)
    qz_p = (zc_b32 @ qb_v32[:, :, None])[:, :, 0].astype(np.float64)
    gz_s = gz_p - ddk[None, :, :] * np.maximum(
        0.0, gz_p - (qz_p[:, :, None] * qz_p[:, None, :]) * (1.0 / qbn2)[:, None, None]
    )
    qq_z = float(np.dot(q_rot[:head_d], q_rot[:head_d]))
    w_z = max(
        0.0,
        1.0
        - ((float(gz_p.sum(0).trace()) * qq_z) / (2.0 * ctx.d_eff_val))
        / max(float(np.sum(np.maximum(0.0, qz_p.sum(0)) ** 2)), 1e-30),
    )

    mu_p = z_ctx.mean(0)
    mn = float(np.linalg.norm(mu_p))
    if mn > 1e-8 and mt >= min_mt:
        mu_p /= np.float32(mn)
        z_loc = z_ctx - (z_ctx @ mu_p)[:, None] * mu_p[None, :]
        z_loc /= np.maximum(np.linalg.norm(z_loc, axis=1, keepdims=True), 1e-8)
        q_loc = q_rot - np.float32(float(np.dot(q_rot, mu_p))) * mu_p
        zs_b32 = z_loc[:, :head_d].reshape(mt, b_cnt, d_b).transpose(1, 0, 2)
        qs_v32 = q_loc[:head_d].reshape(b_cnt, d_b)
        qsn2 = np.maximum(np.sum(qs_v32 * qs_v32, axis=1), 1e-12).astype(np.float64)
        gs_b = (zs_b32 @ zs_b32.transpose(0, 2, 1)).astype(np.float64)
        qs_b = (zs_b32 @ qs_v32[:, :, None])[:, :, 0].astype(np.float64)
        gs_b = gs_b - ddk[None, :, :] * np.maximum(
            0.0, gs_b - (qs_b[:, :, None] * qs_b[:, None, :]) * (1.0 / qsn2)[:, None, None]
        )
        qq_s = float(np.dot(q_loc[:head_d], q_loc[:head_d]))
        w_s = max(
            0.0,
            1.0
            - ((float(gs_b.sum(0).trace()) * qq_s) / (2.0 * ctx.d_eff_val))
            / max(float(np.sum(np.maximum(0.0, qs_b.sum(0)) ** 2)), 1e-30),
        )
    else:
        gs_b, qs_b, qq_s, w_s = gz_p, qz_p, 0.0, 0.0
    return gz_s, qz_p, gs_b, qs_b, qq_z, w_z, qq_s, w_s, gz_p


# Low-rank discrete channels (few active lexical anchors) are pre-divided by b_cnt (Parseval
# scaling so g_b.sum(0) matches g_c_ref) and [None, :, :]-shared across all 8 Walsh blocks: disjoint
# block splitting drops OOB support on unique exact anchors, breaking T12 and wiki30 R@5 (Sprint P5a).
def _build_f5_lex_channel(
    ctx: _ForestContext,
    tree_map: Mapping[int, int],
    mt: int,
    b_cnt: int,
) -> tuple[_F64, _F64, float, float]:
    w_l = qq_l = 0.0
    g_ls = np.zeros((mt, mt), dtype=np.float64)
    q_ls = np.zeros(mt, dtype=np.float64)
    if not ctx.active_anc:
        return g_ls, q_ls, w_l, qq_l
    sa = [(ht, da, wa) for h, _, da, wa in ctx.active_anc if (ht := [tree_map[x] for x in h if x in tree_map])]
    if (ws := sum(w for _, _, w in sa)) <= 1e-8:
        return g_ls, q_ls, w_l, qq_l
    lnull = 0.0
    for ht, da, wa in sa:
        lq2 = wa / ws
        lnull += mt * lq2 * (float(da) / float(ctx.n_eff_val))
        wn = lq2 / float(b_cnt)
        q_ls[ht] += wn
        ha = np.asarray(ht, dtype=np.intp)
        g_ls[ha[:, None], ha] += wn
    w_l = max(0.0, 1.0 - lnull / max(float(np.sum(np.maximum(0.0, b_cnt * q_ls) ** 2)), 1e-30))
    if w_l > 0.0:
        qq_l = 1.0
        n_act_l = max(1, int(np.count_nonzero(np.diag(g_ls) > 1e-12)))
        md = (float(g_ls.trace()) * float(b_cnt)) / float(n_act_l)
        if md > 1e-12:
            sc_l = 1.0 / md
            g_ls *= sc_l
            q_ls *= math.sqrt(sc_l)
    return g_ls, q_ls, w_l, qq_l


# wb = I + ak_wb_sub with q_gr = g_gr @ sfn_t anchors Graph to Stage-II sfn_t as a smooth diagonal
# prior when citations are sparse. w_g's 2 * d_eff_val denominator is load-bearing (pg ~ 0.26):
# mt/Frobenius rescaling crushed pg (0.2598 -> 0.1873/0.1729), regressing R@5 and T4 (40-arm P4b);
# rotating wb across 8 blocks left ~11 cols/half-space (35x variance vs z/s), collapsing mean_k (P5a).
def _build_f5_graph_channel(
    ctx: _ForestContext,
    tree_arr: NDArray[np.intp],
    ak_wb_sub: _F64,
    sup_field_norm: _F32 | None,
    rt: int,
    mt: int,
    b_cnt: int,
) -> tuple[_F64, _F64, float, float]:
    wb = np.eye(mt, dtype=np.float64) + ak_wb_sub
    wb /= np.maximum(np.linalg.norm(wb, axis=1, keepdims=True), 1e-12)
    g_gr = (wb @ wb.T) / float(b_cnt)
    if sup_field_norm is not None:
        sfn_t = np.maximum(0.0, sup_field_norm[ctx.slice_arr[tree_arr]].astype(np.float64))
        sfn_t /= max(math.sqrt(float(sfn_t @ sfn_t)), 1e-12)
        q_gr = g_gr @ sfn_t
    else:
        e_gr = np.zeros(mt, dtype=np.float64)
        e_gr[rt] = 1.0
        q_gr = g_gr @ e_gr
    w_g = max(
        0.0,
        1.0
        - (float(g_gr.trace()) * float(b_cnt) / (2.0 * ctx.d_eff_val))
        / max(float(np.sum(np.maximum(0.0, b_cnt * q_gr) ** 2)), 1e-30),
    )
    return g_gr, q_gr, w_g, (1.0 if w_g > 0.0 else 0.0)


# Discrete pool hyperedges share the same / b_cnt Parseval scaling and [None, :, :] broadcast as
# Lex to prevent IB/OOB support dropout (P5a). Unweighted hm @ hm.T beats 1/|e| and symmetric
# Zhou hypergraph scaling on real-corpus R@5 (Sprint P4 falsification).
def _build_f5_hyper_channel(
    ctx: _ForestContext,
    hp_e: Sequence[tuple[str, list[int], float, float]],
    tree_map: Mapping[int, int],
    mt: int,
    b_cnt: int,
) -> tuple[_F64, _F64, float, float]:
    w_h = qq_h = 0.0
    g_hyp = np.zeros((mt, mt), dtype=np.float64)
    q_hyp = np.zeros(mt, dtype=np.float64)
    if not hp_e:
        return g_hyp, q_hyp, w_h, qq_h
    ch_l: list[_F64] = []
    qhv: list[float] = []
    for _, hh, whc, sh in hp_e:
        if ht := [tree_map[x] for x in hh if x in tree_map]:
            cv = np.zeros(mt, dtype=np.float64)
            cv[ht] = math.sqrt(whc)
            ch_l.append(cv)
            qhv.append(math.sqrt(whc) * sh)
    if not ch_l:
        return g_hyp, q_hyp, w_h, qq_h
    hr = np.column_stack(ch_l)
    rm = max(1.0, float(np.linalg.norm(hr, axis=1).max()))
    hm = hr / rm
    qv_h = np.asarray(qhv, dtype=np.float64) / rm
    if (qhn := math.sqrt(float(qv_h @ qv_h))) > 1e-8:
        g_hyp = (hm @ hm.T) / float(b_cnt)
        q_hyp = (hm @ qv_h) / float(b_cnt)
        denom_h = 2.0 * min(ctx.d_eff_val, max(2.0, float(hm.shape[1]) * math.log(float(mt))))
        w_h = max(
            0.0,
            1.0
            - ((float(g_hyp.trace()) * float(b_cnt) * qhn * qhn) / denom_h)
            / max(float(np.sum(np.maximum(0.0, b_cnt * q_hyp) ** 2)), 1e-30),
        )
        if w_h > 0.0:
            qq_h = qhn * qhn
    return g_hyp, q_hyp, w_h, qq_h


def _select_doc_basis_tree_idx(
    ctx: _ForestContext,
    tp: _F64,
    root_loc: int,
    m_tree: int,
) -> list[int]:
    elig_sorted = sorted(ctx.elig_local, key=lambda i: (-float(tp[i]), i))
    root_doc = int(ctx.doc_arr[root_loc])
    seen_docs: set[int] = set()
    first_pass: list[int] = []
    backfill_pass: list[int] = []
    for i in elig_sorted:
        d = int(ctx.doc_arr[i])
        if d == root_doc:
            if i == root_loc:
                seen_docs.add(d)
                first_pass.append(i)
            else:
                backfill_pass.append(i)
        elif d not in seen_docs:
            seen_docs.add(d)
            first_pass.append(i)
        else:
            backfill_pass.append(i)
    if len(first_pass) >= m_tree:
        tree_idx = first_pass[:m_tree]
        if root_loc not in tree_idx:
            tree_idx = [root_loc, *tree_idx[:-1]]
        return tree_idx
    return [*first_pass, *backfill_pass][:m_tree]


def _build_doc_maps(
    doc_arr: _I32,
    tree_idx: Sequence[int],
    nd_p: int,
    m: int,
) -> tuple[dict[int, int], dict[int, list[int]]]:
    if nd_p == m:
        return {}, {}
    doc_to_rep: dict[int, int] = {}
    for i in tree_idx:
        doc_to_rep.setdefault(int(doc_arr[i]), i)
    doc_to_pool_locs: dict[int, list[int]] = {}
    for i in range(m):
        doc_to_pool_locs.setdefault(int(doc_arr[i]), []).append(i)
    return doc_to_rep, doc_to_pool_locs


def _agg_anchor_mask(mh: _Bool, multi_docs: Sequence[tuple[int, Sequence[int]]]) -> _Bool:
    mh_agg = mh
    for rep_i, locs in multi_docs:
        if not bool(mh_agg[rep_i]) and bool(mh_agg[locs].any()):
            if mh_agg is mh:
                mh_agg = mh.copy()
            mh_agg[rep_i] = True
    return mh_agg


def _aggregate_doc_lexical_context(
    ctx: _ForestContext,
    nd_p: int,
    doc_to_rep: Mapping[int, int],
    doc_to_pool_locs: Mapping[int, Sequence[int]],
) -> _ForestContext:
    if nd_p == ctx.m or not ctx.active_anc:
        return ctx
    multi_docs = [(rep_i, locs) for d, rep_i in doc_to_rep.items() if len(locs := doc_to_pool_locs[d]) > 1]
    if not multi_docs:
        return ctx
    changed_any = False
    agg_active_anc: list[tuple[list[int], _Bool, int, float]] = []
    for h, mh, da, wa in ctx.active_anc:
        mh_agg = _agg_anchor_mask(mh, multi_docs)
        if mh_agg is not mh:
            changed_any = True
            agg_active_anc.append((np.flatnonzero(mh_agg).tolist(), mh_agg, da, wa))
        else:
            agg_active_anc.append((h, mh, da, wa))
    if not changed_any:
        return ctx
    anc_hit_m = np.vstack([mh for _, mh, _, _ in agg_active_anc])
    agg_no_new_lex = ~((~anc_hit_m[:, :, None]) & anc_hit_m[:, None, :]).any(axis=0)
    return replace(ctx, active_anc=agg_active_anc, no_new_lex=agg_no_new_lex)


def _pool_doc_matrix_max_sub(
    mat: _F64,
    inv_d: NDArray[np.intp],
    nd_p: int,
    tree_d: NDArray[np.intp],
    tree_arr: NDArray[np.intp],
) -> _F64:
    if nd_p == mat.shape[0]:
        return mat[tree_arr[:, None], tree_arr]
    row_max = np.zeros((nd_p, mat.shape[1]), dtype=np.float64)
    np.maximum.at(row_max, inv_d, mat)
    doc_mat = np.zeros((nd_p, nd_p), dtype=np.float64)
    np.maximum.at(doc_mat.T, inv_d, row_max.T)
    np.fill_diagonal(doc_mat, 0.0)
    return doc_mat[tree_d[:, None], tree_d]


def _project_hyper_edges(
    ctx: _ForestContext,
    hp_e: Sequence[tuple[str, list[int], float, float]],
    nd_p: int,
    doc_to_rep: Mapping[int, int],
) -> list[tuple[str, list[int], float, float]]:
    if not hp_e or nd_p == ctx.m:
        return list(hp_e)
    out: list[tuple[str, list[int], float, float]] = []
    for t_h, hh, w_h, s_h in hp_e:
        mapped = sorted({doc_to_rep[d] for x in hh if (d := int(ctx.doc_arr[x])) in doc_to_rep})
        if len(mapped) >= 2:
            out.append((t_h, mapped, w_h, s_h))
    return out


def _build_f5_superspace(
    idx: RetrievalIndex,
    ctx: _ForestContext,
    q32: _F32,
    ak: _F64,
    ak_cite: _F64,
    hp_e: Sequence[tuple[str, list[int], float, float]],
    a_hp: _F64,
    sup_field_norm: _F32 | None,
    include_wiki: bool,
    inv_d: NDArray[np.intp],
    nd_p: int,
) -> tuple[
    _ForestContext,
    dict[int, list[int]],
    list[int],
    NDArray[np.intp],
    int,
    _F64,
    _F64,
    _F64,
    _F64,
    _F64,
    _F64,
    float,
    float,
]:
    root_loc = int(
        (ctx.e_comb_norm if include_wiki else np.where(ctx.elig_mask_local, ctx.e_comb_norm, -1e30)).argmax()
    )
    tp = ctx.e_comb_norm + 0.5 * np.sqrt(ak[root_loc])
    b_cnt = ctx.b_cnt
    min_mt = 2 * b_cnt
    m_tree = min(len(ctx.elig_local), max(min_mt, math.ceil(2.5 * ctx.ln_n)))
    tree_idx = _select_doc_basis_tree_idx(ctx, tp, root_loc, m_tree)
    mt = len(tree_idx)
    tree_arr = np.asarray(tree_idx, dtype=np.intp)
    tree_map = {o: loc for loc, o in enumerate(tree_idx)}
    rt = tree_map[root_loc]

    doc_to_rep, doc_to_pool_locs = _build_doc_maps(ctx.doc_arr, tree_idx, nd_p, ctx.m)
    ctx_eff = _aggregate_doc_lexical_context(ctx, nd_p, doc_to_rep, doc_to_pool_locs)
    tree_d = inv_d[tree_arr]

    head_d = (idx.dim // b_cnt) * b_cnt
    d_b = head_d // b_cnt
    ak_sub = _pool_doc_matrix_max_sub(ak, inv_d, nd_p, tree_d, tree_arr)
    ak_wb_sub = _pool_doc_matrix_max_sub(ak_cite, inv_d, nd_p, tree_d, tree_arr)
    hp_e_eff = _project_hyper_edges(ctx_eff, hp_e, nd_p, doc_to_rep)
    # Adding hp_sub to both ak_sub (ddk/ul_t/k_sym) and ak_wb_sub (Graph) alongside g_hyp is
    # load-bearing: decoupling across h1..h4 dropped wiki30 top_none AllGold up to -0.2000 and
    # triggered super-additive -0.0201 dev R@2 collapse with w_g rescaling (40-arm P4b factorial).
    if hp_e_eff:
        hp_sub = _pool_doc_matrix_max_sub(a_hp, inv_d, nd_p, tree_d, tree_arr)
        ak_sub = np.clip(ak_sub + hp_sub, 0.0, 1.0)
        ak_wb_sub = np.clip(ak_wb_sub + hp_sub, 0.0, 1.0)
    ddk = np.where(ctx_eff.same_doc[tree_arr[:, None], tree_arr], 0.0, (ak_sub > 1e-4).astype(np.float64))

    gz_s, qz_p, gs_b, qs_b, qq_z, w_z, qq_s, w_s, gz_p = _build_f5_z_channels(
        idx, ctx_eff, q32, tree_arr, ddk, head_d, d_b, min_mt
    )
    g_ls, q_ls, w_l, qq_l = _build_f5_lex_channel(ctx_eff, tree_map, mt, b_cnt)
    g_gr, q_gr, w_g, qq_g = _build_f5_graph_channel(ctx_eff, tree_arr, ak_wb_sub, sup_field_norm, rt, mt, b_cnt)
    g_hyp, q_hyp, w_h, qq_h = _build_f5_hyper_channel(ctx_eff, hp_e_eff, tree_map, mt, b_cnt)

    # Hybrid 8-block tensor: dense z/s (~40% weight) drive AG(3,2) OOB CV (G_ib != G_oob), while
    # [None, :, :]-shared discrete Lex/Graph/Hyper (~60% weight, pre-divided by b_cnt) act as shared
    # structural bolt-on Grams stabilizing NNLS so g_b.sum(0) preserves the exact Parseval sum.
    wt = max(1e-12, w_z + w_s + w_l + w_g + w_h)
    pz, ps, pl, pg, ph = w_z / wt, w_s / wt, w_l / wt, w_g / wt, w_h / wt
    herf = pz * pz + ps * ps + pl * pl + pg * pg + ph * ph
    g_b = pz * gz_s + ps * gs_b + (pl * g_ls + pg * g_gr + ph * g_hyp)[None, :, :]
    q_b = pz * qz_p + ps * qs_b + (pl * q_ls + pg * q_gr + ph * q_hyp)[None, :]
    qq_sup = max(1e-8, pz * qq_z + ps * qq_s + pl * qq_l + pg * qq_g + ph * qq_h)
    return (
        ctx_eff,
        doc_to_pool_locs,
        tree_idx,
        tree_arr,
        rt,
        g_b,
        q_b,
        g_b.sum(0),
        q_b.sum(0),
        gz_p,
        ak_sub,
        herf,
        qq_sup,
    )


def _pick_tree_candidate(alive: _Bool, rf: _F64, ro: _F64, best_c: _F64) -> int | None:
    act = np.flatnonzero(alive)
    if act.size == 0:
        return None
    pf, po = rf[act], ro[act]
    ok = (pf > 1e-6) & (po > 1e-6)
    if not bool(ok.any()):
        return None
    sc = np.where(ok, pf * po * (1.0 + best_c[act]), -1.0)
    pick = int(np.argmax(sc))
    return int(act[pick]) if float(sc[pick]) > 0.0 else None


def _grow_rooted_ag32_tree(
    mt: int,
    c_other: NDArray[np.intp],
    g_ib: _F64,
    q_ib: _F64,
    g_oob: _F64,
    q_oob: _F64,
    not_dup_tree: _Bool,
    k_sym: _F64,
    thr_oob: float,
    max_k_tree: int,
    root_t: int,
    bufs: tuple[_F64, _F64, _F64, _F64, _F64, _F64],
    vote_cnt: _F64,
    w_sum: _F64,
    edge_votes: _F64,
) -> None:
    gf_buf, go_buf, gf_rows, go_rows, q_sub_f, q_sub_o = bufs
    s_nodes = [root_t]
    pars: dict[int, int] = {root_t: -1}
    gf_buf[0, 0], go_buf[0, 0] = g_ib[root_t, root_t], g_oob[root_t, root_t]
    gf_rows[0, :], go_rows[0, :] = g_ib[root_t, :], g_oob[root_t, :]
    q_sub_f[0], q_sub_o[0] = q_ib[root_t], q_oob[root_t]

    w0 = max(0.0, float(q_sub_f[0]) / max(float(gf_buf[0, 0]), 1e-8))
    w_cur = np.array([w0], dtype=np.float64)
    err_oob_rel = (w0 * w0) * float(go_buf[0, 0]) - 2.0 * w0 * float(q_sub_o[0])
    rf = q_ib - w0 * gf_rows[0, :]
    ro = q_oob - w0 * go_rows[0, :]
    best_par = np.where(not_dup_tree[root_t, :] & (k_sym[root_t, :] > 0.0), root_t, -1)
    best_c = np.where(best_par >= 0, k_sym[root_t, :], 0.0)
    alive = np.zeros(mt, dtype=bool)
    alive[c_other] = True
    alive &= not_dup_tree[root_t, :] | (k_sym[root_t, :] > 0.0)

    while len(s_nodes) < max_k_tree and bool(alive.any()):
        bv = _pick_tree_candidate(alive, rf, ro, best_c)
        if bv is None:
            break
        k_c = len(s_nodes)
        gf_buf[k_c, :k_c] = gf_buf[:k_c, k_c] = gf_rows[:k_c, bv]
        gf_buf[k_c, k_c] = g_ib[bv, bv]
        go_buf[k_c, :k_c] = go_buf[:k_c, k_c] = go_rows[:k_c, bv]
        go_buf[k_c, k_c] = g_oob[bv, bv]
        q_sub_f[k_c], q_sub_o[k_c] = q_ib[bv], q_oob[bv]
        k_n = k_c + 1
        w_new = solve_gram_nnls_fast(gf_buf[:k_n, :k_n], q_sub_f[:k_n])
        # Zero NNLS weight skips only the candidate (continue), whereas failing thr_oob stops tree
        # growth (break): changing break to continue gave 0.0000 recall delta while inflating dev
        # mean_k (10.42 -> 10.63) and OOB rejections/tree (0.1078 -> 0.2033) in the 40-arm P4b factorial.
        if float(w_new[-1]) <= 1e-8:
            alive[bv] = False
            continue
        err_new_rel = float(w_new @ go_buf[:k_n, :k_n] @ w_new - 2.0 * float(q_sub_o[:k_n] @ w_new))
        if err_oob_rel - err_new_rel <= thr_oob:
            break
        s_nodes.append(bv)
        pars[bv] = int(best_par[bv])
        gf_rows[k_c, :], go_rows[k_c, :] = g_ib[bv, :], g_oob[bv, :]
        w_cur, err_oob_rel = w_new, err_new_rel
        alive[bv] = False
        alive &= not_dup_tree[bv, :] | (k_sym[bv, :] > 0.0)
        rf = q_ib - w_cur @ gf_rows[:k_n, :]
        ro = q_oob - w_cur @ go_rows[:k_n, :]
        better = not_dup_tree[bv, :] & (k_sym[bv, :] > best_c)
        best_par = np.where(better, bv, best_par)
        best_c = np.where(better, k_sym[bv, :], best_c)

    for k_i, node in enumerate(s_nodes):
        if float(w_cur[k_i]) > 1e-8 or node == root_t:
            vote_cnt[node] += 1.0
            w_sum[node] += float(w_cur[k_i])
            if (pu := pars[node]) >= 0:
                edge_votes[pu, node] += 1.0


def _find_consensus_parent(
    v: int,
    cons_nodes: Sequence[int],
    not_dup_tree: _Bool,
    edge_votes: _F64,
    k_sym: _F64,
    vote_frac: _F64,
    root_t: int,
) -> int:
    best_u, best_ev = -1, 0.0
    for u in cons_nodes:
        if u != v and bool(not_dup_tree[u, v]) and (ev := float(edge_votes[u, v])) > best_ev:
            best_ev, best_u = ev, u
    if best_u >= 0:
        return best_u
    for u in cons_nodes:
        if (
            u != v
            and bool(not_dup_tree[u, v])
            and (c_uv := float(k_sym[u, v])) > best_ev
            and (u == root_t or float(vote_frac[u]) > float(vote_frac[v]))
        ):
            best_ev, best_u = c_uv, u
    return best_u


def _assemble_consensus_parents(
    cons_nodes: list[int],
    not_dup_tree: _Bool,
    edge_votes: _F64,
    k_sym: _F64,
    vote_frac: _F64,
    mean_w: _F64,
    root_t: int,
) -> tuple[list[int], dict[int, int]]:
    cons_parents: dict[int, int] = {root_t: -1}
    for v in cons_nodes[1:]:
        cons_parents[v] = _find_consensus_parent(v, cons_nodes, not_dup_tree, edge_votes, k_sym, vote_frac, root_t)
    safe_nodes: list[int] = [root_t]
    safe_parents: dict[int, int] = {root_t: -1}
    rem_c = sorted(cons_nodes[1:], key=lambda i: (-float(vote_frac[i]), -float(mean_w[i]), i))
    while rem_c:
        progressed = False
        for v in list(rem_c):
            if (pv := cons_parents[v]) < 0 or pv in safe_parents:
                safe_nodes.append(v)
                safe_parents[v] = pv
                rem_c.remove(v)
                progressed = True
        if not progressed:
            v = rem_c.pop(0)
            safe_nodes.append(v)
            safe_parents[v] = -1
    return safe_nodes, safe_parents


def _topo_weight_order(
    active_nodes: Sequence[int],
    parents: Mapping[int, int],
    w_by_node: Mapping[int, float],
    comb_field: _F32,
    tree_arr_pool: NDArray[np.intp],
    chunk_ids: NDArray[np.int64],
    *,
    root_t: int,
) -> list[int]:
    active_set = set(active_nodes)
    ordered = [root_t]
    emitted = {root_t}
    rem = [n for n in active_nodes if n != root_t]
    while rem:
        ready = [n for n in rem if (par := parents.get(n, -1)) < 0 or par in emitted or par not in active_set]
        if not ready:
            ready = rem
        best = max(
            ready,
            key=lambda v: (
                w_by_node.get(v, 0.0),
                float(comb_field[int(tree_arr_pool[v])]),
                -int(chunk_ids[int(tree_arr_pool[v])]),
            ),
        )
        ordered.append(best)
        emitted.add(best)
        rem.remove(best)
    return ordered


def _ag32_dup_mask(ctx: _ForestContext, tree_arr: NDArray[np.intp], gz_p: _F64, ak_sub: _F64) -> tuple[_Bool, _Bool]:
    mt = len(tree_arr)
    eye_mt = np.eye(mt, dtype=bool)
    ul_t = (ak_sub <= 1e-4) & (~eye_mt)
    same_doc_t = ctx.same_doc[tree_arr[:, None], tree_arr] & (~eye_mt)
    tree_docs = ctx.doc_arr[tree_arr]
    has_multi_docs_t = bool(tree_docs.size > 0 and (tree_docs != tree_docs[0]).any())
    no_new_t = ctx.no_new_lex[tree_arr[:, None], tree_arr] if ctx.no_new_lex is not None else True
    dup_cos = (gz_p.sum(0) >= 1.0 - ctx.tau_null) & ul_t & no_new_t
    not_dup = (~dup_cos) & (~same_doc_t if has_multi_docs_t else True) & (~eye_mt)
    return ul_t, not_dup


def _dedup_consensus_by_doc(
    cn: list[int],
    rt: int,
    doc_arr: _I32,
    tree_arr: NDArray[np.intp],
    vf_t: _F64,
    mw_t: _F64,
) -> list[int]:
    tree_docs = doc_arr[tree_arr]
    has_multi_docs = bool(tree_docs.size > 0 and (tree_docs != tree_docs[0]).any())
    if not has_multi_docs or len(cn) <= 1 or len({int(tree_docs[n]) for n in cn}) == len(cn):
        return cn
    root_doc = int(tree_docs[rt])
    best_by_doc: dict[int, int] = {root_doc: rt}
    for n in cn:
        if n == rt or (d := int(tree_docs[n])) == root_doc:
            continue
        prev = best_by_doc.get(d)
        if prev is None or (float(vf_t[n]), float(mw_t[n]), -n) > (float(vf_t[prev]), float(mw_t[prev]), -prev):
            best_by_doc[d] = n
    kept = set(best_by_doc.values())
    return [n for n in cn if n in kept]


def _run_rooted_ag32_forest(
    idx: RetrievalIndex,
    ctx: _ForestContext,
    slice_pos: Sequence[int],
    q32: _F32,
    tree_arr: NDArray[np.intp],
    rt: int,
    g_b: _F64,
    q_b: _F64,
    g_tot: _F64,
    q_tot: _F64,
    gz_p: _F64,
    ak_sub: _F64,
    herf: float,
    qq_sup: float,
    seed: int,
) -> tuple[_F64, _F64, list[int], dict[int, int], dict[int, float]]:
    mt, b_cnt = len(tree_arr), ctx.b_cnt
    ul_t, not_dup = _ag32_dup_mask(ctx, tree_arr, gz_p, ak_sub)
    k_sym = ak_sub.copy()
    np.fill_diagonal(k_sym, 0.0)

    n_trees = int(ctx.masks.shape[0])
    use_anti = b_cnt == 8 and n_trees == 14
    cid_mix = sum((i + 1) * int(idx.chunk_ids[int(p)]) for i, p in enumerate(slice_pos)) & 0xFFFFFFFF
    q_mix = int(abs(float(q32[: min(8, q32.size)].sum())) * 1e6) & 0xFFFFFFFF
    rng = np.random.default_rng((seed ^ cid_mix ^ q_mix) & 0xFFFFFFFF)
    ot = np.asarray([i for i in range(mt) if i != rt], dtype=np.intp)
    m_sub = (
        max(2, min(int(ot.size), int(math.ceil(_SUBSAMPLE_FRAC * float(ot.size))))) if ot.size >= 2 else int(ot.size)
    )
    ec = np.zeros(mt, dtype=np.float64)
    vc = np.zeros(mt, dtype=np.float64)
    ws_v = np.zeros(mt, dtype=np.float64)
    ev = np.zeros((mt, mt), dtype=np.float64)
    thr_oob = max(1e-7, (herf * qq_sup) / float(max(1, mt * mt)))
    mk = min(mt, max(4, math.ceil(2.0 * math.log(max(2.0, float(mt))))))
    bufs = (np.empty((mk, mk)), np.empty((mk, mk)), np.empty((mk, mt)), np.empty((mk, mt)), np.empty(mk), np.empty(mk))
    g_tc = np.where(ul_t & (g_tot < 0.0), 0.0, g_tot)
    prev: tuple[NDArray[np.intp], _F64, _F64, _F64, _F64] | None = None
    for ti in range(n_trees):
        if use_anti and ti % 2 == 1 and prev is not None:
            co, gi, qi, go, qo = prev[0], prev[3], prev[4], prev[1], prev[2]
        else:
            co = np.sort(rng.choice(ot, size=m_sub, replace=False)) if m_sub < ot.size else ot
            ibl = ctx.masks[ti]
            gs_ib = g_b[ibl].sum(0)
            qs_ib = q_b[ibl].sum(0)
            gir, qi = gs_ib * ctx.scale_ib, qs_ib * ctx.scale_ib
            gor = (g_tot - gs_ib) * ctx.scale_ib if b_cnt > 1 else gir
            qo = (q_tot - qs_ib) * ctx.scale_ib if b_cnt > 1 else qi
            gi = np.where(ul_t & (gir < 0.0), 0.0, gir)
            go = np.where(ul_t & (gor < 0.0), 0.0, gor)
            prev = (co, gi, qi, go, qo)
        ec[rt] += 1.0
        ec[co] += 1.0
        _grow_rooted_ag32_tree(mt, co, gi, qi, go, qo, not_dup, k_sym, thr_oob, mk, rt, bufs, vc, ws_v, ev)

    vf_t = np.where(ec > 0.0, vc / np.maximum(ec, 1.0), 0.0)
    mw_t = np.where(ec > 0.0, ws_v / np.maximum(ec, 1.0), 0.0)
    cn = [rt, *[i for i in range(mt) if i != rt and vf_t[i] >= 0.5]]
    cn = _dedup_consensus_by_doc(cn, rt, ctx.doc_arr, tree_arr, vf_t, mw_t)
    sn, sp = _assemble_consensus_parents(cn, not_dup, ev, k_sym, vf_t, mw_t, rt)
    wf = solve_gram_nnls_fast(g_tc[np.ix_(sn, sn)], q_tot[sn])
    wbn = {n: float(wf[k]) for k, n in enumerate(sn)}
    wbn[rt] = max(wbn.get(rt, 0.0), 1e-6)
    act = [n for n in sn if n == rt or wbn.get(n, 0.0) > 1e-8]
    return vf_t, mw_t, act, sp, wbn


def _hrss_edge_payload(
    idx: RetrievalIndex,
    slice_pos: Sequence[int],
    u_loc: int,
    v_loc: int,
    w_cite: _F64,
    w_pmi: _F64,
    pmi_best_eid: _I32,
) -> _LinkTuple | None:
    src_cid = int(idx.chunk_ids[slice_pos[u_loc]])
    dst_cid = int(idx.chunk_ids[slice_pos[v_loc]])
    if w_cite[u_loc, v_loc] >= w_pmi[u_loc, v_loc] and w_cite[u_loc, v_loc] > 0.0:
        return ("cite", src_cid, dst_cid, "")
    if (
        w_pmi[u_loc, v_loc] > 0.0
        and (eid := int(pmi_best_eid[u_loc, v_loc])) >= 0
        and (cg := idx.citation_graph) is not None
        and eid < len(cg.pmi_terms)
        and (label := sanitize_slip_label(cg.pmi_terms[eid]))
    ):
        return ("pmi", src_cid, dst_cid, label)
    return None


def _hrss_doc_edge_payload(
    idx: RetrievalIndex,
    slice_pos: Sequence[int],
    doc_arr: _I32,
    doc_to_pool_locs: Mapping[int, Sequence[int]],
    u_loc: int,
    v_loc: int,
    w_cite: _F64,
    w_pmi: _F64,
    pmi_best_eid: _I32,
) -> _LinkTuple | None:
    doc_u, doc_v = int(doc_arr[u_loc]), int(doc_arr[v_loc])
    if doc_u == doc_v:
        return None
    u_locs, v_locs = doc_to_pool_locs[doc_u], doc_to_pool_locs[doc_v]
    if len(u_locs) == 1 and len(v_locs) == 1:
        return _hrss_edge_payload(idx, slice_pos, u_loc, v_loc, w_cite, w_pmi, pmi_best_eid)
    src_cid = int(idx.chunk_ids[slice_pos[u_loc]])
    dst_cid = int(idx.chunk_ids[slice_pos[v_loc]])
    c_max = float(w_cite[np.ix_(u_locs, v_locs)].max())
    p_max = float(w_pmi[np.ix_(u_locs, v_locs)].max())
    if c_max >= p_max and c_max > 0.0:
        return ("cite", src_cid, dst_cid, "")
    if p_max <= 0.0 or (cg := idx.citation_graph) is None:
        return None
    sub_eid = pmi_best_eid[np.ix_(u_locs, v_locs)]
    if not (cand_eids := sub_eid[sub_eid >= 0].tolist()):
        return None
    pmi_indptr = cg.pmi_indptr
    for eid in sorted(set(cand_eids), key=lambda e: (int(pmi_indptr[e + 1] - pmi_indptr[e]), int(e))):
        if eid < len(cg.pmi_terms) and (label := sanitize_slip_label(cg.pmi_terms[eid])):
            return ("pmi", src_cid, dst_cid, label)
    return None


def _collect_forest_links(
    idx: RetrievalIndex,
    slice_pos: Sequence[int],
    doc_arr: _I32,
    nd_p: int,
    doc_to_pool_locs: Mapping[int, Sequence[int]],
    tree_idx: Sequence[int],
    sel_t: Sequence[int],
    sel_set: set[int],
    sp: Mapping[int, int],
    w_cite: _F64,
    w_pmi: _F64,
    pmi_eid: _I32,
) -> tuple[_LinkTuple, ...]:
    links: list[_LinkTuple] = []
    m = len(slice_pos)
    for vt in sel_t:
        if (ut := sp.get(vt, -1)) < 0 or ut not in sel_set:
            continue
        u_loc, v_loc = tree_idx[ut], tree_idx[vt]
        payload = (
            _hrss_edge_payload(idx, slice_pos, u_loc, v_loc, w_cite, w_pmi, pmi_eid)
            if nd_p == m
            else _hrss_doc_edge_payload(idx, slice_pos, doc_arr, doc_to_pool_locs, u_loc, v_loc, w_cite, w_pmi, pmi_eid)
        )
        if payload is not None:
            links.append(payload)
    return tuple(links)


def _build_forest_tail_pos(
    ctx: _ForestContext,
    exp_local: Sequence[int],
    exp_set: set[int],
    tree_arr: NDArray[np.intp],
    vf_t: _F64,
    mw_t: _F64,
) -> tuple[int, ...]:
    vf_m = np.zeros(ctx.m, dtype=np.float64)
    mw_m = np.zeros(ctx.m, dtype=np.float64)
    vf_m[tree_arr] = vf_t
    mw_m[tree_arr] = mw_t
    rem_e = sorted(
        [i for i in ctx.elig_local if i not in exp_set],
        key=lambda i: (-float(vf_m[i]), -float(mw_m[i]), -float(ctx.e_comb_norm[i]), i),
    )
    sd = {int(ctx.doc_arr[i]) for i in exp_local}
    tdl: list[int] = []
    tdu: list[int] = []
    for i in rem_e:
        di = int(ctx.doc_arr[i])
        if di not in sd:
            sd.add(di)
            tdl.append(i)
        else:
            tdu.append(i)
    return (*tdl, *tdu, *[i for i in range(ctx.m) if i not in exp_set and not ctx.elig_mask_local[i]])


def fit_explanatory_forest(
    idx: RetrievalIndex,
    slice_pos: Sequence[int],
    q_hat: _F32,
    vec_cache: Mapping[int, _F32],
    lex_feats: Sequence[tuple[_I32, float]],
    steered_ops: DiffusionOperators,
    *,
    n_eff: int | None = None,
    sup_field_norm: _F32 | None = None,
    comb_rank_field: _F32 | None = None,
    hyper_edges: Sequence[HyperEdge] = (),
    top_k: int | None = None,
    include_wiki: bool = False,
    seed: int = 0,
) -> ExplanatoryForest:
    """Fit parameter-free 14-tree AG(3,2) conical NNLS forest on `slice_pos`."""
    m = len(slice_pos)
    if m == 0:
        return ExplanatoryForest((), 0, True, (), ())
    q32 = np.asarray(q_hat, dtype=np.float32).ravel()
    if idx.rotator is None or q32.shape[0] != idx.dim or not bool(np.all(np.isfinite(q32))):
        raise YawRuntimeError("CONSISTENCY_ERROR", "Non-finite query vector during fit_explanatory_forest.")
    if m == 1:
        p0 = int(slice_pos[0])
        if p0 in vec_cache and not bool(np.all(np.isfinite(vec_cache[p0]))):
            raise YawRuntimeError("CONSISTENCY_ERROR", "Non-finite pool vector during fit_explanatory_forest.")
        return ExplanatoryForest((p0,), 1, True, (), ())

    n_eff_val = idx.size if n_eff is None else max(1, int(n_eff))
    nonwiki_mask = resolve_nonwiki_mask(idx)
    doc_out_deg = resolve_doc_out_deg(idx)
    ctx = _build_forest_context(
        idx,
        slice_pos,
        q32,
        vec_cache,
        lex_feats,
        n_eff=n_eff_val,
        sup_field_norm=sup_field_norm,
        comb_rank_field=comb_rank_field,
        include_wiki=include_wiki,
        nonwiki_mask=nonwiki_mask,
    )
    w_cite, w_pmi, pmi_eid = extract_steered_pool_transitions(steered_ops, slice_pos, ctx.doc_arr)
    ak, ak_cite = _extract_kron_dual(idx, slice_pos, w_cite, w_pmi, ctx.doc_arr, doc_out_deg)
    hp_e, a_hp = _extract_hyper_pool_edges(hyper_edges, ctx)
    uniq_docs, inv_d = np.unique(ctx.doc_arr, return_inverse=True)
    nd_p = int(uniq_docs.size)
    (
        ctx_eff,
        doc_to_pool_locs,
        tree_idx,
        tree_arr,
        rt,
        g_b,
        q_b,
        g_tot,
        q_tot,
        gz_p,
        ak_sub,
        herf,
        qq_sup,
    ) = _build_f5_superspace(idx, ctx, q32, ak, ak_cite, hp_e, a_hp, sup_field_norm, include_wiki, inv_d, nd_p)
    vf_t, mw_t, act, sp, wbn = _run_rooted_ag32_forest(
        idx, ctx_eff, slice_pos, q32, tree_arr, rt, g_b, q_b, g_tot, q_tot, gz_p, ak_sub, herf, qq_sup, seed
    )
    comb_full = comb_rank_field if comb_rank_field is not None else np.zeros(idx.size, dtype=np.float32)
    ord_t = _topo_weight_order(act, sp, wbn, comb_full, ctx_eff.slice_arr[tree_arr], idx.chunk_ids, root_t=rt)
    k_cap = len(ctx_eff.elig_local) if top_k is None else max(1, min(int(top_k), len(ctx_eff.elig_local)))
    sel_t = ord_t[:k_cap]
    sel_set = set(sel_t)
    exp_local = [tree_idx[t] for t in sel_t]
    rem_cons_local = [tree_idx[t] for t in ord_t[k_cap:]]
    exp_set = set(exp_local) | set(rem_cons_local)
    tail_l = (
        *rem_cons_local,
        *_build_forest_tail_pos(ctx_eff, [*exp_local, *rem_cons_local], exp_set, tree_arr, vf_t, mw_t),
    )
    links = _collect_forest_links(
        idx, slice_pos, ctx_eff.doc_arr, nd_p, doc_to_pool_locs, tree_idx, sel_t, sel_set, sp, w_cite, w_pmi, pmi_eid
    )
    return ExplanatoryForest(
        selected_pos=tuple(int(slice_pos[i]) for i in exp_local),
        explanatory_k=len(exp_local),
        saturated=len(ord_t) <= k_cap and len(ord_t) < len(ctx_eff.elig_local),
        forest_links=links,
        tail_pos=tuple(int(slice_pos[i]) for i in tail_l),
    )
