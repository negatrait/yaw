"""4-bit IVF / <f2> query vector scoring and Beta-tangent-steered cyclic citation diffusion."""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from yaw.core import YawRuntimeError
from yaw.retrieval.geometry import (
    build_beta_nats_lut,
    eval_signed_beta_nats_lut,
    fetch_unit_vectors_batch,
    grouped_softmax,
    transform_vectors,
)
from yaw.retrieval.ivf import ivf_query_cosines, ivf_query_cosines_batch
from yaw.retrieval.types import (
    IVF_MIN_CHUNKS,
    RECALL_POOL_MIN,
    TANGENT_COS_CLIP,
    TANGENT_RHO_CLIP,
    CoarseIvfIndex,
    DiffusionOperators,
    RetrievalIndex,
)


def fetch_point_vectors(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    positions: Sequence[int] | NDArray[np.intp] | NDArray[np.int32],
    cache: dict[int, NDArray[np.float32]],
    *,
    strict: bool = True,
) -> None:
    """Load and normalize exact `<f2>` chunk embeddings for `positions` into `cache`."""
    missing = list(dict.fromkeys(int(p) for p in positions if int(p) not in cache))
    if not missing:
        return
    present_pos, unit = fetch_unit_vectors_batch(conn, idx.chunk_ids, missing, idx.mean_vec, strict=strict)
    for k, p in enumerate(present_pos):
        cache[p] = unit[k]


def prepare_query_vector(
    idx: RetrievalIndex,
    q_raw: NDArray[np.float32],
    *,
    exclude_vecs: NDArray[np.float32] | None = None,
) -> NDArray[np.float32]:
    """Validate, center, L2-normalize, and optionally orthogonally deflate query embeddings."""
    q = np.asarray(q_raw, dtype=np.float32).ravel()
    if q.shape[0] != idx.dim:
        raise YawRuntimeError("INVALID_INPUT", f"Query embedding dim {q.shape[0]} != index dim {idx.dim}")
    if not np.all(np.isfinite(q)):
        raise YawRuntimeError("INVALID_INPUT", "Query embedding must be finite and non-zero.")
    q64_raw = q.astype(np.float64)
    q_norm = float(np.linalg.norm(q64_raw))
    if not math.isfinite(q_norm) or q_norm <= 1e-12:
        raise YawRuntimeError("INVALID_INPUT", "Query embedding must be finite and non-zero.")
    q_unit = (q64_raw / q_norm).astype(np.float32)
    q_vec = transform_vectors(q_unit[None, :], idx.mean_vec)[0]
    if float(np.linalg.norm(q_vec)) <= 1e-12:
        q_vec = q_unit

    if exclude_vecs is not None and exclude_vecs.shape[0] > 0:
        u_mat, s_vals, _ = np.linalg.svd(exclude_vecs.T.astype(np.float64), full_matrices=False)
        keep = s_vals > 1e-8
        if np.any(keep):
            q_orth = u_mat[:, keep]
            q_res = q_vec.astype(np.float64) - q_orth @ (q_orth.T @ q_vec.astype(np.float64))
            res_norm = float(np.linalg.norm(q_res))
            if res_norm > 1e-8:
                q_vec = (q_res / res_norm).astype(np.float32)
    return q_vec


def compute_exact_cosines(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    q_mat: NDArray[np.float32],
    cache: dict[int, NDArray[np.float32]],
    positions: NDArray[np.intp],
    *,
    strict: bool = True,
) -> NDArray[np.float32]:
    """Score exact centered `<f2>` inner products over `positions` for `(R, dim)` rays."""
    is_1d = q_mat.ndim == 1
    rays = q_mat[None, :] if is_1d else q_mat
    n_rays = int(rays.shape[0])
    out = np.zeros((n_rays, idx.size), dtype=np.float32)
    if positions.size > 0 and n_rays > 0:
        fetch_point_vectors(conn, idx, positions, cache, strict=strict)
        present = [int(p) for p in positions if int(p) in cache]
        if present:
            unit = np.vstack([cache[p] for p in present])
            dots = np.clip(unit @ rays.T, -1.0, 1.0).astype(np.float32, copy=False)
            out[:, np.asarray(present, dtype=np.intp)] = dots.T
    return out[0] if is_1d else out


def _ivf_stage1_cosines(
    ivf_index: CoarseIvfIndex,
    q_hat: NDArray[np.float32],
    elig_mask: NDArray[np.bool_],
    n_eff_val: int,
    n: int,
) -> tuple[NDArray[np.float32], NDArray[np.intp]] | None:
    if q_hat.ndim == 2 and q_hat.shape[0] > 1:
        cos_mat, valid_list = ivf_query_cosines_batch(ivf_index, q_hat)
        merged = np.full(n, -np.inf, dtype=np.float32)
        nonempty: list[NDArray[np.intp]] = []
        for r, valid_r in enumerate(valid_list):
            if valid_r.size > 0:
                nonempty.append(valid_r)
                merged[valid_r] = np.maximum(merged[valid_r], cos_mat[r, valid_r])
        probed = np.unique(np.concatenate(nonempty)) if nonempty else np.zeros(0, dtype=np.intp)
        all_cos = np.where(np.isneginf(merged), np.float32(0.0), merged)
    else:
        q_1d = q_hat[0] if q_hat.ndim == 2 else q_hat
        all_cos, probed = ivf_query_cosines(ivf_index, q_1d)
    if n_eff_val >= n:
        return all_cos, probed
    elig_hits = int(np.count_nonzero(elig_mask[probed])) if probed.size > 0 else 0
    if elig_hits >= min(RECALL_POOL_MIN, n_eff_val):
        masked_cos = np.where(elig_mask, all_cos, np.float32(0.0))
        return masked_cos, probed[elig_mask[probed]]
    return None


def compute_stage1_cosines(
    conn: sqlite3.Connection | None,
    idx: RetrievalIndex,
    q_hat: NDArray[np.float32],
    cache: dict[int, NDArray[np.float32]],
    *,
    elig: NDArray[np.bool_] | None = None,
    n_eff: int | None = None,
    strict: bool = True,
) -> tuple[NDArray[np.float32], NDArray[np.intp] | None]:
    """Compute Stage I cosines via 4-bit IVF sidecar, falling back to `<f2>` on tiny/sparse filters."""
    if q_hat.ndim not in (1, 2) or (q_hat.ndim == 2 and q_hat.shape[0] == 0):
        raise YawRuntimeError("INVALID_INPUT", "Expected 1D or non-empty 2D query ray array.")
    n = idx.size
    if n == 0:
        return np.zeros(0, dtype=np.float32), None
    elig_mask = np.ones(n, dtype=bool) if elig is None else np.asarray(elig, dtype=bool).reshape(n)
    n_eff_val = n if elig is None else (int(np.count_nonzero(elig_mask)) if n_eff is None else int(n_eff))
    if n_eff_val == 0:
        return np.zeros(n, dtype=np.float32), np.zeros(0, dtype=np.intp)

    if (
        idx.ivf_index is not None
        and n_eff_val >= IVF_MIN_CHUNKS
        and (ivf_res := _ivf_stage1_cosines(idx.ivf_index, q_hat, elig_mask, n_eff_val, n)) is not None
    ):
        return ivf_res

    if conn is None:
        raise YawRuntimeError("CONSISTENCY_ERROR", "SQLite connection required for `<f2>` Stage I fallback.")
    elig_pos = np.arange(n, dtype=np.intp) if n_eff_val >= n else np.flatnonzero(elig_mask)
    cos_res = compute_exact_cosines(conn, idx, q_hat, cache, elig_pos, strict=strict)
    if cos_res.ndim == 2:
        cos_res = cos_res.max(axis=0).astype(np.float32, copy=False)
    return cos_res, elig_pos


def compute_ray_cosines(
    conn: sqlite3.Connection | None,
    idx: RetrievalIndex,
    rays: NDArray[np.float32],
    cache: dict[int, NDArray[np.float32]],
    *,
    elig: NDArray[np.bool_],
    n_eff: int,
    strict: bool = True,
) -> NDArray[np.float32]:
    """Score `(R, dim)` pursuit rays via batched 4-bit IVF or exact `<f2>` fallback."""
    n_rays = int(rays.shape[0])
    if n_rays == 0 or idx.size == 0 or n_eff == 0:
        return np.zeros((n_rays, idx.size), dtype=np.float32)
    all_elig = n_eff >= idx.size
    if idx.ivf_index is not None and n_eff >= IVF_MIN_CHUNKS:
        cos_mat, probed_list = ivf_query_cosines_batch(idx.ivf_index, rays)
        if all_elig:
            return cos_mat
        min_hits = min((int(np.count_nonzero(elig[pr])) if pr.size > 0 else 0) for pr in probed_list)
        if min_hits >= min(RECALL_POOL_MIN, n_eff):
            cos_mat[:, ~elig] = np.float32(0.0)
            return cos_mat
    if conn is None:
        raise YawRuntimeError("CONSISTENCY_ERROR", "SQLite connection required for `<f2>` ray cosine fallback.")
    elig_pos = np.arange(idx.size, dtype=np.intp) if all_elig else np.flatnonzero(elig)
    return compute_exact_cosines(conn, idx, rays, cache, elig_pos, strict=strict)


def apply_tangent_steer_ops(
    ops: DiffusionOperators,
    all_q_cos: NDArray[np.float32],
    d_eff: float,
    n_size: int,
    t_path: float,
    edge_lut: tuple[NDArray[np.float64], NDArray[np.float64], float] | None = None,
) -> DiffusionOperators:
    """Steer forward/reverse citation matrices with P3a probed-support Beta-tail tangent weights."""
    if (
        ops.d_own is None
        or ops.d_id_t is None
        or ops.edge_f_rows is None
        or ops.edge_f_rows.size == 0
        or ops.edge_f_cols is None
        or ops.edge_c_ud is None
        or ops.edge_inv_s_ud is None
        or ops.edge_fwd_indptr is None
        or ops.edge_t_order is None
        or ops.edge_t_indptr is None
        or ops.edge_t_indices is None
    ):
        return ops

    f_rows = ops.edge_f_rows
    f_cols = ops.edge_f_cols
    c_ud = ops.edge_c_ud.astype(np.float64, copy=False)
    inv_s_ud = ops.edge_inv_s_ud.astype(np.float64, copy=False)

    # P3a probed-support document alignment: normalize only over non-zero scored eligible
    # chunks so unprobed 0.0 IVF chunks never dilute c_qd on multi-chunk documents.
    scored_mask = (all_q_cos != 0.0).astype(np.float32)
    c_qd_raw = (ops.d_id_t @ all_q_cos) / np.maximum(ops.d_id_t @ scored_mask, np.float32(1.0))
    c_qd = np.clip(c_qd_raw.astype(np.float64), -TANGENT_COS_CLIP, TANGENT_COS_CLIP)
    c_qu = np.clip(all_q_cos.astype(np.float64), -TANGENT_COS_CLIP, TANGENT_COS_CLIP)
    inv_sq_u = 1.0 / np.sqrt(np.maximum(1e-6, 1.0 - c_qu * c_qu))
    inv_sq_d = 1.0 / np.sqrt(np.maximum(1e-6, 1.0 - c_qd * c_qd))

    cq_u = c_qu[f_rows]
    cq_d = c_qd[f_cols]
    rho_fwd = np.clip((cq_d - cq_u * c_ud) * (inv_sq_u[f_rows] * inv_s_ud), -TANGENT_RHO_CLIP, TANGENT_RHO_CLIP)
    rho_rev = np.clip((cq_u - cq_d * c_ud) * (inv_sq_d[f_cols] * inv_s_ud), -TANGENT_RHO_CLIP, TANGENT_RHO_CLIP)

    beta_lut, beta_lut_diff, beta_scale = (
        build_beta_nats_lut(max(2.0, float(d_eff) - 1.0)) if edge_lut is None else edge_lut
    )
    inv_t_path = 1.0 / max(float(t_path), 1e-12)
    logits_fwd = eval_signed_beta_nats_lut(rho_fwd, beta_lut, beta_lut_diff, beta_scale, inv_t_path)
    logits_rev = eval_signed_beta_nats_lut(rho_rev, beta_lut, beta_lut_diff, beta_scale, inv_t_path)
    w_fwd = grouped_softmax(f_rows, logits_fwd, n_size)
    w_rev = grouped_softmax(f_cols, logits_rev, ops.edge_nd)

    m_fwd_t_q = sp.csr_array(
        (w_fwd[ops.edge_t_order], ops.edge_t_indices, ops.edge_t_indptr),
        shape=(ops.edge_nd, n_size),
        copy=False,
    )
    r_rev_q = sp.csr_array(
        (w_rev, f_cols, ops.edge_fwd_indptr),
        shape=(n_size, ops.edge_nd),
        copy=False,
    )
    return replace(ops, m_fwd_t=m_fwd_t_q, r_rev=r_rev_q)


def apply_citation_step(
    ops: DiffusionOperators,
    x: NDArray[np.float32],
    el_f: NDArray[np.float32] | None,
    size: int,
) -> NDArray[np.float32]:
    """Execute one steered forward/reverse citation and centered PMI bipartite step."""
    xm = (x if el_f is None else x * el_f) * ops.inv_m
    y: NDArray[np.float32] | None = None
    if ops.d_own is not None and ops.m_fwd_t is not None and ops.r_rev is not None and ops.d_id_t is not None:
        y = (ops.d_own @ (ops.m_fwd_t @ xm)) + (ops.r_rev @ (ops.d_id_t @ xm))
    if ops.p2c is not None and ops.c2p_t is not None and ops.self_pmi is not None and ops.pmi_scale is not None:
        xp = xm * ops.pmi_scale
        pmi_y = (ops.p2c @ (ops.c2p_t @ xp)) - ops.self_pmi * xp
        np.maximum(pmi_y, np.float32(0.0), out=pmi_y)
        y = pmi_y if y is None else (y + pmi_y)
    if y is None:
        return np.zeros(size, dtype=np.float32)
    return y.astype(np.float32, copy=False) if el_f is None else (y * el_f).astype(np.float32, copy=False)


def diffuse_citation(
    ops: DiffusionOperators,
    a_init: NDArray[np.float32],
    l_vec: NDArray[np.float32],
    el_f: NDArray[np.float32] | None,
    n_eff: int,
) -> NDArray[np.float32]:
    """Run geometric-series tangent-steered cyclic diffusion gated by semantic likelihood."""
    if ops.d_own is not None and (ops.m_fwd_t is None or ops.r_rev is None or ops.d_id_t is None):
        raise YawRuntimeError("CONSISTENCY_ERROR", "DiffusionOperators missing steered citation matrices.")
    w = 0.5
    acc = w * a_init.astype(np.float64)
    if ops.d_own is None and ops.p2c is None:
        st = float(acc.sum())
        return (acc / st).astype(np.float32, copy=False) if st > 1e-15 else acc.astype(np.float32)
    w_stop = 1.0 / float(max(2, n_eff))
    l_pos = np.maximum(l_vec.astype(np.float32, copy=False), np.float32(0.0))
    l_buf = np.empty_like(l_pos)
    a_cur = a_init
    size = int(a_init.size)
    hop = 0
    while True:
        w *= 0.5
        hop += 1
        if w < w_stop:
            break
        step_vec = apply_citation_step(ops, a_cur, el_f, size)
        np.power(l_pos, np.float32(1.0 / float(hop + 1)), out=l_buf)
        raw = step_vec * l_buf
        s = float(raw.sum())
        if s <= 1e-12:
            break
        a_next = (raw / s).astype(np.float32, copy=False)
        acc += w * a_next
        if float(np.abs(a_next - a_cur).max()) <= 1e-9:
            acc += w * a_next
            break
        a_cur = a_next
    st = float(acc.sum())
    return (acc / st).astype(np.float32, copy=False) if st > 1e-15 else acc.astype(np.float32)
