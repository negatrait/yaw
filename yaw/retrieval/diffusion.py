"""4-bit IVF / <f2> query vector scoring and Hilbert superspace diffusion."""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from yaw.core import YawRuntimeError
from yaw.retrieval.geometry import fetch_unit_vectors_batch, grouped_l1_normalize, transform_vectors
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


def _signed_tangent_weights(raw: NDArray[np.float64], half_deff: float) -> NDArray[np.float64]:
    out = np.ones(raw.shape, dtype=np.float64)
    if bool((nz := raw != 0.0).any()):
        r_nz = raw[nz]
        r_abs = np.minimum(np.abs(r_nz), TANGENT_RHO_CLIP)
        mi = -half_deff * np.log1p(-(r_abs * r_abs))
        mag = 1.0 + mi * mi
        out[nz] = np.where(r_nz > 0.0, mag, 1.0 / mag)
    return out


def apply_hilbert_steer_ops(
    ops: DiffusionOperators,
    all_q_cos: NDArray[np.float32],
    d_eff: float,
    n_size: int,
) -> DiffusionOperators:
    """Build tangent-steered forward and reverse citation operators using signed rational Hilbert energies."""
    if ops.d_own is None or ops.d_id_t is None or ops.edge_f_rows is None or ops.edge_f_rows.size == 0:
        return ops
    if ops.edge_f_cols is None or ops.edge_c_ud is None or ops.edge_inv_s_ud is None:
        return ops
    if (
        ops.edge_t_order is None
        or ops.edge_t_indices is None
        or ops.edge_t_indptr is None
        or ops.edge_fwd_indptr is None
    ):
        return ops

    f_rows = ops.edge_f_rows
    f_cols = ops.edge_f_cols
    c_ud = ops.edge_c_ud.astype(np.float64, copy=False)
    inv_s_ud = ops.edge_inv_s_ud.astype(np.float64, copy=False)

    scored_mask = (all_q_cos != 0.0).astype(np.float32)
    c_qd_raw = (ops.d_id_t @ all_q_cos) / np.maximum(ops.d_id_t @ scored_mask, np.float32(1.0))
    c_qd = np.clip(c_qd_raw.astype(np.float64), -TANGENT_COS_CLIP, TANGENT_COS_CLIP)
    c_qu = np.clip(all_q_cos.astype(np.float64), -TANGENT_COS_CLIP, TANGENT_COS_CLIP)
    inv_sq_u = 1.0 / np.sqrt(np.maximum(1e-6, 1.0 - c_qu * c_qu))
    inv_sq_d = 1.0 / np.sqrt(np.maximum(1e-6, 1.0 - c_qd * c_qd))

    cq_u = c_qu[f_rows]
    cq_d = c_qd[f_cols]
    half_deff = 0.5 * max(2.0, float(d_eff) - 1.0)
    e_fwd = _signed_tangent_weights((cq_d - cq_u * c_ud) * (inv_sq_u[f_rows] * inv_s_ud), half_deff)
    e_rev = _signed_tangent_weights((cq_u - cq_d * c_ud) * (inv_sq_d[f_cols] * inv_s_ud), half_deff)

    w_fwd = grouped_l1_normalize(e_fwd, f_rows, n_size).astype(np.float32, copy=False)
    w_rev = grouped_l1_normalize(e_rev, f_cols, ops.edge_nd).astype(np.float32, copy=False)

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


def apply_superspace_step(
    ops: DiffusionOperators,
    x_mat: NDArray[np.float32],
    el_f: NDArray[np.float32] | None,
    size: int,
) -> NDArray[np.float32]:
    """Execute one parallel multi-column SpMM step on `(N, M)` over citations + PMI."""
    xm = (x_mat if el_f is None else x_mat * el_f[:, None]) * ops.inv_m[:, None]
    y: NDArray[np.float32] | None = None
    if ops.d_own is not None and ops.m_fwd_t is not None and ops.r_rev is not None and ops.d_id_t is not None:
        y = (ops.d_own @ (ops.m_fwd_t @ xm)) + (ops.r_rev @ (ops.d_id_t @ xm))
    if ops.p2c is not None and ops.c2p_t is not None and ops.self_pmi is not None and ops.pmi_scale is not None:
        xp = xm * ops.pmi_scale[:, None]
        pmi_y = (ops.p2c @ (ops.c2p_t @ xp)) - ops.self_pmi[:, None] * xp
        np.maximum(pmi_y, np.float32(0.0), out=pmi_y)
        y = pmi_y if y is None else (y + pmi_y)
    if y is None:
        return np.zeros((size, x_mat.shape[1]), dtype=np.float32)
    return y.astype(np.float32, copy=False) if el_f is None else (y * el_f[:, None]).astype(np.float32, copy=False)


def _hop_gate(g_uniq: NDArray[np.float32], hop: int) -> NDArray[np.float32]:
    if hop == 1:
        return g_uniq
    if hop == 2:
        return np.cbrt(g_uniq * g_uniq)
    if hop == 3:
        return np.sqrt(g_uniq)
    return np.power(g_uniq, np.float32(2.0 / float(hop + 1)))


def transport_superspace_matrix(
    ops: DiffusionOperators,
    psi_0: NDArray[np.float32],
    gate_mat: NDArray[np.float32],
    el_f: NDArray[np.float32] | None,
    n_eff: int,
    *,
    n_rays: int | None = None,
) -> NDArray[np.float32]:
    """Transport `(N, 1 + R_q)` orthogonal Hilbert rays with L2 column norm and squared power gating."""
    size, n_cols = psi_0.shape
    psi_acc = np.zeros((size, n_cols), dtype=np.float32)
    psi_acc[:, 0] = np.float32(0.5) * psi_0[:, 0]
    if ops.d_own is None and ops.p2c is None:
        return psi_acc

    ln_n = math.log(max(2, n_eff) + 1.0)
    h_hops = max(2, int(math.ceil(math.log(max(math.e, ln_n)))))
    n_uniq = n_cols if n_rays is None else min(n_cols, 1 + n_rays)
    g_uniq = np.maximum(gate_mat[:, :n_uniq], np.float32(1e-12))
    psi_cur = psi_0.copy()
    w = 0.5
    for hop in range(1, h_hops + 1):
        w *= 0.5
        raw = apply_superspace_step(ops, psi_cur, el_f, size)
        if float(raw.max()) <= 1e-12:
            break
        g_u = _hop_gate(g_uniq, hop)
        raw[:, :n_uniq] *= g_u
        if n_cols > n_uniq:
            raw[:, n_uniq:] *= g_u[:, 0:1]
        col_norms = np.sqrt(np.einsum("ij,ij->j", raw, raw, dtype=np.float64))
        alive = col_norms > 1e-12
        if not bool(np.any(alive)):
            break
        safe_norms = np.where(alive, col_norms, 1.0).astype(np.float32)
        psi_next = (raw / safe_norms[None, :]) * alive.astype(np.float32)[None, :]
        psi_acc += np.float32(w) * psi_next
        psi_cur = psi_next
    return psi_acc
