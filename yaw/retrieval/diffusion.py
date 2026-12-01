"""1-bit SoA RaBitQ query preparation, tangent-steered cyclic diffusion, and greedy DPP reranking."""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from yaw.core import YawRuntimeError
from yaw.retrieval.db import decode_f16_batch, iter_sql_in_batches, validate_chunk_embedding_bytes
from yaw.retrieval.rabitq import (
    build_beta_nats_lut,
    compute_shannon_d_eff,
    eval_signed_beta_nats_lut,
    grouped_softmax,
    parametric_null_nats_vec,
    rabitq_dot_lut,
    rotate_vectors,
    transform_vectors,
    unpack_1bit_signed,
)
from yaw.retrieval.types import TANGENT_COS_CLIP, TANGENT_RHO_CLIP, DiffusionOperators, RetrievalIndex


def fetch_point_vectors(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    positions: Sequence[int],
    cache: dict[int, NDArray[np.float32]],
    *,
    strict: bool = True,
) -> None:
    """Load and normalize exact float16 chunk embeddings for `positions` into `cache`."""
    missing = list(dict.fromkeys(int(p) for p in positions if int(p) not in cache))
    if not missing:
        return
    missing_cids = [int(idx.chunk_ids[p]) for p in missing]
    fetched: dict[int, bytes] = {}
    for batch, ph in iter_sql_in_batches(missing_cids):
        for cid_val, blob in conn.execute(
            f"SELECT chunk_id, embedding_f16 FROM chunks WHERE chunk_id IN ({ph})",
            batch,
        ).fetchall():
            cid_int = int(cid_val)
            _, ebytes = validate_chunk_embedding_bytes(blob, cid_int, idx.dim)
            fetched[cid_int] = ebytes
    present_pos: list[int] = []
    buf = bytearray()
    for p, cid_int in zip(missing, missing_cids, strict=True):
        if (ebytes := fetched.get(cid_int)) is None:
            if strict:
                raise YawRuntimeError(
                    "CONSISTENCY_ERROR", f"Missing chunk_id={cid_int} in chunks table during point lookup."
                )
            continue
        present_pos.append(p)
        buf.extend(ebytes)
    if not present_pos:
        return
    mat = decode_f16_batch(buf, len(present_pos), idx.dim)
    unit = transform_vectors(mat, idx.mean_vec)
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
            q64 = q_vec.astype(np.float64)
            q_defl = q64 - q_orth @ (q_orth.T @ q64)
            d_norm = float(np.linalg.norm(q_defl))
            if d_norm > 1e-8:
                q_vec = (q_defl / d_norm).astype(np.float32)
    return q_vec


def compute_all_query_cosines(idx: RetrievalIndex, q_hat: NDArray[np.float32]) -> NDArray[np.float32]:
    """Compute unbiased 1-bit SoA RaBitQ cosines against all indexed chunks."""
    assert idx.rotator is not None
    q_rot = rotate_vectors(idx.rotator, q_hat)
    return (rabitq_dot_lut(idx.codes, q_rot, idx.dim) / np.maximum(idx.ip_norm, 1e-6)).astype(np.float32)


def apply_tangent_steer_ops(
    ops: DiffusionOperators,
    all_q_cos: NDArray[np.float32],
    d_eff: float,
    n_size: int,
    t_path: float,
) -> DiffusionOperators:
    """Rewire forward and reverse CSR transition weights using query-tangent partial correlations."""
    if ops.d_own is None or ops.edge_f_rows is None or ops.edge_f_rows.size == 0:
        return ops
    assert (
        ops.edge_f_cols is not None
        and ops.edge_c_ud is not None
        and ops.edge_inv_s_ud is not None
        and ops.edge_fwd_indptr is not None
        and ops.edge_t_order is not None
        and ops.edge_t_indptr is not None
        and ops.edge_t_indices is not None
    )
    f_rows = ops.edge_f_rows
    f_cols = ops.edge_f_cols
    c_ud = ops.edge_c_ud.astype(np.float64, copy=False)
    inv_s_ud = ops.edge_inv_s_ud.astype(np.float64, copy=False)
    c_qd = np.clip((ops.d_own.T @ all_q_cos).astype(np.float64), -TANGENT_COS_CLIP, TANGENT_COS_CLIP)
    c_qu = np.clip(all_q_cos.astype(np.float64), -TANGENT_COS_CLIP, TANGENT_COS_CLIP)
    inv_sq_u = 1.0 / np.sqrt(np.maximum(1e-6, 1.0 - c_qu * c_qu))
    inv_sq_d = 1.0 / np.sqrt(np.maximum(1e-6, 1.0 - c_qd * c_qd))
    cq_u = c_qu[f_rows]
    cq_d = c_qd[f_cols]
    rho_fwd = np.clip((cq_d - cq_u * c_ud) * (inv_sq_u[f_rows] * inv_s_ud), -TANGENT_RHO_CLIP, TANGENT_RHO_CLIP)
    rho_rev = np.clip((cq_u - cq_d * c_ud) * (inv_sq_d[f_cols] * inv_s_ud), -TANGENT_RHO_CLIP, TANGENT_RHO_CLIP)
    d_tan = max(2.0, d_eff - 1.0)
    if (
        ops.edge_beta_lut is not None
        and ops.edge_beta_lut_diff is not None
        and abs(ops.edge_beta_d_tan - d_tan) <= 1e-9
    ):
        beta_lut, beta_lut_diff, beta_scale = ops.edge_beta_lut, ops.edge_beta_lut_diff, ops.edge_beta_scale
    else:
        beta_lut, beta_lut_diff, beta_scale = build_beta_nats_lut(d_tan)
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
    """Execute one uniform-channel citation + non-self-loop PMI transition step."""
    xm = (x if el_f is None else x * el_f) * ops.inv_m
    y: NDArray[np.float32] | None = None
    if ops.d_own is not None:
        assert ops.m_fwd_t is not None and ops.r_rev is not None and ops.d_id_t is not None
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
    """Converged depth-tempered geometric-restart diffusion (rho_stop = 0.5, l_vec**(1/(h+1)))."""
    assert ops.d_own is None or (ops.m_fwd_t is not None and ops.r_rev is not None and ops.d_id_t is not None)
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


def _update_1bit_chol(
    gram: NDArray[np.float64],
    chol: NDArray[np.float64],
    diags: NDArray[np.float64],
    n_cols: int,
    best: int,
) -> tuple[NDArray[np.float64], int]:
    if diags[best] <= 1e-14:
        return diags, n_cols
    d_val = math.sqrt(float(diags[best]))
    proj = chol[:, :n_cols] @ chol[best, :n_cols] if n_cols > 0 else 0.0
    col = (gram[:, best] - proj) / d_val
    chol[:, n_cols] = col
    return np.maximum(0.0, diags - col * col), n_cols + 1


def _update_orth_basis(q_basis: NDArray[np.float64], n_q: int, vec: NDArray[np.float64]) -> int:
    u = vec.copy()
    if n_q > 0:
        q_cur = q_basis[:, :n_q]
        u = u - q_cur @ (q_cur.T @ u)
        u = u - q_cur @ (q_cur.T @ u)
    u_norm = math.sqrt(float(u @ u))
    if u_norm > 1e-8:
        q_basis[:, n_q] = u / u_norm
        return n_q + 1
    return n_q


def rerank_twospace_orth(
    idx: RetrievalIndex,
    post: NDArray[np.float32],
    pool: Sequence[int],
    *,
    q_hat: NDArray[np.float32],
    v_pool: NDArray[np.float32],
    top_k: int,
    t_path: float,
    lex_mask: NDArray[np.bool_] | None = None,
    lex_weights: NDArray[np.float64] | None = None,
) -> list[int]:
    """Greedy C6a_ALPHA2 + KF1a_LEX_UNCOV two-space orthogonal-residual and uncovered-RSJ reranking.

    `pool` (and aligned `v_pool`, `lex_mask`) must be ordered with the top posterior anchor at index 0.
    """
    m = len(pool)
    k_sel = min(top_k, m)
    if k_sel <= 1:
        return list(pool[:k_sel])
    pool_arr = np.asarray(pool, dtype=np.intp)
    v_f32 = np.asarray(v_pool, dtype=np.float32)
    v_64 = v_f32.astype(np.float64)
    q64 = np.asarray(q_hat, dtype=np.float64).ravel()
    dim = idx.dim

    x_bar = unpack_1bit_signed(idx.codes, pool, dim).astype(np.float64)
    gram = x_bar @ x_bar.T
    diags = np.ones(m, dtype=np.float64)
    chol = np.zeros((m, k_sel), dtype=np.float64)
    n_cols = 0

    v_til = transform_vectors(v_f32, np.mean(v_f32, axis=0))
    d_pool = compute_shannon_d_eff(v_til)
    v_til64 = v_til.astype(np.float64)
    ctil_1j = np.clip(v_til64 @ v_til64[0], -1.0, 1.0)
    i_cor = parametric_null_nats_vec(np.maximum(0.0, ctil_1j), d_pool)
    i_cor[0] = 0.0

    log_p = np.log(np.maximum(post[pool_arr].astype(np.float64), 1e-30))
    inv_t = 1.0 / max(float(t_path), 1e-12)
    cids = idx.chunk_ids[pool_arr]
    q_basis = np.zeros((dim, k_sel), dtype=np.float64)
    n_q = 0
    q_perp = q64.copy()
    v_perp = v_64.copy()
    avail = np.ones(m, dtype=bool)
    selected: list[int] = []
    if lex_mask is not None and lex_weights is not None and lex_weights.size > 0:
        lex_b: NDArray[np.bool_] | None = np.asarray(lex_mask, dtype=np.bool_)
        lex_w: NDArray[np.float64] | None = np.asarray(lex_weights, dtype=np.float64)
        cov: NDArray[np.bool_] | None = np.zeros(lex_w.size, dtype=np.bool_)
    else:
        lex_b = None
        lex_w = None
        cov = None

    for step in range(k_sel):
        if step == 0:
            best = 0
        else:
            r_i = np.sqrt(np.clip(np.sum(v_perp * v_perp, axis=1), 0.0, 1.0))
            alpha2 = float(q_perp @ q_perp)
            alpha = math.sqrt(max(0.0, alpha2))
            d_rem = max(2.0, float(idx.d_eff) - float(n_q))
            rho_p = np.zeros(m, dtype=np.float64)
            if alpha > 1e-8:
                valid = r_i > 1e-6
                if np.any(valid):
                    rho_p[valid] = np.clip((v_perp[valid] @ q_perp) / (np.maximum(r_i[valid], 1e-12) * alpha), 0.0, 1.0)
            i_part = alpha2 * parametric_null_nats_vec(rho_p, d_rem)
            if lex_b is not None and lex_w is not None and cov is not None and bool((uncov := ~cov).any()):
                i_part = i_part + (lex_b[:, uncov].astype(np.float64) @ lex_w[uncov])
            d1b = np.clip(diags, 0.0, 1.0)
            gains = np.where(avail, log_p + np.maximum(d1b * i_cor, i_part) * inv_t, -np.inf)
            max_gain = float(gains.max())
            if not math.isfinite(max_gain):
                raise YawRuntimeError("CONSISTENCY_ERROR", "Non-finite gain during rerank_twospace_orth.")
            cands = np.flatnonzero(gains == max_gain)
            if cands.size == 0:
                raise YawRuntimeError("CONSISTENCY_ERROR", "Non-finite gain during rerank_twospace_orth.")
            best = int(cands[0]) if cands.size == 1 else int(cands[np.argmin(cids[cands])])
        avail[best] = False
        selected.append(int(pool[best]))
        if step + 1 >= k_sel:
            break
        diags, n_cols = _update_1bit_chol(gram, chol, diags, n_cols, best)
        new_nq = _update_orth_basis(q_basis, n_q, v_64[best])
        if new_nq > n_q:
            u_new = q_basis[:, n_q]
            q_perp = q_perp - float(u_new @ q_perp) * u_new
            v_perp = v_perp - np.outer(v_perp @ u_new, u_new)
            n_q = new_nq
        if cov is not None and lex_b is not None:
            cov |= lex_b[best]
    return selected
