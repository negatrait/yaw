"""1-bit SoA RaBitQ query preparation, tangent-steered cyclic diffusion, and greedy DPP reranking."""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy import special
from scipy.linalg import get_blas_funcs

from yaw.core import YawRuntimeError
from yaw.retrieval.db import decode_f16_batch, iter_sql_in_batches, validate_chunk_embedding_bytes
from yaw.retrieval.ivf import ivf_query_cosines
from yaw.retrieval.rabitq import (
    build_beta_nats_lut,
    compute_shannon_d_eff_from_gram,
    eval_signed_beta_nats_lut,
    grouped_softmax,
    parametric_null_nats_vec,
    rabitq_cosine_lut_positions,
    rabitq_dot_lut,
    rotate_vectors,
    transform_vectors,
)
from yaw.retrieval.types import IVF_MIN_CHUNKS, TANGENT_COS_CLIP, TANGENT_RHO_CLIP, DiffusionOperators, RetrievalIndex

_DGER: Any = get_blas_funcs("ger", dtype=np.float64)
_BETAINC: Any = special.betainc
_BETALN: Any = special.betaln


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
    """Compute unbiased 1-bit SoA RaBitQ cosines against all indexed chunks (or coarse IVF probes)."""
    if idx.ivf_index is not None:
        return ivf_query_cosines(idx.ivf_index, q_hat)[0]
    assert idx.rotator is not None
    q_rot = rotate_vectors(idx.rotator, q_hat)
    return (rabitq_dot_lut(idx.codes, q_rot, idx.dim) / np.maximum(idx.ip_norm, 1e-6)).astype(np.float32)


def _score_eligible_into(
    idx: RetrievalIndex,
    q_hat: NDArray[np.float32],
    elig: NDArray[np.bool_],
    out: NDArray[np.float32],
) -> None:
    assert idx.rotator is not None
    elig_pos = np.flatnonzero(elig)
    q_rot = rotate_vectors(idx.rotator, q_hat)
    out[elig_pos] = rabitq_cosine_lut_positions(idx.codes, idx.ip_norm, q_rot, idx.dim, elig_pos)


def compute_query_cosines_with_probed(
    idx: RetrievalIndex,
    q_hat: NDArray[np.float32],
    *,
    elig: NDArray[np.bool_] | None = None,
    n_eff: int | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.intp] | None]:
    """Compute dense cosines using coarse IVF when active, with exact filtered-subset fallback."""
    if idx.ivf_index is None:
        return compute_all_query_cosines(idx, q_hat), None
    n_eff_val = int(np.count_nonzero(elig)) if (elig is not None and n_eff is None) else n_eff
    if elig is not None and n_eff_val is not None and n_eff_val < idx.size:
        if n_eff_val < IVF_MIN_CHUNKS:
            out = np.zeros(idx.size, dtype=np.float32)
            _score_eligible_into(idx, q_hat, elig, out)
            return out, None
        out, valid_ids = ivf_query_cosines(idx.ivf_index, q_hat)
        elig_valid = valid_ids[elig[valid_ids]]
        if int(elig_valid.size) < min(50, n_eff_val):
            out.fill(0.0)
            _score_eligible_into(idx, q_hat, elig, out)
            return out, None
        out[~elig] = 0.0
        return out, elig_valid
    return ivf_query_cosines(idx.ivf_index, q_hat)


def backfill_probed_cosines(
    idx: RetrievalIndex,
    q_hat: NDArray[np.float32],
    all_q_cos: NDArray[np.float32],
    probed_ids: NDArray[np.intp],
    lex_feats: tuple[tuple[NDArray[np.int32], float], ...],
) -> NDArray[np.intp]:
    """Backfill exact 1-bit RaBitQ cosines for lexical/title-hit positions outside IVF probes."""
    if idx.rotator is None or not lex_feats:
        return probed_ids
    arrs = [arr.astype(np.intp, copy=False) for arr, _ in lex_feats if arr.size]
    if not arrs:
        return probed_ids
    lex_pos = np.unique(np.concatenate(arrs))
    missing = np.setdiff1d(lex_pos, probed_ids)
    if missing.size == 0:
        return probed_ids
    q_rot = rotate_vectors(idx.rotator, q_hat)
    all_q_cos[missing] = rabitq_cosine_lut_positions(idx.codes, idx.ip_norm, q_rot, idx.dim, missing)
    return np.concatenate((probed_ids, missing))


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
    assert ops.edge_f_cols is not None and ops.edge_c_ud is not None and ops.edge_inv_s_ud is not None
    assert ops.edge_fwd_indptr is not None and ops.edge_t_order is not None
    assert ops.edge_t_indptr is not None and ops.edge_t_indices is not None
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
        (w_fwd[ops.edge_t_order], ops.edge_t_indices, ops.edge_t_indptr), shape=(ops.edge_nd, n_size), copy=False
    )
    r_rev_q = sp.csr_array((w_rev, f_cols, ops.edge_fwd_indptr), shape=(n_size, ops.edge_nd), copy=False)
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


@dataclass(slots=True)
class _LexPursuitState:
    lex_b: NDArray[np.bool_]
    lex_w: NDArray[np.float64]
    total_lex: float
    uncov_nats: NDArray[np.float64]
    lex_u64_arr: NDArray[np.uint64]
    active_mask: int
    cov_arr: NDArray[np.bool_] | None
    saturated: bool
    cov_mask: int = 0
    cov_nats: float = 0.0


def _compute_1bit_gram(codes: NDArray[np.uint8], pool_arr: NDArray[np.intp], dim: int) -> NDArray[np.float64]:
    active_bytes = (dim + 7) // 8
    sub = np.ascontiguousarray(codes[:active_bytes, pool_arr].T, dtype=np.uint8)
    if (rem := dim % 8) != 0:
        sub[:, -1] &= np.uint8((1 << rem) - 1)
    s_b = np.bitwise_count(sub).sum(axis=1, dtype=np.float32) * np.float32(2.0)
    bits = np.unpackbits(sub, axis=1, bitorder="little")
    bits_f = (bits if bits.shape[1] == dim else bits[:, :dim]).astype(np.float32)
    bb = bits_f @ bits_f.T
    bb *= np.float32(4.0)
    bb -= s_b[:, None]
    bb -= s_b[None, :]
    bb += np.float32(dim)
    inv_sq = np.float32(1.0 / math.sqrt(dim))
    bb *= inv_sq * inv_sq
    return bb.astype(np.float64)


def _compute_pool_corroboration(v_f32: NDArray[np.float32], m: int, dim: int) -> NDArray[np.float64]:
    v_til = transform_vectors(v_f32, v_f32.mean(axis=0))
    v_til64 = v_til.astype(np.float64)
    g_til = v_til64 @ v_til64.T
    d_pool = compute_shannon_d_eff_from_gram(g_til, m, dim)
    i_cor = parametric_null_nats_vec(np.maximum(0.0, g_til[:, 0].clip(-1.0, 1.0)), d_pool)
    i_cor[0] = 0.0
    return i_cor


def _init_lex_pursuit(
    lex_mask: NDArray[np.bool_] | None, lex_weights: NDArray[np.float64] | None
) -> _LexPursuitState | None:
    if lex_mask is None or lex_weights is None or lex_weights.size == 0:
        return None
    lex_b, lex_w = np.asarray(lex_mask, dtype=np.bool_), np.asarray(lex_weights, dtype=np.float64)
    if not np.all(np.isfinite(lex_w)):
        raise YawRuntimeError("CONSISTENCY_ERROR", "Non-finite gain during rerank_twospace_orth.")
    total_lex, n_feat = float(lex_w.sum()), lex_w.size
    uncov_nats = lex_b.astype(np.float64) @ lex_w
    if n_feat <= 64:
        lex_u64_arr = lex_b.astype(np.uint64) @ (np.uint64(1) << np.arange(n_feat, dtype=np.uint64))
        active_mask = int(np.bitwise_or.reduce(lex_u64_arr))
        return _LexPursuitState(lex_b, lex_w, total_lex, uncov_nats, lex_u64_arr, active_mask, None, active_mask == 0)
    return _LexPursuitState(
        lex_b, lex_w, total_lex, uncov_nats, np.zeros(0, dtype=np.uint64), 0, np.zeros(n_feat, dtype=np.bool_), False
    )


def _advance_lex_pursuit(state: _LexPursuitState, best: int, *, update_uncov: bool) -> None:
    if state.saturated:
        return
    if state.cov_arr is None:
        if not (newly := int(state.lex_u64_arr[best]) & ~state.cov_mask):
            return
        state.cov_mask |= newly
        state.saturated = state.cov_mask == state.active_mask
        tmp = newly
        while tmp:
            lsb = tmp & -tmp
            bit = lsb.bit_length() - 1
            w_b = float(state.lex_w[bit])
            state.cov_nats += w_b
            if update_uncov and not state.saturated:
                state.uncov_nats[state.lex_b[:, bit]] -= w_b
            tmp ^= lsb
        if update_uncov and not state.saturated:
            uncov_mask = np.uint64(state.active_mask & ~state.cov_mask)
            state.uncov_nats[(state.lex_u64_arr & uncov_mask) == 0] = 0.0
            np.maximum(0.0, state.uncov_nats, out=state.uncov_nats)
        return
    newly_mask = state.lex_b[best] & ~state.cov_arr
    if not bool(newly_mask.any()):
        return
    state.cov_arr |= newly_mask
    state.cov_nats += float(state.lex_w[newly_mask].sum())
    uncov = ~state.cov_arr
    state.saturated = not bool(uncov.any())
    if not state.saturated and update_uncov:
        state.uncov_nats = state.lex_b[:, uncov].astype(np.float64) @ state.lex_w[uncov]


def _add_ortho_surprisal(
    c_vec: NDArray[np.float64],
    g_diag: NDArray[np.float64],
    alpha2: float,
    d_eff_f: float,
    n_q: int,
    i_part: NDArray[np.float64],
) -> None:
    if (alpha := math.sqrt(max(0.0, alpha2))) <= 1e-8:
        return
    cand_mask = (c_vec > 0.0) & (g_diag > 1e-12)
    if not cand_mask.any():
        return
    rho_sub = c_vec[cand_mask] / (np.sqrt(np.minimum(g_diag[cand_mask], 1.0)) * alpha)
    np.minimum(rho_sub, 1.0 - 1e-15, out=rho_sub)
    rho_sub *= rho_sub
    np.subtract(1.0, rho_sub, out=rho_sub)
    np.maximum(rho_sub, 1e-30, out=rho_sub)
    a_p = max(0.5, 0.5 * (max(2.0, d_eff_f - float(n_q)) - 1.0))
    p_two = _BETAINC(a_p, 0.5, rho_sub)
    if float(p_two.min()) <= 1e-300:
        low = p_two <= 1e-300
        vals = -np.log(np.maximum(p_two, 1e-300))
        vals[low] = -(a_p * np.log(rho_sub[low]) - math.log(a_p) - float(_BETALN(a_p, 0.5)))
        i_part[cand_mask] += alpha2 * vals
    else:
        np.log(p_two, out=p_two)
        p_two *= -alpha2
        np.maximum(p_two, 0.0, out=p_two)
        i_part[cand_mask] += p_two


def _rerank_k1_telemetry(
    pool: Sequence[int],
    k_sel: int,
    q64: NDArray[np.float64],
    alpha2: float,
    v_pool: NDArray[np.float32],
    lex_state: _LexPursuitState | None,
) -> tuple[list[int], float, float | None]:
    if k_sel <= 0:
        return [], alpha2, (0.0 if lex_state is not None and lex_state.total_lex > 0.0 else None)
    v0 = np.asarray(v_pool[0], dtype=np.float64).ravel()
    if (r0 := math.sqrt(max(0.0, float(v0 @ v0)))) > 1e-8:
        gamma = float(v0 @ q64) / r0
        alpha2 = max(0.0, alpha2 - gamma * gamma)
    cov_frac = (
        min(1.0, max(0.0, float(lex_state.lex_w[lex_state.lex_b[0]].sum()) / lex_state.total_lex))
        if lex_state is not None and lex_state.total_lex > 0.0
        else None
    )
    return [int(pool[0])], alpha2, cov_frac


def _step_1bit_chol_t(
    gram_1bit: NDArray[np.float64],
    chol_t: NDArray[np.float64],
    diags: NDArray[np.float64],
    col_1b: NDArray[np.float64],
    n_cols: int,
    best: int,
) -> int:
    if diags[best] <= 1e-14:
        return n_cols
    if n_cols > 0:
        np.dot(chol_t[:n_cols, best], chol_t[:n_cols], out=col_1b)
        np.subtract(gram_1bit[:, best], col_1b, out=col_1b)
    else:
        col_1b[:] = gram_1bit[:, best]
    col_1b *= 1.0 / math.sqrt(float(diags[best]))
    chol_t[n_cols] = col_1b
    col_1b *= col_1b
    diags -= col_1b
    np.maximum(0.0, diags, out=diags)
    return n_cols + 1


def _select_best_candidate(gains: NDArray[np.float64], cids: NDArray[np.int64]) -> int:
    best = int(gains.argmax())
    max_gain = float(gains[best])
    if not math.isfinite(max_gain):
        raise YawRuntimeError("CONSISTENCY_ERROR", "Non-finite gain during rerank_twospace_orth.")
    if int(np.count_nonzero(gains == max_gain)) > 1:
        cands = np.flatnonzero(gains == max_gain)
        return int(cands[np.argmin(cids[cands])])
    return best


def rerank_twospace_orth_with_telemetry(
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
) -> tuple[list[int], float, float | None]:
    """Run Schur-complement + uint64 bitmask two-space pursuit, returning `(selected, alpha_rem_sq, lex_cov_frac)`."""
    m = len(pool)
    k_sel = min(top_k, m)
    q64 = np.asarray(q_hat, dtype=np.float64).ravel()
    alpha2 = float(q64 @ q64)
    if not math.isfinite(alpha2) or (k_sel >= 1 and not np.all(np.isfinite(v_pool))):
        raise YawRuntimeError("CONSISTENCY_ERROR", "Non-finite vector input during rerank_twospace_orth.")
    lex_state = _init_lex_pursuit(lex_mask, lex_weights)
    if k_sel <= 1:
        return _rerank_k1_telemetry(pool, k_sel, q64, alpha2, v_pool, lex_state)

    pool_arr = np.asarray(pool, dtype=np.intp)
    v_f32 = np.asarray(v_pool, dtype=np.float32)
    v_64 = v_f32.astype(np.float64)
    g_mat = np.empty((m, m), dtype=np.float64, order="F")
    np.matmul(v_64, v_64.T, out=g_mat)
    g_diag = g_mat.diagonal().copy()
    c_vec = v_64 @ q64

    gram_1bit = _compute_1bit_gram(idx.codes, pool_arr, idx.dim)
    diags = np.ones(m, dtype=np.float64)
    chol_t = np.empty((k_sel, m), dtype=np.float64)
    i_cor = _compute_pool_corroboration(v_f32, m, idx.dim)
    log_p_avail = np.log(np.maximum(post[pool_arr].astype(np.float64), 1e-30))
    inv_t, cids, d_eff_f = 1.0 / max(float(t_path), 1e-12), idx.chunk_ids[pool_arr], float(idx.d_eff)

    n_cols = n_q = 0
    selected: list[int] = []
    i_part, gains = np.empty(m, dtype=np.float64), np.empty(m, dtype=np.float64)
    col_buf, col_1b = np.empty(m, dtype=np.float64), np.empty(m, dtype=np.float64)

    for step in range(k_sel):
        if step == 0:
            best = 0
        else:
            if lex_state is not None and not lex_state.saturated:
                i_part[:] = lex_state.uncov_nats
            else:
                i_part.fill(0.0)
            _add_ortho_surprisal(c_vec, g_diag, alpha2, d_eff_f, n_q, i_part)
            np.multiply(diags, i_cor, out=gains)
            np.maximum(gains, i_part, out=gains)
            gains *= inv_t
            gains += log_p_avail
            best = _select_best_candidate(gains, cids)

        g_diag[best] = -1.0
        log_p_avail[best] = -math.inf
        selected.append(int(pool[best]))

        more_steps = step + 1 < k_sel
        r_best = math.sqrt(max(0.0, float(g_mat[best, best])))
        if r_best > 1e-8:
            gamma = float(c_vec[best]) / r_best
            alpha2 = max(0.0, alpha2 - gamma * gamma)
            n_q += 1
            if more_steps:
                np.multiply(g_mat[:, best], 1.0 / r_best, out=col_buf)
                _DGER(-1.0, col_buf, col_buf, a=g_mat, overwrite_a=1)
                c_vec -= gamma * col_buf
                col_buf *= col_buf
                g_diag -= col_buf

        if lex_state is not None:
            _advance_lex_pursuit(lex_state, best, update_uncov=more_steps)
        if not more_steps:
            break
        n_cols = _step_1bit_chol_t(gram_1bit, chol_t, diags, col_1b, n_cols, best)

    has_lex = lex_state is not None and lex_state.total_lex > 0.0
    cov_frac = min(1.0, max(0.0, lex_state.cov_nats / lex_state.total_lex)) if has_lex and lex_state else None
    return selected, alpha2, cov_frac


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
    """Greedy C6a_ALPHA2 + KF1a_LEX_UNCOV two-space orthogonal-residual and uncovered-RSJ reranking."""
    res = rerank_twospace_orth_with_telemetry(
        idx,
        post,
        pool,
        q_hat=q_hat,
        v_pool=v_pool,
        top_k=top_k,
        t_path=t_path,
        lex_mask=lex_mask,
        lex_weights=lex_weights,
    )
    return res[0]
