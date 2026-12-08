"""Cellular Sheaf Explanatory Forest with 2-hop Kron closure and AG(3,2) Hadamard Biplane."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.linalg import hadamard
from scipy.optimize import nnls

from yaw.core import YawRuntimeError
from yaw.retrieval.geometry import rotate_vectors
from yaw.retrieval.types import DiffusionOperators, RetrievalIndex

type _F32 = NDArray[np.float32]
type _F64 = NDArray[np.float64]
type _Bool = NDArray[np.bool_]

_SUBSAMPLE_FRAC = 1.0 - math.exp(-1.0)
_N_BUCKETS = 8

# Exact 14-plane Antithetic Hadamard Biplane AG(3,2) over 8 buckets (7 origin planes + 7 parallel complements).
# Every bucket has exact inclusion frequency 7/14 = 0.5000 and pairwise overlap lambda = 3.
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
_HADAMARD_CACHE: dict[int, _F64] = {}


@dataclass(frozen=True, slots=True)
class SheafForestResult:
    """Topological consensus explanatory nodes and fitted weights returned by `run_sheaf_forest`."""

    selected_pos: tuple[int, ...]
    weights: tuple[float, ...]
    vote_frac: tuple[float, ...]


def _rademacher_hadamard(k_dim: int) -> _F64:
    p = _N_BUCKETS if k_dim <= _N_BUCKETS else (1 << math.ceil(math.log2(k_dim)))
    if (cached := _HADAMARD_CACHE.get(p)) is not None:
        return cached
    rng = np.random.default_rng(0x59415739 ^ p)
    signs = rng.choice((-1.0, 1.0), size=p)
    h_mat = (hadamard(p).astype(np.float64) / math.sqrt(float(p))) * signs[None, :]
    _HADAMARD_CACHE[p] = h_mat
    return h_mat


def _solve_full_psd_nnls(g_mat: _F64, c_vec: _F64) -> _F64:
    """Solve exact conic NNLS `min_{w >= 0} 0.5 w^T G w - c^T w` preserving Sheaf edge contractions."""
    k = g_mat.shape[0]
    g_reg = g_mat.copy()
    g_reg.flat[:: k + 1] += 1e-8
    if k == 1:
        return np.array([max(0.0, float(c_vec[0]) / max(float(g_reg[0, 0]), 1e-12))], dtype=np.float64)
    try:
        w_unc = np.linalg.solve(g_reg, c_vec)
        if float(w_unc.min()) >= 0.0:
            return w_unc
        l_mat = np.linalg.cholesky(g_reg)
        rhs = np.linalg.solve(l_mat, c_vec)
        w, _ = nnls(l_mat.T, rhs)
        return w
    except np.linalg.LinAlgError:
        evals, evecs = np.linalg.eigh(g_reg)
        evals = np.maximum(evals, 1e-6)
        r_mat = np.sqrt(evals)[:, None] * evecs.T
        rhs = (evecs.T @ c_vec) / np.sqrt(evals)
        w, _ = nnls(r_mat, rhs)
        return w


def _extract_kron_2hop(
    ops: DiffusionOperators,
    p_arr: NDArray[np.intp],
    y_step1: _F64,
    el_f: _F32 | None,
    m: int,
    *,
    has_cite: bool,
    has_pmi: bool,
) -> _F64:
    w_mid = y_step1.copy()
    w_mid[p_arr, :] = 0.0
    nz_rows = np.flatnonzero(np.any(w_mid > 1e-12, axis=1))
    if nz_rows.size == 0:
        return np.zeros((m, m), dtype=np.float64)

    w_mid_nz = w_mid[nz_rows, :] * ops.inv_m[nz_rows, None].astype(np.float64)
    if el_f is not None:
        w_mid_nz *= el_f[nz_rows, None].astype(np.float64)

    w_2hop = np.zeros((m, m), dtype=np.float64)
    if has_cite:
        assert ops.d_own is not None and ops.m_fwd_t is not None and ops.r_rev is not None and ops.d_id_t is not None
        f_doc2 = ops.m_fwd_t[:, nz_rows] @ w_mid_nz
        r_doc2 = ops.d_id_t[:, nz_rows] @ w_mid_nz
        w_2hop += ((ops.d_own[p_arr, :] @ f_doc2) + (ops.r_rev[p_arr, :] @ r_doc2)).T
    if has_pmi:
        assert ops.p2c is not None and ops.c2p_t is not None and ops.pmi_scale is not None
        xp2 = w_mid_nz * ops.pmi_scale[nz_rows, None].astype(np.float64)
        w_2hop += np.maximum(0.0, ops.p2c[p_arr, :] @ (ops.c2p_t[:, nz_rows] @ xp2)).T
    if el_f is not None:
        w_2hop *= el_f[None, p_arr].astype(np.float64)
    return w_2hop


def _compute_step1_out(
    ops: DiffusionOperators,
    p_arr: NDArray[np.intp],
    el_f: _F32 | None,
    n_total: int,
    *,
    has_cite: bool,
    has_pmi: bool,
) -> _F64:
    m = p_arr.size
    inv_m_p = ops.inv_m[p_arr].astype(np.float64)
    if el_f is not None:
        inv_m_p = inv_m_p * el_f[p_arr].astype(np.float64)

    y_step1 = np.zeros((n_total, m), dtype=np.float64)
    if has_cite:
        assert ops.d_own is not None and ops.m_fwd_t is not None and ops.r_rev is not None and ops.d_id_t is not None
        xm_sub = sp.csr_array((inv_m_p, (np.arange(m, dtype=np.int32), np.arange(m, dtype=np.int32))), shape=(m, m))
        y_step1 += (ops.d_own @ (ops.m_fwd_t[:, p_arr] @ xm_sub).tocsr()).toarray()
        y_step1 += (ops.r_rev @ (ops.d_id_t[:, p_arr] @ xm_sub).tocsr()).toarray()
    if has_pmi:
        assert ops.p2c is not None and ops.c2p_t is not None and ops.self_pmi is not None and ops.pmi_scale is not None
        xp_p = inv_m_p * ops.pmi_scale[p_arr].astype(np.float64)
        xp_sub = sp.csr_array((xp_p, (np.arange(m, dtype=np.int32), np.arange(m, dtype=np.int32))), shape=(m, m))
        pmi_mat = (ops.p2c @ (ops.c2p_t[:, p_arr] @ xp_sub)).toarray()
        pmi_mat[p_arr, np.arange(m)] -= ops.self_pmi[p_arr].astype(np.float64) * xp_p
        np.maximum(pmi_mat, 0.0, out=pmi_mat)
        y_step1 += pmi_mat
    if el_f is not None:
        y_step1 *= el_f[:, None].astype(np.float64)
    return y_step1


def extract_kron_pool_transitions(
    idx: RetrievalIndex,
    ops: DiffusionOperators,
    pool: Sequence[int],
    el_f: _F32 | None = None,
) -> _F64:
    """Compute exact 2-hop Schur/Kron-closed row-substochastic transition matrix `W_q^Kron` over `pool`."""
    m = len(pool)
    if m == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if ops.d_own is not None and (ops.m_fwd_t is None or ops.r_rev is None or ops.d_id_t is None):
        raise YawRuntimeError("CONSISTENCY_ERROR", "DiffusionOperators missing steered citation matrices.")
    has_cite = ops.d_own is not None and ops.m_fwd_t is not None and ops.r_rev is not None and ops.d_id_t is not None
    has_pmi = ops.p2c is not None and ops.c2p_t is not None and ops.self_pmi is not None and ops.pmi_scale is not None
    if not has_cite and not has_pmi:
        return np.zeros((m, m), dtype=np.float64)

    p_arr = np.asarray(pool, dtype=np.intp)
    y_step1 = _compute_step1_out(ops, p_arr, el_f, idx.size, has_cite=has_cite, has_pmi=has_pmi)
    w_kron = y_step1[p_arr, :].T.copy() + _extract_kron_2hop(
        ops, p_arr, y_step1, el_f, m, has_cite=has_cite, has_pmi=has_pmi
    )
    np.fill_diagonal(w_kron, 0.0)
    row_sums = w_kron.sum(axis=1)
    return np.where(row_sums[:, None] > 1.0, w_kron / np.maximum(row_sums[:, None], 1e-12), w_kron)


def _compute_sheaf_coeff(w_q: _F64) -> _F64:
    """Build symmetric doubly-substochastic `C_tilde` contraction matrix preserving diagonal isometry."""
    c_mat = 0.5 * (w_q + w_q.T)
    np.fill_diagonal(c_mat, 0.0)
    for _ in range(16):
        row_s = c_mat.sum(axis=1)
        if float(row_s.max()) <= 1.0 + 1e-9:
            break
        scale = 1.0 / np.sqrt(np.maximum(1.0, row_s))
        c_mat = (c_mat * scale[:, None]) * scale[None, :]
    c_row = np.minimum(1.0, c_mat.sum(axis=1))
    one_m_c = np.sqrt(np.maximum(0.0, 1.0 - c_row))
    coeff = np.outer(one_m_c, one_m_c) - c_mat
    np.fill_diagonal(coeff, 1.0)
    return coeff


def _compute_pythagorean_resolvent(w_q: _F64, cos_q: _F64, d_eff: float) -> tuple[_F64, _F64, _F64]:
    m = w_q.shape[0]
    eta = np.maximum(0.0, cos_q) ** 2
    gamma = np.minimum(1.0 - 1.0 / max(2.0, float(d_eff)), np.sqrt(np.maximum(0.0, 1.0 - eta)))
    op_mat = np.eye(m, dtype=np.float64) - gamma[:, None] * w_q
    try:
        k_py = np.maximum(0.0, np.linalg.solve(op_mat, np.eye(m, dtype=np.float64)))
    except np.linalg.LinAlgError:
        k_py = np.maximum(0.0, np.linalg.pinv(op_mat))
    psi = k_py / np.maximum(np.linalg.norm(k_py, axis=1, keepdims=True), 1e-12)
    k_sym = np.maximum(k_py, k_py.T)
    np.fill_diagonal(k_sym, 0.0)
    return k_py, psi, k_sym


def _extract_lex_anchors(z_rot: _F64, lex_b: _Bool, cos_q: _F64) -> _F64 | None:
    m = z_rot.shape[0]
    pos_cos = np.maximum(0.0, cos_q) + 1.0 / float(m)
    anchor_cols: list[_F64] = []
    for a in range(lex_b.shape[1]):
        mask_a = lex_b[:, a]
        if not bool(mask_a.any()):
            continue
        w_a = mask_a.astype(np.float64) * pos_cos
        mu = (w_a @ z_rot) / max(float(w_a.sum()), 1e-12)
        if np.linalg.norm(mu) > 1e-8:
            anchor_cols.append(mu)
    return np.column_stack(anchor_cols) if anchor_cols else None


def _slice_z_buckets(
    z_rot: _F64,
    z_q: _F64,
    lex_b: _Bool,
    cos_q: _F64,
    *,
    has_lex: bool,
) -> tuple[list[_F64], list[_F64], Sequence[_F64 | None]]:
    m, dim_z = z_rot.shape
    extra_z = _extract_lex_anchors(z_rot, lex_b, cos_q) if has_lex else None

    if dim_z >= _N_BUCKETS and dim_z % _N_BUCKETS == 0:
        b_sz = dim_z // _N_BUCKETS
        z_slices = [z_rot[:, b * b_sz : (b + 1) * b_sz] for b in range(_N_BUCKETS)]
        zq_slices = [z_q[b * b_sz : (b + 1) * b_sz] for b in range(_N_BUCKETS)]
        ex_slices: list[_F64 | None] = (
            [extra_z[b * b_sz : (b + 1) * b_sz, :] for b in range(_N_BUCKETS)]
            if extra_z is not None
            else [None] * _N_BUCKETS
        )
        return z_slices, zq_slices, ex_slices

    h_mat = _rademacher_hadamard(dim_z)
    p = h_mat.shape[0]
    zp, zqp = np.zeros((m, p), dtype=np.float64), np.zeros(p, dtype=np.float64)
    zp[:, :dim_z], zqp[:dim_z] = z_rot, z_q
    zh, zqh = zp @ h_mat.T, zqp @ h_mat.T
    z_slices = [zh[:, b::_N_BUCKETS] for b in range(_N_BUCKETS)]
    zq_slices = [zqh[b::_N_BUCKETS] for b in range(_N_BUCKETS)]
    if extra_z is None:
        return z_slices, zq_slices, [None] * _N_BUCKETS
    ep = np.zeros((p, extra_z.shape[1]), dtype=np.float64)
    ep[:dim_z, :] = extra_z
    eh = h_mat @ ep
    return z_slices, zq_slices, [eh[b::_N_BUCKETS, :] for b in range(_N_BUCKETS)]


def _bucket_z_sheaf(
    z_rot: _F64,
    z_q: _F64,
    lex_b: _Bool,
    cos_q: _F64,
    sheaf_coeff: _F64,
    s2: float,
    *,
    has_lex: bool,
) -> tuple[_F64, _F64]:
    m = z_rot.shape[0]
    z_slices, zq_slices, ex_slices = _slice_z_buckets(z_rot, z_q, lex_b, cos_q, has_lex=has_lex)
    gz_raw_b = np.empty((_N_BUCKETS, m, m), dtype=np.float64)
    gz_sheaf_b = np.empty((_N_BUCKETS, m, m), dtype=np.float64)
    for b in range(_N_BUCKETS):
        zb, zqb, exb = z_slices[b], zq_slices[b], ex_slices[b]
        cols = [zqb] + ([exb[:, c_i] for c_i in range(exb.shape[1])] if exb is not None else [])
        mb = np.column_stack(cols)
        if float(np.linalg.norm(mb)) > 1e-12:
            u_mat, s_vals, _ = np.linalg.svd(mb, full_matrices=False)
            keep = s_vals > 1e-8
            qb_orth = u_mat[:, keep] if bool(keep.any()) else u_mat[:, :1]
            gp = (zb @ qb_orth) @ (zb @ qb_orth).T
        else:
            gp = np.zeros((m, m), dtype=np.float64)
        gr = zb @ zb.T
        gz_raw_b[b] = gr * s2
        gz_sheaf_b[b] = (gp + sheaf_coeff * (gr - gp)) * s2
    return gz_raw_b, gz_sheaf_b


def _bucket_fwht_walk_sheaf(psi: _F64, psi_q: _F64, sheaf_coeff: _F64, s2: float) -> tuple[_F64, _F64]:
    m, k_dim = psi.shape
    h_mat = _rademacher_hadamard(k_dim)
    p = h_mat.shape[0]
    x_pad, q_pad = np.zeros((m, p), dtype=np.float64), np.zeros(p, dtype=np.float64)
    x_pad[:, :k_dim], q_pad[:k_dim] = psi, psi_q
    xh, qh = x_pad @ h_mat.T, q_pad @ h_mat.T
    gw_raw_b = np.empty((_N_BUCKETS, m, m), dtype=np.float64)
    gw_sheaf_b = np.empty((_N_BUCKETS, m, m), dtype=np.float64)
    for b in range(_N_BUCKETS):
        xb, q_b = xh[:, b::_N_BUCKETS], qh[b::_N_BUCKETS]
        g_raw = xb @ xb.T
        if (n_q := float(np.linalg.norm(q_b))) > 1e-12:
            proj = xb @ (q_b / n_q)
            g_par = np.outer(proj, proj)
        else:
            g_par = np.zeros((m, m), dtype=np.float64)
        gw_raw_b[b] = g_raw * s2
        gw_sheaf_b[b] = (g_par + sheaf_coeff * (g_raw - g_par)) * s2
    return gw_raw_b, gw_sheaf_b


def _bucket_fwht_lex_raw(l_mat: _F64, s2: float) -> _F64:
    """Isometric Rademacher-FWHT 8-bucket Lex Gram tensor without Sheaf distortion."""
    m, k_dim = l_mat.shape
    h_mat = _rademacher_hadamard(k_dim)
    x_pad = np.zeros((m, h_mat.shape[0]), dtype=np.float64)
    x_pad[:, :k_dim] = l_mat
    xh = x_pad @ h_mat.T
    gl_b = np.empty((_N_BUCKETS, m, m), dtype=np.float64)
    for b in range(_N_BUCKETS):
        xb = xh[:, b::_N_BUCKETS]
        gl_b[b] = (xb @ xb.T) * s2
    return gl_b


def _record_tree_votes(
    s_nodes: Sequence[int],
    w_cur: _F64,
    pars: dict[int, int],
    vote_cnt: _F64,
    w_sum: _F64,
    edge_votes: _F64,
) -> None:
    for k_i, node in enumerate(s_nodes):
        w_val = float(w_cur[k_i])
        if w_val <= 1e-8:
            continue
        vote_cnt[node] += 1.0
        w_sum[node] += w_val
        if (pu := pars[node]) >= 0:
            edge_votes[pu, node] += 1.0


def _pick_next_tree_node(
    gf: _F64,
    go: _F64,
    qf: _F64,
    qo: _F64,
    rf: _F64,
    ro: _F64,
    c_arr: NDArray[np.intp],
    alive: _Bool,
    s_nodes: list[int],
    best_c: _F64,
    err_oob: float,
    thr_abs: float,
) -> tuple[int, _F64, float] | None:
    while bool(alive.any()):
        act = c_arr[alive]
        pf, po = rf[act], ro[act]
        ok = (pf > 1e-6) & (po > 1e-6)
        if not bool(ok.any()):
            return None
        bv = int(act[int(np.argmax(np.where(ok, pf * po * (1.0 + best_c[act]), -1.0)))])
        idx_new = np.asarray([*s_nodes, bv], dtype=np.intp)
        w_new = _solve_full_psd_nnls(gf[np.ix_(idx_new, idx_new)], qf[idx_new])
        if float(w_new[-1]) <= 1e-8:
            alive[c_arr == bv] = False
            continue
        err_new = float(-2.0 * (w_new @ qo[idx_new]) + w_new @ go[np.ix_(idx_new, idx_new)] @ w_new)
        if err_oob - err_new <= thr_abs:
            return None
        return bv, w_new, err_new
    return None


def _grow_sheaf_tree(
    gf: _F64,
    go: _F64,
    qf: _F64,
    qo: _F64,
    c_arr: NDArray[np.intp],
    not_dup: _Bool,
    k_sym: _F64,
    thr_abs: float,
    vote_cnt: _F64,
    w_sum: _F64,
    edge_votes: _F64,
    root_idx: int = 0,
) -> None:
    s_nodes = [root_idx]
    pars: dict[int, int] = {root_idx: -1}
    w0 = max(0.0, float(qf[root_idx]) / max(float(gf[root_idx, root_idx]), 1e-8))
    w_cur = np.array([w0], dtype=np.float64)
    err_oob = -2.0 * w0 * float(qo[root_idx]) + (w0 * w0) * float(go[root_idx, root_idx])
    rf, ro = qf - w0 * gf[root_idx, :], qo - w0 * go[root_idx, :]
    best_par = np.where(not_dup[root_idx, :] & (k_sym[root_idx, :] > 0.0), root_idx, -1)
    best_c = np.where(best_par >= 0, k_sym[root_idx, :], 0.0)
    alive = np.ones(c_arr.size, dtype=np.bool_)

    while (
        step := _pick_next_tree_node(gf, go, qf, qo, rf, ro, c_arr, alive, s_nodes, best_c, err_oob, thr_abs)
    ) is not None:
        bv, w_cur, err_oob = step
        s_nodes.append(bv)
        pars[bv] = int(best_par[bv])
        alive[c_arr == bv] = False
        s_idx = np.asarray(s_nodes, dtype=np.intp)
        rf, ro = qf - w_cur @ gf[s_idx, :], qo - w_cur @ go[s_idx, :]
        better = not_dup[bv, :] & (k_sym[bv, :] > best_c)
        best_par = np.where(better, bv, best_par)
        best_c = np.where(better, k_sym[bv, :], best_c)

    _record_tree_votes(s_nodes, w_cur, pars, vote_cnt, w_sum, edge_votes)


def _pick_consensus_parent(
    v: int,
    cons_nodes: Sequence[int],
    not_dup: _Bool,
    edge_votes: _F64,
    k_sym: _F64,
    vote_frac: _F64,
    root_idx: int,
) -> int:
    best_u = max(
        (u for u in cons_nodes if u != v and bool(not_dup[u, v]) and float(edge_votes[u, v]) > 0.0),
        key=lambda u: float(edge_votes[u, v]),
        default=-1,
    )
    if best_u >= 0:
        return best_u
    return max(
        (
            u
            for u in cons_nodes
            if u != v
            and bool(not_dup[u, v])
            and float(k_sym[u, v]) > 0.0
            and (u == root_idx or float(vote_frac[u]) > float(vote_frac[v]))
        ),
        key=lambda u: float(k_sym[u, v]),
        default=-1,
    )


def _resolve_consensus_parents(
    cons_nodes: Sequence[int],
    not_dup: _Bool,
    edge_votes: _F64,
    k_sym: _F64,
    vote_frac: _F64,
    mean_w: _F64,
    root_idx: int,
) -> tuple[list[int], dict[int, int]]:
    cons_parents: dict[int, int] = {
        root_idx: -1,
        **{
            v: _pick_consensus_parent(v, cons_nodes, not_dup, edge_votes, k_sym, vote_frac, root_idx)
            for v in cons_nodes[1:]
        },
    }
    safe_nodes: list[int] = [root_idx]
    safe_parents: dict[int, int] = {root_idx: -1}
    rem_c = sorted(cons_nodes[1:], key=lambda i: (-float(vote_frac[i]), -float(mean_w[i]), i))
    while rem_c:
        ready = [v for v in rem_c if cons_parents[v] < 0 or cons_parents[v] in safe_parents]
        if ready:
            for v in ready:
                safe_nodes.append(v)
                safe_parents[v] = cons_parents[v]
                rem_c.remove(v)
        else:
            v = rem_c.pop(0)
            safe_nodes.append(v)
            safe_parents[v] = -1
    return safe_nodes, safe_parents


def _assemble_topo_order(
    cons_nodes: Sequence[int],
    not_dup: _Bool,
    edge_votes: _F64,
    k_sym: _F64,
    vote_frac: _F64,
    mean_w: _F64,
    g_full: _F64,
    q_full: _F64,
    post: _F32,
    core_pool: Sequence[int],
    chunk_ids: NDArray[np.int64],
    root_idx: int = 0,
) -> tuple[list[int], dict[int, float]]:
    safe_nodes, safe_parents = _resolve_consensus_parents(
        cons_nodes, not_dup, edge_votes, k_sym, vote_frac, mean_w, root_idx
    )

    s_idx = np.asarray(safe_nodes, dtype=np.intp)
    w_full = _solve_full_psd_nnls(g_full[np.ix_(s_idx, s_idx)], q_full[s_idx])
    w_by_node = {node: float(w_full[k_i]) for k_i, node in enumerate(safe_nodes)}
    w_by_node[root_idx] = max(w_by_node.get(root_idx, 0.0), 1e-6)
    active = [n for n in safe_nodes if n == root_idx or w_by_node.get(n, 0.0) > 1e-8]

    active_set = set(active)
    ordered = [root_idx]
    emitted = {root_idx}
    rem = [n for n in active if n != root_idx]
    while rem:
        ready = [n for n in rem if (par := safe_parents.get(n, -1)) < 0 or par in emitted or par not in active_set]
        if not ready:
            ready = rem
        best = max(
            ready,
            key=lambda v: (w_by_node.get(v, 0.0), float(post[core_pool[v]]), -int(chunk_ids[core_pool[v]])),
        )
        ordered.append(best)
        emitted.add(best)
        rem.remove(best)
    return ordered, w_by_node


def _build_tvec(post: _F32, a_hyper: _F32 | None, p_arr: NDArray[np.intp], t_path: float) -> _F64:
    base_wave = np.maximum(post[p_arr].astype(np.float64), 0.0)
    if a_hyper is not None:
        a_hyp_s = np.maximum(a_hyper[p_arr].astype(np.float64), 0.0)
        if float(a_hyp_s.max()) > 1e-9:
            inv_t = 1.0 / max(float(t_path), 1e-12)
            m_sum = float(base_wave.sum())
            lw = np.log(np.maximum(base_wave, 1e-30)) + a_hyp_s * inv_t
            lw -= float(lw.max())
            wh = np.exp(lw)
            wh /= max(float(wh.sum()), 1e-12)
            base_wave = wh * m_sum
    if (p_sum := float(base_wave.sum())) > 1e-12:
        return base_wave / math.sqrt(p_sum)
    out = np.zeros(p_arr.size, dtype=np.float64)
    out[0] = 1.0
    return out


def _build_sheaf_gram_tensors(
    idx: RetrievalIndex,
    core_v: _F32,
    q32: _F32,
    cos_q: _F64,
    k_py: _F64,
    psi: _F64,
    sheaf_coeff: _F64,
    t_vec: _F64,
    lex_mask: _Bool | None,
    lex_weights: _F64 | None,
) -> tuple[_F64, _F64, int]:
    assert idx.rotator is not None
    m = core_v.shape[0]
    if lex_mask is not None and lex_weights is not None and lex_weights.size > 0:
        col_nz = np.any(lex_mask, axis=0)
        lex_b = np.asarray(lex_mask[:, col_nz], dtype=np.bool_)
        lex_w = np.asarray(lex_weights[col_nz], dtype=np.float64)
    else:
        lex_b, lex_w = np.zeros((m, 0), dtype=np.bool_), np.zeros(0, dtype=np.float64)
    has_lex = lex_w.size > 0 and float(lex_w.sum()) > 1e-12
    n_blk = 3 if has_lex else 2
    s2 = 1.0 / float(n_blk)

    z_rot = rotate_vectors(idx.rotator, core_v).astype(np.float64)
    z_q = rotate_vectors(idx.rotator, q32).astype(np.float64)
    gz_raw_b, gz_sheaf_b = _bucket_z_sheaf(z_rot, z_q, lex_b, cos_q, sheaf_coeff, s2, has_lex=has_lex)

    psi_q = psi.T @ t_vec
    psi_q /= max(float(np.linalg.norm(psi_q)), 1e-12)
    gw_raw_b, gw_sheaf_b = _bucket_fwht_walk_sheaf(psi, psi_q, sheaf_coeff, s2)

    if has_lex:
        l_q = np.sqrt(lex_w) / math.sqrt(float(lex_w.sum()))
        coupled0 = (np.arange(m) == 0) | ((k_py[0, :] + k_py[:, 0]) > 1e-9)
        g_sem = np.where(coupled0, 1.0, np.minimum(1.0, np.maximum(0.0, math.sqrt(max(2.0, float(idx.d_eff))) * cos_q)))
        gl_b = _bucket_fwht_lex_raw(lex_b.astype(np.float64) * l_q[None, :] * g_sem[:, None], s2)
    else:
        gl_b = np.zeros((_N_BUCKETS, m, m), dtype=np.float64)

    g_sheaf_b = gz_sheaf_b + gw_sheaf_b + gl_b
    q_all_b = (gz_raw_b + gw_raw_b + gl_b) @ t_vec
    return g_sheaf_b, q_all_b, n_blk


def _run_biplane_ensemble(
    idx: RetrievalIndex,
    core_pool: Sequence[int],
    p_arr: NDArray[np.intp],
    q32: _F32,
    post: _F32,
    not_dup: _Bool,
    k_sym: _F64,
    g_sheaf_b: _F64,
    q_all_b: _F64,
    n_blk: int,
) -> SheafForestResult:
    m = len(core_pool)
    g_full, q_full = g_sheaf_b.sum(axis=0), q_all_b.sum(axis=0)
    g_tot2, q_tot2 = 2.0 * g_full, 2.0 * q_full
    thr_abs = (2.0 / float(n_blk)) / float(m * m)

    cid_mix = sum((i + 1) * int(cid) for i, cid in enumerate(idx.chunk_ids[p_arr])) & 0xFFFFFFFF
    q_mix = int(abs(float(q32[: min(8, q32.size)].sum())) * 1e6) & 0xFFFFFFFF
    rng = np.random.default_rng(cid_mix ^ q_mix)

    other_elig = np.arange(1, m, dtype=np.intp)
    sub_n = max(2, int(math.ceil(_SUBSAMPLE_FRAC * other_elig.size))) if other_elig.size >= 2 else int(other_elig.size)
    elig_cnt = np.zeros(m, dtype=np.float64)
    vote_cnt = np.zeros(m, dtype=np.float64)
    w_sum = np.zeros(m, dtype=np.float64)
    edge_votes = np.zeros((m, m), dtype=np.float64)

    for t_i in range(_AG32_BIPLANE_14.shape[0]):
        ib = _AG32_BIPLANE_14[t_i]
        gf, qf = 2.0 * g_sheaf_b[ib].sum(axis=0), 2.0 * q_all_b[ib].sum(axis=0)
        c_arr = rng.choice(other_elig, size=sub_n, replace=False) if sub_n > 0 else other_elig
        elig_cnt[0] += 1.0
        elig_cnt[c_arr] += 1.0
        _grow_sheaf_tree(gf, g_tot2 - gf, qf, q_tot2 - qf, c_arr, not_dup, k_sym, thr_abs, vote_cnt, w_sum, edge_votes)

    vote_frac = np.where(elig_cnt > 0.0, vote_cnt / np.maximum(elig_cnt, 1.0), 0.0)
    mean_w = np.where(elig_cnt > 0.0, w_sum / np.maximum(elig_cnt, 1.0), 0.0)
    cons_nodes = [0, *[i for i in range(1, m) if float(vote_frac[i]) >= 0.5]]
    ordered_cons, w_by_node = _assemble_topo_order(
        cons_nodes, not_dup, edge_votes, k_sym, vote_frac, mean_w, g_full, q_full, post, core_pool, idx.chunk_ids
    )
    return SheafForestResult(
        selected_pos=tuple(int(core_pool[i]) for i in ordered_cons),
        weights=tuple(w_by_node.get(i, 0.0) for i in range(m)),
        vote_frac=tuple(float(vote_frac[i]) for i in range(m)),
    )


def run_sheaf_forest(
    idx: RetrievalIndex,
    ops: DiffusionOperators,
    q_hat: _F32,
    post: _F32,
    core_pool: Sequence[int],
    core_vecs: _F32,
    *,
    a_hyper: _F32 | None = None,
    lex_mask: _Bool | None = None,
    lex_weights: _F64 | None = None,
    t_path: float = 1.0,
    el_f: _F32 | None = None,
) -> SheafForestResult:
    """Fit 14-tree AG(3,2) Cellular Sheaf Forest over `core_pool` under `G_sheaf w = G_raw t_vec`."""
    if idx.rotator is None:
        raise YawRuntimeError("CONSISTENCY_ERROR", "RetrievalIndex missing orthogonal rotator.")
    q32 = np.asarray(q_hat, dtype=np.float32).ravel()
    if q32.shape[0] != idx.dim or not bool(np.all(np.isfinite(q32))):
        raise YawRuntimeError("CONSISTENCY_ERROR", "Non-finite query vector during run_sheaf_forest.")
    m = len(core_pool)
    if m == 0:
        return SheafForestResult((), (), ())
    if m == 1:
        return SheafForestResult((int(core_pool[0]),), (1.0,), (1.0,))

    p_arr = np.asarray(core_pool, dtype=np.intp)
    core_v = core_vecs.astype(np.float32, copy=False)
    if not bool(np.all(np.isfinite(core_v))) or not bool(np.all(np.isfinite(post[p_arr]))):
        raise YawRuntimeError("CONSISTENCY_ERROR", "Non-finite pool vector or posterior during run_sheaf_forest.")

    w_q = extract_kron_pool_transitions(idx, ops, core_pool, el_f)
    sheaf_coeff = _compute_sheaf_coeff(w_q)
    g_dense, cos_q = (core_v @ core_v.T).astype(np.float64), (core_v @ q32).astype(np.float64)
    bridged = (w_q > 1e-9) | (w_q.T > 1e-9)
    not_dup = (g_dense < (1.0 - 1.0 / math.sqrt(max(2.0, float(idx.d_eff))))) | bridged
    np.fill_diagonal(not_dup, False)

    k_py, psi, k_sym = _compute_pythagorean_resolvent(w_q, cos_q, float(idx.d_eff))
    t_vec = _build_tvec(post, a_hyper, p_arr, t_path)
    g_sheaf_b, q_all_b, n_blk = _build_sheaf_gram_tensors(
        idx, core_v, q32, cos_q, k_py, psi, sheaf_coeff, t_vec, lex_mask, lex_weights
    )
    return _run_biplane_ensemble(idx, core_pool, p_arr, q32, post, not_dup, k_sym, g_sheaf_b, q_all_b, n_blk)
