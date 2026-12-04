"""Real-space Sub+Superspace Random Forest and Conical NNLS Smallest Explanatory Graph."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import nnls

from yaw.core import YawRuntimeError, is_wiki_rel_path
from yaw.retrieval.rabitq import rotate_vectors, unpack_1bit_bool
from yaw.retrieval.types import DiffusionOperators, RetrievalIndex

type _F32 = NDArray[np.float32]
type _F64 = NDArray[np.float64]
type _Bool = NDArray[np.bool_]
type _LinkTuple = tuple[Literal["cite", "pmi"], int, int, str]

_SUBSAMPLE_FRAC = 1.0 - math.exp(-1.0)
_WALSH_4OF8 = np.array(
    [
        [0, 1, 2, 3],
        [0, 1, 4, 5],
        [0, 1, 6, 7],
        [0, 2, 4, 6],
        [0, 2, 5, 7],
        [0, 3, 4, 7],
        [0, 3, 5, 6],
        [1, 2, 4, 7],
    ],
    dtype=np.intp,
)
_WALSH_2OF4 = np.array([[0, 1], [0, 2], [0, 3], [1, 2]], dtype=np.intp)
_WALSH_1OF2 = np.array([[0], [1]], dtype=np.intp)
_SINGLE_BUCKET = np.array([[0]], dtype=np.intp)


@dataclass(frozen=True, slots=True)
class ExplanatoryForest:
    """Arbitrary-n consensus explanatory graph and ranked tail produced by the real-space forest fit."""

    selected_pos: tuple[int, ...]
    explanatory_k: int
    saturated: bool
    forest_links: tuple[_LinkTuple, ...]
    tail_pos: tuple[int, ...]
    weights: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class _ForestBlocks:
    t_vec: _F64
    k_sym: _F64
    not_dup: _Bool
    gz_b: _F64
    gd_b: _F64
    qz_b: _F64
    qd_b: _F64
    g_base: _F64
    q_base: _F64
    g_full: _F64
    q_full: _F64
    g_tot2: _F64
    q_tot2_zd: _F64
    qq_base: float
    thr_abs: float
    rng: np.random.Generator


def _bucket_config(dim_n: int) -> tuple[int, NDArray[np.intp], float]:
    if dim_n >= 8:
        return 8, _WALSH_4OF8, 2.0
    if dim_n >= 4:
        return 4, _WALSH_2OF4, 2.0
    if dim_n >= 2:
        return 2, _WALSH_1OF2, 2.0
    return 1, _SINGLE_BUCKET, 1.0


def _extract_cite_fwd(
    doc_to_idx: Mapping[int, list[int]],
    slice_pos: Sequence[int],
    inv_m_s: _F64,
    inv_dsz_s: _F64,
    ops: DiffusionOperators,
    w_cite: _F64,
) -> None:
    assert ops.edge_fwd_indptr is not None and ops.edge_f_cols is not None and ops.m_fwd_t is not None
    fwd_ptr, f_cols = ops.edge_fwd_indptr, ops.edge_f_cols
    mf_ptr, mf_idx, mf_dat = ops.m_fwd_t.indptr, ops.m_fwd_t.indices, ops.m_fwd_t.data
    for i, u in enumerate(slice_pos):
        im_i = float(inv_m_s[i])
        if im_i <= 0.0:
            continue
        for d in f_cols[int(fwd_ptr[u]) : int(fwd_ptr[u + 1])].tolist():
            if (targets := doc_to_idx.get(int(d))) is None or not targets:
                continue
            r0, r1 = int(mf_ptr[d]), int(mf_ptr[d + 1])
            if r1 <= r0:
                continue
            k = int(np.searchsorted(mf_idx[r0:r1], u))
            if k < (r1 - r0) and int(mf_idx[r0 + k]) == u:
                wf = im_i * float(mf_dat[r0 + k])
                for j in targets:
                    w_cite[i, j] += wf * float(inv_dsz_s[j])


def _extract_cite_rev(
    doc_to_idx: Mapping[int, list[int]],
    slice_pos: Sequence[int],
    inv_m_s: _F64,
    ops: DiffusionOperators,
    w_cite: _F64,
) -> None:
    assert ops.r_rev is not None
    rr_ptr, rr_idx, rr_dat = ops.r_rev.indptr, ops.r_rev.indices, ops.r_rev.data
    for j in range(len(slice_pos)):
        for k in range(int(rr_ptr[slice_pos[j]]), int(rr_ptr[slice_pos[j] + 1])):
            if (sources := doc_to_idx.get(int(rr_idx[k]))) is None or not sources:
                continue
            wr = float(rr_dat[k])
            for i in sources:
                w_cite[i, j] += float(inv_m_s[i]) * wr


def _accumulate_pmi_eid(
    idx: RetrievalIndex,
    slice_pos: Sequence[int],
    pmi_sc_s: _F64,
    c2p_ptr: NDArray[np.int32],
    c2p_idx: NDArray[np.int32],
    c2p_dat: NDArray[np.float32],
    eid: int,
    members: Sequence[tuple[int, float]],
    w_pmi: _F64,
    best_df: NDArray[np.int32],
    pmi_best_eid: NDArray[np.int32],
) -> None:
    r0, r1 = int(c2p_ptr[eid]), int(c2p_ptr[eid + 1])
    df_val = r1 - r0
    c_slice = c2p_idx[r0:r1]
    srcs: list[tuple[int, float]] = []
    for i, _ in members:
        if float(pmi_sc_s[i]) <= 0.0:
            continue
        u = slice_pos[i]
        pos = int(np.searchsorted(c_slice, u))
        if pos < df_val and int(c_slice[pos]) == u:
            srcs.append((i, float(c2p_dat[r0 + pos])))
    if not srcs:
        return
    for j, p_val in members:
        doc_j = int(idx.path_idx[slice_pos[j]])
        for i, c_val in srcs:
            if i == j:
                continue
            w_pmi[i, j] += float(pmi_sc_s[i]) * p_val * c_val
            if int(idx.path_idx[slice_pos[i]]) != doc_j and df_val < int(best_df[i, j]):
                best_df[i, j] = df_val
                pmi_best_eid[i, j] = eid


def _extract_pmi_transitions(
    idx: RetrievalIndex,
    ops: DiffusionOperators,
    slice_pos: Sequence[int],
    inv_m_s: _F64,
    s_arr: NDArray[np.intp],
) -> tuple[_F64, NDArray[np.int32]]:
    m = len(slice_pos)
    w_pmi = np.zeros((m, m), dtype=np.float64)
    pmi_best_eid = np.full((m, m), -1, dtype=np.int32)
    if ops.p2c is None or ops.c2p_t is None or ops.pmi_scale is None:
        return w_pmi, pmi_best_eid
    p2c_ptr, p2c_idx, p2c_dat = ops.p2c.indptr, ops.p2c.indices, ops.p2c.data
    c2p_ptr, c2p_idx, c2p_dat = ops.c2p_t.indptr, ops.c2p_t.indices, ops.c2p_t.data
    pmi_sc_s = inv_m_s * ops.pmi_scale[s_arr].astype(np.float64)
    eid_members: dict[int, list[tuple[int, float]]] = {}
    for j, v in enumerate(slice_pos):
        for k in range(int(p2c_ptr[v]), int(p2c_ptr[v + 1])):
            eid_members.setdefault(int(p2c_idx[k]), []).append((j, float(p2c_dat[k])))
    best_df = np.full((m, m), np.iinfo(np.int32).max, dtype=np.int32)
    for eid, members in eid_members.items():
        if len(members) >= 2:
            _accumulate_pmi_eid(
                idx, slice_pos, pmi_sc_s, c2p_ptr, c2p_idx, c2p_dat, eid, members, w_pmi, best_df, pmi_best_eid
            )
    return w_pmi, pmi_best_eid


def extract_steered_pool_transitions(
    idx: RetrievalIndex,
    ops: DiffusionOperators,
    slice_pos: Sequence[int],
) -> tuple[_F64, _F64, NDArray[np.int32]]:
    """Extract induced row-transitions `(W_cite, W_pmi, pmi_best_eid)` matching `apply_citation_step`."""
    m = len(slice_pos)
    if m == 0:
        return np.zeros((0, 0), dtype=np.float64), np.zeros((0, 0), dtype=np.float64), np.zeros((0, 0), dtype=np.int32)
    w_cite = np.zeros((m, m), dtype=np.float64)
    s_arr = np.asarray(slice_pos, dtype=np.intp)
    inv_m_s = ops.inv_m[s_arr].astype(np.float64)
    doc_to_idx: dict[int, list[int]] = {}
    for i, p in enumerate(slice_pos):
        doc_to_idx.setdefault(int(idx.path_idx[p]), []).append(i)
    if ops.d_own is not None and ops.m_fwd_t is not None and ops.r_rev is not None:
        d_own_ptr, d_own_dat = ops.d_own.indptr, ops.d_own.data
        inv_dsz_s = np.array(
            [
                float(d_own_dat[int(d_own_ptr[v])]) if int(d_own_ptr[v + 1]) > int(d_own_ptr[v]) else 0.0
                for v in slice_pos
            ],
            dtype=np.float64,
        )
        _extract_cite_fwd(doc_to_idx, slice_pos, inv_m_s, inv_dsz_s, ops, w_cite)
        _extract_cite_rev(doc_to_idx, slice_pos, inv_m_s, ops, w_cite)
    w_pmi, pmi_best_eid = _extract_pmi_transitions(idx, ops, slice_pos, inv_m_s, s_arr)
    return w_cite, w_pmi, pmi_best_eid


def _solve_pos_gram_nnls(g_mat: _F64, c_vec: _F64) -> _F64:
    """Solve `min_{w >= 0} 0.5 w^T G_+ w - c^T w` over positive-clipped Gram off-diagonals."""
    g_pos = np.maximum(0.0, g_mat)
    k = g_pos.shape[0]
    g_pos.flat[:: k + 1] += 1e-8
    if k == 1:
        return np.array([max(0.0, float(c_vec[0]) / max(float(g_pos[0, 0]), 1e-12))], dtype=np.float64)
    if k == 2:
        a, b, c = float(g_pos[0, 0]), float(g_pos[0, 1]), float(g_pos[1, 1])
        det = a * c - b * b
        if det > 1e-12:
            w0 = (c * float(c_vec[0]) - b * float(c_vec[1])) / det
            w1 = (a * float(c_vec[1]) - b * float(c_vec[0])) / det
            if w0 >= 0.0 and w1 >= 0.0:
                return np.array([w0, w1], dtype=np.float64)
    try:
        w_unc = np.linalg.solve(g_pos, c_vec)
        if float(w_unc.min()) >= 0.0:
            return w_unc
        l_mat = np.linalg.cholesky(g_pos)
        rhs = np.linalg.solve(l_mat, c_vec)
        w, _ = nnls(l_mat.T, rhs)
        return w
    except np.linalg.LinAlgError:
        evals, evecs = np.linalg.eigh(g_pos)
        evals = np.maximum(evals, 1e-6)
        inv_sqrt = 1.0 / np.sqrt(evals)
        r_mat = np.sqrt(evals)[:, None] * evecs.T
        rhs = (evecs.T @ c_vec) * inv_sqrt
        w, _ = nnls(r_mat, rhs)
        return w


def _compute_tangent_blocks(
    idx: RetrievalIndex, v_eff: _F32, p_arr: NDArray[np.intp], n_bkt: int, s2: float
) -> tuple[_F64, _F64]:
    assert idx.rotator is not None
    m = int(p_arr.size)
    z_rot = rotate_vectors(idx.rotator, v_eff)
    inv_sqd = np.float32(1.0 / math.sqrt(float(idx.dim)))
    b_bool = unpack_1bit_bool(idx.codes, p_arr, idx.dim)
    b_pool = b_bool.astype(np.float32) * (np.float32(2.0) * inv_sqd) - inv_sqd
    delta_rot = z_rot - np.sum(z_rot * b_pool, axis=1, keepdims=True) * b_pool
    delta_rot /= np.maximum(np.linalg.norm(delta_rot, axis=1, keepdims=True), np.float32(1e-12))

    b_sz = max(1, z_rot.shape[1] // n_bkt)
    n_use = n_bkt * b_sz
    zb = z_rot[:, :n_use].reshape(m, n_bkt, b_sz).transpose(1, 0, 2)
    db = delta_rot[:, :n_use].reshape(m, n_bkt, b_sz).transpose(1, 0, 2)
    return (zb @ zb.transpose(0, 2, 1)).astype(np.float64) * s2, (db @ db.transpose(0, 2, 1)).astype(np.float64) * s2


def _compute_lex_block(
    idx: RetrievalIndex,
    lex_b: _Bool,
    lex_w: _F64,
    k_q: _F64,
    cos_q: _F64,
    t_vec: _F64,
    root_idx: int,
    m: int,
    s2: float,
) -> tuple[_F64, _F64, float]:
    l_q = np.sqrt(lex_w) / math.sqrt(float(lex_w.sum()))
    coupled0 = (np.arange(m) == root_idx) | ((k_q[root_idx, :] + k_q[:, root_idx]) > 1e-9)
    g_sem = np.where(coupled0, 1.0, np.minimum(1.0, np.maximum(0.0, math.sqrt(max(2.0, float(idx.d_eff))) * cos_q)))
    l_mat = lex_b.astype(np.float64) * l_q[None, :] * g_sem[:, None]
    p_max = float(t_vec[root_idx])
    return (l_mat @ l_mat.T) * s2, (l_mat @ (l_q * p_max)) * s2, float((p_max * p_max) * s2)


def _build_forest_blocks(
    idx: RetrievalIndex,
    q_hat: _F32,
    p_arr: NDArray[np.intp],
    post: _F32,
    v_eff: _F32,
    w_cite: _F64,
    w_pmi: _F64,
    lex_b: _Bool,
    lex_w: _F64,
    elig_nodes: Sequence[int],
    root_idx: int,
    n_bkt: int,
) -> _ForestBlocks:
    m = int(p_arr.size)
    p_mask = np.zeros(m, dtype=np.float64)
    p_mask[list(elig_nodes)] = np.maximum(post[p_arr].astype(np.float64), 0.0)[list(elig_nodes)]
    if (p_sum := float(p_mask.sum())) > 1e-12:
        t_vec = p_mask / math.sqrt(p_sum)
    else:
        t_vec = np.zeros(m, dtype=np.float64)
        t_vec[root_idx] = 1.0

    w_q = w_cite + w_pmi
    k_q = np.maximum(0.0, np.linalg.solve(np.eye(m, dtype=np.float64) - 0.5 * w_q, 0.5 * w_q))
    k_sym = np.maximum(k_q, k_q.T)
    np.fill_diagonal(k_sym, 0.0)
    g_dense, cos_q = (v_eff @ v_eff.T).astype(np.float64), (v_eff @ q_hat).astype(np.float64)
    not_dup = g_dense < (1.0 - 1.0 / math.sqrt(max(2.0, float(idx.d_eff))))
    np.fill_diagonal(not_dup, False)

    has_lex = lex_w.size > 0 and float(lex_w.sum()) > 1e-12
    n_blk = 4 if has_lex else 3
    s2 = 1.0 / float(n_blk)
    gz_b, gd_b = _compute_tangent_blocks(idx, v_eff, p_arr, n_bkt, s2)
    gz_tot, gd_tot = gz_b.sum(axis=0), gd_b.sum(axis=0)
    if has_lex:
        g_lex, q_lex, qq_lex = _compute_lex_block(idx, lex_b, lex_w, k_q, cos_q, t_vec, root_idx, m, s2)
    else:
        g_lex, q_lex, qq_lex = np.zeros((m, m), dtype=np.float64), np.zeros(m, dtype=np.float64), 0.0

    w_basis = np.eye(m, dtype=np.float64) + k_q
    w_basis /= np.maximum(np.linalg.norm(w_basis, axis=1, keepdims=True), 1e-12)
    g_walk = (w_basis @ w_basis.T) * s2
    q_walk = g_walk @ t_vec
    qq_walk = float(t_vec @ q_walk)

    qz_b, qd_b = gz_b @ t_vec, gd_b @ t_vec
    qz_tot, qd_tot = qz_b.sum(axis=0), qd_b.sum(axis=0)
    g_base, q_base = g_lex + g_walk, q_lex + q_walk
    m_el = float(max(1, len(elig_nodes)))
    cid_mix = sum((i + 1) * int(cid) for i, cid in enumerate(idx.chunk_ids[p_arr])) & 0xFFFFFFFF
    q_mix = int(abs(float(q_hat[: min(8, q_hat.size)].sum())) * 1e6) & 0xFFFFFFFF
    return _ForestBlocks(
        t_vec=t_vec,
        k_sym=k_sym,
        not_dup=not_dup,
        gz_b=gz_b,
        gd_b=gd_b,
        qz_b=qz_b,
        qd_b=qd_b,
        g_base=g_base,
        q_base=q_base,
        g_full=gz_tot + gd_tot + g_base,
        q_full=qz_tot + qd_tot + q_base,
        g_tot2=2.0 * (gz_tot + gd_tot) + g_base,
        q_tot2_zd=2.0 * (qz_tot + qd_tot),
        qq_base=qq_lex + qq_walk,
        thr_abs=(2.0 / float(n_blk)) / (m_el * m_el),
        rng=np.random.default_rng(cid_mix ^ q_mix),
    )


def _pick_tree_candidate(c_arr: _Bool | NDArray[np.intp], alive: _Bool, rf: _F64, ro: _F64, best_c: _F64) -> int | None:
    act = c_arr[alive]
    pf, po = rf[act], ro[act]
    ok = (pf > 1e-6) & (po > 1e-6)
    if not bool(ok.any()):
        return None
    sc = np.where(ok, pf * po * (1.0 + best_c[act]), -1.0)
    pick = int(np.argmax(sc))
    return int(act[pick]) if float(sc[pick]) > 0.0 else None


def _grow_single_tree(
    blk: _ForestBlocks,
    gf: _F64,
    go: _F64,
    qf: _F64,
    qo: _F64,
    qq_oob: float,
    c_arr: NDArray[np.intp],
    root_idx: int,
    bufs: tuple[_F64, _F64, _F64, _F64, _F64, _F64],
    vote_cnt: _F64,
    w_sum: _F64,
    edge_votes: _F64,
) -> None:
    gf_buf, go_buf, gf_rows, go_rows, q_sub_f, q_sub_o = bufs
    s_nodes = [root_idx]
    pars: dict[int, int] = {root_idx: -1}
    gf_buf[0, 0], go_buf[0, 0] = gf[root_idx, root_idx], go[root_idx, root_idx]
    gf_rows[0, :], go_rows[0, :] = gf[root_idx, :], go[root_idx, :]
    q_sub_f[0], q_sub_o[0] = qf[root_idx], qo[root_idx]

    w0 = max(0.0, float(q_sub_f[0]) / max(float(gf_buf[0, 0]), 1e-8))
    w_cur = np.array([w0], dtype=np.float64)
    err_oob = qq_oob - 2.0 * w0 * float(q_sub_o[0]) + (w0 * w0) * float(go_buf[0, 0])
    rf, ro = qf - w0 * gf_rows[0, :], qo - w0 * go_rows[0, :]
    best_par = np.where(blk.not_dup[root_idx, :] & (blk.k_sym[root_idx, :] > 0.0), root_idx, -1)
    best_c = np.where(best_par >= 0, blk.k_sym[root_idx, :], 0.0)
    alive = np.ones(c_arr.size, dtype=np.bool_)

    while bool(alive.any()) and (bv := _pick_tree_candidate(c_arr, alive, rf, ro, best_c)) is not None:
        k_c = len(s_nodes)
        gf_buf[k_c, :k_c] = gf_buf[:k_c, k_c] = gf_rows[:k_c, bv]
        gf_buf[k_c, k_c] = gf[bv, bv]
        go_buf[k_c, :k_c] = go_buf[:k_c, k_c] = go_rows[:k_c, bv]
        go_buf[k_c, k_c] = go[bv, bv]
        q_sub_f[k_c], q_sub_o[k_c] = qf[bv], qo[bv]
        k_n = k_c + 1
        w_new = _solve_pos_gram_nnls(gf_buf[:k_n, :k_n], q_sub_f[:k_n])
        if float(w_new[-1]) <= 1e-8:
            alive[c_arr == bv] = False
            continue
        err_new = float(qq_oob - 2.0 * (w_new @ q_sub_o[:k_n]) + w_new @ go_buf[:k_n, :k_n] @ w_new)
        if err_oob - err_new <= blk.thr_abs:
            break
        s_nodes.append(bv)
        pars[bv] = int(best_par[bv])
        gf_rows[k_c, :], go_rows[k_c, :] = gf[bv, :], go[bv, :]
        w_cur, err_oob = w_new, err_new
        alive[c_arr == bv] = False
        rf, ro = qf - w_cur @ gf_rows[:k_n, :], qo - w_cur @ go_rows[:k_n, :]
        better = blk.not_dup[bv, :] & (blk.k_sym[bv, :] > best_c)
        best_par = np.where(better, bv, best_par)
        best_c = np.where(better, blk.k_sym[bv, :], best_c)

    for k_i, node in enumerate(s_nodes):
        if float(w_cur[k_i]) > 1e-8:
            vote_cnt[node] += 1.0
            w_sum[node] += float(w_cur[k_i])
            if (pu := pars[node]) >= 0:
                edge_votes[pu, node] += 1.0


def _find_consensus_parent(
    v: int,
    cons_nodes: Sequence[int],
    not_dup: _Bool,
    edge_votes: _F64,
    k_sym: _F64,
    vote_frac: _F64,
    root_idx: int,
) -> int:
    best_u, best_ev = -1, 0.0
    for u in cons_nodes:
        if u != v and bool(not_dup[u, v]) and (ev := float(edge_votes[u, v])) > best_ev:
            best_ev, best_u = ev, u
    if best_u >= 0:
        return best_u
    for u in cons_nodes:
        if (
            u != v
            and bool(not_dup[u, v])
            and (c_uv := float(k_sym[u, v])) > best_ev
            and (u == root_idx or float(vote_frac[u]) > float(vote_frac[v]))
        ):
            best_ev, best_u = c_uv, u
    return best_u


def _assemble_consensus_parents(
    cons_nodes: Sequence[int],
    not_dup: _Bool,
    edge_votes: _F64,
    k_sym: _F64,
    vote_frac: _F64,
    mean_w: _F64,
    root_idx: int,
) -> tuple[list[int], dict[int, int]]:
    cons_parents: dict[int, int] = {root_idx: -1}
    for v in cons_nodes[1:]:
        cons_parents[v] = _find_consensus_parent(v, cons_nodes, not_dup, edge_votes, k_sym, vote_frac, root_idx)
    safe_nodes: list[int] = [root_idx]
    safe_parents: dict[int, int] = {root_idx: -1}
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
    full_scores: Sequence[float],
    post: _F32,
    pool: Sequence[int],
    chunk_ids: NDArray[np.int64],
    *,
    root_idx: int,
) -> list[int]:
    active_set = set(active_nodes)
    ordered = [root_idx]
    emitted = {root_idx}
    rem = [n for n in active_nodes if n != root_idx]
    while rem:
        ready = [n for n in rem if (par := parents.get(n, -1)) < 0 or par in emitted or par not in active_set]
        if not ready:
            ready = rem
        best = max(ready, key=lambda v: (full_scores[v], float(post[pool[v]]), -int(chunk_ids[pool[v]])))
        ordered.append(best)
        emitted.add(best)
        rem.remove(best)
    return ordered


def _edge_payload_tuple(
    idx: RetrievalIndex,
    u_pos: int,
    v_pos: int,
    w_cite_uv: float,
    w_pmi_uv: float,
    eid_uv: int,
) -> _LinkTuple | None:
    if int(idx.path_idx[u_pos]) == int(idx.path_idx[v_pos]):
        return None
    u_cid, v_cid = int(idx.chunk_ids[u_pos]), int(idx.chunk_ids[v_pos])
    if w_cite_uv > 0.0:
        return ("cite", u_cid, v_cid, "")
    if (
        w_pmi_uv > 0.0
        and eid_uv >= 0
        and idx.citation_graph is not None
        and (term := idx.citation_graph.pmi_terms[eid_uv].strip())
    ):
        return ("pmi", u_cid, v_cid, term)
    return None


def _run_forest_ensemble(
    blk: _ForestBlocks,
    elig_nodes: Sequence[int],
    m: int,
    root_idx: int,
    n_bkt: int,
    split_rows: NDArray[np.intp],
    factor: float,
) -> tuple[_F64, _F64, _F64, _F64]:
    other_elig = np.asarray([i for i in elig_nodes if i != root_idx], dtype=np.intp)
    sub_n = max(2, int(math.ceil(_SUBSAMPLE_FRAC * other_elig.size))) if other_elig.size >= 2 else int(other_elig.size)
    elig_cnt = np.zeros(m, dtype=np.float64)
    vote_cnt = np.zeros(m, dtype=np.float64)
    w_sum = np.zeros(m, dtype=np.float64)
    edge_votes = np.zeros((m, m), dtype=np.float64)
    bufs = (
        np.empty((m, m), dtype=np.float64),
        np.empty((m, m), dtype=np.float64),
        np.empty((m, m), dtype=np.float64),
        np.empty((m, m), dtype=np.float64),
        np.empty(m, dtype=np.float64),
        np.empty(m, dtype=np.float64),
    )
    bkt_perm_z = blk.rng.permutation(n_bkt)
    bkt_perm_d = blk.rng.permutation(n_bkt)
    for t_i in range(split_rows.shape[0]):
        iz, id_ = bkt_perm_z[split_rows[t_i]], bkt_perm_d[split_rows[t_i]]
        g_zd_f = factor * (blk.gz_b[iz].sum(axis=0) + blk.gd_b[id_].sum(axis=0))
        q_zd_f = factor * (blk.qz_b[iz].sum(axis=0) + blk.qd_b[id_].sum(axis=0))
        qo_zd = blk.q_tot2_zd - q_zd_f if factor > 1.0 else q_zd_f
        go_use = blk.g_tot2 - g_zd_f if factor > 1.0 else (g_zd_f + blk.g_base)
        c_arr = blk.rng.choice(other_elig, size=sub_n, replace=False) if sub_n > 0 else other_elig
        elig_cnt[root_idx] += 1.0
        elig_cnt[c_arr] += 1.0
        _grow_single_tree(
            blk,
            g_zd_f + blk.g_base,
            go_use,
            q_zd_f + blk.q_base,
            qo_zd + blk.q_base,
            float(blk.t_vec @ qo_zd) + blk.qq_base,
            c_arr,
            root_idx,
            bufs,
            vote_cnt,
            w_sum,
            edge_votes,
        )
    return (
        np.where(elig_cnt > 0.0, vote_cnt / np.maximum(elig_cnt, 1.0), 0.0),
        np.where(elig_cnt > 0.0, w_sum / np.maximum(elig_cnt, 1.0), 0.0),
        edge_votes,
        blk.k_sym,
    )


def _resolve_elig_nodes(idx: RetrievalIndex, pool: Sequence[int], include_wiki: bool, root_idx: int) -> list[int]:
    m = len(pool)
    elig = list(range(m)) if include_wiki else [i for i in range(m) if not is_wiki_rel_path(idx.rel_path_at(pool[i]))]
    if not elig:
        return [root_idx]
    return elig if root_idx in elig else [root_idx, *elig]


def _validate_forest_inputs(idx: RetrievalIndex, q_hat: _F32, pool: Sequence[int], post: _F32, v_dense: _F32) -> _F32:
    q32 = np.asarray(q_hat, dtype=np.float32).ravel()
    if idx.rotator is None or q32.shape[0] != idx.dim or not bool(np.all(np.isfinite(q32))):
        raise YawRuntimeError("CONSISTENCY_ERROR", "Non-finite query vector during fit_explanatory_forest.")
    if pool and (
        not bool(np.all(np.isfinite(v_dense))) or not bool(np.all(np.isfinite(post[np.asarray(pool, dtype=np.intp)])))
    ):
        raise YawRuntimeError("CONSISTENCY_ERROR", "Non-finite pool vector or posterior during fit_explanatory_forest.")
    return q32


def _finalize_explanatory_forest(
    idx: RetrievalIndex,
    pool: Sequence[int],
    post: _F32,
    blk: _ForestBlocks,
    w_cite: _F64,
    w_pmi: _F64,
    pmi_best_eid: NDArray[np.int32],
    elig_nodes: Sequence[int],
    vote_frac: _F64,
    mean_w: _F64,
    edge_votes: _F64,
    k_sym: _F64,
    root_idx: int,
    top_k: int | None,
) -> ExplanatoryForest:
    m = len(pool)
    cons_nodes = [root_idx, *[i for i in elig_nodes if i != root_idx and float(vote_frac[i]) >= 0.5]]
    safe_nodes, safe_parents = _assemble_consensus_parents(
        cons_nodes, blk.not_dup, edge_votes, k_sym, vote_frac, mean_w, root_idx
    )
    s_idx = np.asarray(safe_nodes, dtype=np.intp)
    w_full = _solve_pos_gram_nnls(blk.g_full[np.ix_(s_idx, s_idx)], blk.q_full[s_idx])
    w_by_node = {node: float(w_full[k_i]) for k_i, node in enumerate(safe_nodes)}
    w_by_node[root_idx] = max(w_by_node.get(root_idx, 0.0), 1e-6)
    active = [n for n in safe_nodes if n == root_idx or w_by_node.get(n, 0.0) > 1e-8]
    ordered = _topo_weight_order(
        active, safe_parents, [w_by_node.get(i, 0.0) for i in range(m)], post, pool, idx.chunk_ids, root_idx=root_idx
    )
    cap = len(elig_nodes) if top_k is None else max(1, min(int(top_k), len(elig_nodes)))
    selected_nodes = ordered[:cap]
    selected_set = set(selected_nodes)
    links: list[_LinkTuple] = []
    for v in selected_nodes:
        if (u := safe_parents.get(v, -1)) >= 0 and u in selected_set:
            lk = _edge_payload_tuple(
                idx, int(pool[u]), int(pool[v]), float(w_cite[u, v]), float(w_pmi[u, v]), int(pmi_best_eid[u, v])
            )
            if lk is not None:
                links.append(lk)
    return ExplanatoryForest(
        selected_pos=tuple(int(pool[v]) for v in selected_nodes),
        explanatory_k=len(selected_nodes),
        saturated=len(ordered) <= cap,
        forest_links=tuple(links),
        tail_pos=tuple(int(pool[i]) for i in range(m) if i not in selected_set),
        weights=tuple(w_by_node.get(i, 0.0) for i in range(m)),
    )


def fit_explanatory_forest(
    idx: RetrievalIndex,
    q_hat: _F32,
    pool: Sequence[int],
    post: _F32,
    v_dense: _F32,
    w_cite: _F64,
    w_pmi: _F64,
    pmi_best_eid: NDArray[np.int32],
    lex_incidence: tuple[_Bool, _F64] | None = None,
    *,
    top_k: int | None = None,
    keff_vecs_by_pos: Mapping[int, _F32] | None = None,
    include_wiki: bool = False,
    root_idx: int = 0,
) -> ExplanatoryForest:
    """Fit the canonical real-space Sub+Superspace Random Forest + Conical NNLS explanatory graph over `pool`."""
    q32 = _validate_forest_inputs(idx, q_hat, pool, post, v_dense)
    m = len(pool)
    if m == 0:
        return ExplanatoryForest((), 0, True, (), (), ())
    if m == 1:
        return ExplanatoryForest((int(pool[0]),), 1, True, (), (), (1.0,))
    p_arr = np.asarray(pool, dtype=np.intp)
    v_eff = v_dense.astype(np.float32, copy=True)
    if keff_vecs_by_pos is not None:
        for i, p in enumerate(pool):
            if (kv := keff_vecs_by_pos.get(p)) is not None:
                v_eff[i, :] = kv
    elig_nodes = _resolve_elig_nodes(idx, pool, include_wiki, root_idx)
    lex_b, lex_w = (
        lex_incidence
        if lex_incidence is not None
        else (np.zeros((m, 0), dtype=np.bool_), np.zeros(0, dtype=np.float64))
    )
    n_bkt, split_rows, factor = _bucket_config(idx.dim)
    blk = _build_forest_blocks(idx, q32, p_arr, post, v_eff, w_cite, w_pmi, lex_b, lex_w, elig_nodes, root_idx, n_bkt)
    vote_frac, mean_w, edge_votes, k_sym = _run_forest_ensemble(blk, elig_nodes, m, root_idx, n_bkt, split_rows, factor)
    return _finalize_explanatory_forest(
        idx,
        pool,
        post,
        blk,
        w_cite,
        w_pmi,
        pmi_best_eid,
        elig_nodes,
        vote_frac,
        mean_w,
        edge_votes,
        k_sym,
        root_idx,
        top_k,
    )
