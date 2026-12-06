"""CSR document-chunk and static citation + non-self-loop PMI diffusion operator builders."""

from __future__ import annotations

import sqlite3

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from yaw.core import YawRuntimeError
from yaw.retrieval.db import snapshot_tx
from yaw.retrieval.geometry import fetch_unit_vectors_batch
from yaw.retrieval.types import TANGENT_RHO_CLIP, CitationGraph, DiffusionOperators


def csr_indptr(counts: NDArray[np.intp] | NDArray[np.int32], size: int) -> NDArray[np.int32]:
    """Build a zero-based int32 CSR indptr array from per-row counts."""
    indptr = np.empty(size + 1, dtype=np.int32)
    indptr[0] = 0
    np.cumsum(counts, dtype=np.int32, out=indptr[1:])
    return indptr


def build_dc_csr(path_idx: NDArray[np.uint32], nd: int) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """Build document-to-chunk CSR arrays from chunk path indices."""
    if nd == 0 or path_idx.size == 0:
        return np.zeros(nd + 1, dtype=np.int32), np.zeros(0, dtype=np.int32)
    indptr = csr_indptr(np.bincount(path_idx, minlength=nd), nd)
    indices = np.argsort(path_idx, kind="stable").astype(np.int32, copy=False)
    return indptr, indices


def _compute_edge_cosines(
    pidx: NDArray[np.int32],
    el_idx: NDArray[np.int32],
    f_rows: NDArray[np.int32],
    f_cols: NDArray[np.int32],
    nd: int,
    *,
    unit_vecs: NDArray[np.float32] | None = None,
    conn: sqlite3.Connection | None = None,
    chunk_ids: NDArray[np.int64] | None = None,
    mean_vec: NDArray[np.float32] | None = None,
) -> NDArray[np.float32]:
    dst_docs = np.unique(f_cols)
    dst_mask = np.zeros(nd, dtype=bool)
    dst_mask[dst_docs] = True
    dst_pos = el_idx[dst_mask[pidx[el_idx]]]
    if unit_vecs is not None:
        vecs = unit_vecs
        dst_local_vec, src_local = dst_pos, f_rows
    else:
        assert conn is not None and chunk_ids is not None and mean_vec is not None
        need_pos = np.unique(np.concatenate([f_rows, dst_pos]))
        with snapshot_tx(conn, require_fts=False):
            present_pos, vecs = fetch_unit_vectors_batch(conn, chunk_ids, need_pos, mean_vec, strict=True)
        if len(present_pos) != int(need_pos.size):
            raise YawRuntimeError("CONSISTENCY_ERROR", "Missing chunk embedding while building citation edge cosines.")
        dst_local_vec = np.searchsorted(need_pos, dst_pos)
        src_local = np.searchsorted(need_pos, f_rows)
    doc_sum = np.zeros((dst_docs.size, int(vecs.shape[1])), dtype=np.float64)
    if dst_pos.size > 0:
        np.add.at(doc_sum, np.searchsorted(dst_docs, pidx[dst_pos]), vecs[dst_local_vec])
    norms = np.linalg.norm(doc_sum, axis=1, keepdims=True)
    doc_mu = np.where(norms > 1e-12, doc_sum / np.maximum(norms, 1e-12), 0.0).astype(np.float32)
    return np.sum(vecs[src_local] * doc_mu[np.searchsorted(dst_docs, f_cols)], axis=1).astype(np.float32, copy=False)


def _resolve_citation_edge_weights(
    cg: CitationGraph,
    u_all: NDArray[np.int32],
    pidx: NDArray[np.int32],
    el: NDArray[np.bool_],
    el_idx: NDArray[np.int32],
    doc_sz: NDArray[np.float32],
    nd: int,
    *,
    chunk_ids: NDArray[np.int64] | None,
    conn: sqlite3.Connection | None,
    mean_vec: NDArray[np.float32] | None,
    unit_vecs: NDArray[np.float32] | None,
    base_ops: DiffusionOperators | None,
) -> tuple[
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.float32],
    NDArray[np.float32],
]:
    full_doc_sz = (cg.dc_indptr[1:] - cg.dc_indptr[:-1]).astype(np.float32, copy=False)
    if (
        base_ops is not None
        and base_ops.edge_f_rows is not None
        and base_ops.edge_f_cols is not None
        and base_ops.edge_c_ud is not None
        and base_ops.edge_inv_s_ud is not None
        and bool(np.all((doc_sz == 0.0) | (doc_sz == full_doc_sz)))
    ):
        f_keep = el[base_ops.edge_f_rows] & (doc_sz[base_ops.edge_f_cols] > 0.0)
        return (
            base_ops.edge_f_rows[f_keep],
            base_ops.edge_f_cols[f_keep],
            base_ops.edge_c_ud[f_keep],
            base_ops.edge_inv_s_ud[f_keep],
        )

    f_rows_all = np.repeat(u_all, cg.fi[1:] - cg.fi[:-1]).astype(np.int32, copy=False)
    f_cols_all = cg.fx.astype(np.int32, copy=False)
    f_keep = el[f_rows_all] & (doc_sz[f_cols_all] > 0.0)
    f_rows = f_rows_all[f_keep]
    f_cols = f_cols_all[f_keep]
    if f_rows.size == 0:
        empty_i = np.zeros(0, dtype=np.int32)
        empty_f = np.zeros(0, dtype=np.float32)
        return empty_i, empty_i, empty_f, empty_f
    if f_rows.size > 1:
        if bool(np.any((f_rows[:-1] == f_rows[1:]) & (f_cols[:-1] > f_cols[1:]))):
            lex_order = np.lexsort((f_cols, f_rows))
            f_rows = f_rows[lex_order]
            f_cols = f_cols[lex_order]
        if bool(np.any((f_rows[:-1] == f_rows[1:]) & (f_cols[:-1] == f_cols[1:]))):
            raise YawRuntimeError("CONSISTENCY_ERROR", "Duplicate (f_rows, f_cols) edge in citation_graph.")

    if unit_vecs is not None:
        c_ud_raw = _compute_edge_cosines(pidx, el_idx, f_rows, f_cols, nd, unit_vecs=unit_vecs)
    elif conn is not None and chunk_ids is not None and mean_vec is not None:
        c_ud_raw = _compute_edge_cosines(
            pidx, el_idx, f_rows, f_cols, nd, conn=conn, chunk_ids=chunk_ids, mean_vec=mean_vec
        )
    else:
        raise YawRuntimeError(
            "CONSISTENCY_ERROR",
            "build_diffusion_operators requires unit_vecs or conn+chunk_ids+mean_vec when citation edges exist.",
        )

    edge_c_ud = np.clip(c_ud_raw, -TANGENT_RHO_CLIP, TANGENT_RHO_CLIP).astype(np.float32)
    edge_inv_s_ud = (1.0 / np.sqrt(np.maximum(1e-6, 1.0 - edge_c_ud.astype(np.float64) ** 2))).astype(np.float32)
    return f_rows, f_cols, edge_c_ud, edge_inv_s_ud


def _build_citation_edge_buffers(
    cg: CitationGraph,
    u_all: NDArray[np.int32],
    pidx: NDArray[np.int32],
    el: NDArray[np.bool_],
    el_idx: NDArray[np.int32],
    *,
    chunk_ids: NDArray[np.int64] | None,
    conn: sqlite3.Connection | None,
    mean_vec: NDArray[np.float32] | None,
    unit_vecs: NDArray[np.float32] | None,
    base_ops: DiffusionOperators | None,
) -> tuple[
    sp.csr_array | None,
    sp.csr_array | None,
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.int32] | None,
    NDArray[np.int32] | None,
    NDArray[np.float32] | None,
    NDArray[np.float32] | None,
    NDArray[np.int32] | None,
    NDArray[np.int32] | None,
    NDArray[np.int32] | None,
    NDArray[np.int32] | None,
    int,
]:
    n = int(pidx.size)
    nd = len(cg.doc_titles)
    has_fwd = np.zeros(n, dtype=np.float32)
    has_rev = np.zeros(n, dtype=np.float32)
    if n == 0 or nd == 0 or cg.fx.size == 0 or el_idx.size == 0:
        return None, None, has_fwd, has_rev, None, None, None, None, None, None, None, None, 0

    doc_sz = np.bincount(pidx[el_idx], minlength=nd).astype(np.float32)
    f_rows, f_cols, edge_c_ud, edge_inv_s_ud = _resolve_citation_edge_weights(
        cg,
        u_all,
        pidx,
        el,
        el_idx,
        doc_sz,
        nd,
        chunk_ids=chunk_ids,
        conn=conn,
        mean_vec=mean_vec,
        unit_vecs=unit_vecs,
        base_ops=base_ops,
    )
    if f_rows.size == 0:
        return None, None, has_fwd, has_rev, None, None, None, None, None, None, None, None, 0

    d_own = sp.csr_array(
        (1.0 / np.maximum(doc_sz[pidx[el_idx]], 1.0), (el_idx, pidx[el_idx])),
        shape=(n, nd),
        dtype=np.float32,
    )
    out_deg = np.bincount(f_rows, minlength=n)
    has_fwd = (out_deg > 0).astype(np.float32)
    edge_fwd_indptr = csr_indptr(out_deg, n)
    edge_t_order = np.lexsort((f_rows, f_cols)).astype(np.int32)
    in_deg_doc = np.bincount(f_cols, minlength=nd)
    edge_t_indptr = csr_indptr(in_deg_doc, nd)
    edge_t_indices = f_rows[edge_t_order].astype(np.int32, copy=False)
    d_id_t = sp.csr_array(
        (np.ones(el_idx.size, dtype=np.float32), (pidx[el_idx], el_idx)),
        shape=(nd, n),
        dtype=np.float32,
    )
    has_rev = (el & (in_deg_doc[pidx] > 0)).astype(np.float32)
    return (
        d_own,
        d_id_t,
        has_fwd,
        has_rev,
        f_rows,
        f_cols,
        edge_c_ud,
        edge_inv_s_ud,
        edge_fwd_indptr,
        edge_t_order,
        edge_t_indptr,
        edge_t_indices,
        nd,
    )


def _build_pmi_buffers(
    cg: CitationGraph,
    el: NDArray[np.bool_],
    n: int,
    n_elig: int,
) -> tuple[
    sp.csr_array | None,
    sp.csr_array | None,
    NDArray[np.float32] | None,
    NDArray[np.float32] | None,
    NDArray[np.float32],
]:
    has_pmi = np.zeros(n, dtype=np.float32)
    n_pmi = len(cg.pmi_terms)
    if n == 0 or n_pmi == 0 or cg.cpmi_indices.size == 0 or n_elig == 0:
        return None, None, None, None, has_pmi
    if n_elig == n:
        b_ptr = cg.cpmi_indptr
        b_idx = cg.cpmi_indices
        t_deg = (cg.pmi_indptr[1:] - cg.pmi_indptr[:-1]).astype(np.int32, copy=False)
        pmi_df = t_deg.astype(np.float32)
        c2p_t_indptr = cg.pmi_indptr
        c2p_t_indices = cg.pmi_indices
    else:
        deg = cg.cpmi_indptr[1:] - cg.cpmi_indptr[:-1]
        b_ptr = csr_indptr(np.where(el, deg, 0), n)
        if b_ptr[-1] == 0:
            return None, None, None, None, has_pmi
        b_idx = cg.cpmi_indices[np.repeat(el, deg)]
        c2p_t_indices = cg.pmi_indices[el[cg.pmi_indices]]
        pmi_df = np.bincount(b_idx, minlength=n_pmi).astype(np.float32)
        t_deg = pmi_df.astype(np.int32)
        c2p_t_indptr = csr_indptr(t_deg, n_pmi)

    pmi_idf = np.where(
        pmi_df > 0.0,
        np.log((float(n_elig) + 1.0) / (np.maximum(pmi_df, 1.0) + 0.5)),
        0.0,
    ).astype(np.float32)
    b_data = pmi_idf[b_idx]
    nz_rows = np.flatnonzero(b_ptr[1:] > b_ptr[:-1])
    pr_sum = np.zeros(n, dtype=np.float32)
    pr_sum[nz_rows] = np.add.reduceat(b_data, b_ptr[nz_rows])
    pc_sum = pmi_df * pmi_idf
    r_inv = np.where(pr_sum > 0.0, 1.0 / np.maximum(pr_sum, 1e-12), 0.0).astype(np.float32)
    c_inv = np.where(pc_sum > 0.0, 1.0 / np.maximum(pc_sum, 1e-12), 0.0).astype(np.float32)
    c2p_data = b_data * np.repeat(r_inv, b_ptr[1:] - b_ptr[:-1])
    p2c_data = b_data * c_inv[b_idx]
    self_pmi = np.zeros(n, dtype=np.float32)
    self_pmi[nz_rows] = np.add.reduceat(c2p_data * p2c_data, b_ptr[nz_rows])
    non_self_pmi = np.maximum(np.float32(1.0) - self_pmi, np.float32(0.0))
    has_pmi = (el & (non_self_pmi > 1e-6)).astype(np.float32)
    pmi_scale = np.where(has_pmi > 0.0, 1.0 / np.maximum(non_self_pmi, 1e-6), 0.0).astype(np.float32)
    p2c = sp.csr_array((p2c_data, b_idx, b_ptr), shape=(n, n_pmi), copy=False)
    c2p_t_data = (np.repeat(pmi_idf, t_deg) * r_inv[c2p_t_indices]).astype(np.float32, copy=False)
    c2p_t = sp.csr_array((c2p_t_data, c2p_t_indices, c2p_t_indptr), shape=(n_pmi, n), copy=False)
    return p2c, c2p_t, self_pmi, pmi_scale, has_pmi


def build_diffusion_operators(
    cg: CitationGraph,
    path_idx: NDArray[np.uint32],
    *,
    chunk_ids: NDArray[np.int64] | None = None,
    conn: sqlite3.Connection | None = None,
    mean_vec: NDArray[np.float32] | None = None,
    unit_vecs: NDArray[np.float32] | None = None,
    eligible: NDArray[np.bool_] | None = None,
    base_ops: DiffusionOperators | None = None,
) -> DiffusionOperators:
    """Build static O(nnz) forward/transpose citation + non-self-loop PMI operators using exact `<f2>` cosines."""
    n = int(path_idx.size)
    u_all = np.arange(n, dtype=np.int32)
    pidx = path_idx.astype(np.int32, copy=False)
    el = np.ones(n, dtype=bool) if eligible is None else np.asarray(eligible, dtype=bool).reshape(n)
    el_idx = u_all if eligible is None else np.flatnonzero(el).astype(np.int32, copy=False)
    (
        d_own,
        d_id_t,
        has_fwd,
        has_rev,
        edge_f_rows,
        edge_f_cols,
        edge_c_ud,
        edge_inv_s_ud,
        edge_fwd_indptr,
        edge_t_order,
        edge_t_indptr,
        edge_t_indices,
        edge_nd,
    ) = _build_citation_edge_buffers(
        cg,
        u_all,
        pidx,
        el,
        el_idx,
        chunk_ids=chunk_ids,
        conn=conn,
        mean_vec=mean_vec,
        unit_vecs=unit_vecs,
        base_ops=base_ops,
    )
    p2c, c2p_t, self_pmi, pmi_scale, has_pmi = _build_pmi_buffers(cg, el, n, int(el_idx.size))
    m_cnt = has_fwd + has_rev + has_pmi
    inv_m = np.where(el & (m_cnt > 0.0), 1.0 / np.maximum(m_cnt, 1.0), 0.0).astype(np.float32)
    return DiffusionOperators(
        d_own=d_own,
        m_fwd_t=None,
        r_rev=None,
        d_id_t=d_id_t,
        p2c=p2c,
        c2p_t=c2p_t,
        self_pmi=self_pmi,
        pmi_scale=pmi_scale,
        inv_m=inv_m,
        edge_f_rows=edge_f_rows,
        edge_f_cols=edge_f_cols,
        edge_c_ud=edge_c_ud,
        edge_inv_s_ud=edge_inv_s_ud,
        edge_fwd_indptr=edge_fwd_indptr,
        edge_t_order=edge_t_order,
        edge_t_indptr=edge_t_indptr,
        edge_t_indices=edge_t_indices,
        edge_nd=edge_nd,
    )
