"""1-bit Extended SoA RaBitQ quantization, Beta-tail LUT, and spectral operators."""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Sequence
from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy import special
from scipy.linalg import get_blas_funcs

from yaw.core import YawRuntimeError, is_strict_int
from yaw.retrieval.db import (
    append_column_row,
    compute_db_fingerprints_and_mean,
    decode_f16_batch,
    freeze_column_buffers,
    new_column_buffers,
    snapshot_tx,
    validate_chunk_embedding_bytes,
)
from yaw.retrieval.types import TANGENT_RHO_CLIP, ChunkColumns, Rotator, empty_chunk_columns

_RABITQ_SEED = 0x594157  # Fixed deterministic orthogonal rotator seed ("YAW").
_TANGENT_Z_MAX = math.sqrt(-math.log1p(-TANGENT_RHO_CLIP * TANGENT_RHO_CLIP))
_TANGENT_LUT_BINS = 16384
_STREAM_BATCH_SIZE = 16_384
_DSYRK: Any = get_blas_funcs("syrk", dtype=np.float64)

_BYTE_BITS_TBL: NDArray[np.float32] = (
    np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder="little").astype(np.float32) * 2.0 - 1.0
)


def make_hadamard(n: int) -> NDArray[np.float32]:
    """Build a normalized n x n Walsh-Hadamard orthogonal matrix."""
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return (h / math.sqrt(n)).astype(np.float32)


def build_rotator(dim: int) -> Rotator:
    """Build the deterministic 3-round orthogonal rotator for dimension `dim`."""
    rng = np.random.default_rng(_RABITQ_SEED + dim)
    h64 = make_hadamard(64)
    signs = tuple(rng.choice([-1.0, 1.0], size=dim).astype(np.float32) for _ in range(3))
    perms = tuple(rng.permutation(dim) for _ in range(3))
    rem = dim % 64
    tail_q: NDArray[np.float32] | None = None
    if rem > 0:
        q_mat, r_mat = np.linalg.qr(rng.standard_normal((rem, rem)))
        diag = np.sign(np.diag(r_mat))
        diag[diag == 0.0] = 1.0
        tail_q = (q_mat * diag).astype(np.float32)
    return Rotator(dim=dim, h64=h64, signs=signs, perms=perms, tail_q=tail_q)


def rotate_vectors(rot: Rotator, arr: NDArray[np.float32]) -> NDArray[np.float32]:
    """Apply the 3-round orthogonal block-Hadamard + QR tail rotation."""
    is_1d = arr.ndim == 1
    y = arr[None, :].astype(np.float32, copy=True) if is_1d else arr.astype(np.float32, copy=True)
    buf = np.empty_like(y)
    n_blocks = rot.dim // 64
    head_end = n_blocks * 64
    for s, p in zip(rot.signs, rot.perms, strict=True):
        y *= s
        np.take(y, p, axis=1, out=buf)
        y, buf = buf, y
        if n_blocks > 0:
            if rot.tail_q is None:
                np.matmul(y.reshape(-1, 64), rot.h64, out=buf.reshape(-1, 64))
                y, buf = buf, y
            else:
                y[:, :head_end] = (y[:, :head_end].reshape(-1, 64) @ rot.h64).reshape(-1, head_end)
        if rot.tail_q is not None:
            y[:, head_end:] = y[:, head_end:] @ rot.tail_q
    return y[0] if is_1d else y


def normalize_embedding_batch(
    raw: Any,
    *,
    expected_rows: int | None = None,
    expected_dim: int | None = None,
    label: str = "Embedder",
) -> NDArray[np.float32]:
    """Validate embedding shape, finiteness, and non-zero norms, returning L2-unit float32 rows."""
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 1 and (expected_rows is None or expected_rows == 1):
        arr = arr.reshape(1, -1)
    if (
        arr.ndim != 2
        or arr.shape[1] < 1
        or (expected_rows is not None and arr.shape[0] != expected_rows)
        or (expected_dim is not None and arr.shape[1] != expected_dim)
    ):
        raise YawRuntimeError("MODEL_ERROR", f"{label} produced invalid embedding array shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise YawRuntimeError("MODEL_ERROR", f"{label} produced non-finite embedding values.")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise YawRuntimeError("MODEL_ERROR", f"{label} produced zero-norm embedding vector.")
    return (arr / norms).astype(np.float32, copy=False)


def transform_vectors(raw_vecs: NDArray[np.float32], mean_vec: NDArray[np.float32]) -> NDArray[np.float32]:
    """Mean-center and L2-normalize vectors with zero-norm protection."""
    out = raw_vecs.astype(np.float32, copy=False) - mean_vec.astype(np.float32, copy=False)
    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    mask = norms > np.float32(1e-12)
    if bool(mask.all()):
        out /= norms
    else:
        safe = np.where(mask, norms, np.float32(1.0))
        np.divide(out, safe, out=out)
        out *= mask
    return out


def compute_shannon_d_eff_from_gram(gram: NDArray[np.float64], n: int, d: int) -> float:
    """Compute exact Shannon spectral entropy effective dimension from a centered-unit Gram matrix."""
    if n < 2:
        return float(max(2, d))
    eigvals = np.linalg.eigvalsh(gram, UPLO="U") / float(n)
    pos = eigvals[eigvals > 1e-12]
    total = float(pos.sum())
    if pos.size == 0 or total <= 1e-12:
        return float(max(2, min(d, max(2, n))))
    probs = pos / total
    ent = -float(np.sum(probs * np.log(probs)))
    return max(2.0, math.exp(ent))


def compute_shannon_d_eff(centered_unit: NDArray[np.float32]) -> float:
    """Compute exact full-sample Shannon spectral entropy effective dimension via Gram eigvalsh."""
    n, d = centered_unit.shape
    if n < 2:
        return float(max(2, d))
    if n < d:
        gram = _DSYRK(1.0, centered_unit.astype(np.float64), trans=0)
    else:
        gram = np.zeros((d, d), dtype=np.float64, order="F")
        for s in range(0, n, 1024):
            _DSYRK(1.0, centered_unit[s : s + 1024].astype(np.float64).T, trans=0, beta=1.0, c=gram, overwrite_c=True)
    return compute_shannon_d_eff_from_gram(gram, n, d)


def pack_rabitq_soa(unit_vecs: NDArray[np.float32], rot: Rotator) -> tuple[NDArray[np.uint8], NDArray[np.float32]]:
    """Quantize unit vectors into SoA uint8[W*8, N] bit-packed codes + ip_norm[N]."""
    n, d = unit_vecs.shape
    w = (d + 63) // 64
    if n == 0:
        return np.zeros((w * 8, 0), dtype=np.uint8), np.zeros(0, dtype=np.float32)
    rotated = rotate_vectors(rot, unit_vecs)
    packed_t = np.packbits(rotated >= 0.0, axis=1, bitorder="little").T
    if packed_t.shape[0] == w * 8:
        codes = np.ascontiguousarray(packed_t, dtype=np.uint8)
    else:
        codes = np.zeros((w * 8, n), dtype=np.uint8)
        codes[: packed_t.shape[0], :] = packed_t
    inv_sqrt_d = np.float32(1.0 / math.sqrt(d))
    np.abs(rotated, out=rotated)
    ip_norm = np.maximum(rotated.sum(axis=1) * inv_sqrt_d, np.float32(inv_sqrt_d * 0.5))
    return codes, ip_norm


def build_rabitq_lut(rotated_q: NDArray[np.float32], dim: int) -> tuple[int, NDArray[np.float32]]:
    """Build `(active_bytes, lut)` of shape `(active_bytes, 256)` (`float32`) for 1-bit byte-LUT scoring."""
    active_bytes = (dim + 7) // 8
    q_scaled = np.zeros(active_bytes * 8, dtype=np.float32)
    q_scaled[:dim] = rotated_q * np.float32(1.0 / math.sqrt(dim))
    lut = (q_scaled.reshape(active_bytes, 8) @ _BYTE_BITS_TBL.T).astype(np.float32, copy=False)
    return active_bytes, lut


def rabitq_dot_lut(codes: NDArray[np.uint8], rotated_q: NDArray[np.float32], dim: int) -> NDArray[np.float32]:
    """Compute <x_bar_i, rotated_q> using L1/L2-blocked zero-2D-allocation byte-LUT accumulation."""
    n = codes.shape[1]
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    active_bytes, lut = build_rabitq_lut(rotated_q, dim)
    acc = np.zeros(n, dtype=np.float32)
    codes_act = codes[:active_bytes]
    row_range = range(active_bytes)
    block_size = 8_192 if n <= 16_384 else 32_768
    for s in range(0, n, block_size):
        e = min(n, s + block_size)
        buf = acc[s:e]
        blk = codes_act[:, s:e]
        for b in row_range:
            buf += lut[b, blk[b]]
    return acc


def rabitq_cosine_lut_positions(
    codes: NDArray[np.uint8],
    ip_norm: NDArray[np.float32],
    rotated_q: NDArray[np.float32],
    dim: int,
    positions: NDArray[np.intp],
) -> NDArray[np.float32]:
    """Score arbitrary selected column indices `positions` via exact 1-bit RaBitQ cosine LUT."""
    pos = np.asarray(positions, dtype=np.intp)
    m = int(pos.size)
    if m == 0:
        return np.zeros(0, dtype=np.float32)
    active_bytes, lut = build_rabitq_lut(rotated_q, dim)
    sub = np.ascontiguousarray(codes[:active_bytes, pos], dtype=np.uint8)
    acc = np.zeros(m, dtype=np.float32)
    for b in range(active_bytes):
        acc += lut[b, sub[b]]
    return (acc / np.maximum(ip_norm[pos], 1e-6)).astype(np.float32, copy=False)


def unpack_1bit_signed(codes: NDArray[np.uint8], indices: Sequence[int], dim: int) -> NDArray[np.float32]:
    """Unpack 1-bit SoA codes into signed +/- 1/sqrt(dim) float32 vectors."""
    idx_arr = np.asarray(indices, dtype=np.intp).ravel()
    if idx_arr.size == 0:
        return np.zeros((0, dim), dtype=np.float32)
    active_bytes = (dim + 7) // 8
    sub = np.ascontiguousarray(codes[:active_bytes, idx_arr].T, dtype=np.uint8)
    bits = np.unpackbits(sub, axis=1, bitorder="little")[:, :dim]
    inv_sqrt_d = np.float32(1.0 / math.sqrt(dim))
    return ((bits.astype(np.float32) * np.float32(2.0) - np.float32(1.0)) * inv_sqrt_d).astype(np.float32, copy=False)


def pack_doc_1bit_codes(
    codes: NDArray[np.uint8],
    dim: int,
    el_idx: NDArray[np.int32],
    pidx: NDArray[np.int32],
    nd: int,
) -> NDArray[np.uint8]:
    """Pack uint8[active_bytes, nd] doc 1-bit sign codes (0.0 ties broken by first eligible chunk)."""
    active_bytes = (dim + 7) // 8
    if nd <= 0 or el_idx.size == 0:
        return np.zeros((active_bytes, max(0, nd)), dtype=np.uint8)
    pidx_el = pidx[el_idx].astype(np.int32, copy=False)
    first_c = np.full(nd, -1, dtype=np.int32)
    first_c[pidx_el[::-1]] = el_idx[::-1]
    w = np.where(first_c[pidx_el] == el_idx, np.int32(3), np.int32(2))
    m_doc = sp.csr_array(
        (w, (pidx_el, np.arange(el_idx.size, dtype=np.int32))), shape=(nd, el_idx.size), dtype=np.int32
    )
    doc_codes = np.zeros((active_bytes, nd), dtype=np.uint8)
    for b0 in range(0, active_bytes, 8):
        b1 = min(active_bytes, b0 + 8)
        w_d = min(dim, b1 * 8) - b0 * 8
        sub = np.ascontiguousarray(codes[b0:b1, el_idx].T, dtype=np.uint8)
        signed = np.unpackbits(sub, axis=1, bitorder="little")[:, :w_d].astype(np.int32) * 2 - 1
        doc_codes[b0:b1, :] = np.packbits((m_doc @ signed) > 0, axis=1, bitorder="little").T
    return doc_codes


def compute_edge_ham_cos(
    codes: NDArray[np.uint8],
    doc_codes: NDArray[np.uint8],
    f_rows: NDArray[np.int32],
    f_cols: NDArray[np.int32],
    dim: int,
) -> NDArray[np.float32]:
    """Compute spherical edge cosines cos(pi * hamming(u, d) / dim) via bitwise XOR + popcount."""
    m_edges = int(f_rows.size)
    if m_edges == 0:
        return np.zeros(0, dtype=np.float32)
    active_bytes = (dim + 7) // 8
    h_ud = np.empty(m_edges, dtype=np.int32)
    rem = dim % 8
    last_mask = np.uint8((1 << rem) - 1) if rem != 0 else np.uint8(0xFF)
    block = 16384
    for s in range(0, m_edges, block):
        e = min(m_edges, s + block)
        xb = np.bitwise_xor(codes[:active_bytes, f_rows[s:e]], doc_codes[:active_bytes, f_cols[s:e]])
        if rem != 0:
            xb[active_bytes - 1] &= last_mask
        h_ud[s:e] = np.bitwise_count(xb).sum(axis=0, dtype=np.int32)
    return np.cos(math.pi * h_ud.astype(np.float64) / float(dim)).astype(np.float32)


def grouped_softmax(group_ids: NDArray[np.int32], logits: NDArray[np.float64], n_groups: int) -> NDArray[np.float32]:
    """Evaluate numerically stabilized per-group softmax over flat COO edge logits."""
    if group_ids.size == 0:
        return np.zeros(0, dtype=np.float32)
    g_max = np.full(n_groups, -np.inf, dtype=np.float64)
    np.maximum.at(g_max, group_ids, logits)
    ex = np.exp(logits - g_max[group_ids])
    g_sum = np.bincount(group_ids, weights=ex, minlength=n_groups)
    return (ex / np.maximum(g_sum[group_ids], 1e-30)).astype(np.float32)


def parametric_null_nats_vec(cos_vals: NDArray[np.float64], d_eff: float) -> NDArray[np.float64]:
    """Evaluate exact two-sided regularized incomplete Beta spherical-null surprisal nats."""
    out = np.zeros_like(cos_vals, dtype=np.float64)
    pos = cos_vals > 0.0
    if not np.any(pos):
        return out
    c = np.minimum(cos_vals[pos], 1.0 - 1e-15)
    a = max(0.5, 0.5 * (d_eff - 1.0))
    one_m_c2 = np.maximum(1e-30, 1.0 - c * c)
    p_two = special.betainc(a, 0.5, one_m_c2)
    low = p_two <= 1e-300
    vals = -np.log(np.maximum(p_two, 1e-300))
    if np.any(low):
        asymp = a * np.log(one_m_c2[low]) - math.log(a) - float(special.betaln(a, 0.5))
        vals[low] = -asymp
    out[pos] = np.maximum(0.0, vals)
    return out


def build_beta_nats_lut(
    d_eff: float, n_bins: int = _TANGENT_LUT_BINS
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Precompute a piecewise-linear Beta-tail surprisal LUT parameterized by z = sqrt(-log1p(-c^2))."""
    z_grid = np.linspace(0.0, _TANGENT_Z_MAX, n_bins + 1, dtype=np.float64)
    c_grid = np.sqrt(-np.expm1(-z_grid * z_grid))
    lut = parametric_null_nats_vec(c_grid, d_eff)
    return lut, np.diff(lut), float(n_bins) / _TANGENT_Z_MAX


def _interp_beta_lut(
    vals: NDArray[np.float64],
    lut: NDArray[np.float64],
    lut_diff: NDArray[np.float64],
    scale: float,
) -> NDArray[np.float64]:
    z = np.sqrt(-np.log1p(-vals * vals))
    n_bins = lut_diff.size
    pos = np.minimum(z * scale, float(n_bins))
    idx = np.minimum(pos.astype(np.int32), n_bins - 1)
    return lut[idx] + (pos - idx) * lut_diff[idx]


def eval_signed_beta_nats_lut(
    rho: NDArray[np.float64],
    lut: NDArray[np.float64],
    lut_diff: NDArray[np.float64],
    scale: float,
    inv_t_path: float,
) -> NDArray[np.float64]:
    """Interpolate signed Beta-tail surprisal logits from the precomputed LUT."""
    val = _interp_beta_lut(rho, lut, lut_diff, scale) * inv_t_path
    return np.copysign(val, rho)


def eval_pos_beta_nats_lut(
    cos_vals: NDArray[np.float64],
    d_eff: float,
    lut: NDArray[np.float64] | None,
    lut_diff: NDArray[np.float64] | None,
    scale: float,
) -> NDArray[np.float64]:
    """Evaluate spherical-null surprisal nats via cached LUT on `[0, TANGENT_RHO_CLIP]`, exact above."""
    if lut is None or lut_diff is None or scale <= 0.0:
        return parametric_null_nats_vec(cos_vals, d_eff)
    out = np.zeros_like(cos_vals, dtype=np.float64)
    tail = cos_vals > TANGENT_RHO_CLIP
    mid = (cos_vals > 0.0) & (~tail)
    if np.any(mid):
        out[mid] = _interp_beta_lut(cos_vals[mid], lut, lut_diff, scale)
    if np.any(tail):
        out[tail] = parametric_null_nats_vec(cos_vals[tail], d_eff)
    return out


def compute_rabitq_streaming(
    conn: sqlite3.Connection,
    *,
    batch_size: int = _STREAM_BATCH_SIZE,
    pass1: tuple[int, int, str, str, NDArray[np.float32]] | None = None,
) -> tuple[int, int, str, str, ChunkColumns, NDArray[np.float32], NDArray[np.uint8], NDArray[np.float32], float]:
    """2-pass bounded-RAM streaming SHA-256 fingerprinting, SoA RaBitQ packing, and exact Gram d_eff."""
    if not is_strict_int(batch_size, min_value=1):
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    with snapshot_tx(conn, require_fts=False):
        if pass1 is None:
            n, dim, vec_sha, src_sha, _cols, mean_vec = compute_db_fingerprints_and_mean(
                conn, batch_size=batch_size, collect_columns=False, compute_mean=True
            )
        else:
            n, dim, vec_sha, src_sha, mean_vec = pass1
        if n == 0:
            empty_u8, empty_f32 = np.zeros((0, 0), dtype=np.uint8), np.zeros(0, dtype=np.float32)
            return 0, 0, vec_sha, src_sha, empty_chunk_columns(), mean_vec, empty_u8, empty_f32, 0.0

        w = (dim + 63) // 64
        codes = np.empty((w * 8, n), dtype=np.uint8)
        ip_norm = np.empty(n, dtype=np.float32)
        gram = np.zeros((dim, dim), dtype=np.float64, order="F")
        rot = build_rotator(dim)
        col_bufs = new_column_buffers()
        cur = conn.execute(
            "SELECT chunk_id, embedding_f16, rel_path, start_line, end_line, "
            "char_start, char_end, ast_island_start, ast_island_end "
            "FROM chunks ORDER BY chunk_id ASC"
        )
        off = 0
        while rows := cur.fetchmany(batch_size):
            buf = bytearray()
            for cid, raw_emb, rel_val, sl, el, cs, ce, is_, ie in rows:
                _, ebytes = validate_chunk_embedding_bytes(raw_emb, cid, dim)
                buf.extend(ebytes)
                append_column_row(col_bufs, cid, rel_val, sl, el, cs, ce, is_, ie)
            m = len(rows)
            unit_b = transform_vectors(decode_f16_batch(buf, m, dim), mean_vec)
            _DSYRK(1.0, unit_b.astype(np.float64).T, trans=0, beta=1.0, c=gram, overwrite_c=True)
            codes[:, off : off + m], ip_norm[off : off + m] = pack_rabitq_soa(unit_b, rot)
            off += m
        if off != n:
            raise YawRuntimeError(
                "CONSISTENCY_ERROR", f"Chunk row count drifted between pass 1 ({n}) and pass 2 ({off})."
            )
    d_eff = compute_shannon_d_eff_from_gram(gram, n, dim)
    return n, dim, vec_sha, src_sha, freeze_column_buffers(col_bufs), mean_vec, codes, ip_norm, d_eff


def sigmoid(x: float) -> float:
    """Numerically clamped logistic sigmoid."""
    if x >= 30.0:
        return 1.0
    if x <= -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))
