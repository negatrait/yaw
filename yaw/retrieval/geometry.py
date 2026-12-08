"""Subspace orthogonal rotation, vector normalization, and spectral geometry operators."""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import special
from scipy.linalg import get_blas_funcs

from yaw.core import YawRuntimeError, is_strict_int
from yaw.retrieval.db import (
    append_column_row,
    compute_db_fingerprints_and_mean,
    decode_f16_batch,
    freeze_column_buffers,
    iter_sql_in_batches,
    new_column_buffers,
    snapshot_tx,
    validate_chunk_embedding_bytes,
)
from yaw.retrieval.types import (
    TANGENT_COS_CLIP,
    TANGENT_RHO_CLIP,
    ChunkColumns,
    RetrievalIndex,
    Rotator,
    empty_chunk_columns,
)

_ROTATOR_SEED = 0x594157  # Fixed deterministic orthogonal rotator seed ("YAW").
_STREAM_BATCH_SIZE = 16_384
_TANGENT_Z_MAX = math.sqrt(-math.log1p(-TANGENT_RHO_CLIP * TANGENT_RHO_CLIP))
_TANGENT_LUT_BINS = 16_384
_DSYRK: Any = get_blas_funcs("syrk", dtype=np.float64)


def make_hadamard(n: int) -> NDArray[np.float32]:
    """Build a normalized n x n Walsh-Hadamard orthogonal matrix."""
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return (h / math.sqrt(n)).astype(np.float32)


# 3-round random sign/permutation + H_64 block-Hadamard (+ QR tail) is an exact orthogonal isometry
# spreading embedding energy isotropically before Stage-III E1e in-RAM 1-bit sign projection
# (rotate_vectors(idx.rotator, v_pool) >= 0.0).
def build_rotator(dim: int) -> Rotator:
    """Build the deterministic 3-round orthogonal rotator for dimension `dim`."""
    rng = np.random.default_rng(_ROTATOR_SEED + dim)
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


def hilbert_proj_nats(
    cos_vals: NDArray[np.float32] | NDArray[np.float64] | float,
    d_eff: float,
) -> NDArray[np.float64]:
    """Compute exact spherical Hilbert projection mutual information `-0.5 * d_eff * ln(1 - c^2)`."""
    c = np.clip(np.asarray(cos_vals, dtype=np.float64), 0.0, TANGENT_COS_CLIP)
    return -0.5 * float(d_eff) * np.log1p(-(c * c))


def sigmoid(x: float) -> float:
    """Compute numerically stable scalar logistic sigmoid."""
    if x >= 30.0:
        return 1.0
    if x <= -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def grouped_softmax(
    group_ids: NDArray[np.int32],
    logits: NDArray[np.float64],
    n_groups: int,
) -> NDArray[np.float32]:
    """Compute per-group softmax weights in float64 and return float32."""
    if group_ids.size == 0:
        return np.zeros(0, dtype=np.float32)
    g_max = np.full(n_groups, -np.inf, dtype=np.float64)
    np.maximum.at(g_max, group_ids, logits)
    ex = np.exp(logits - g_max[group_ids])
    g_sum = np.bincount(group_ids, weights=ex, minlength=n_groups)
    return (ex / np.maximum(g_sum[group_ids], 1e-30)).astype(np.float32)


def parametric_null_nats_vec(cos_vals: NDArray[np.float64], d_eff: float) -> NDArray[np.float64]:
    """Compute exact Beta-tail null surprisal `-ln I_{1-c^2}((d_eff - 1)/2, 1/2)` in nats."""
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
    """Build a 16,384-bin linear-interpolation LUT for Beta-tail null surprisal over Hilbert `z`."""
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
    i_arr = np.minimum(pos.astype(np.int32), n_bins - 1)
    return lut[i_arr] + (pos - i_arr) * lut_diff[i_arr]


def eval_signed_beta_nats_lut(
    rho: NDArray[np.float64],
    lut: NDArray[np.float64],
    lut_diff: NDArray[np.float64],
    scale: float,
    inv_t_path: float,
) -> NDArray[np.float64]:
    """Evaluate temperature-scaled signed Beta-tail surprisal via LUT for tangent steering."""
    val = _interp_beta_lut(rho, lut, lut_diff, scale) * inv_t_path
    return np.copysign(val, rho)


def eval_pos_beta_nats_lut(
    cos_vals: NDArray[np.float64],
    d_eff: float,
    lut: NDArray[np.float64] | None,
    lut_diff: NDArray[np.float64] | None,
    scale: float,
) -> NDArray[np.float64]:
    """Evaluate positive-cosine Beta-tail null surprisal via LUT with exact asymptotic tail fallback."""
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


def resolve_beta_luts(
    idx: RetrievalIndex,
) -> tuple[
    tuple[NDArray[np.float64], NDArray[np.float64], float],
    tuple[NDArray[np.float64], NDArray[np.float64], float],
]:
    """Return precomputed `(sem_beta_lut, edge_beta_lut)` or build them on-the-fly for unit fixtures."""
    d_eff = max(2.0, float(idx.d_eff))
    sem_lut = idx.sem_beta_lut if idx.sem_beta_lut is not None else build_beta_nats_lut(d_eff)
    edge_lut = idx.edge_beta_lut if idx.edge_beta_lut is not None else build_beta_nats_lut(max(2.0, d_eff - 1.0))
    return sem_lut, edge_lut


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


def fetch_unit_vectors_batch(
    conn: sqlite3.Connection,
    chunk_ids: NDArray[np.int64],
    positions: Sequence[int] | NDArray[np.intp] | NDArray[np.int32],
    mean_vec: NDArray[np.float32],
    *,
    strict: bool = True,
) -> tuple[list[int], NDArray[np.float32]]:
    """Fetch `<f2>` chunk embeddings for `positions`, center with `mean_vec`, and L2-normalize."""
    dim = int(mean_vec.size)
    pos_list = [int(p) for p in positions]
    if not pos_list:
        return [], np.zeros((0, dim), dtype=np.float32)
    req_cids = [int(chunk_ids[p]) for p in pos_list]
    fetched: dict[int, bytes] = {}
    for batch, ph in iter_sql_in_batches(req_cids):
        for cid_val, blob in conn.execute(
            f"SELECT chunk_id, embedding_f16 FROM chunks WHERE chunk_id IN ({ph})",
            batch,
        ).fetchall():
            cid_int = int(cid_val)
            _, ebytes = validate_chunk_embedding_bytes(blob, cid_int, dim)
            fetched[cid_int] = ebytes
    present_pos: list[int] = []
    present_bytes: list[bytes] = []
    for p, cid_int in zip(pos_list, req_cids, strict=True):
        if (ebytes := fetched.get(cid_int)) is None:
            if strict:
                raise YawRuntimeError(
                    "CONSISTENCY_ERROR", f"Missing chunk_id={cid_int} in chunks table during point lookup."
                )
            continue
        present_pos.append(p)
        present_bytes.append(ebytes)
    if not present_pos:
        return [], np.zeros((0, dim), dtype=np.float32)
    mat = decode_f16_batch(b"".join(present_bytes), len(present_pos), dim)
    return present_pos, transform_vectors(mat, mean_vec)


def compute_geometry_streaming(
    conn: sqlite3.Connection,
    *,
    batch_size: int = _STREAM_BATCH_SIZE,
    pass1: tuple[int, int, str, str, NDArray[np.float32]] | None = None,
) -> tuple[int, int, str, str, ChunkColumns, NDArray[np.float32], float]:
    """2-pass bounded-RAM streaming SHA-256 fingerprinting, mean centering, and exact Gram d_eff."""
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
            return 0, 0, vec_sha, src_sha, empty_chunk_columns(), mean_vec, 0.0

        gram = np.zeros((dim, dim), dtype=np.float64, order="F")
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
            off += m
        if off != n:
            raise YawRuntimeError(
                "CONSISTENCY_ERROR", f"Chunk row count drifted between pass 1 ({n}) and pass 2 ({off})."
            )
    d_eff = compute_shannon_d_eff_from_gram(gram, n, dim)
    return n, dim, vec_sha, src_sha, freeze_column_buffers(col_bufs), mean_vec, d_eff
