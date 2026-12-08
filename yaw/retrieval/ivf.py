"""Coarse 4-bit IVF ANN index construction, immutable generation cache, and incremental delta sync."""

from __future__ import annotations

import contextlib
import hashlib
import itertools
import math
import os
import sqlite3
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from rabitqlib import FormatError, IvfIndex

from yaw.core import YawRuntimeError, is_strict_int, write_text_atomic, write_via_temp_atomic
from yaw.retrieval.db import decode_f16_batch, iter_sql_in_batches, snapshot_tx, validate_chunk_embedding_bytes
from yaw.retrieval.geometry import transform_vectors
from yaw.retrieval.types import IVF_MIN_CHUNKS, CoarseIvfIndex

IVF_MIN_DIM = 64
IVF_NBITS = 4
_IVF_SEED = 0x594157
_IVF_TRAIN_SAMPLE = 65_536
_IVF_ADD_BATCH = 65_536
_META_MAGIC = b"YIV1"
_META_HEADER = struct.Struct("<4s6I")
_IVF_LOAD_ERRORS = (OSError, RuntimeError, ValueError, FormatError)
_GEN_SEQ_LOCK = threading.Lock()
_PUBLISH_LOCK = threading.Lock()
_GEN_COUNTER = itertools.count(1)


def _validate_batch_size(batch_size: int) -> int:
    if not is_strict_int(batch_size, min_value=1):
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    return batch_size


@dataclass(frozen=True, slots=True)
class _IvfCacheMeta:
    dim: int
    nbits: int
    num_clusters: int
    n_stored: int
    n_tombstones: int
    vec_sha: str
    mean_vec: NDArray[np.float32]
    point_chunk_ids: NDArray[np.int64]
    point_emb_crc: NDArray[np.uint64]


def _next_gen_id(vec_sha: str) -> str:
    with _GEN_SEQ_LOCK:
        seq = next(_GEN_COUNTER)
    return f"{vec_sha[:12]}-{os.getpid()}-{time.time_ns()}-{seq}"


def _resolve_db_path(conn: sqlite3.Connection) -> Path | None:
    for _seq, name, file_str in conn.execute("PRAGMA database_list").fetchall():
        if name == "main":
            if not file_str or file_str == ":memory:":
                return None
            return Path(file_str)
    return None


def _chunk_emb_crc(ebytes: bytes) -> int:
    return int.from_bytes(hashlib.sha256(ebytes).digest()[:8], "little")


def _encode_meta_bytes(meta: _IvfCacheMeta) -> bytes:
    sha_bytes = meta.vec_sha.encode("utf-8")
    header = _META_HEADER.pack(
        _META_MAGIC,
        meta.dim,
        meta.nbits,
        meta.num_clusters,
        meta.n_stored,
        meta.n_tombstones,
        len(sha_bytes),
    )
    return b"".join(
        (
            header,
            sha_bytes,
            np.asarray(meta.mean_vec, dtype="<f4").tobytes(),
            np.asarray(meta.point_chunk_ids, dtype="<i8").tobytes(),
            np.asarray(meta.point_emb_crc, dtype="<u8").tobytes(),
        )
    )


def _decode_meta_bytes(raw: bytes) -> _IvfCacheMeta | None:
    if len(raw) < _META_HEADER.size:
        return None
    magic, dim, nbits, num_clusters, n_stored, n_tombstones, sha_len = _META_HEADER.unpack_from(raw, 0)
    if (
        magic != _META_MAGIC
        or dim < IVF_MIN_DIM
        or nbits <= 0
        or num_clusters <= 0
        or sha_len <= 0
        or n_tombstones > n_stored
    ):
        return None
    if len(raw) != _META_HEADER.size + sha_len + dim * 4 + n_stored * 16:
        return None
    off = _META_HEADER.size
    try:
        vec_sha = raw[off : off + sha_len].decode("utf-8")
    except UnicodeDecodeError:
        return None
    off += sha_len
    mean_vec = np.frombuffer(raw, dtype="<f4", count=dim, offset=off).astype(np.float32, copy=True)
    if not np.isfinite(mean_vec).all():
        return None
    off += dim * 4
    point_chunk_ids = np.frombuffer(raw, dtype="<i8", count=n_stored, offset=off).astype(np.int64, copy=True)
    off += n_stored * 8
    point_emb_crc = np.frombuffer(raw, dtype="<u8", count=n_stored, offset=off).astype(np.uint64, copy=True)
    if bool((point_chunk_ids < -1).any()) or int(np.count_nonzero(point_chunk_ids < 0)) != n_tombstones:
        return None
    return _IvfCacheMeta(
        dim=dim,
        nbits=nbits,
        num_clusters=num_clusters,
        n_stored=n_stored,
        n_tombstones=n_tombstones,
        vec_sha=vec_sha,
        mean_vec=mean_vec,
        point_chunk_ids=point_chunk_ids,
        point_emb_crc=point_emb_crc,
    )


def _read_published_cache(db_path: Path) -> tuple[str, _IvfCacheMeta, Path] | None:
    ptr_path = db_path.parent / f"{db_path.stem}.ivf.current"
    try:
        gen_id = ptr_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not gen_id or "/" in gen_id or "\\" in gen_id or ".." in gen_id or "\n" in gen_id:
        return None
    meta_path = db_path.parent / f"{db_path.stem}.ivf.{gen_id}.meta"
    rabitq_path = db_path.parent / f"{db_path.stem}.ivf.{gen_id}.rabitq"
    if not meta_path.is_file() or not rabitq_path.is_file():
        return None
    try:
        meta = _decode_meta_bytes(meta_path.read_bytes())
    except OSError:
        return None
    if meta is None:
        return None
    return gen_id, meta, rabitq_path


def _cleanup_old_generations(db_path: Path, keep_gen_id: str) -> None:
    keep_names = {
        f"{db_path.stem}.ivf.current",
        f"{db_path.stem}.ivf.{keep_gen_id}.rabitq",
        f"{db_path.stem}.ivf.{keep_gen_id}.meta",
    }
    for path in db_path.parent.glob(f"{db_path.stem}.ivf.*"):
        if path.name not in keep_names and path.suffix in {".rabitq", ".meta"}:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)


def _publish_generation(db_path: Path, idx: IvfIndex, meta: _IvfCacheMeta) -> None:
    gen_id = _next_gen_id(meta.vec_sha)
    rabitq_path = db_path.parent / f"{db_path.stem}.ivf.{gen_id}.rabitq"
    meta_path = db_path.parent / f"{db_path.stem}.ivf.{gen_id}.meta"
    ptr_path = db_path.parent / f"{db_path.stem}.ivf.current"
    meta_bytes = _encode_meta_bytes(meta)
    with _PUBLISH_LOCK:
        write_via_temp_atomic(rabitq_path, idx.save)
        try:
            write_via_temp_atomic(meta_path, lambda tmp: tmp.write_bytes(meta_bytes))
            write_text_atomic(ptr_path, gen_id, newline="\n")
        except BaseException:
            with contextlib.suppress(OSError):
                meta_path.unlink(missing_ok=True)
            with contextlib.suppress(OSError):
                rabitq_path.unlink(missing_ok=True)
            raise
        _cleanup_old_generations(db_path, gen_id)


def clear_ivf_cache_for_conn(conn: sqlite3.Connection) -> None:
    """Remove persisted IVF generation cache files scoped to `conn`'s main database stem."""
    db_path = _resolve_db_path(conn)
    if db_path is None or not db_path.parent.is_dir():
        return
    ptr_path = db_path.parent / f"{db_path.stem}.ivf.current"
    with contextlib.suppress(OSError):
        ptr_path.unlink(missing_ok=True)
    for path in db_path.parent.glob(f"{db_path.stem}.ivf.*"):
        if path.suffix in {".rabitq", ".meta"}:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)


def _ivf_num_clusters(n: int) -> int:
    return max(2, min(4096, int(math.sqrt(n))))


def _new_ivf_index(dim: int, num_clusters: int, nbits: int) -> IvfIndex:
    idx = IvfIndex(dim=dim, num_clusters=num_clusters, nbits=nbits, metric="ip", seed=_IVF_SEED)
    idx.cp.niter = 10
    return idx


def _finalize_coarse_ivf(
    idx: IvfIndex,
    n: int,
    dim: int,
    num_clusters: int,
    point_to_pos: NDArray[np.int32] | None = None,
) -> CoarseIvfIndex:
    if int(idx.num_points) != n:
        raise YawRuntimeError("CONSISTENCY_ERROR", f"IVF index point count mismatch: {int(idx.num_points)} != {n}.")
    return CoarseIvfIndex(
        index=idx,
        n_chunks=n,
        dim=dim,
        num_clusters=num_clusters,
        default_nprobe=min(num_clusters, max(4, math.ceil(2.0 * math.sqrt(num_clusters)))),
        default_k=n,
        point_to_pos=point_to_pos,
    )


def _extract_chunk_rows(
    rows: list[tuple[Any, Any]],
    dim: int,
    mean_vec: NDArray[np.float32],
    *,
    capture_meta: bool,
) -> tuple[NDArray[np.float32], NDArray[np.int64] | None, NDArray[np.uint64] | None]:
    buf = bytearray()
    cids = np.empty(len(rows), dtype=np.int64) if capture_meta else None
    crcs = np.empty(len(rows), dtype=np.uint64) if capture_meta else None
    for i, (raw_cid, raw_emb) in enumerate(rows):
        cid = int(raw_cid)
        _, ebytes = validate_chunk_embedding_bytes(raw_emb, cid, dim)
        buf.extend(ebytes)
        if cids is not None and crcs is not None:
            cids[i] = cid
            crcs[i] = _chunk_emb_crc(ebytes)
    return transform_vectors(decode_f16_batch(buf, len(rows), dim), mean_vec), cids, crcs


def _sample_training_vectors_from_conn(
    conn: sqlite3.Connection,
    n_chunks: int,
    dim: int,
    mean_vec: NDArray[np.float32],
    *,
    batch_size: int = _IVF_ADD_BATCH,
) -> NDArray[np.float32]:
    sample_target = min(_IVF_TRAIN_SAMPLE, n_chunks)
    stride = max(1, n_chunks // sample_target)
    sample_buf = bytearray()
    sample_count = 0
    row_idx = 0
    cur = conn.execute("SELECT chunk_id, embedding_f16 FROM chunks ORDER BY chunk_id ASC")
    while rows := cur.fetchmany(batch_size):
        for cid, raw_emb in rows:
            _, ebytes = validate_chunk_embedding_bytes(raw_emb, int(cid), dim)
            if row_idx % stride == 0 and sample_count < sample_target:
                sample_buf.extend(ebytes)
                sample_count += 1
            row_idx += 1
    if row_idx != n_chunks:
        raise YawRuntimeError(
            "CONSISTENCY_ERROR", f"Chunk row count mismatch during IVF sampling: {row_idx} != {n_chunks}."
        )
    return transform_vectors(decode_f16_batch(sample_buf, sample_count, dim), mean_vec)


def _train_and_add_vectors(
    unit_vecs: NDArray[np.float32],
    dim: int,
    nbits: int,
    *,
    batch_size: int = _IVF_ADD_BATCH,
) -> tuple[IvfIndex, int]:
    n = int(unit_vecs.shape[0])
    num_clusters = _ivf_num_clusters(n)
    idx = _new_ivf_index(dim, num_clusters, nbits)
    if n <= _IVF_TRAIN_SAMPLE:
        train_vecs = np.ascontiguousarray(unit_vecs, dtype=np.float32)
    else:
        stride = max(1, n // _IVF_TRAIN_SAMPLE)
        train_vecs = np.ascontiguousarray(unit_vecs[::stride][:_IVF_TRAIN_SAMPLE], dtype=np.float32)
    idx.train(train_vecs)
    for start in range(0, n, batch_size):
        batch = np.ascontiguousarray(unit_vecs[start : start + batch_size], dtype=np.float32)
        idx.add(batch)
    return idx, num_clusters


def _stream_add_ivf_from_conn(
    conn: sqlite3.Connection,
    idx: IvfIndex,
    n_chunks: int,
    dim: int,
    mean_vec: NDArray[np.float32],
    *,
    batch_size: int,
    capture_meta: bool,
) -> tuple[NDArray[np.int64] | None, NDArray[np.uint64] | None]:
    cids_out = np.empty(n_chunks, dtype=np.int64) if capture_meta else None
    crcs_out = np.empty(n_chunks, dtype=np.uint64) if capture_meta else None
    cur = conn.execute("SELECT chunk_id, embedding_f16 FROM chunks ORDER BY chunk_id ASC")
    added = 0
    while rows := cur.fetchmany(batch_size):
        batch_vecs, batch_cids, batch_crcs = _extract_chunk_rows(rows, dim, mean_vec, capture_meta=capture_meta)
        end = added + len(rows)
        if end > n_chunks:
            raise YawRuntimeError("CONSISTENCY_ERROR", f"Chunk row count exceeded expected {n_chunks}.")
        assigned = idx.add(np.ascontiguousarray(batch_vecs, dtype=np.float32))
        if cids_out is not None and crcs_out is not None and batch_cids is not None and batch_crcs is not None:
            cids_out[assigned] = batch_cids
            crcs_out[assigned] = batch_crcs
        added = end
    if added != n_chunks:
        raise YawRuntimeError("CONSISTENCY_ERROR", f"Chunk row count mismatch during IVF add: {added} != {n_chunks}.")
    return cids_out, crcs_out


def _build_full_ivf_from_conn(
    conn: sqlite3.Connection,
    n_chunks: int,
    dim: int,
    mean_vec: NDArray[np.float32],
    *,
    nbits: int,
    capture_meta: bool,
    batch_size: int = _IVF_ADD_BATCH,
) -> tuple[IvfIndex, int, NDArray[np.int64] | None, NDArray[np.uint64] | None]:
    _validate_batch_size(batch_size)
    with snapshot_tx(conn, require_fts=False):
        if n_chunks <= batch_size:
            rows = conn.execute("SELECT chunk_id, embedding_f16 FROM chunks ORDER BY chunk_id ASC").fetchall()
            if len(rows) != n_chunks:
                raise YawRuntimeError(
                    "CONSISTENCY_ERROR", f"Chunk row count mismatch during IVF build: {len(rows)} != {n_chunks}."
                )
            unit_vecs, cids, crcs = _extract_chunk_rows(rows, dim, mean_vec, capture_meta=capture_meta)
            idx, num_clusters = _train_and_add_vectors(unit_vecs, dim, nbits, batch_size=batch_size)
            return idx, num_clusters, cids, crcs

        num_clusters = _ivf_num_clusters(n_chunks)
        sample_vecs = _sample_training_vectors_from_conn(conn, n_chunks, dim, mean_vec, batch_size=batch_size)
        idx = _new_ivf_index(dim, num_clusters, nbits)
        idx.train(np.ascontiguousarray(sample_vecs, dtype=np.float32))
        cids_out, crcs_out = _stream_add_ivf_from_conn(
            conn, idx, n_chunks, dim, mean_vec, batch_size=batch_size, capture_meta=capture_meta
        )
    return idx, num_clusters, cids_out, crcs_out


def _scan_chunk_digests(
    conn: sqlite3.Connection,
    n_chunks: int,
    dim: int,
    *,
    batch_size: int = _IVF_ADD_BATCH,
) -> tuple[NDArray[np.int64], NDArray[np.uint64]]:
    cids = np.empty(n_chunks, dtype=np.int64)
    crcs = np.empty(n_chunks, dtype=np.uint64)
    cur = conn.execute("SELECT chunk_id, embedding_f16 FROM chunks ORDER BY chunk_id ASC")
    idx_pos = 0
    while rows := cur.fetchmany(batch_size):
        for raw_cid, raw_emb in rows:
            if idx_pos >= n_chunks:
                raise YawRuntimeError("CONSISTENCY_ERROR", f"Chunk row count exceeded expected {n_chunks}.")
            cid = int(raw_cid)
            _, ebytes = validate_chunk_embedding_bytes(raw_emb, cid, dim)
            cids[idx_pos] = cid
            crcs[idx_pos] = _chunk_emb_crc(ebytes)
            idx_pos += 1
    if idx_pos != n_chunks:
        raise YawRuntimeError(
            "CONSISTENCY_ERROR", f"Chunk row count mismatch during IVF sync: {idx_pos} != {n_chunks}."
        )
    return cids, crcs


def _diff_live_ivf_points(
    meta: _IvfCacheMeta,
    cur_cids: NDArray[np.int64],
    cur_crc: NDArray[np.uint64],
) -> tuple[NDArray[np.int64], NDArray[np.intp]] | None:
    n_chunks = int(cur_cids.size)
    live_pids = np.flatnonzero(meta.point_chunk_ids >= 0)
    n_prev_live = int(live_pids.size)
    if n_chunks == 0 or n_prev_live == 0:
        return None
    live_cids = meta.point_chunk_ids[live_pids]
    live_crcs = meta.point_emb_crc[live_pids]
    pos = np.searchsorted(cur_cids, live_cids)
    clamped = np.minimum(pos, n_chunks - 1)
    in_cur = (pos < n_chunks) & (cur_cids[clamped] == live_cids)
    kept_mask = np.zeros_like(in_cur)
    if bool(in_cur.any()):
        kept_mask[in_cur] = cur_crc[pos[in_cur]] == live_crcs[in_cur]
    removed_pids = live_pids[~kept_mask].astype(np.int64, copy=False)
    if int(removed_pids.size) == n_prev_live:
        return None
    already_live = np.zeros(n_chunks, dtype=bool)
    if bool(kept_mask.any()):
        already_live[pos[kept_mask]] = True
    if int(np.count_nonzero(already_live)) != int(np.count_nonzero(kept_mask)):
        return None
    return removed_pids, np.flatnonzero(~already_live)


def _compute_delta_plan(
    meta: _IvfCacheMeta,
    cur_cids: NDArray[np.int64],
    cur_crc: NDArray[np.uint64],
    mean_vec: NDArray[np.float32],
    d_eff: float,
) -> tuple[NDArray[np.int64], NDArray[np.intp]] | None:
    diff = _diff_live_ivf_points(meta, cur_cids, cur_crc)
    if diff is None:
        return None
    removed_pids, added_indices = diff
    n_chunks = int(cur_cids.size)
    mean_shift = float(np.linalg.norm(mean_vec.astype(np.float64) - meta.mean_vec.astype(np.float64)))
    if mean_shift > math.exp(-2.0) / math.sqrt(max(2.0, d_eff)):
        return None
    if n_chunks <= 64:
        tombstone_cap = churn_cap = max(4, n_chunks // 2)
    else:
        tombstone_cap = max(64, n_chunks // 10)
        churn_cap = max(64, n_chunks // 4)
    if (meta.n_tombstones + int(removed_pids.size)) > tombstone_cap:
        return None
    target_clusters = _ivf_num_clusters(n_chunks)
    if abs(target_clusters - meta.num_clusters) > max(4, meta.num_clusters // 4):
        return None
    if (int(removed_pids.size) + int(added_indices.size)) > churn_cap:
        return None
    return removed_pids, added_indices


def _fetch_chunk_batch_vectors(
    conn: sqlite3.Connection,
    batch_cids: list[int],
    dim: int,
    mean_vec: NDArray[np.float32],
) -> NDArray[np.float32]:
    fetched: dict[int, bytes] = {}
    for sql_batch, ph in iter_sql_in_batches(batch_cids):
        for raw_cid, raw_emb in conn.execute(
            f"SELECT chunk_id, embedding_f16 FROM chunks WHERE chunk_id IN ({ph})",
            sql_batch,
        ).fetchall():
            cid = int(raw_cid)
            _, ebytes = validate_chunk_embedding_bytes(raw_emb, cid, dim)
            fetched[cid] = ebytes
    buf = bytearray()
    for cid in batch_cids:
        ebytes = fetched.get(cid)
        if ebytes is None:
            raise YawRuntimeError("CONSISTENCY_ERROR", f"Missing chunk_id={cid} during IVF delta sync.")
        buf.extend(ebytes)
    return transform_vectors(decode_f16_batch(buf, len(batch_cids), dim), mean_vec)


def _apply_added_chunks(
    conn: sqlite3.Connection,
    idx: IvfIndex,
    added_cids: NDArray[np.int64],
    added_crc: NDArray[np.uint64],
    dim: int,
    center_mean: NDArray[np.float32],
    new_cids: NDArray[np.int64],
    new_crc: NDArray[np.uint64],
    *,
    batch_size: int = _IVF_ADD_BATCH,
) -> tuple[NDArray[np.int64], NDArray[np.uint64]]:
    n_add = int(added_cids.size)
    if n_add == 0:
        return new_cids, new_crc
    base_len = int(new_cids.size)
    ext_cids = np.full(base_len + n_add, -1, dtype=np.int64)
    ext_crc = np.zeros(base_len + n_add, dtype=np.uint64)
    ext_cids[:base_len] = new_cids
    ext_crc[:base_len] = new_crc
    for start in range(0, n_add, batch_size):
        end = min(n_add, start + batch_size)
        batch_cids = [int(c) for c in added_cids[start:end]]
        new_vecs = _fetch_chunk_batch_vectors(conn, batch_cids, dim, center_mean)
        assigned = idx.add(np.ascontiguousarray(new_vecs, dtype=np.float32))
        ext_cids[assigned] = added_cids[start:end]
        ext_crc[assigned] = added_crc[start:end]
    return ext_cids, ext_crc


def _load_and_verify_ivf(
    rabitq_path: Path,
    meta: _IvfCacheMeta,
    dim: int,
    nbits: int,
    *,
    expected_live: int,
) -> IvfIndex | None:
    try:
        idx = IvfIndex.load(str(rabitq_path))
    except _IVF_LOAD_ERRORS:
        return None
    if (
        int(idx.num_stored_points) != meta.n_stored
        or int(idx.num_points) != expected_live
        or int(idx.dim) != dim
        or int(idx.nbits) != nbits
        or int(idx.num_clusters) != meta.num_clusters
    ):
        return None
    return idx


def _try_incremental_sync(
    conn: sqlite3.Connection,
    db_path: Path,
    prev_meta: _IvfCacheMeta,
    prev_rabitq: Path,
    n_chunks: int,
    dim: int,
    mean_vec: NDArray[np.float32],
    vec_sha: str,
    d_eff: float,
    nbits: int,
    *,
    batch_size: int = _IVF_ADD_BATCH,
) -> bool:
    expected_prev_live = prev_meta.n_stored - prev_meta.n_tombstones
    idx = _load_and_verify_ivf(prev_rabitq, prev_meta, dim, nbits, expected_live=expected_prev_live)
    if idx is None:
        return False
    with snapshot_tx(conn, require_fts=False):
        cur_cids, cur_crc = _scan_chunk_digests(conn, n_chunks, dim, batch_size=batch_size)
        plan = _compute_delta_plan(prev_meta, cur_cids, cur_crc, mean_vec, d_eff)
        if plan is None:
            return False
        removed_pids, added_indices = plan
        new_cids = prev_meta.point_chunk_ids.copy()
        new_crc = prev_meta.point_emb_crc.copy()
        if removed_pids.size > 0:
            idx.remove(removed_pids)
            new_cids[removed_pids] = -1
            new_crc[removed_pids] = 0
        if added_indices.size > 0:
            new_cids, new_crc = _apply_added_chunks(
                conn,
                idx,
                cur_cids[added_indices],
                cur_crc[added_indices],
                dim,
                prev_meta.mean_vec,
                new_cids,
                new_crc,
                batch_size=batch_size,
            )
    if int(idx.num_stored_points) != len(new_cids) or int(idx.num_points) != n_chunks:
        raise YawRuntimeError(
            "CONSISTENCY_ERROR",
            f"IVF delta sync count mismatch: stored={int(idx.num_stored_points)}/{len(new_cids)}, "
            f"live={int(idx.num_points)}/{n_chunks}.",
        )
    new_meta = _IvfCacheMeta(
        dim=dim,
        nbits=nbits,
        num_clusters=prev_meta.num_clusters,
        n_stored=len(new_cids),
        n_tombstones=int(np.count_nonzero(new_cids < 0)),
        vec_sha=vec_sha,
        mean_vec=prev_meta.mean_vec,
        point_chunk_ids=new_cids,
        point_emb_crc=new_crc,
    )
    _publish_generation(db_path, idx, new_meta)
    return True


def _try_reuse_or_sync_cache(
    conn: sqlite3.Connection,
    db_path: Path,
    n_chunks: int,
    dim: int,
    mean_f32: NDArray[np.float32],
    vec_sha: str,
    d_eff: float,
    nbits: int,
    batch_size: int,
) -> bool | None:
    published = _read_published_cache(db_path)
    if published is None:
        return None
    _gen_id, prev_meta, prev_rabitq = published
    if prev_meta.dim != dim or prev_meta.nbits != nbits:
        return None
    if prev_meta.vec_sha == vec_sha:
        loaded = _load_and_verify_ivf(prev_rabitq, prev_meta, dim, nbits, expected_live=n_chunks)
        if loaded is not None:
            return False
        return None
    if _try_incremental_sync(
        conn, db_path, prev_meta, prev_rabitq, n_chunks, dim, mean_f32, vec_sha, d_eff, nbits, batch_size=batch_size
    ):
        return True
    return None


def sync_ivf_cache_from_conn(
    conn: sqlite3.Connection,
    n_chunks: int,
    dim: int,
    mean_vec: NDArray[np.float32],
    vec_sha: str,
    d_eff: float,
    *,
    min_chunks: int = IVF_MIN_CHUNKS,
    nbits: int = IVF_NBITS,
    batch_size: int = _IVF_ADD_BATCH,
) -> bool:
    """Incrementally sync or rebuild immutable IVF generation cache beside `conn`'s SQLite database."""
    _validate_batch_size(batch_size)
    db_path = _resolve_db_path(conn)
    if db_path is None:
        return False
    if n_chunks < max(min_chunks, IVF_MIN_CHUNKS) or dim < IVF_MIN_DIM:
        clear_ivf_cache_for_conn(conn)
        return False
    mean_f32 = np.asarray(mean_vec, dtype=np.float32).ravel()
    reused = _try_reuse_or_sync_cache(conn, db_path, n_chunks, dim, mean_f32, vec_sha, d_eff, nbits, batch_size)
    if reused is not None:
        return reused

    idx, num_clusters, point_cids, point_crc = _build_full_ivf_from_conn(
        conn, n_chunks, dim, mean_f32, nbits=nbits, capture_meta=True, batch_size=batch_size
    )
    assert point_cids is not None and point_crc is not None
    if int(idx.num_stored_points) != n_chunks or int(idx.num_points) != n_chunks:
        raise YawRuntimeError(
            "CONSISTENCY_ERROR",
            f"IVF full build count mismatch: stored={int(idx.num_stored_points)}, "
            f"live={int(idx.num_points)}, expected={n_chunks}.",
        )
    full_meta = _IvfCacheMeta(
        dim=dim,
        nbits=nbits,
        num_clusters=num_clusters,
        n_stored=n_chunks,
        n_tombstones=0,
        vec_sha=vec_sha,
        mean_vec=mean_f32,
        point_chunk_ids=point_cids,
        point_emb_crc=point_crc,
    )
    _publish_generation(db_path, idx, full_meta)
    return True


def _build_point_to_pos(
    point_chunk_ids: NDArray[np.int64],
    chunk_ids: NDArray[np.int64],
    n_chunks: int,
) -> tuple[bool, NDArray[np.int32] | None]:
    if chunk_ids.size != n_chunks:
        return False, None
    if point_chunk_ids.size == chunk_ids.size and np.array_equal(point_chunk_ids, chunk_ids):
        return True, None
    live_mask = point_chunk_ids >= 0
    if int(np.count_nonzero(live_mask)) != n_chunks:
        return False, None
    live_cids = point_chunk_ids[live_mask]
    pos = np.searchsorted(chunk_ids, live_cids)
    if bool(np.any(pos >= n_chunks)) or not np.array_equal(chunk_ids[pos], live_cids):
        return False, None
    seen = np.zeros(n_chunks, dtype=bool)
    seen[pos] = True
    if int(np.count_nonzero(seen)) != n_chunks:
        return False, None
    point_to_pos = np.full(point_chunk_ids.size, -1, dtype=np.int32)
    point_to_pos[live_mask] = pos.astype(np.int32)
    return True, point_to_pos


def _try_load_cached_ivf(
    db_path: Path,
    n_chunks: int,
    dim: int,
    chunk_ids: NDArray[np.int64],
    vec_sha: str,
    nbits: int,
) -> CoarseIvfIndex | None:
    published = _read_published_cache(db_path)
    if published is None:
        return None
    _gen_id, meta, rabitq_path = published
    if meta.vec_sha != vec_sha or meta.dim != dim or meta.nbits != nbits:
        return None
    idx = _load_and_verify_ivf(rabitq_path, meta, dim, nbits, expected_live=n_chunks)
    if idx is None:
        return None
    ok, point_to_pos = _build_point_to_pos(meta.point_chunk_ids, chunk_ids, n_chunks)
    if not ok:
        return None
    return _finalize_coarse_ivf(idx, n_chunks, dim, meta.num_clusters, point_to_pos=point_to_pos)


def load_or_build_coarse_ivf(
    conn: sqlite3.Connection,
    n_chunks: int,
    dim: int,
    mean_vec: NDArray[np.float32],
    chunk_ids: NDArray[np.int64],
    vec_sha: str,
    *,
    min_chunks: int = IVF_MIN_CHUNKS,
    nbits: int = IVF_NBITS,
    batch_size: int = _IVF_ADD_BATCH,
) -> CoarseIvfIndex | None:
    """Strictly read-only load of matching IVF generation cache, falling back to in-memory build."""
    _validate_batch_size(batch_size)
    if n_chunks < max(min_chunks, IVF_MIN_CHUNKS) or dim < IVF_MIN_DIM:
        return None
    db_path = _resolve_db_path(conn)
    if (
        db_path is not None
        and (cached := _try_load_cached_ivf(db_path, n_chunks, dim, chunk_ids, vec_sha, nbits)) is not None
    ):
        return cached
    return build_coarse_ivf_index_from_conn(
        conn, n_chunks, dim, mean_vec, min_chunks=min_chunks, nbits=nbits, batch_size=batch_size
    )


def build_coarse_ivf_index_from_vectors(
    unit_vecs: NDArray[np.float32],
    *,
    min_chunks: int = IVF_MIN_CHUNKS,
    nbits: int = IVF_NBITS,
    batch_size: int = _IVF_ADD_BATCH,
) -> CoarseIvfIndex | None:
    """Build a coarse 4-bit inner-product IVF index directly from unit-normalized float32 vectors."""
    _validate_batch_size(batch_size)
    if unit_vecs.ndim != 2:
        return None
    n, dim = int(unit_vecs.shape[0]), int(unit_vecs.shape[1])
    if n < max(min_chunks, IVF_MIN_CHUNKS) or dim < IVF_MIN_DIM:
        return None
    idx, num_clusters = _train_and_add_vectors(unit_vecs, dim, nbits, batch_size=batch_size)
    return _finalize_coarse_ivf(idx, n, dim, num_clusters)


def build_coarse_ivf_index_from_conn(
    conn: sqlite3.Connection,
    n_chunks: int,
    dim: int,
    mean_vec: NDArray[np.float32],
    *,
    min_chunks: int = IVF_MIN_CHUNKS,
    nbits: int = IVF_NBITS,
    batch_size: int = _IVF_ADD_BATCH,
) -> CoarseIvfIndex | None:
    """Stream chunk embeddings from read-only SQLite and build a coarse 4-bit IVF index above threshold."""
    _validate_batch_size(batch_size)
    if n_chunks < max(min_chunks, IVF_MIN_CHUNKS) or dim < IVF_MIN_DIM:
        return None
    idx, num_clusters, _, _ = _build_full_ivf_from_conn(
        conn, n_chunks, dim, mean_vec, nbits=nbits, capture_meta=False, batch_size=batch_size
    )
    return _finalize_coarse_ivf(idx, n_chunks, dim, num_clusters)


def _map_ivf_hits(
    ivf: CoarseIvfIndex,
    ids_1d: NDArray[np.intp],
    dists_1d: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.intp]]:
    base_mask = (ids_1d >= 0) & np.isfinite(dists_1d)
    raw_ids = ids_1d[base_mask]
    raw_dists = dists_1d[base_mask]
    if ivf.point_to_pos is not None:
        in_bounds = raw_ids < ivf.point_to_pos.size
        raw_ids = raw_ids[in_bounds]
        raw_dists = raw_dists[in_bounds]
        mapped = ivf.point_to_pos[raw_ids].astype(np.intp, copy=False)
        pos_mask = (mapped >= 0) & (mapped < ivf.n_chunks)
        valid_ids = mapped[pos_mask]
        valid_dists = raw_dists[pos_mask]
    else:
        pos_mask = raw_ids < ivf.n_chunks
        valid_ids = raw_ids[pos_mask]
        valid_dists = raw_dists[pos_mask]
    cos = np.clip(1.0 - valid_dists, -1.0, 1.0).astype(np.float32, copy=False)
    return cos, valid_ids


def ivf_query_cosines(
    ivf: CoarseIvfIndex,
    q_hat: NDArray[np.float32],
    *,
    k: int | None = None,
    nprobe: int | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.intp]]:
    """Probe `ivf` and return `(zero_filled_cosines, valid_probed_ids)`."""
    k_eff = ivf.default_k if k is None else min(ivf.n_chunks, max(1, int(k)))
    nprobe_eff = ivf.default_nprobe if nprobe is None else min(ivf.num_clusters, max(1, int(nprobe)))
    ids, dists = ivf.index.search(
        np.ascontiguousarray(q_hat[None, :], dtype=np.float32),
        k=k_eff,
        nprobe=nprobe_eff,
        num_threads=1,
    )
    cos, valid_ids = _map_ivf_hits(ivf, np.asarray(ids[0], dtype=np.intp), np.asarray(dists[0], dtype=np.float32))
    out = np.zeros(ivf.n_chunks, dtype=np.float32)
    out[valid_ids] = cos
    return out, valid_ids


def ivf_query_cosines_batch(
    ivf: CoarseIvfIndex,
    q_batch: NDArray[np.float32],
    *,
    k: int | None = None,
    nprobe: int | None = None,
) -> tuple[NDArray[np.float32], list[NDArray[np.intp]]]:
    """Probe `ivf` for a batch of rays and return `(dense_cos_matrix, valid_ids_per_ray)`."""
    q_mat = np.ascontiguousarray(q_batch, dtype=np.float32)
    if q_mat.ndim != 2 or q_mat.shape[0] == 0:
        return np.zeros((0, ivf.n_chunks), dtype=np.float32), []
    n_rays = q_mat.shape[0]
    n_threads = min(n_rays, 4) if n_rays > 1 else 1
    k_eff = ivf.default_k if k is None else min(ivf.n_chunks, max(1, int(k)))
    nprobe_eff = ivf.default_nprobe if nprobe is None else min(ivf.num_clusters, max(1, int(nprobe)))
    ids, dists = ivf.index.search(q_mat, k=k_eff, nprobe=nprobe_eff, num_threads=n_threads)
    out = np.zeros((n_rays, ivf.n_chunks), dtype=np.float32)
    valid_list: list[NDArray[np.intp]] = []
    for r in range(n_rays):
        cos, valid_ids = _map_ivf_hits(ivf, np.asarray(ids[r], dtype=np.intp), np.asarray(dists[r], dtype=np.float32))
        out[r, valid_ids] = cos
        valid_list.append(valid_ids)
    return out, valid_list
