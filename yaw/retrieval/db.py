"""Read-only WAL SQLite snapshot access, chunk fingerprinting, and text normalization."""

from __future__ import annotations

import hashlib
import re
import sqlite3
import threading
from array import array
from collections.abc import Generator, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from yaw.core import DASH_RE, YawRuntimeError, is_strict_int
from yaw.retrieval.types import CJK_RUN_RE, POSS_RE, ChunkColumns, empty_chunk_columns

_REQUIRED_INDEX_TABLES: frozenset[str] = frozenset(
    {"chunks", "chunk_fts", "chunk_vocab", "embedding_meta", "citation_graph"}
)


def inspect_sqlite_health(db_path: Path | str | None) -> dict[str, Any]:
    """Inspect SQLite FTS5 availability and WAL/5-table schema integrity without mutating state."""
    target = Path(db_path).resolve() if db_path is not None else None
    if target is None or not target.is_file():
        mem = sqlite3.connect(":memory:")
        try:
            mem.execute("CREATE VIRTUAL TABLE _t USING fts5(x)")
        finally:
            mem.close()
        return {
            "exists": False,
            "ok": True,
            "initialized": False,
            "journal_mode": None,
            "tables": (),
            "missing_tables": (),
            "chunk_count": 0,
            "dim": None,
            "integrity_ok": True,
            "error": None,
        }
    conn = open_readonly_db(target)
    try:
        jm_row = conn.execute("PRAGMA journal_mode").fetchone()
        jm = str(jm_row[0]).lower() if jm_row and jm_row[0] is not None else ""
        tbls = tuple(
            sorted(str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"))
        )
        tbl_set = set(tbls)
        missing = tuple(sorted(_REQUIRED_INDEX_TABLES - tbl_set))
        chunk_count = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]) if "chunks" in tbl_set else 0
        if "chunk_vocab" in tbl_set:
            conn.execute("SELECT COUNT(*) FROM chunk_vocab").fetchone()
        row = (
            conn.execute("SELECT LENGTH(embedding_f16) FROM chunks LIMIT 1").fetchone() if "chunks" in tbl_set else None
        )
        dim = int(row[0]) // 2 if row and row[0] else None
        integ_row = conn.execute("PRAGMA quick_check(1)").fetchone()
        integrity_ok = bool(integ_row and str(integ_row[0]).lower() == "ok")
        return {
            "exists": True,
            "ok": jm == "wal" and not missing and integrity_ok,
            "initialized": True,
            "journal_mode": jm,
            "tables": tbls,
            "missing_tables": missing,
            "chunk_count": chunk_count,
            "dim": dim,
            "integrity_ok": integrity_ok,
            "error": None,
        }
    finally:
        conn.close()


def iter_sql_in_batches[T](items: Sequence[T], batch_size: int = 500) -> Iterator[tuple[Sequence[T], str]]:
    """Yield `(slice, '?,?,...')` placeholder pairs respecting SQLite parameter limits."""
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        yield batch, ",".join("?" * len(batch))


@dataclass(slots=True)
class _ConnSnapshotState:
    lock: threading.RLock
    holders: int = 0
    depth: int = 0
    fts_verified: bool = False


class _LockedConnection(sqlite3.Connection):
    """Read-only SQLite connection carrying its own snapshot lock and FTS check state."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._snapshot_state = _ConnSnapshotState(lock=threading.RLock())

    @contextmanager
    def snapshot_state(self) -> Generator[_ConnSnapshotState]:
        """Acquire this connection's reentrant snapshot lock and yield its state."""
        with self._snapshot_state.lock:
            yield self._snapshot_state


_FALLBACK_GUARD = threading.Lock()
_FALLBACK_STATES: dict[int, _ConnSnapshotState] = {}


@contextmanager
def _acquire_snapshot_state(conn: sqlite3.Connection) -> Generator[_ConnSnapshotState]:
    if isinstance(conn, _LockedConnection):
        with conn.snapshot_state() as state:
            yield state
        return
    cid = id(conn)
    with _FALLBACK_GUARD:
        state = _FALLBACK_STATES.get(cid)
        if state is None:
            state = _ConnSnapshotState(lock=threading.RLock())
            _FALLBACK_STATES[cid] = state
        state.holders += 1
    try:
        with state.lock:
            yield state
    finally:
        with _FALLBACK_GUARD:
            state.holders -= 1
            if state.holders == 0:
                _FALLBACK_STATES.pop(cid, None)


def open_readonly_db(db_path: Path | str) -> sqlite3.Connection:
    """Open a read-only URI SQLite connection with WAL-safe snapshot settings (no extensions)."""
    target = Path(db_path).resolve()
    if not target.is_file():
        raise YawRuntimeError("INDEX_NOT_READY", f"SQLite database does not exist: {target}")
    conn = sqlite3.connect(
        target.as_uri() + "?mode=ro",
        uri=True,
        check_same_thread=False,
        isolation_level=None,
        factory=_LockedConnection,
    )
    try:
        for pragma in (
            "busy_timeout=30000",
            "cache_size=-65536",
            "temp_store=MEMORY",
            "mmap_size=268435456",
            "query_only=ON",
        ):
            conn.execute(f"PRAGMA {pragma}")
    except Exception:
        conn.close()
        raise
    return conn


@contextmanager
def snapshot_tx(conn: sqlite3.Connection, *, require_fts: bool = True) -> Generator[None]:
    """Acquire connection lock and wrap queries in an isolated SQLite read snapshot."""
    with _acquire_snapshot_state(conn) as state:
        started_txn = not conn.in_transaction
        if started_txn:
            conn.execute("BEGIN")
        state.depth += 1
        try:
            if require_fts and not state.fts_verified:
                sql = "SELECT name FROM main.sqlite_master WHERE type='table' AND name IN ('chunk_fts', 'chunk_vocab')"
                present = {r[0] for r in conn.execute(sql).fetchall()}
                if "chunk_fts" not in present:
                    raise YawRuntimeError("CONSISTENCY_ERROR", "Missing chunk_fts table in SQLite index.")
                if "chunk_vocab" not in present:
                    raise YawRuntimeError("CONSISTENCY_ERROR", "Missing chunk_vocab table in SQLite index.")
                state.fts_verified = True
            yield
        finally:
            state.depth -= 1
            if state.depth == 0:
                state.fts_verified = False
            if started_txn:
                conn.execute("ROLLBACK")


def normalize_fts_unicode61(text: str) -> str:
    """Casefold text and expand CJK runs into overlapping bigrams for unicode61 FTS5 indexing."""
    norm = " ".join(text.casefold().split())
    if not norm or CJK_RUN_RE.search(norm) is None:
        return norm

    def _cjk_repl(m: re.Match[str]) -> str:
        run = m.group(0)
        if len(run) <= 1:
            return f" {run} "
        return " " + " ".join(run[i : i + 2] for i in range(len(run) - 1)) + " "

    return " ".join(CJK_RUN_RE.sub(_cjk_repl, norm).split())


def norm_entity_text(text: str) -> str:
    """Normalize dashes and English possessive suffixes before lexical/entity matching."""
    return POSS_RE.sub("", DASH_RE.sub("-", text))


def validate_chunk_embedding_bytes(raw_emb: Any, cid: int, expected_dim: int | None) -> tuple[int, bytes]:
    """Validate float16 blob presence and byte alignment, returning `(dim, bytes)`."""
    if raw_emb is None:
        raise YawRuntimeError("CONSISTENCY_ERROR", f"Missing embedding_f16 blob for chunk_id={cid}.")
    ebytes = raw_emb if isinstance(raw_emb, bytes) else bytes(raw_emb)
    nbytes = len(ebytes)
    if nbytes == 0 or (nbytes % 2) != 0:
        raise YawRuntimeError(
            "CONSISTENCY_ERROR", f"Invalid float16 embedding byte length {nbytes} for chunk_id={cid}."
        )
    dim = nbytes // 2
    if expected_dim is not None and dim != expected_dim:
        raise YawRuntimeError(
            "CONSISTENCY_ERROR",
            f"Mismatched float16 embedding byte length {nbytes} for chunk_id={cid} (expected {expected_dim * 2}).",
        )
    return dim, ebytes


def hash_chunk_metadata(row: Any, cid: int, ebytes: bytes, vec_h: Any, src_h: Any) -> None:
    """Update incremental vector and metadata SHA-256 digests for one ordered chunk row."""
    vec_h.update(cid.to_bytes(8, "little", signed=True))
    vec_h.update(ebytes)
    meta_str = f"{cid}|{row[2]}|{row[3]}|{row[4]}|{row[5]}|{row[6]}|{row[7]}|{row[8]}|{row[9]}|{row[10]}\n"
    src_h.update(meta_str.encode("utf-8"))


def decode_f16_batch(chunks_bytes: bytearray | bytes, m: int, dim: int) -> Any:
    """Decode `m * dim` little-endian float16 bytes and reject non-finite values."""
    batch_f32 = np.frombuffer(chunks_bytes, dtype="<f2").reshape(m, dim).astype(np.float32)
    if not np.isfinite(batch_f32).all():
        raise YawRuntimeError("CONSISTENCY_ERROR", "Non-finite embedding_f16 value in chunks table.")
    return batch_f32


type ColumnBuffers = tuple[
    array[int],
    array[int],
    list[str],
    dict[str, int],
    array[int],
    array[int],
    array[int],
    array[int],
    array[int],
    array[int],
]


def new_column_buffers() -> ColumnBuffers:
    """Allocate growable typed-array accumulators for streaming ChunkColumns construction."""
    return (
        array("q"),
        array("I"),
        [],
        {},
        array("i"),
        array("i"),
        array("i"),
        array("i"),
        array("i"),
        array("i"),
    )


def append_column_row(
    bufs: ColumnBuffers,
    cid: int,
    raw_rel: str,
    sl: int,
    el: int,
    cs: int,
    ce: int,
    is_: int,
    ie: int,
) -> None:
    """Append one normalized metadata row into streaming ColumnBuffers."""
    chunk_ids, path_idx, distinct_paths, path_to_idx, start_line, end_line, char_start, char_end, isl_s, isl_e = bufs
    rel = raw_rel.replace("\\", "/")
    if (p_idx := path_to_idx.get(rel)) is None:
        p_idx = len(distinct_paths)
        path_to_idx[rel] = p_idx
        distinct_paths.append(rel)
    chunk_ids.append(cid)
    path_idx.append(p_idx)
    start_line.append(sl)
    end_line.append(el)
    char_start.append(cs)
    char_end.append(ce)
    isl_s.append(is_)
    isl_e.append(ie)


def freeze_column_buffers(bufs: ColumnBuffers) -> ChunkColumns:
    """Freeze streaming ColumnBuffers into an immutable ChunkColumns container."""
    chunk_ids, path_idx, distinct_paths, _, start_line, end_line, char_start, char_end, isl_s, isl_e = bufs
    return ChunkColumns(
        chunk_ids=np.asarray(chunk_ids, dtype=np.int64),
        path_idx=np.asarray(path_idx, dtype=np.uint32),
        distinct_paths=tuple(distinct_paths),
        start_line=np.asarray(start_line, dtype=np.int32),
        end_line=np.asarray(end_line, dtype=np.int32),
        char_start=np.asarray(char_start, dtype=np.int32),
        char_end=np.asarray(char_end, dtype=np.int32),
        ast_island_start=np.asarray(isl_s, dtype=np.int32),
        ast_island_end=np.asarray(isl_e, dtype=np.int32),
    )


def _process_fingerprint_batch(
    rows: list[Any],
    dim: int | None,
    sum_vec: Any,
    col_bufs: Any,
    vec_h: Any,
    src_h: Any,
    compute_mean: bool,
) -> tuple[int, Any]:
    buf = bytearray() if compute_mean else None
    for r in rows:
        cid = int(r[0])
        row_dim, ebytes = validate_chunk_embedding_bytes(r[1], cid, dim)
        if dim is None:
            dim = row_dim
            if compute_mean:
                sum_vec = np.zeros(dim, dtype=np.float64)
        hash_chunk_metadata(r, cid, ebytes, vec_h, src_h)
        if buf is not None:
            buf.extend(ebytes)
        if col_bufs is not None:
            append_column_row(
                col_bufs,
                cid,
                str(r[2]),
                int(r[4]),
                int(r[5]),
                int(r[6]),
                int(r[7]),
                int(r[8]),
                int(r[9]),
            )
    assert dim is not None
    if buf is not None:
        sum_vec += decode_f16_batch(buf, len(rows), dim).sum(axis=0, dtype=np.float64)
    return dim, sum_vec


def compute_db_fingerprints_and_mean(
    conn: sqlite3.Connection,
    *,
    batch_size: int = 16_384,
    collect_columns: bool = True,
    compute_mean: bool = False,
) -> tuple[int, int, str, str, ChunkColumns, Any]:
    """Stream ordered chunk rows via `fetchmany`, returning digests, optional columns, and optional mean."""
    if not is_strict_int(batch_size, min_value=1):
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    cur = conn.execute(
        "SELECT chunk_id, embedding_f16, rel_path, source_hash, start_line, end_line, "
        "char_start, char_end, ast_island_start, ast_island_end, title "
        "FROM chunks ORDER BY chunk_id ASC"
    )
    vec_h = hashlib.sha256()
    src_h = hashlib.sha256()
    col_bufs = new_column_buffers() if collect_columns else None
    dim: int | None = None
    sum_vec: Any = None
    n = 0

    while rows := cur.fetchmany(batch_size):
        dim, sum_vec = _process_fingerprint_batch(rows, dim, sum_vec, col_bufs, vec_h, src_h, compute_mean)
        n += len(rows)

    if n == 0:
        empty = hashlib.sha256(b"").hexdigest()
        mean_out = np.zeros(0, dtype=np.float32) if compute_mean else None
        return 0, 0, empty, empty, empty_chunk_columns(), mean_out
    assert dim is not None
    cols = freeze_column_buffers(col_bufs) if col_bufs is not None else empty_chunk_columns()
    mean_out = None
    if compute_mean:
        mean_out = (sum_vec / float(n)).astype(np.float32) if n >= 2 else np.zeros(dim, dtype=np.float32)
    return n, dim, vec_h.hexdigest(), src_h.hexdigest(), cols, mean_out
