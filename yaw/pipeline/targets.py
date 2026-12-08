"""SQLite chunk/FTS5/artifact schemas, CocoIndex target handlers, and reconciliation."""

from __future__ import annotations

import contextlib
import sqlite3
import threading
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, override

import cocoindex as coco
import numpy as np
from cocoindex.connectorkits import statediff
from cocoindex.connectorkits.fingerprint import fingerprint_object
from cocoindex.connectors import sqlite

from yaw.core import YawRuntimeError, require_corpus_dir
from yaw.pipeline.code_graph import build_code_edge_extractor
from yaw.retrieval import (
    IVF_MIN_CHUNKS,
    clear_ivf_cache_for_conn,
    compute_db_fingerprints_and_mean,
    compute_index_artifacts,
    open_readonly_db,
    snapshot_tx,
    sync_ivf_cache_from_conn,
)

CHUNK_INDEX_MODE = "chunks_f16_fts_u61_vocab_v1"
_BIND_LIMIT = 999
_CHUNK_COLUMNS = (
    "chunk_id",
    "embedding_f16",
    "rel_path",
    "source_hash",
    "start_line",
    "end_line",
    "char_start",
    "char_end",
    "ast_island_start",
    "ast_island_end",
    "title",
)
_CHUNK_VALUES_PLACEHOLDERS = "(" + ", ".join("?" for _ in _CHUNK_COLUMNS) + ")"
_CHUNK_INDEX_DROP_TABLES = (
    "chunk_vocab",
    "chunk_fts",
    "chunks",
    "rabitq_index",
    "citation_graph",
    "embedding_meta",
)
_CHUNK_UPSERT_SQL_PREFIX = f'INSERT INTO "chunks" ({", ".join(_CHUNK_COLUMNS)}) VALUES '
_CHUNK_UPSERT_SQL_CONFLICT = "ON CONFLICT(chunk_id) DO UPDATE SET " + ", ".join(
    f"{col}=excluded.{col}" for col in _CHUNK_COLUMNS[1:]
)
_EMBEDDING_META_COLS = frozenset(
    {
        "id",
        "n_chunks",
        "dim",
        "embedding_model",
        "task_mode",
        "vec_sha256",
        "source_sha256",
        "mean_blob",
        "d_eff_shannon",
    }
)
_CITATION_GRAPH_COLS = frozenset({"id", "n_chunks", "vec_sha256", "source_sha256", "doc_titles_blob", "graph_blob"})


@dataclass(frozen=True, slots=True)
class ChunkRow:
    """Row schema for the plain SQLite `chunks` table storing IEEE float16 embeddings."""

    chunk_id: int
    embedding_f16: bytes
    rel_path: str
    source_hash: str
    start_line: int
    end_line: int
    char_start: int
    char_end: int
    ast_island_start: int
    ast_island_end: int
    title: str


@dataclass(frozen=True, slots=True)
class ChunkIndexEntry:
    """Combined SQLite `chunks` row and normalized FTS5 `(title, body)` payload."""

    row: ChunkRow
    fts_title: str
    fts_body: str


@dataclass(frozen=True, slots=True)
class SourceChunk:
    """Deterministic file chunk ready for batched embedding and target declaration."""

    chunk_id: int
    rel_path: str
    source_hash: str
    start_line: int
    end_line: int
    char_start: int
    char_end: int
    ast_island_start: int
    ast_island_end: int
    title: str
    body: str


@dataclass(slots=True)
class SinkMutationTracker:
    """Thread-safe monotonic counter incremented strictly on actual SQLite target writes."""

    seq: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def bump(self) -> int:
        """Increment and return the target mutation sequence counter."""
        with self._lock:
            self.seq += 1
            return self.seq


SINK_TRACKER = coco.ContextKey[SinkMutationTracker]("yaw/pipeline/sink_tracker")


def _bump_sink_tracker(context_provider: coco.ContextProvider) -> None:
    try:
        tracker = context_provider.get(SINK_TRACKER)
    except KeyError:
        return
    tracker.bump()


@dataclass(frozen=True, slots=True)
class _ChunkIndexTableAction:
    db_key: str
    action: statediff.DiffAction | None
    desired_mode: str | coco.NonExistenceType


@dataclass(frozen=True, slots=True)
class _ChunkIndexRowAction:
    chunk_id: int
    entry: ChunkIndexEntry | None


_ChunkIndexRowOutput = coco.TargetReconcileOutput[_ChunkIndexRowAction, bytes, None]


def _apply_chunk_deletes(conn: sqlite3.Connection, deletes: Sequence[int]) -> None:
    for start in range(0, len(deletes), _BIND_LIMIT):
        batch = deletes[start : start + _BIND_LIMIT]
        placeholders = ", ".join("?" for _ in batch)
        conn.execute(f'DELETE FROM "chunks" WHERE chunk_id IN ({placeholders})', batch)
        conn.execute(f'DELETE FROM "chunk_fts" WHERE rowid IN ({placeholders})', batch)


def _chunk_row_tuple(r: ChunkRow) -> tuple[Any, ...]:
    return (
        r.chunk_id,
        r.embedding_f16,
        r.rel_path,
        r.source_hash,
        r.start_line,
        r.end_line,
        r.char_start,
        r.char_end,
        r.ast_island_start,
        r.ast_island_end,
        r.title,
    )


def _upsert_chunk_rows(conn: sqlite3.Connection, upserts: Sequence[ChunkIndexEntry]) -> None:
    chunk_batch_size = _BIND_LIMIT // len(_CHUNK_COLUMNS)
    for start in range(0, len(upserts), chunk_batch_size):
        batch = upserts[start : start + chunk_batch_size]
        values_sql = ", ".join(_CHUNK_VALUES_PLACEHOLDERS for _ in batch)
        params: list[Any] = []
        for entry in batch:
            params.extend(_chunk_row_tuple(entry.row))
        conn.execute(f"{_CHUNK_UPSERT_SQL_PREFIX}{values_sql} {_CHUNK_UPSERT_SQL_CONFLICT}", params)


def _insert_fts_rows(conn: sqlite3.Connection, upserts: Sequence[ChunkIndexEntry]) -> None:
    fts_batch_size = _BIND_LIMIT // 3
    for start in range(0, len(upserts), fts_batch_size):
        batch = upserts[start : start + fts_batch_size]
        values_sql = ", ".join("(?, ?, ?)" for _ in batch)
        params: list[Any] = []
        for entry in batch:
            params.extend((entry.row.chunk_id, entry.fts_title, entry.fts_body))
        conn.execute(f'INSERT OR REPLACE INTO "chunk_fts"(rowid, title, body) VALUES {values_sql}', params)


def _apply_chunk_upserts(conn: sqlite3.Connection, upserts: Sequence[ChunkIndexEntry]) -> None:
    _upsert_chunk_rows(conn, upserts)
    _insert_fts_rows(conn, upserts)


class _ChunkIndexRowHandler(coco.TargetHandler[ChunkIndexEntry, bytes]):
    """Declarative target handler reconciling `chunks` and contentless `chunk_fts` rows atomically."""

    tracks_value_fingerprint = True

    def __init__(self, conn_mgr: sqlite.ManagedConnection) -> None:
        self._conn_mgr = conn_mgr
        self._sink = coco.TargetActionSink.from_fn(self._apply)

    def _apply(self, context_provider: coco.ContextProvider, actions: Sequence[_ChunkIndexRowAction], /) -> None:
        if not actions:
            return
        deletes = [act.chunk_id for act in actions if act.entry is None]
        upserts = [act.entry for act in actions if act.entry is not None]
        with self._conn_mgr.transaction() as conn:
            if deletes:
                _apply_chunk_deletes(conn, deletes)
            if upserts:
                _apply_chunk_upserts(conn, upserts)
        _bump_sink_tracker(context_provider)

    @override
    def reconcile(
        self,
        key: coco.StableKey,
        desired: ChunkIndexEntry | coco.NonExistenceType,
        prev_possible_records: Collection[bytes],
        prev_may_be_missing: bool,
        /,
    ) -> coco.TargetReconcileOutput[_ChunkIndexRowAction, bytes] | None:
        if not isinstance(key, int) or isinstance(key, bool):
            raise TypeError(f"Expected int chunk_id key, got {key!r}")
        if coco.is_non_existence(desired):
            if not prev_possible_records and not prev_may_be_missing:
                return None
            return _ChunkIndexRowOutput(
                action=_ChunkIndexRowAction(key, None),
                sink=self._sink,
                tracking_record=coco.NON_EXISTENCE,
            )
        fp = fingerprint_object(desired)
        if not prev_may_be_missing and prev_possible_records and all(p == fp for p in prev_possible_records):
            return None
        return _ChunkIndexRowOutput(
            action=_ChunkIndexRowAction(key, desired),
            sink=self._sink,
            tracking_record=fp,
        )


def _chunk_index_row_handler_factory(
    context_provider: coco.ContextProvider, action: _ChunkIndexTableAction
) -> _ChunkIndexRowHandler:
    return _ChunkIndexRowHandler(context_provider.get(action.db_key, sqlite.ManagedConnection))


def _apply_chunk_index_table_ddl(conn: sqlite3.Connection, act: _ChunkIndexTableAction) -> None:
    if act.action in ("delete", "replace"):
        for tbl in _CHUNK_INDEX_DROP_TABLES:
            conn.execute(f'DROP TABLE IF EXISTS "{tbl}"')
    if not coco.is_non_existence(act.desired_mode) and act.action in ("insert", "upsert", "replace"):
        conn.execute(
            'CREATE TABLE IF NOT EXISTS "chunks" ('
            "chunk_id INTEGER PRIMARY KEY, "
            "embedding_f16 BLOB NOT NULL, "
            "rel_path TEXT NOT NULL, "
            "source_hash TEXT NOT NULL, "
            "start_line INTEGER NOT NULL, "
            "end_line INTEGER NOT NULL, "
            "char_start INTEGER NOT NULL, "
            "char_end INTEGER NOT NULL, "
            "ast_island_start INTEGER NOT NULL, "
            "ast_island_end INTEGER NOT NULL, "
            "title TEXT NOT NULL)"
        )
        conn.execute(
            'CREATE VIRTUAL TABLE IF NOT EXISTS "chunk_fts" '
            "USING fts5(title, body, content='', contentless_delete=1, "
            "tokenize='unicode61 remove_diacritics 1')"
        )
        conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS \"chunk_vocab\" USING fts5vocab(chunk_fts, 'row')")


def _apply_chunk_index_tables(
    context_provider: coco.ContextProvider, actions: Sequence[_ChunkIndexTableAction], /
) -> None:
    by_db: dict[str, list[_ChunkIndexTableAction]] = {}
    for act in actions:
        if act.action in ("delete", "replace") or (
            not coco.is_non_existence(act.desired_mode) and act.action in ("insert", "upsert", "replace")
        ):
            by_db.setdefault(act.db_key, []).append(act)
    for db_key, db_actions in by_db.items():
        conn_mgr = context_provider.get(db_key, sqlite.ManagedConnection)
        had_destructive = any(act.action in ("delete", "replace") for act in db_actions)
        had_create = any(
            not coco.is_non_existence(act.desired_mode) and act.action in ("insert", "upsert", "replace")
            for act in db_actions
        )
        with conn_mgr.transaction() as conn:
            for act in db_actions:
                _apply_chunk_index_table_ddl(conn, act)
        if had_destructive:
            with conn_mgr.readonly() as conn:
                clear_ivf_cache_for_conn(conn)
            if not had_create:
                _reclaim_wal_pages(conn_mgr)
        _bump_sink_tracker(context_provider)


_CHUNK_INDEX_TABLE_SINK = coco.TargetActionSink.from_fn(
    _apply_chunk_index_tables,
    child_handler=_chunk_index_row_handler_factory,
)


_ChunkIndexTableOutput = coco.TargetReconcileOutput[_ChunkIndexTableAction, str, _ChunkIndexRowHandler]


class _ChunkIndexTableHandler(coco.TargetHandler[str, str, _ChunkIndexRowHandler]):
    @override
    def reconcile(
        self,
        key: coco.StableKey,
        desired: str | coco.NonExistenceType,
        prev_possible_records: Collection[str],
        prev_may_be_missing: bool,
        /,
    ) -> coco.TargetReconcileOutput[_ChunkIndexTableAction, str, _ChunkIndexRowHandler] | None:
        if not isinstance(key, str) or not key:
            raise TypeError(f"Expected non-empty str db_key, got {key!r}")
        action = statediff.diff(statediff.TrackingRecordTransition(desired, prev_possible_records, prev_may_be_missing))
        invalid: Literal["destructive"] | None = "destructive" if action in ("delete", "replace") else None
        return _ChunkIndexTableOutput(
            action=_ChunkIndexTableAction(key, action, desired),
            sink=_CHUNK_INDEX_TABLE_SINK,
            tracking_record=desired,
            child_invalidation=invalid,
        )


CHUNK_INDEX_TABLES = coco.register_root_target_states_provider("yaw/pipeline/chunk_index", _ChunkIndexTableHandler())


def open_managed_db(db_path: Path | str) -> sqlite.ManagedConnection:
    """Open CocoIndex ManagedConnection with incremental auto-vacuum (new DBs), WAL, and zero vector extensions."""
    target = Path(db_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    conn_mgr = sqlite.connect(target, timeout=30.0, load_vec=False)
    with conn_mgr.readonly() as conn:
        conn.execute("PRAGMA busy_timeout=30000")
        if int(conn.execute("PRAGMA page_count").fetchone()[0]) == 0:
            conn.execute("PRAGMA auto_vacuum=INCREMENTAL")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
    return conn_mgr


def _create_index_tables(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS "embedding_meta" (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            n_chunks INTEGER NOT NULL,
            dim INTEGER NOT NULL,
            embedding_model TEXT NOT NULL,
            task_mode TEXT NOT NULL,
            vec_sha256 TEXT NOT NULL,
            source_sha256 TEXT NOT NULL,
            mean_blob BLOB NOT NULL,
            d_eff_shannon REAL NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS "citation_graph" (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            n_chunks INTEGER NOT NULL,
            vec_sha256 TEXT NOT NULL,
            source_sha256 TEXT NOT NULL,
            doc_titles_blob BLOB NOT NULL,
            graph_blob BLOB NOT NULL
        )
        """
    )


def _table_cols(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(r[1]) for r in conn.execute(f'PRAGMA table_info("{table}")')}


_FTS_OPTIMIZE_MIN_DELTA = 64


def _persisted_artifact_state(
    conn: sqlite3.Connection, n_chunks: int, embedding_model: str, task_mode: str
) -> tuple[bool, tuple[int, str, str] | None, int | None]:
    if not _EMBEDDING_META_COLS.issubset(_table_cols(conn, "embedding_meta")):
        return False, None, None
    if not _CITATION_GRAPH_COLS.issubset(_table_cols(conn, "citation_graph")):
        return False, None, None
    if n_chunks == 0:
        has_m = conn.execute('SELECT 1 FROM "embedding_meta" WHERE id = 1').fetchone() is not None
        has_g = conn.execute('SELECT 1 FROM "citation_graph" WHERE id = 1').fetchone() is not None
        has_legacy = (
            conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='rabitq_index'").fetchone()
            is not None
        )
        return (not has_m and not has_g and not has_legacy), None, None
    m_row = conn.execute(
        "SELECT n_chunks, dim, embedding_model, task_mode, vec_sha256, source_sha256, "
        'length(mean_blob) FROM "embedding_meta" WHERE id = 1'
    ).fetchone()
    g_row = conn.execute(
        "SELECT n_chunks, vec_sha256, source_sha256, length(doc_titles_blob), length(graph_blob) "
        'FROM "citation_graph" WHERE id = 1'
    ).fetchone()
    if (
        m_row is None
        or g_row is None
        or int(m_row[1]) <= 0
        or (str(m_row[2]), str(m_row[3])) != (embedding_model, task_mode)
        or str(g_row[1]) != str(m_row[4])
        or str(g_row[2]) != str(m_row[5])
        or min(int(m_row[6]), int(g_row[3]), int(g_row[4])) <= 0
    ):
        return False, None, None
    prev_n = int(m_row[0])
    if prev_n != n_chunks or int(g_row[0]) != n_chunks:
        return False, None, prev_n
    return False, (int(m_row[1]), str(m_row[4]), str(m_row[5])), prev_n


def _should_optimize_fts(n: int, prev_n: int | None, optimize_fts: bool | None) -> bool:
    if optimize_fts is not None:
        return optimize_fts
    if prev_n is None:
        return True
    return abs(n - prev_n) >= max(_FTS_OPTIMIZE_MIN_DELTA, prev_n // 4)


def _optimize_chunk_fts(conn: sqlite3.Connection) -> bool:
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunk_fts'").fetchone() is None:
        return False
    conn.execute("INSERT INTO chunk_fts(chunk_fts) VALUES('optimize')")
    return True


def _managed_wal_db_path(conn_mgr: sqlite.ManagedConnection) -> Path | None:
    with conn_mgr.readonly() as conn:
        mode_row = conn.execute("PRAGMA journal_mode").fetchone()
        if mode_row is None or str(mode_row[0]).casefold() != "wal":
            return None
        for _seq, name, file_str in conn.execute("PRAGMA database_list").fetchall():
            if name == "main" and file_str and file_str != ":memory:":
                return Path(file_str)
    return None


def _plan_index_reconcile_on_conn(
    conn: sqlite3.Connection,
    embedding_model: str,
    task_mode: str,
    resolved_root: Path,
    resolved_wiki: Path | None,
    resolved_raw: Path | None,
    optimize_fts: bool | None,
) -> tuple[str, int, int | None, Any]:
    with snapshot_tx(conn, require_fts=False):
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks'").fetchone() is None:
            orphan = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name IN ('chunk_fts', 'chunk_vocab', 'embedding_meta', 'citation_graph') LIMIT 1"
            ).fetchone()
            if orphan is not None:
                raise YawRuntimeError(
                    "CONSISTENCY_ERROR",
                    f"SQLite table 'chunks' is missing while '{orphan[0]}' still exists.",
                )
            return "noop", 0, None, None
        n = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        empty_clean, persisted, prev_n = _persisted_artifact_state(conn, n, embedding_model, task_mode)
        if n == 0:
            return ("noop" if empty_clean else "clear"), 0, prev_n, None
        pass1 = None
        if persisted is not None:
            p1_n, p1_dim, p1_vsha, p1_ssha, _cols, mean_vec = compute_db_fingerprints_and_mean(
                conn, collect_columns=False, compute_mean=True
            )
            assert mean_vec is not None
            if (p1_dim, p1_vsha, p1_ssha) == persisted:
                return ("optimize_only" if optimize_fts is True else "noop"), n, prev_n, None
            pass1 = (p1_n, p1_dim, p1_vsha, p1_ssha, mean_vec)
        artifacts = compute_index_artifacts(
            conn,
            resolved_root,
            wiki_root=resolved_wiki,
            raw_root=resolved_raw,
            pass1=pass1,
            code_edge_fn=build_code_edge_extractor(conn),
        )
        return "write", n, prev_n, artifacts


def _write_reconciled_tables(
    conn: sqlite3.Connection,
    artifacts: Any,
    embedding_model: str,
    task_mode: str,
    *,
    optimize_fts: bool,
) -> None:
    if optimize_fts:
        _optimize_chunk_fts(conn)
    conn.execute('DROP TABLE IF EXISTS "rabitq_index"')
    for tbl, req_cols in (("embedding_meta", _EMBEDDING_META_COLS), ("citation_graph", _CITATION_GRAPH_COLS)):
        cur_cols = _table_cols(conn, tbl)
        if cur_cols and not req_cols.issubset(cur_cols):
            conn.execute(f'DROP TABLE IF EXISTS "{tbl}"')
    _create_index_tables(conn)
    conn.execute(
        """
        INSERT OR REPLACE INTO "embedding_meta" (
            id, n_chunks, dim, embedding_model, task_mode, vec_sha256, source_sha256,
            mean_blob, d_eff_shannon
        ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            artifacts.n_chunks,
            artifacts.dim,
            embedding_model,
            task_mode,
            artifacts.vec_sha256,
            artifacts.source_sha256,
            artifacts.mean_blob,
            artifacts.d_eff_shannon,
        ),
    )
    conn.execute(
        """
        INSERT OR REPLACE INTO "citation_graph" (
            id, n_chunks, vec_sha256, source_sha256, doc_titles_blob, graph_blob
        ) VALUES (1, ?, ?, ?, ?, ?)
        """,
        (
            artifacts.n_chunks,
            artifacts.vec_sha256,
            artifacts.source_sha256,
            artifacts.doc_titles_blob,
            artifacts.graph_blob,
        ),
    )


def _heal_noop_ivf_cache_on_conn(conn: sqlite3.Connection, n: int) -> None:
    if n < IVF_MIN_CHUNKS:
        clear_ivf_cache_for_conn(conn)
        return
    with snapshot_tx(conn, require_fts=False):
        row = conn.execute(
            'SELECT n_chunks, dim, vec_sha256, mean_blob, d_eff_shannon FROM "embedding_meta" WHERE id = 1'
        ).fetchone()
        if row is not None:
            sync_ivf_cache_from_conn(
                conn, int(row[0]), int(row[1]), np.frombuffer(row[3], dtype="<f4"), str(row[2]), float(row[4])
            )


def _apply_reconcile_action(
    conn_mgr: sqlite.ManagedConnection,
    ivf_conn: sqlite3.Connection | None,
    action: str,
    n: int,
    prev_n: int | None,
    artifacts: Any,
    *,
    embedding_model: str,
    task_mode: str,
    optimize_fts: bool | None,
) -> bool:
    if action in ("noop", "optimize_only"):
        changed = False
        if action == "optimize_only":
            with conn_mgr.transaction() as conn:
                changed = _optimize_chunk_fts(conn)
        if ivf_conn is not None:
            _heal_noop_ivf_cache_on_conn(ivf_conn, n)
        return changed
    if action == "clear":
        with conn_mgr.transaction() as conn:
            conn.execute('DROP TABLE IF EXISTS "rabitq_index"')
            _create_index_tables(conn)
            r_del = conn.execute('DELETE FROM "embedding_meta" WHERE id = 1').rowcount
            g_del = conn.execute('DELETE FROM "citation_graph" WHERE id = 1').rowcount
        if ivf_conn is not None:
            clear_ivf_cache_for_conn(ivf_conn)
        return bool((r_del or 0) + (g_del or 0))
    assert artifacts is not None
    with conn_mgr.transaction() as conn:
        _write_reconciled_tables(
            conn, artifacts, embedding_model, task_mode, optimize_fts=_should_optimize_fts(n, prev_n, optimize_fts)
        )
    if ivf_conn is not None:
        mean_vec = np.frombuffer(artifacts.mean_blob, dtype="<f4")
        sync_ivf_cache_from_conn(
            ivf_conn,
            artifacts.n_chunks,
            artifacts.dim,
            mean_vec,
            artifacts.vec_sha256,
            artifacts.d_eff_shannon,
        )
    return True


def _reclaim_wal_pages(conn_mgr: sqlite.ManagedConnection) -> None:
    if _managed_wal_db_path(conn_mgr) is None:
        return
    with conn_mgr.transaction() as conn:
        conn.execute("PRAGMA incremental_vacuum").fetchall()
    with conn_mgr.transaction() as conn:
        prev_timeout = max(0, int(conn.execute("PRAGMA busy_timeout").fetchone()[0]))
        conn.execute("PRAGMA busy_timeout=0")
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        finally:
            conn.execute(f"PRAGMA busy_timeout={prev_timeout}")


def has_any_chunk_index_tables(conn_mgr: sqlite.ManagedConnection) -> bool:
    """Return True if any YAW SQLite index table exists in `conn_mgr`."""
    placeholders = ", ".join("?" for _ in _CHUNK_INDEX_DROP_TABLES)
    with conn_mgr.readonly() as conn:
        row = conn.execute(
            f"SELECT 1 FROM sqlite_master WHERE type='table' AND name IN ({placeholders}) LIMIT 1",
            _CHUNK_INDEX_DROP_TABLES,
        ).fetchone()
    return row is not None


def drop_chunk_index_tables(conn_mgr: sqlite.ManagedConnection) -> None:
    """Drop all YAW SQLite index tables, clear `.ivf` sidecars, and reclaim WAL/freelist pages."""
    with conn_mgr.transaction() as conn:
        for tbl in _CHUNK_INDEX_DROP_TABLES:
            conn.execute(f'DROP TABLE IF EXISTS "{tbl}"')
    with conn_mgr.readonly() as conn:
        clear_ivf_cache_for_conn(conn)
    _reclaim_wal_pages(conn_mgr)


def reconcile_index_tables(
    conn_mgr: sqlite.ManagedConnection,
    *,
    embedding_model: str,
    task_mode: str,
    corpus_root: Path | str,
    wiki_root: Path | str | None = None,
    raw_root: Path | str | None = None,
    optimize_fts: bool | None = None,
) -> bool:
    """Materialize `embedding_meta` + `citation_graph` and optimize FTS5 on initial, large-delta, or explicit runs."""
    r_root = require_corpus_dir(corpus_root)
    r_wiki = require_corpus_dir(wiki_root) if wiki_root is not None else None
    r_raw = require_corpus_dir(raw_root) if raw_root is not None else None
    db_path = _managed_wal_db_path(conn_mgr)
    if db_path is not None:
        # Hold one independent WAL read snapshot across planning, write commit, and sidecar IVF sync.
        with contextlib.closing(open_readonly_db(db_path)) as snap_conn, snapshot_tx(snap_conn, require_fts=False):
            action, n, prev_n, artifacts = _plan_index_reconcile_on_conn(
                snap_conn, embedding_model, task_mode, r_root, r_wiki, r_raw, optimize_fts
            )
            changed = _apply_reconcile_action(
                conn_mgr,
                snap_conn,
                action,
                n,
                prev_n,
                artifacts,
                embedding_model=embedding_model,
                task_mode=task_mode,
                optimize_fts=optimize_fts,
            )
        if changed:
            _reclaim_wal_pages(conn_mgr)
        return changed
    with conn_mgr.readonly() as conn:
        action, n, prev_n, artifacts = _plan_index_reconcile_on_conn(
            conn, embedding_model, task_mode, r_root, r_wiki, r_raw, optimize_fts
        )
    return _apply_reconcile_action(
        conn_mgr,
        None,
        action,
        n,
        prev_n,
        artifacts,
        embedding_model=embedding_model,
        task_mode=task_mode,
        optimize_fts=optimize_fts,
    )


def list_user_tables(conn: sqlite3.Connection) -> tuple[str, ...]:
    """Return top-level logical tables in yaw.db excluding FTS5 and SQLite internal shadow tables."""
    return tuple(
        str(name)
        for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
        if not str(name).startswith(("chunk_fts_", "sqlite_"))
    )
