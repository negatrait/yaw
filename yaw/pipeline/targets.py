"""SQLite chunk/FTS5/artifact schemas, CocoIndex target handlers, and reconciliation."""

from __future__ import annotations

import contextlib
import re
import sqlite3
import threading
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, NamedTuple, override

import cocoindex as coco
import numpy as np
from cocoindex.connectorkits import statediff
from cocoindex.connectorkits.fingerprint import fingerprint_object
from cocoindex.connectors import sqlite

from yaw.core import require_corpus_dir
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

_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
FTS_MODE = "chunk_fts_u61_vocab"
_RABITQ_COLS = frozenset(
    {
        "id",
        "n_chunks",
        "dim",
        "embedding_model",
        "task_mode",
        "vec_sha256",
        "source_sha256",
        "n_words",
        "codes_blob",
        "ip_norm_blob",
        "mean_blob",
        "d_eff_shannon",
    }
)
_CITATION_GRAPH_COLS = frozenset({"id", "n_chunks", "vec_sha256", "source_sha256", "doc_titles_blob", "graph_blob"})


def validate_identifier(name: str) -> str:
    """Validate that `name` is a safe unquoted SQLite identifier."""
    if not isinstance(name, str) or not _IDENTIFIER_RE.match(name):
        raise ValueError(f"Invalid SQLite identifier: {name!r}")
    return name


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


class FtsTableKey(NamedTuple):
    """CocoIndex stable key identifying `(db_key, table_name)` for contentless FTS5 targets."""

    db_key: str
    table_name: str


@dataclass(frozen=True)
class _FtsTableAction:
    key: FtsTableKey
    table_name: str
    action: statediff.DiffAction | None
    desired_mode: str | coco.NonExistenceType


@dataclass(frozen=True)
class _FtsRowAction:
    chunk_id: int
    title: str | None
    body: str | None


_FtsRowOutput = coco.TargetReconcileOutput[_FtsRowAction, bytes, None]


class _FtsRowHandler(coco.TargetHandler[tuple[str, str], bytes]):
    """Declarative target handler reconciling contentless FTS5 rows in `chunk_fts`."""

    tracks_value_fingerprint = True

    def __init__(self, conn_mgr: sqlite.ManagedConnection, table_name: str) -> None:
        self._conn_mgr = conn_mgr
        self._table_name = validate_identifier(table_name)
        self._delete_sql = f'DELETE FROM "{self._table_name}" WHERE rowid = ?'
        self._insert_sql = f'INSERT OR REPLACE INTO "{self._table_name}"(rowid, title, body) VALUES (?, ?, ?)'
        self._sink = coco.TargetActionSink.from_fn(self._apply)

    def _apply(self, context_provider: coco.ContextProvider, actions: Sequence[_FtsRowAction], /) -> None:
        if not actions:
            return
        deletes: list[tuple[int]] = []
        inserts: list[tuple[int, str, str]] = []
        for act in actions:
            if act.title is not None and act.body is not None:
                inserts.append((act.chunk_id, act.title, act.body))
            else:
                deletes.append((act.chunk_id,))
        if not deletes and not inserts:
            return
        with self._conn_mgr.transaction() as conn:
            if deletes:
                conn.executemany(self._delete_sql, deletes)
            if inserts:
                conn.executemany(self._insert_sql, inserts)
        _bump_sink_tracker(context_provider)

    @override
    def reconcile(
        self,
        key: coco.StableKey,
        desired: tuple[str, str] | coco.NonExistenceType,
        prev_possible_records: Collection[bytes],
        prev_may_be_missing: bool,
        /,
    ) -> coco.TargetReconcileOutput[_FtsRowAction, bytes] | None:
        if not isinstance(key, tuple) or not key or not isinstance(key[0], int):
            raise TypeError(f"Expected (chunk_id,) int key, got {key!r}")
        row_id = key[0]
        if coco.is_non_existence(desired):
            if not prev_possible_records and not prev_may_be_missing:
                return None
            return _FtsRowOutput(
                action=_FtsRowAction(row_id, None, None),
                sink=self._sink,
                tracking_record=coco.NON_EXISTENCE,
            )
        fp = fingerprint_object(desired)
        if not prev_may_be_missing and prev_possible_records and all(p == fp for p in prev_possible_records):
            return None
        return _FtsRowOutput(
            action=_FtsRowAction(row_id, desired[0], desired[1]),
            sink=self._sink,
            tracking_record=fp,
        )


def _fts_row_handler_factory(context_provider: coco.ContextProvider, action: _FtsTableAction) -> _FtsRowHandler:
    return _FtsRowHandler(context_provider.get(action.key.db_key, sqlite.ManagedConnection), action.table_name)


def _apply_fts_tables(context_provider: coco.ContextProvider, actions: Sequence[_FtsTableAction], /) -> None:
    by_db: dict[str, list[_FtsTableAction]] = {}
    for act in actions:
        if act.action in ("delete", "replace") or (
            not coco.is_non_existence(act.desired_mode) and act.action in ("insert", "upsert", "replace")
        ):
            by_db.setdefault(act.key.db_key, []).append(act)
    for db_key, db_actions in by_db.items():
        conn_mgr = context_provider.get(db_key, sqlite.ManagedConnection)
        with conn_mgr.transaction() as conn:
            for act in db_actions:
                table = act.table_name
                if act.action in ("delete", "replace"):
                    conn.execute('DROP TABLE IF EXISTS "chunk_vocab"')
                    conn.execute(f'DROP TABLE IF EXISTS "{table}"')
                if not coco.is_non_existence(act.desired_mode) and act.action in ("insert", "upsert", "replace"):
                    conn.execute(
                        f'CREATE VIRTUAL TABLE IF NOT EXISTS "{table}" '
                        "USING fts5(title, body, content='', contentless_delete=1, "
                        "tokenize='unicode61 remove_diacritics 1')"
                    )
                    conn.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS \"chunk_vocab\" USING fts5vocab({table}, 'row')")
        _bump_sink_tracker(context_provider)


_FTS_TABLE_SINK = coco.TargetActionSink.from_fn(
    _apply_fts_tables,
    child_handler=_fts_row_handler_factory,
)


_FtsTableOutput = coco.TargetReconcileOutput[_FtsTableAction, str, _FtsRowHandler]


class _FtsTableHandler(coco.TargetHandler[str, str, _FtsRowHandler]):
    @override
    def reconcile(
        self,
        key: coco.StableKey,
        desired: str | coco.NonExistenceType,
        prev_possible_records: Collection[str],
        prev_may_be_missing: bool,
        /,
    ) -> coco.TargetReconcileOutput[_FtsTableAction, str, _FtsRowHandler] | None:
        if not isinstance(key, tuple) or len(key) != 2:
            raise TypeError(f"Expected (db_key, table_name) key, got {key!r}")
        t_key = FtsTableKey(str(key[0]), validate_identifier(str(key[1])))
        action = statediff.diff(statediff.TrackingRecordTransition(desired, prev_possible_records, prev_may_be_missing))
        invalid: Literal["destructive"] | None = "destructive" if action in ("delete", "replace") else None
        return _FtsTableOutput(
            action=_FtsTableAction(t_key, t_key.table_name, action, desired),
            sink=_FTS_TABLE_SINK,
            tracking_record=desired,
            child_invalidation=invalid,
        )


FTS_TABLES = coco.register_root_target_states_provider("yaw/pipeline/fts5", _FtsTableHandler())


def open_managed_db(db_path: Path | str) -> sqlite.ManagedConnection:
    """Open CocoIndex ManagedConnection with WAL configured and no vector extensions."""
    target = Path(db_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    conn_mgr = sqlite.connect(target, timeout=30.0, load_vec=False)
    with conn_mgr.readonly() as conn:
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
    return conn_mgr


def _create_index_tables(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS "rabitq_index" (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            n_chunks INTEGER NOT NULL,
            dim INTEGER NOT NULL,
            embedding_model TEXT NOT NULL,
            task_mode TEXT NOT NULL,
            vec_sha256 TEXT NOT NULL,
            source_sha256 TEXT NOT NULL,
            n_words INTEGER NOT NULL,
            codes_blob BLOB NOT NULL,
            ip_norm_blob BLOB NOT NULL,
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
    if not _RABITQ_COLS.issubset(_table_cols(conn, "rabitq_index")):
        return False, None, None
    if not _CITATION_GRAPH_COLS.issubset(_table_cols(conn, "citation_graph")):
        return False, None, None
    if n_chunks == 0:
        has_r = conn.execute('SELECT 1 FROM "rabitq_index" WHERE id = 1').fetchone() is not None
        has_g = conn.execute('SELECT 1 FROM "citation_graph" WHERE id = 1').fetchone() is not None
        return (not has_r and not has_g), None, None
    r_row = conn.execute(
        "SELECT n_chunks, dim, embedding_model, task_mode, vec_sha256, source_sha256, "
        'length(codes_blob), length(ip_norm_blob), length(mean_blob) FROM "rabitq_index" WHERE id = 1'
    ).fetchone()
    g_row = conn.execute(
        "SELECT n_chunks, vec_sha256, source_sha256, length(doc_titles_blob), length(graph_blob) "
        'FROM "citation_graph" WHERE id = 1'
    ).fetchone()
    if (
        r_row is None
        or g_row is None
        or int(r_row[1]) <= 0
        or (str(r_row[2]), str(r_row[3])) != (embedding_model, task_mode)
        or str(g_row[1]) != str(r_row[4])
        or str(g_row[2]) != str(r_row[5])
        or min(int(r_row[6]), int(r_row[7]), int(r_row[8]), int(g_row[3]), int(g_row[4])) <= 0
    ):
        return False, None, None
    prev_n = int(r_row[0])
    if prev_n != n_chunks or int(g_row[0]) != n_chunks:
        return False, None, prev_n
    return False, (int(r_row[1]), str(r_row[4]), str(r_row[5])), prev_n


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
    for tbl, req_cols in (("rabitq_index", _RABITQ_COLS), ("citation_graph", _CITATION_GRAPH_COLS)):
        cur_cols = _table_cols(conn, tbl)
        if cur_cols and not req_cols.issubset(cur_cols):
            conn.execute(f'DROP TABLE IF EXISTS "{tbl}"')
    _create_index_tables(conn)
    conn.execute(
        """
        INSERT OR REPLACE INTO "rabitq_index" (
            id, n_chunks, dim, embedding_model, task_mode, vec_sha256, source_sha256,
            n_words, codes_blob, ip_norm_blob, mean_blob, d_eff_shannon
        ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            artifacts.n_chunks,
            artifacts.dim,
            embedding_model,
            task_mode,
            artifacts.vec_sha256,
            artifacts.source_sha256,
            artifacts.n_words,
            artifacts.codes_blob,
            artifacts.ip_norm_blob,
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
            'SELECT n_chunks, dim, vec_sha256, mean_blob, d_eff_shannon FROM "rabitq_index" WHERE id = 1'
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
            _create_index_tables(conn)
            r_del = conn.execute('DELETE FROM "rabitq_index" WHERE id = 1').rowcount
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
    """Materialize `rabitq_index` + `citation_graph` and optimize FTS5 on initial, large-delta, or explicit runs."""
    resolved_root = require_corpus_dir(corpus_root)
    resolved_wiki = require_corpus_dir(wiki_root) if wiki_root is not None else None
    resolved_raw = require_corpus_dir(raw_root) if raw_root is not None else None
    db_path = _managed_wal_db_path(conn_mgr)
    if db_path is not None:
        # Hold one independent WAL read snapshot across planning, write commit, and sidecar IVF sync.
        with contextlib.closing(open_readonly_db(db_path)) as snap_conn, snapshot_tx(snap_conn, require_fts=False):
            action, n, prev_n, artifacts = _plan_index_reconcile_on_conn(
                snap_conn, embedding_model, task_mode, resolved_root, resolved_wiki, resolved_raw, optimize_fts
            )
            return _apply_reconcile_action(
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
    with conn_mgr.readonly() as conn:
        action, n, prev_n, artifacts = _plan_index_reconcile_on_conn(
            conn, embedding_model, task_mode, resolved_root, resolved_wiki, resolved_raw, optimize_fts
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
