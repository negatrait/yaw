"""SQLite chunk pointer/title queries, doc-title blob codec, span resolution, and MaxP deduplication."""

from __future__ import annotations

import json
import sqlite3
import zlib
from collections.abc import Mapping, Sequence
from typing import Any

from yaw.core import ChunkPointer, YawRuntimeError
from yaw.retrieval.db import iter_sql_in_batches, snapshot_tx
from yaw.retrieval.types import ChunkColumns, RetrievalIndex

MAX_HYDRATE_SPAN = 10_000


def resolve_island_bounds(
    sl: int,
    el: int,
    is_: int,
    ie_: int,
    *,
    include_island: bool,
    total_lines: int | None = None,
) -> tuple[int, int]:
    """Resolve effective 1-indexed inclusive `[es, ee]` hydration lines without widening sentinel `(1, 1)`."""
    if not include_island or is_ <= 0 or ie_ < is_ or (is_, ie_) == (1, 1):
        return sl, el
    es, ee = min(sl, is_), max(el, ie_)
    if total_lines is not None:
        max_ln = max(1, int(total_lines))
        es = max(1, min(es, max_ln))
        ee = max(es, min(ee, max_ln))
    max_span = max(el - sl + 1, MAX_HYDRATE_SPAN - 1)
    if ee - es + 1 > max_span:
        ee = min(ee, max(el, es + max_span - 1))
        if ee - es + 1 > max_span:
            es = max(1, ee - max_span + 1)
    return es, ee


def resolve_hydrated_line_span(
    ptr: ChunkPointer,
    *,
    include_island: bool,
    total_lines: int | None = None,
) -> tuple[int, int]:
    """Resolve effective 1-indexed inclusive `[es, ee]` hydration lines without widening sentinel `(1, 1)`."""
    return resolve_island_bounds(
        ptr.start_line,
        ptr.end_line,
        ptr.ast_island_start,
        ptr.ast_island_end,
        include_island=include_island,
        total_lines=total_lines,
    )


def chunk_dedup_span(idx: RetrievalIndex, pos: int, *, include_island: bool = False) -> tuple[Any, ...]:
    """Return canonical MaxP (or expanded AST island) deduplication span key for chunk position `pos`."""
    p_idx = int(idx.path_idx[pos])
    sl, el = int(idx.start_line[pos]), int(idx.end_line[pos])
    if include_island:
        es, ee = resolve_island_bounds(
            sl, el, int(idx.ast_island_start[pos]), int(idx.ast_island_end[pos]), include_island=True
        )
        if es < ee:
            return (p_idx, es, ee)
    return (p_idx, sl, el, int(idx.char_start[pos]), int(idx.char_end[pos]))


def dedup_ranked_positions(
    idx: RetrievalIndex,
    ranked_chunks: Sequence[tuple[int, float]],
    *,
    limit: int | None = None,
    include_island: bool = False,
) -> tuple[tuple[int, int, float], ...]:
    """Apply MaxP span (or expanded AST island when `include_island=True`) deduplication with zero disk opens."""
    if not ranked_chunks or (limit is not None and limit <= 0):
        return ()
    out: list[tuple[int, int, float]] = []
    seen_spans: set[tuple[Any, ...]] = set()
    for cid, score in ranked_chunks:
        cid_int = int(cid)
        if (pos := idx.pos_of(cid_int)) is None:
            continue
        span = chunk_dedup_span(idx, pos, include_island=include_island)
        if span in seen_spans:
            continue
        seen_spans.add(span)
        out.append((pos, cid_int, float(score)))
        if limit is not None and len(out) >= limit:
            break
    return tuple(out)


def pack_doc_titles_blob(doc_titles: Mapping[str, str]) -> bytes:
    """Serialize and zlib-compress the relative-path to title mapping."""
    payload = json.dumps(dict(doc_titles), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return zlib.compress(payload, level=6)


def unpack_doc_titles_blob(blob: bytes) -> dict[str, str]:
    """Decompress and validate the relative-path to title mapping from `doc_titles_blob`."""
    if not blob:
        raise YawRuntimeError("CONSISTENCY_ERROR", "Empty doc_titles_blob in citation_graph.")
    try:
        loaded = json.loads(zlib.decompress(blob).decode("utf-8"))
    except (zlib.error, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise YawRuntimeError("CONSISTENCY_ERROR", f"Corrupt citation_graph.doc_titles_blob: {exc}") from exc
    if not isinstance(loaded, dict):
        raise YawRuntimeError("CONSISTENCY_ERROR", "Corrupt citation_graph.doc_titles_blob structure.")
    return {str(k): str(v) for k, v in loaded.items() if v}


def _fetch_meta_by_chunk_ids(
    conn: sqlite3.Connection, chunk_ids: Sequence[int], *, strict: bool = True
) -> dict[int, tuple[str, str]]:
    if conn is None:
        raise YawRuntimeError("CONSISTENCY_ERROR", "SQLite connection is required for chunk pointer lookup.")
    uniq_cids = list(dict.fromkeys(int(cid) for cid in chunk_ids))
    if not uniq_cids:
        return {}
    meta: dict[int, tuple[str, str]] = {}
    with snapshot_tx(conn, require_fts=False):
        for batch, ph in iter_sql_in_batches(uniq_cids):
            for cid_val, src_hash, title in conn.execute(
                f"SELECT chunk_id, source_hash, title FROM chunks WHERE chunk_id IN ({ph})",
                batch,
            ).fetchall():
                meta[int(cid_val)] = (str(src_hash or ""), str(title or ""))
    if strict:
        for cid in uniq_cids:
            if cid not in meta:
                raise YawRuntimeError(
                    "CONSISTENCY_ERROR", f"Missing chunk_id={cid} in chunks table during pointer lookup."
                )
    return meta


def pointer_from_cols(cols: RetrievalIndex | ChunkColumns, pos: int, source_hash: str, title: str) -> ChunkPointer:
    """Assemble a `ChunkPointer` from columnar index/chunk arrays at `pos`."""
    return ChunkPointer(
        chunk_id=int(cols.chunk_ids[pos]),
        rel_path=cols.distinct_paths[int(cols.path_idx[pos])],
        source_hash=source_hash,
        start_line=int(cols.start_line[pos]),
        end_line=int(cols.end_line[pos]),
        char_start=int(cols.char_start[pos]),
        char_end=int(cols.char_end[pos]),
        ast_island_start=int(cols.ast_island_start[pos]),
        ast_island_end=int(cols.ast_island_end[pos]),
        title=title,
    )


def fetch_chunk_pointers(
    conn: sqlite3.Connection,
    idx: RetrievalIndex | ChunkColumns,
    positions: Sequence[int],
    *,
    strict: bool = True,
) -> dict[int, ChunkPointer]:
    """Fetch `(source_hash, title)` from SQLite and assemble `ChunkPointer` objects for `positions`."""
    if conn is None:
        raise YawRuntimeError("CONSISTENCY_ERROR", "SQLite connection is required for chunk pointer lookup.")
    uniq_pos = list(dict.fromkeys(int(p) for p in positions))
    if not uniq_pos:
        return {}
    meta = _fetch_meta_by_chunk_ids(conn, [int(idx.chunk_ids[p]) for p in uniq_pos], strict=strict)
    out: dict[int, ChunkPointer] = {}
    for p in uniq_pos:
        if (row_meta := meta.get(int(idx.chunk_ids[p]))) is not None:
            src_hash, title = row_meta
            out[p] = pointer_from_cols(idx, p, src_hash, title)
    return out


def fetch_chunk_titles(
    conn: sqlite3.Connection,
    idx: RetrievalIndex,
    chunk_ids: Sequence[int],
    *,
    strict: bool = False,
) -> dict[int, str]:
    """Fetch chunk titles keyed by `chunk_id` for slip `next` labels."""
    if conn is None:
        raise YawRuntimeError("CONSISTENCY_ERROR", "SQLite connection is required for chunk title lookup.")
    valid_cids = [int(cid) for cid in chunk_ids if idx.pos_of(int(cid)) is not None]
    if not valid_cids:
        return {}
    meta = _fetch_meta_by_chunk_ids(conn, valid_cids, strict=strict)
    return {cid: title for cid, (_, title) in meta.items()}
