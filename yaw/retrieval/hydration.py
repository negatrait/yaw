"""Zero-copy disk hydration, CocoIndex fingerprint freshness verification, and MaxP island deduplication."""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import zlib
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from cocoindex.connectorkits.fingerprint import fingerprint_str
from numpy.typing import NDArray

from yaw.core import (
    DASH_RE,
    ChunkPointer,
    HydratedPassage,
    YawRuntimeError,
    advance_markdown_fence,
    is_raw_rel_path,
    is_strict_int,
    is_wiki_rel_path,
    leading_frontmatter_end,
    normalize_ast_heading,
    normalize_lf,
    resolve_corpus_path,
    resolve_h1_at,
    split_lf_lines,
    strip_raw_rel_path,
    strip_wiki_rel_path,
)

from .db import iter_sql_in_batches, open_readonly_db, snapshot_tx
from .types import CACHE_LOCK, ChunkColumns, RetrievalIndex, trim_fifo_cache

_MAX_HYDRATE_SPAN = 10_000
_MARKDOWN_SUFFIXES = (".md", ".markdown", ".mdx")
_MISSING_FILE_ERRORS = (FileNotFoundError, IsADirectoryError, NotADirectoryError)

type _FileCache = dict[str, tuple[Path, str, list[str]] | None]


def is_markdown_path(rel_path: str) -> bool:
    """Return True when `rel_path` has a recognized Markdown file suffix."""
    return rel_path.lower().endswith(_MARKDOWN_SUFFIXES)


def _resolve_island_bounds(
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
    max_span = max(el - sl + 1, _MAX_HYDRATE_SPAN - 1)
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
    return _resolve_island_bounds(
        ptr.start_line,
        ptr.end_line,
        ptr.ast_island_start,
        ptr.ast_island_end,
        include_island=include_island,
        total_lines=total_lines,
    )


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


def _pointer_from_cols(cols: RetrievalIndex | ChunkColumns, pos: int, source_hash: str, title: str) -> ChunkPointer:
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
            out[p] = _pointer_from_cols(idx, p, src_hash, title)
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


def _validate_max_chars(max_chars: int | None) -> int | None:
    if max_chars is None:
        return None
    if not is_strict_int(max_chars, min_value=0):
        raise ValueError(f"max_chars must be a non-negative int or None, got {max_chars!r}")
    return max_chars


def _crop_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    lines = split_lf_lines(text)
    if len(lines) >= 3 and max_chars >= 120:
        half = max(20, (max_chars - 48) // 2)
        head: list[str] = []
        used = 0
        for ln in lines:
            if head and used + len(ln) + 1 > half:
                break
            head.append(ln)
            used += len(ln) + 1
        tail: list[str] = []
        used_t = 0
        for ln in reversed(lines[len(head) :]):
            if tail and used_t + len(ln) + 1 > half:
                break
            tail.append(ln)
            used_t += len(ln) + 1
        tail.reverse()
        omitted_start = len(head) + 1
        omitted_end = len(lines) - len(tail)
        if omitted_end >= omitted_start and head and tail:
            marker = f"[... lines {omitted_start}-{omitted_end} omitted ...]"
            candidate = "\n".join([*head, marker, *tail])
            if len(candidate) <= max_chars:
                return candidate
    marker_c = "\n[... AST section cropped ...]\n"
    if max_chars <= len(marker_c) + 8:
        return text[:max_chars]
    rem = max_chars - len(marker_c)
    left = rem // 2
    right = rem - left
    return f"{text[:left]}{marker_c}{text[-right:]}"


def _resolve_cached_path(
    corpus_root: Path | str,
    rel_posix_path: str,
    path_cache: dict[tuple[Path, str], Path] | None,
    *,
    wiki_root: Path | str | None = None,
    raw_root: Path | str | None = None,
) -> Path:
    if is_wiki_rel_path(rel_posix_path):
        if wiki_root is None:
            raise YawRuntimeError(
                "CONSISTENCY_ERROR",
                f"Cannot resolve wiki path {rel_posix_path!r} when wiki_root is not configured.",
            )
        base_root, rel = wiki_root, strip_wiki_rel_path(rel_posix_path)
    elif is_raw_rel_path(rel_posix_path):
        if raw_root is None:
            raise YawRuntimeError(
                "CONSISTENCY_ERROR",
                f"Cannot resolve raw path {rel_posix_path!r} when raw_root is not configured.",
            )
        base_root, rel = raw_root, strip_raw_rel_path(rel_posix_path)
    else:
        base_root, rel = corpus_root, rel_posix_path
    p_key = (base_root, rel_posix_path) if path_cache is not None and isinstance(base_root, Path) else None
    resolved_root: Path | None = None
    if p_key is not None and path_cache is not None:
        with CACHE_LOCK:
            if (cached := path_cache.get(p_key)) is not None:
                return cached
            resolved_root = path_cache.get((p_key[0], ""))
        if resolved_root is None:
            resolved_root = Path(os.path.realpath(os.fspath(base_root)))
    target = resolve_corpus_path(
        resolved_root if resolved_root is not None else base_root, rel, resolved_root=resolved_root is not None
    )
    if p_key is not None and path_cache is not None:
        with CACHE_LOCK:
            if resolved_root is not None:
                path_cache[(p_key[0], "")] = resolved_root
            path_cache[p_key] = target
            trim_fifo_cache(path_cache)
    return target


def _read_text_lf(target: Path, *, max_line: int | None = None) -> str | None:
    try:
        with target.open("rb") as fh:
            if max_line is None:
                raw = fh.read()
            else:
                parts: list[bytes] = []
                for _ in range(max_line):
                    if not (ln := fh.readline()):
                        break
                    parts.append(ln)
                    if b"\r" in ln and not ln.endswith(b"\n"):
                        parts.append(fh.read())
                        break
                raw = b"".join(parts)
        return normalize_lf(raw.decode("utf-8"))
    except _MISSING_FILE_ERRORS:
        return None
    except (OSError, UnicodeDecodeError) as exc:
        if isinstance(exc, PermissionError) and not target.is_file():
            return None
        raise YawRuntimeError("CONSISTENCY_ERROR", f"Invalid UTF-8 or unreadable source file {target}: {exc}") from exc


def _render_hydrated_slice(
    ptr: ChunkPointer,
    text: str,
    lines: list[str],
    raw_slice: str,
    es: int,
    ee: int,
    full_span: bool,
    limit: int | None,
    *,
    prepend_title: bool = True,
) -> str:
    sl, el = ptr.start_line, ptr.end_line
    if (es, ee) != (sl, el):
        rendered = "\n".join(lines[es - 1 : ee])
    elif not full_span and ptr.char_end > ptr.char_start:
        rendered = text[ptr.char_start : ptr.char_end]
    else:
        rendered = raw_slice
    if prepend_title and ptr.title:
        head_span = max(1, el - es + 1)
        has_opening = rendered == ptr.title or rendered.startswith(f"{ptr.title}\n")
        if not has_opening:
            for ln in rendered.split("\n", head_span)[:head_span]:
                if normalize_ast_heading(ln) == ptr.title:
                    has_opening = True
                    break
        if not has_opening:
            rendered = f"{ptr.title}\n{rendered}"
    if limit is not None and limit > 0:
        rendered = _crop_text(rendered, limit)
    return rendered


def hydrate_passage(
    ptr: ChunkPointer,
    corpus_root: Path,
    *,
    score: float = 0.0,
    max_chars: int | None = None,
    include_island: bool = False,
    full_span: bool = False,
    strict: bool = False,
    prepend_title: bool = True,
    file_cache: _FileCache | None = None,
    path_cache: dict[tuple[Path, str], Path] | None = None,
    wiki_root: Path | None = None,
    raw_root: Path | None = None,
) -> HydratedPassage:
    """Hydrate one verified slice from disk, enforcing line bounds and fingerprint freshness."""
    limit = _validate_max_chars(max_chars)
    sl, el = ptr.start_line, ptr.end_line
    if sl < 1 or el < sl or (el - sl + 1) > _MAX_HYDRATE_SPAN:
        raise ValueError(f"Invalid hydration line range [{sl}, {el}] for {ptr.rel_posix_path}")

    rel = ptr.rel_posix_path
    if file_cache is not None and rel in file_cache:
        loaded = file_cache[rel]
    else:
        target = _resolve_cached_path(corpus_root, rel, path_cache, wiki_root=wiki_root, raw_root=raw_root)
        text_opt = _read_text_lf(target)
        loaded = None if text_opt is None else (target, text_opt, split_lf_lines(text_opt))
        if file_cache is not None:
            file_cache[rel] = loaded

    if loaded is None:
        if strict:
            raise YawRuntimeError("CONSISTENCY_ERROR", f"Missing corpus source file: {rel}")
        return HydratedPassage(ptr, "", float(score), stale_on_disk=True)

    target, text, lines = loaded
    if el > len(lines):
        if strict:
            raise YawRuntimeError("CONSISTENCY_ERROR", f"Stale line range [{sl}, {el}] in {target}")
        return HydratedPassage(ptr, "", float(score), stale_on_disk=True)
    raw_slice = "\n".join(lines[sl - 1 : el])
    if ptr.source_hash and fingerprint_str(raw_slice).hex() != ptr.source_hash:
        if strict:
            raise YawRuntimeError("CONSISTENCY_ERROR", f"Source fingerprint drift detected on disk for {target}")
        return HydratedPassage(ptr, "", float(score), stale_on_disk=True)

    es, ee = resolve_hydrated_line_span(ptr, include_island=include_island, total_lines=len(lines))
    rendered = _render_hydrated_slice(
        ptr,
        text,
        lines,
        raw_slice,
        es,
        ee,
        full_span,
        limit,
        prepend_title=prepend_title,
    )
    return HydratedPassage(
        ptr,
        rendered,
        float(score),
        stale_on_disk=False,
        hydrated_start_line=es,
        hydrated_end_line=ee,
    )


def read_corpus_file_lines(
    rel_path: str,
    corpus_root: Path | str,
    *,
    wiki_root: Path | str | None = None,
    raw_root: Path | str | None = None,
    file_cache: _FileCache | None = None,
    path_cache: dict[tuple[Path, str], Path] | None = None,
) -> list[str] | None:
    """Resolve and read LF-normalized lines for `rel_path`, optionally memoizing in `file_cache`."""
    if file_cache is not None and rel_path in file_cache:
        loaded = file_cache[rel_path]
        return None if loaded is None else loaded[2]
    target = _resolve_cached_path(corpus_root, rel_path, path_cache, wiki_root=wiki_root, raw_root=raw_root)
    text_opt = _read_text_lf(target)
    loaded = None if text_opt is None else (target, text_opt, split_lf_lines(text_opt))
    if file_cache is not None:
        file_cache[rel_path] = loaded
    return None if loaded is None else loaded[2]


def verify_source_fingerprint(
    corpus_root: Path | str,
    rel_path: str,
    start_line: int,
    end_line: int,
    expected_hash: str,
    *,
    wiki_root: Path | str | None = None,
    raw_root: Path | str | None = None,
    file_cache: _FileCache | None = None,
    path_cache: dict[tuple[Path, str], Path] | None = None,
) -> tuple[bool, str]:
    """Verify the CocoIndex fingerprint_str hex digest for a 1-indexed source line range on disk."""
    if not is_strict_int(start_line, min_value=1):
        raise ValueError(f"start_line must be an int >= 1, got {start_line!r}")
    if not is_strict_int(end_line, min_value=start_line):
        raise ValueError(f"end_line must be an int >= start_line, got {end_line!r}")
    if file_cache is not None:
        lines = read_corpus_file_lines(
            rel_path,
            corpus_root,
            wiki_root=wiki_root,
            raw_root=raw_root,
            file_cache=file_cache,
            path_cache=path_cache,
        )
        if lines is None or len(lines) < end_line:
            return False, ""
    else:
        target = _resolve_cached_path(corpus_root, rel_path, path_cache, wiki_root=wiki_root, raw_root=raw_root)
        text = _read_text_lf(target, max_line=end_line)
        if text is None or not text:
            return False, ""
        trimmed = text[:-1] if text.endswith("\n") else text
        lines = trimmed.split("\n", end_line)[:end_line]
        if len(lines) < end_line:
            return False, ""
    actual = fingerprint_str("\n".join(lines[start_line - 1 : end_line])).hex()
    return actual == expected_hash, actual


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
        p_idx = int(idx.path_idx[pos])
        sl, el = int(idx.start_line[pos]), int(idx.end_line[pos])
        cs, ce = int(idx.char_start[pos]), int(idx.char_end[pos])
        span: tuple[Any, ...] = (p_idx, sl, el, cs, ce)
        if include_island:
            es, ee = _resolve_island_bounds(
                sl, el, int(idx.ast_island_start[pos]), int(idx.ast_island_end[pos]), include_island=True
            )
            if es < ee:
                span = (p_idx, es, ee)
        if span in seen_spans:
            continue
        seen_spans.add(span)
        out.append((pos, cid_int, float(score)))
        if limit is not None and len(out) >= limit:
            break
    return tuple(out)


def _hydrate_entries(
    idx: RetrievalIndex,
    entries: Sequence[tuple[int, float]],
    ptr_by_pos: Mapping[int, ChunkPointer],
    corpus_root: Path,
    *,
    max_chars: int | None = None,
    include_island: bool = False,
    full_span: bool = False,
    strict: bool = False,
    wiki_root: Path | None = None,
    raw_root: Path | None = None,
) -> tuple[HydratedPassage, ...]:
    file_cache: _FileCache = {}
    out: list[HydratedPassage] = []
    for pos, score in entries:
        if (ptr := ptr_by_pos.get(pos)) is None:
            out.append(HydratedPassage(_pointer_from_cols(idx, pos, "", ""), "", float(score), stale_on_disk=True))
            continue
        out.append(
            hydrate_passage(
                ptr,
                corpus_root,
                score=score,
                max_chars=max_chars,
                include_island=include_island,
                full_span=full_span,
                strict=strict,
                file_cache=file_cache,
                path_cache=idx.resolved_path_cache,
                wiki_root=wiki_root,
                raw_root=raw_root,
            )
        )
    return tuple(out)


def hydrate_ranked_passages(
    idx: RetrievalIndex,
    ranked_chunks: Sequence[tuple[int, float]],
    corpus_root: Path,
    *,
    conn: sqlite3.Connection,
    top_k: int = 5,
    max_chars: int | None = None,
    include_island: bool = True,
    full_span: bool = False,
    wiki_root: Path | None = None,
    raw_root: Path | None = None,
) -> tuple[HydratedPassage, ...]:
    """Apply MaxP span/island deduplication and hydrate up to `top_k` passages from disk."""
    if conn is None:
        raise YawRuntimeError("CONSISTENCY_ERROR", "SQLite connection is required to hydrate ranked passages.")
    limit = _validate_max_chars(max_chars)
    deduped = dedup_ranked_positions(idx, ranked_chunks, limit=top_k, include_island=include_island)
    if not deduped:
        return ()
    with snapshot_tx(conn, require_fts=False):
        ptr_by_pos = fetch_chunk_pointers(conn, idx, [pos for pos, _, _ in deduped], strict=False)
    return _hydrate_entries(
        idx,
        [(pos, sc) for pos, _cid, sc in deduped],
        ptr_by_pos,
        corpus_root,
        max_chars=limit,
        include_island=include_island,
        full_span=full_span,
        wiki_root=wiki_root,
        raw_root=raw_root,
    )


def hydrate_chunk_ids(
    idx: RetrievalIndex,
    ranked: Sequence[tuple[int, float]],
    corpus_root: Path,
    *,
    conn: sqlite3.Connection | Path,
    include_island: bool = False,
    strict: bool = False,
    wiki_root: Path | None = None,
    raw_root: Path | None = None,
) -> tuple[HydratedPassage, ...]:
    """Hydrate specific `chunk_id`s from disk in requested order without MaxP span deduplication."""
    if not ranked:
        return ()
    entries = [(pos, float(sc)) for cid, sc in ranked if (pos := idx.pos_of(int(cid))) is not None]
    if not entries:
        return ()
    with (
        (
            contextlib.closing(open_readonly_db(conn)) if isinstance(conn, Path) else contextlib.nullcontext(conn)
        ) as active_conn,
        snapshot_tx(active_conn, require_fts=False),
    ):
        ptr_by_pos = fetch_chunk_pointers(active_conn, idx, [pos for pos, _ in entries], strict=strict)
    return _hydrate_entries(
        idx,
        entries,
        ptr_by_pos,
        corpus_root,
        include_island=include_island,
        strict=strict,
        wiki_root=wiki_root,
        raw_root=raw_root,
    )


def _resolve_chunk_doc_h1(lines: Sequence[str], ptrs: Sequence[ChunkPointer]) -> str:
    if not ptrs or not lines:
        return ""
    ordered = sorted(ptrs, key=lambda p: (int(p.start_line), int(p.char_start)))
    max_el = min(len(lines), max(int(p.end_line) for p in ordered))
    start_idx = leading_frontmatter_end(lines, max_el)
    fence = ("", 0)
    h1_by_line: dict[int, str] = {}
    for idx in range(start_idx, max_el):
        fence, is_delim = advance_markdown_fence(lines[idx], fence)
        if not is_delim and not fence[0] and (resolved := resolve_h1_at(lines, idx)) is not None:
            h1_by_line[idx + 1] = resolved[0]
    has_titled_chunk = any(p.title.strip() for p in ordered)
    for ptr in ordered:
        t_ptr = DASH_RE.sub("-", ptr.title.strip())
        if has_titled_chunk and not t_ptr:
            continue
        first_hit = ""
        for ln in range(max(1, int(ptr.start_line)), min(max_el, int(ptr.end_line)) + 1):
            if (h := h1_by_line.get(ln)) is not None:
                if h == t_ptr:
                    return t_ptr
                if not first_hit:
                    first_hit = h
        if first_hit:
            return first_hit
    return ""


def _flush_doc_batch(
    conn: sqlite3.Connection,
    cols: ChunkColumns,
    pending_docs: list[tuple[int, str, list[int]]],
    c_root: Path,
    w_root: Path | None,
    title_targets: set[int],
    path_cache: dict[tuple[Path, str], Path] | None = None,
    r_root: Path | None = None,
    on_doc_lines: Callable[[int, str, Sequence[str]], None] | None = None,
) -> Iterator[tuple[int, str, str, list[tuple[int, str]]]]:
    if not pending_docs:
        return
    all_positions = [pos for _, _, pos_list in pending_docs for pos in pos_list]
    ptr_by_pos = fetch_chunk_pointers(conn, cols, all_positions)
    for doc_pos, rel, pos_list in pending_docs:
        local_cache: _FileCache = {}
        chunk_texts = [
            (
                pos,
                hydrate_passage(
                    ptr_by_pos[pos],
                    c_root,
                    score=1.0,
                    strict=True,
                    prepend_title=False,
                    file_cache=local_cache,
                    path_cache=path_cache,
                    wiki_root=w_root,
                    raw_root=r_root,
                ).text,
            )
            for pos in pos_list
        ]
        doc_title = ""
        if (loaded := local_cache.get(rel)) is not None:
            if on_doc_lines is not None:
                on_doc_lines(doc_pos, rel, loaded[2])
            if doc_pos in title_targets:
                doc_title = _resolve_chunk_doc_h1(loaded[2], [ptr_by_pos[pos] for pos in pos_list])
        yield doc_pos, rel, doc_title, chunk_texts


def hydrate_doc_chunks_iter(
    conn: sqlite3.Connection,
    cols: ChunkColumns,
    dc_indptr: NDArray[np.int32],
    dc_indices: NDArray[np.int32],
    corpus_root: Path,
    *,
    extract_titles_for: Collection[int] = (),
    wiki_root: Path | None = None,
    raw_root: Path | None = None,
    on_doc_lines: Callable[[int, str, Sequence[str]], None] | None = None,
) -> Iterator[tuple[int, str, str, list[tuple[int, str]]]]:
    """Stream raw chunk texts and optional H1 titles using 500-chunk SQLite batches and 1 file in RAM."""
    if cols.chunk_ids.size == 0:
        return
    c_root = corpus_root.resolve()
    w_root = None if wiki_root is None else wiki_root.resolve()
    r_root = None if raw_root is None else raw_root.resolve()
    path_cache: dict[tuple[Path, str], Path] = {}
    title_targets = set(extract_titles_for)
    pending_docs: list[tuple[int, str, list[int]]] = []
    pending_chunks = 0
    for doc_pos, rel in enumerate(cols.distinct_paths):
        s, e = int(dc_indptr[doc_pos]), int(dc_indptr[doc_pos + 1])
        if s >= e:
            continue
        pos_list = dc_indices[s:e].tolist()
        pending_docs.append((doc_pos, rel, pos_list))
        pending_chunks += e - s
        if pending_chunks >= 500:
            yield from _flush_doc_batch(
                conn, cols, pending_docs, c_root, w_root, title_targets, path_cache, r_root, on_doc_lines
            )
            pending_docs.clear()
            pending_chunks = 0
    if pending_docs:
        yield from _flush_doc_batch(
            conn, cols, pending_docs, c_root, w_root, title_targets, path_cache, r_root, on_doc_lines
        )
