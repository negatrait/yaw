"""Zero-copy disk hydration and CocoIndex fingerprint freshness verification."""

from __future__ import annotations

import contextlib
import os
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from cocoindex.connectorkits.fingerprint import fingerprint_str

from yaw.core import (
    ChunkPointer,
    HydratedPassage,
    YawRuntimeError,
    is_raw_rel_path,
    is_strict_int,
    is_wiki_rel_path,
    normalize_ast_heading,
    normalize_lf,
    resolve_corpus_path,
    split_lf_lines,
    strip_raw_rel_path,
    strip_wiki_rel_path,
)
from yaw.retrieval.db import open_readonly_db, snapshot_tx
from yaw.retrieval.pointers import (
    MAX_HYDRATE_SPAN,
    dedup_ranked_positions,
    fetch_chunk_pointers,
    pointer_from_cols,
    resolve_hydrated_line_span,
)
from yaw.retrieval.types import CACHE_LOCK, RetrievalIndex, trim_fifo_cache

_MARKDOWN_SUFFIXES = (".md", ".markdown", ".mdx")
_MISSING_FILE_ERRORS = (FileNotFoundError, IsADirectoryError, NotADirectoryError)
_SOURCE_DRIFT_PREFIXES: tuple[str, str, str] = (
    "Missing corpus source file: ",
    "Stale line range ",
    "Source fingerprint drift detected on disk for ",
)

type FileCache = dict[str, tuple[Path, str, list[str]] | None]


def is_source_drift_error(exc: BaseException) -> bool:
    """Return True when `exc` is a strict disk-hydration drift `CONSISTENCY_ERROR`."""
    return (
        isinstance(exc, YawRuntimeError)
        and exc.code == "CONSISTENCY_ERROR"
        and exc.detail.startswith(_SOURCE_DRIFT_PREFIXES)
    )


def is_markdown_path(rel_path: str) -> bool:
    """Return True when `rel_path` has a recognized Markdown file suffix."""
    return rel_path.lower().endswith(_MARKDOWN_SUFFIXES)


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


def warm_file_cache(
    rel_paths: Iterable[str],
    corpus_root: Path,
    file_cache: FileCache,
    *,
    path_cache: dict[tuple[Path, str], Path] | None = None,
    wiki_root: Path | None = None,
    raw_root: Path | None = None,
) -> FileCache:
    """Resolve and read uncached `rel_paths` into `file_cache` without touching SQLite."""
    for rel in dict.fromkeys(rel_paths):
        if rel in file_cache:
            continue
        target = _resolve_cached_path(corpus_root, rel, path_cache, wiki_root=wiki_root, raw_root=raw_root)
        text_opt = _read_text_lf(target)
        file_cache[rel] = None if text_opt is None else (target, text_opt, split_lf_lines(text_opt))
    return file_cache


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
) -> tuple[str, int, int]:
    sl, el = ptr.start_line, ptr.end_line
    matched_slice = (
        text[ptr.char_start : ptr.char_end] if (not full_span and ptr.char_end > ptr.char_start) else raw_slice
    )
    if (es, ee) != (sl, el):
        island_text = "\n".join(lines[es - 1 : ee])
        if limit is not None and limit > 0 and len(island_text) > limit:
            es, ee = sl, el
            rendered = matched_slice
        else:
            rendered = island_text
    else:
        rendered = matched_slice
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
    return rendered, es, ee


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
    file_cache: FileCache | None = None,
    path_cache: dict[tuple[Path, str], Path] | None = None,
    wiki_root: Path | None = None,
    raw_root: Path | None = None,
) -> HydratedPassage:
    """Hydrate one verified slice from disk, enforcing line bounds and fingerprint freshness."""
    limit = _validate_max_chars(max_chars)
    sl, el = ptr.start_line, ptr.end_line
    if sl < 1 or el < sl or (el - sl + 1) > MAX_HYDRATE_SPAN:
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
    rendered, es, ee = _render_hydrated_slice(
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
    file_cache: FileCache | None = None,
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
    file_cache: FileCache | None = None,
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


def _resolve_opt_root(root: Path | str | None) -> Path | None:
    if root is None:
        return None
    return root if isinstance(root, Path) and root.is_absolute() else Path(root).resolve()


def resolve_roots(
    corpus_root: Path | str, wiki_root: Path | str | None, raw_root: Path | str | None = None
) -> tuple[Path, Path | None, Path | None]:
    """Resolve `corpus_root` and optional `wiki_root`/`raw_root` to absolute `Path` instances."""
    c_root = corpus_root if isinstance(corpus_root, Path) and corpus_root.is_absolute() else Path(corpus_root).resolve()
    return c_root, _resolve_opt_root(wiki_root), _resolve_opt_root(raw_root)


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
    file_cache: FileCache | None = None,
) -> tuple[HydratedPassage, ...]:
    cache = file_cache if file_cache is not None else {}
    out: list[HydratedPassage] = []
    for pos, score in entries:
        if (ptr := ptr_by_pos.get(pos)) is None:
            out.append(HydratedPassage(pointer_from_cols(idx, pos, "", ""), "", float(score), stale_on_disk=True))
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
                file_cache=cache,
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
    file_cache: FileCache | None = None,
    ptr_by_pos: Mapping[int, ChunkPointer] | None = None,
) -> tuple[HydratedPassage, ...]:
    """Apply MaxP span/island deduplication and hydrate up to `top_k` passages from disk."""
    if conn is None:
        raise YawRuntimeError("CONSISTENCY_ERROR", "SQLite connection is required to hydrate ranked passages.")
    limit = _validate_max_chars(max_chars)
    deduped = dedup_ranked_positions(idx, ranked_chunks, limit=top_k, include_island=include_island)
    if not deduped:
        return ()
    need_pos = [pos for pos, _, _ in deduped]
    if ptr_by_pos is None or any(pos not in ptr_by_pos for pos in need_pos):
        missing = need_pos if ptr_by_pos is None else [pos for pos in need_pos if pos not in ptr_by_pos]
        with snapshot_tx(conn, require_fts=False):
            fetched = fetch_chunk_pointers(conn, idx, missing, strict=False)
        merged_ptrs = fetched if ptr_by_pos is None else {**ptr_by_pos, **fetched}
    else:
        merged_ptrs = ptr_by_pos
    return _hydrate_entries(
        idx,
        [(pos, sc) for pos, _cid, sc in deduped],
        merged_ptrs,
        corpus_root,
        max_chars=limit,
        include_island=include_island,
        full_span=full_span,
        wiki_root=wiki_root,
        raw_root=raw_root,
        file_cache=file_cache,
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
