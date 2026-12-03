"""Declarative CocoIndex v1 chunking, embedding, and file processing flow."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cocoindex as coco
import numpy as np
from cocoindex.connectorkits.fingerprint import fingerprint_str
from cocoindex.connectors import localfs, sqlite
from cocoindex.ops.code import CodeMatch, CodeSource, render_match
from cocoindex.ops.text import RecursiveSplitter, detect_code_language
from cocoindex.resources.chunk import Chunk, TextPosition
from cocoindex.resources.file import FileLike, PatternFilePathMatcher

from yaw.core import (
    RAW_REL_PREFIX,
    WIKI_REL_PREFIX,
    YawRuntimeError,
    compute_chunk_int_id,
    format_doc_for_embedding,
    inclusive_end_line,
    is_wiki_rel_path,
    leading_frontmatter_end,
    markdown_heading_level,
    normalize_ast_heading,
    normalize_lf,
    split_lf_lines,
    strip_wiki_sources_for_indexing,
)
from yaw.pipeline.embedder import EMBEDDER, PipelineEmbedder
from yaw.pipeline.targets import FTS_MODE, FTS_TABLES, ChunkRow, FtsTableKey, SourceChunk
from yaw.retrieval import normalize_fts_unicode61

CORPUS_ROOT = coco.ContextKey[Path]("yaw/pipeline/corpus_root")
WIKI_ROOT = coco.ContextKey[Path]("yaw/pipeline/wiki_root")
RAW_ROOT = coco.ContextKey[Path]("yaw/pipeline/raw_root")
SQLITE_DB = coco.ContextKey[sqlite.ManagedConnection]("yaw/pipeline/sqlite_db")

_SPLITTER = RecursiveSplitter()
# CocoIndex 1.2.0 SourceView.segments labels all frames uniformly as kind='frame' without AST node_type;
# CodePattern rejects Markdown and typed/annotated defs like '-> int:'.
_CONTROL_FLOW_FRAME_RE = re.compile(
    r"^(?:async\s+(?:for|with)|else\s+if|if|elif|else|for|while|try|except|finally|"
    r"with|match|case|switch|do|catch|loop)\b"
)
_MAX_ISLAND_LINES = 60


def _compute_line_positions(lines: Sequence[str]) -> list[tuple[TextPosition, TextPosition] | None]:
    positions: list[tuple[TextPosition, TextPosition] | None] = []
    append = positions.append
    byte_off = 0
    char_off = 0
    for line_no, raw_ln in enumerate(lines, start=1):
        line_chars = len(raw_ln)
        line_bytes = line_chars if raw_ln.isascii() else len(raw_ln.encode("utf-8"))
        stripped = raw_ln.lstrip()
        if not stripped:
            append(None)
        else:
            lead_chars = line_chars - len(stripped)
            lead_bytes = lead_chars if raw_ln[:lead_chars].isascii() else len(raw_ln[:lead_chars].encode("utf-8"))
            append(
                (
                    TextPosition(byte_off + lead_bytes, char_off + lead_chars, line_no, lead_chars + 1),
                    TextPosition(byte_off + line_bytes, char_off + line_chars, line_no, line_chars + 1),
                )
            )
        byte_off += line_bytes + 1
        char_off += line_chars + 1
    return positions


def _resolve_chunk_anchor(
    lines: Sequence[str],
    frames: Sequence[int],
    *,
    is_markdown: bool,
    frontmatter_end: int | None = None,
) -> tuple[int, str] | None:
    if is_markdown:
        headings = [
            (ln, lvl)
            for ln in frames
            if (lvl := markdown_heading_level(lines, ln, frontmatter_end=frontmatter_end)) is not None
        ]
        if not headings:
            return None
        chosen_ln = headings[-1][0]
        title = normalize_ast_heading(lines[chosen_ln - 1])
        return (chosen_ln, title) if title else None
    for ln in reversed(frames):
        stripped = lines[ln - 1].lstrip()
        if not stripped or _CONTROL_FLOW_FRAME_RE.match(stripped):
            continue
        if title := normalize_ast_heading(lines[ln - 1]):
            return ln, title
    return None


def _query_frame_lines(source: CodeSource, span: tuple[TextPosition, TextPosition]) -> list[int]:
    view = render_match(source, CodeMatch(kind="probe", chunks=[Chunk("", span[0], span[1])], captures={}))
    return [
        int(seg.start.line)
        for seg in view.segments
        if seg.kind == "frame" and seg.start.byte_offset < seg.end.byte_offset
    ]


def _has_inner_frame(
    lines: Sequence[str],
    frames: Sequence[int],
    sl: int,
    *,
    is_markdown: bool,
    frontmatter_end: int | None = None,
) -> bool:
    if is_markdown:
        return any(
            ln >= sl and markdown_heading_level(lines, ln, frontmatter_end=frontmatter_end) is not None for ln in frames
        )
    return any(f >= sl for f in frames)


def _probe_markdown_candidates(
    lines: Sequence[str],
    line_spans: Sequence[tuple[TextPosition, TextPosition] | None],
    source: CodeSource,
    non_empty: Sequence[int],
    sl: int,
    *,
    frontmatter_end: int | None = None,
) -> list[int] | None:
    for pos in range(len(non_empty) - 1):
        if markdown_heading_level(lines, non_empty[pos], frontmatter_end=frontmatter_end) is None:
            continue
        if (span := line_spans[non_empty[pos + 1] - 1]) is None:
            continue
        fl = _query_frame_lines(source, span)
        if _has_inner_frame(lines, fl, sl, is_markdown=True, frontmatter_end=frontmatter_end):
            return fl
    return None


def _probe_code_candidates(
    lines: Sequence[str],
    line_spans: Sequence[tuple[TextPosition, TextPosition] | None],
    source: CodeSource,
    non_empty: Sequence[int],
    sl: int,
) -> list[int] | None:
    saw_step = False
    first_raw = lines[non_empty[0] - 1]
    prev_indent = len(first_raw) - len(first_raw.lstrip())
    for ln in non_empty[1:]:
        raw_ln = lines[ln - 1]
        indent = len(raw_ln) - len(raw_ln.lstrip())
        is_step = indent > prev_indent
        prev_indent = indent
        if not is_step:
            continue
        saw_step = True
        if (span := line_spans[ln - 1]) is None:
            continue
        fl = _query_frame_lines(source, span)
        if _has_inner_frame(lines, fl, sl, is_markdown=False):
            return fl
    if not saw_step and len(non_empty) > 1 and (tail_span := line_spans[non_empty[-1] - 1]) is not None:
        tail_fl = _query_frame_lines(source, tail_span)
        if _has_inner_frame(lines, tail_fl, sl, is_markdown=False):
            return tail_fl
    return None


def _probe_opening_frames(
    lines: Sequence[str],
    line_spans: Sequence[tuple[TextPosition, TextPosition] | None],
    source: CodeSource,
    non_empty: Sequence[int],
    sl: int,
    *,
    is_markdown: bool,
    frontmatter_end: int | None = None,
) -> list[int]:
    if not non_empty:
        return []
    if len(non_empty) >= 2 and (span1 := line_spans[non_empty[1] - 1]) is not None:
        ln0, ln1 = non_empty[0], non_empty[1]
        raw0, raw1 = lines[ln0 - 1], lines[ln1 - 1]
        try_second = (
            (markdown_heading_level(lines, ln0, frontmatter_end=frontmatter_end) is not None)
            if is_markdown
            else ((len(raw1) - len(raw1.lstrip())) > (len(raw0) - len(raw0.lstrip())))
        )
        if try_second:
            fl1 = _query_frame_lines(source, span1)
            if _has_inner_frame(lines, fl1, sl, is_markdown=is_markdown, frontmatter_end=frontmatter_end):
                return fl1
    span0 = line_spans[non_empty[0] - 1]
    first_frames = _query_frame_lines(source, span0) if span0 is not None else []
    if _has_inner_frame(lines, first_frames, sl, is_markdown=is_markdown, frontmatter_end=frontmatter_end):
        return first_frames
    if is_markdown:
        return (
            _probe_markdown_candidates(lines, line_spans, source, non_empty, sl, frontmatter_end=frontmatter_end)
            or first_frames
        )
    return _probe_code_candidates(lines, line_spans, source, non_empty, sl) or first_frames


def _probe_chunk_anchor(
    lines: Sequence[str],
    line_spans: Sequence[tuple[TextPosition, TextPosition] | None],
    source: CodeSource,
    sl: int,
    el: int,
    *,
    is_markdown: bool,
    frontmatter_end: int | None = None,
) -> tuple[int, str] | None:
    non_empty = [ln for ln in range(sl, el + 1) if line_spans[ln - 1] is not None]
    picked = _probe_opening_frames(
        lines, line_spans, source, non_empty, sl, is_markdown=is_markdown, frontmatter_end=frontmatter_end
    )
    has_inner = _has_inner_frame(lines, picked, sl, is_markdown=is_markdown, frontmatter_end=frontmatter_end)
    if not has_inner:
        nxt_ln = next((ln for ln in range(el + 1, len(lines) + 1) if line_spans[ln - 1] is not None), None)
        if nxt_ln is not None and (nxt_span := line_spans[nxt_ln - 1]) is not None:
            bounded = [f for f in _query_frame_lines(source, nxt_span) if f <= el]
            if _has_inner_frame(lines, bounded, sl, is_markdown=is_markdown, frontmatter_end=frontmatter_end):
                picked = bounded
                has_inner = True
    if (
        is_markdown
        and not has_inner
        and len(non_empty) == 1
        and markdown_heading_level(lines, non_empty[0], frontmatter_end=frontmatter_end) is not None
        and (title := normalize_ast_heading(lines[non_empty[0] - 1]))
    ):
        return non_empty[0], title
    return _resolve_chunk_anchor(lines, picked, is_markdown=is_markdown, frontmatter_end=frontmatter_end)


def _emit_bounded_island(
    out: list[tuple[int, int, str]],
    spans: Sequence[tuple[int, int, int, int, str]],
    start_idx: int,
    end_idx: int,
    group_start: int,
    ceil_ln: int,
    title: str,
) -> None:
    if ceil_ln - group_start + 1 <= _MAX_ISLAND_LINES:
        for k in range(start_idx, end_idx):
            out[k] = (group_start, ceil_ln, title)
        return
    k = start_idx
    win_start = group_start
    while k < end_idx:
        sl, el = spans[k][0], spans[k][1]
        if el - win_start + 1 > _MAX_ISLAND_LINES:
            win_start = sl
        win_limit = min(ceil_ln, max(el, win_start + _MAX_ISLAND_LINES - 1))
        j = k + 1
        while j < end_idx and spans[j][1] <= win_limit:
            j += 1
        win_end = max(spans[m][1] for m in range(k, j)) if j < end_idx else win_limit
        for m in range(k, j):
            out[m] = (win_start, win_end, title)
        k = j


def _assign_island_bounds(
    spans: Sequence[tuple[int, int, int, int, str]],
    anchors: Sequence[tuple[int, str] | None],
    lines: Sequence[str],
) -> list[tuple[int, int, str]]:
    n = len(spans)
    out: list[tuple[int, int, str]] = [(s[0], s[1], "") for s in spans]
    idx = 0
    while idx < n:
        anchor = anchors[idx]
        if anchor is None:
            idx += 1
            continue
        end_idx = idx + 1
        while end_idx < n and anchors[end_idx] == anchor:
            end_idx += 1
        anchor_line, title = anchor
        first_sl = min(spans[k][0] for k in range(idx, end_idx))
        min_allowed = min(first_sl, spans[idx - 1][1] + 1 if idx > 0 else 1)
        group_start = max(min_allowed, min(anchor_line, first_sl))
        while group_start < first_sl and not lines[group_start - 1].strip():
            group_start += 1
        max_el = max(spans[k][1] for k in range(idx, end_idx))
        ceil_ln = max(max_el, spans[end_idx][0] - 1) if end_idx < n else len(lines)
        while ceil_ln > max_el and not lines[ceil_ln - 1].strip():
            ceil_ln -= 1
        _emit_bounded_island(out, spans, idx, end_idx, group_start, ceil_ln, title)
        idx = end_idx
    return out


def _wiki_body_split_slice(
    rel_path: str,
    language: str | None,
    text: str,
    lines: Sequence[str],
) -> tuple[str, int, int, int]:
    """Slice leading YAML frontmatter off wiki Markdown before AST chunking."""
    if not (is_wiki_rel_path(rel_path) and language == "markdown"):
        return text, 0, 0, 0
    fm_end = leading_frontmatter_end(lines)
    if fm_end <= 0:
        return text, 0, 0, 0
    body_start_line = next((ln for ln in range(fm_end + 1, len(lines) + 1) if lines[ln - 1].strip()), 0)
    if body_start_line <= 0:
        return "", 0, 0, fm_end
    line_shift = body_start_line - 1
    char_offset = sum(len(lines[i]) + 1 for i in range(line_shift))
    return text[char_offset:], char_offset, line_shift, fm_end


@coco.fn
def chunk_file_content(
    rel_path: str,
    raw_text: str,
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    min_chunk_size: int = 100,
) -> tuple[SourceChunk, ...]:
    """Use one native CocoIndex AST parse and populate AST heading titles, islands, and source fingerprints."""
    text = normalize_lf(raw_text)
    if not text.strip():
        return ()
    lines = split_lf_lines(text)
    language = detect_code_language(filename=rel_path)
    split_text, char_offset, line_shift, fm_end = _wiki_body_split_slice(rel_path, language, text, lines)
    split_source = CodeSource(split_text, language=language)
    chunks = _SPLITTER.split(split_source, chunk_size, min_chunk_size=min_chunk_size, chunk_overlap=chunk_overlap)
    kept: list[tuple[int, int, int, int, str]] = []
    for chunk in chunks:
        rel_cs, rel_ce = int(chunk.start.char_offset), int(chunk.end.char_offset)
        body = split_text[rel_cs:rel_ce]
        if not body.strip():
            continue
        size = len(body.encode("utf-8"))
        if size > chunk_size:
            raise ValueError(
                f"{rel_path}:{line_shift + chunk.start.line}: native chunk is {size} bytes, "
                f"exceeding chunk_size={chunk_size}"
            )
        sl = line_shift + int(chunk.start.line)
        el = line_shift + inclusive_end_line(int(chunk.start.line), int(chunk.end.line), int(chunk.end.column))
        kept.append((sl, el, char_offset + rel_cs, char_offset + rel_ce, body))
    if not kept:
        return ()

    if language is not None:
        source = CodeSource(text, language=language) if line_shift > 0 else split_source
        line_spans = _compute_line_positions(lines)
        is_md = language == "markdown"
        full_fm_end = leading_frontmatter_end(lines) if is_md else 0
        anchors = [
            _probe_chunk_anchor(lines, line_spans, source, sl, el, is_markdown=is_md, frontmatter_end=full_fm_end)
            for sl, el, *_ in kept
        ]
    else:
        anchors = [None] * len(kept)

    islands = _assign_island_bounds(kept, anchors, lines)
    fm_hash = fingerprint_str("\n".join(lines[:fm_end])).hex() if fm_end > 0 else ""
    out: list[SourceChunk] = []
    for (sl, el, cs, ce, body), (is_s, is_e, title) in zip(kept, islands, strict=True):
        source_hash = fingerprint_str("\n".join(lines[sl - 1 : el])).hex()
        id_hash = f"{source_hash}:{fm_hash}" if fm_hash else source_hash
        cid = compute_chunk_int_id(rel_path, sl, el, cs, ce, id_hash)
        out.append(SourceChunk(cid, rel_path, source_hash, sl, el, cs, ce, is_s, is_e, title, body))
    return tuple(out)


@coco.fn(memo=True, version=11)
async def _process_file(
    file: FileLike[Any],
    chunks_target: sqlite.TableTarget[ChunkRow],
    fts_target: coco.TargetStateProvider[tuple[str, str] | coco.NonExistenceType, None],
    embedder: PipelineEmbedder,
    chunk_size: int,
    chunk_overlap: int,
    min_chunk_size: int,
    task_mode: str,
    rel_prefix: str = "",
) -> int:
    rel_path = rel_prefix + file.file_path.as_posix()
    raw_text = await file.read_text()
    pieces = await chunk_file_content.as_async(
        rel_path,
        raw_text,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        min_chunk_size=min_chunk_size,
    )
    if not pieces:
        return 0
    is_wiki = is_wiki_rel_path(rel_path)
    index_bodies = [strip_wiki_sources_for_indexing(p.body) if is_wiki else p.body for p in pieces]
    vecs = await asyncio.gather(
        *(
            embedder.embed(format_doc_for_embedding(idx_body, title=p.title, task_mode=task_mode))
            for p, idx_body in zip(pieces, index_bodies, strict=True)
        )
    )
    for piece, idx_body, vec in zip(pieces, index_bodies, vecs, strict=True):
        chunks_target.declare_row(
            row=ChunkRow(
                chunk_id=piece.chunk_id,
                embedding_f16=np.asarray(vec, dtype="<f2").tobytes(),
                rel_path=piece.rel_path,
                source_hash=piece.source_hash,
                start_line=piece.start_line,
                end_line=piece.end_line,
                char_start=piece.char_start,
                char_end=piece.char_end,
                ast_island_start=piece.ast_island_start,
                ast_island_end=piece.ast_island_end,
                title=piece.title,
            )
        )
        coco.declare_target_state(
            fts_target.target_state(
                (piece.chunk_id,),
                (normalize_fts_unicode61(piece.title), normalize_fts_unicode61(idx_body)),
            )
        )
    return len(pieces)


def build_wiki_path_matcher(excluded_patterns: Sequence[str] = ()) -> PatternFilePathMatcher:
    """Build the CocoIndex matcher for `wiki_root` excluding hidden `.*`, `.tmp` dirs, and `.tmp.md` files."""
    return PatternFilePathMatcher(
        included_patterns=["*.md"],
        excluded_patterns=list(
            dict.fromkeys(
                [
                    *excluded_patterns,
                    ".*",
                    "*/.*",
                    "*.tmp",
                    "*.tmp/**",
                    "**/*.tmp/**",
                    "*.tmp.md",
                    "**/*.tmp.md",
                ]
            )
        ),
    )


def _build_corpus_mounts(
    corpus_base: Path,
    corpus_subpaths: tuple[str, ...],
    matcher: PatternFilePathMatcher,
) -> list[tuple[coco.ComponentSubpath, localfs.FilePath | coco.ContextKey[Path], bool, PatternFilePathMatcher, str]]:
    if not corpus_subpaths:
        return [(coco.ComponentSubpath("corpus"), CORPUS_ROOT, True, matcher, "")]
    mounts: list[
        tuple[coco.ComponentSubpath, localfs.FilePath | coco.ContextKey[Path], bool, PatternFilePathMatcher, str]
    ] = []
    files_by_parent: dict[str, list[str]] = {}
    for sub in corpus_subpaths:
        target = corpus_base / sub
        if not target.exists():
            raise YawRuntimeError("CONSISTENCY_ERROR", f"corpus_root entry does not exist: {target}")
        if target.is_dir():
            mounts.append(
                (coco.ComponentSubpath("corpus", sub), localfs.FilePath(sub, base_dir=CORPUS_ROOT), True, matcher, "")
            )
            continue
        if not target.is_file():
            raise YawRuntimeError("CONSISTENCY_ERROR", f"corpus_root entry is not a directory or file: {target}")
        rel_parent = Path(sub).parent.as_posix()
        parent = "" if rel_parent == "." else rel_parent
        files_by_parent.setdefault(parent, []).append(Path(sub).name)
    for parent, names in sorted(files_by_parent.items()):
        mounts.append(
            (
                coco.ComponentSubpath("corpus_files", parent or "."),
                localfs.FilePath(parent or ".", base_dir=CORPUS_ROOT),
                False,
                PatternFilePathMatcher(included_patterns=sorted(names), excluded_patterns=[]),
                "",
            )
        )
    return mounts


@coco.fn
async def indexing_main(
    included_patterns: tuple[str, ...],
    excluded_patterns: tuple[str, ...],
    chunk_size: int,
    chunk_overlap: int,
    min_chunk_size: int,
    task_mode: str,
    live: bool,
    has_wiki: bool = False,
    has_raw: bool = False,
    corpus_subpaths: tuple[str, ...] = (),
) -> None:
    """Declarative CocoIndex main flow mounting SQLite chunks and FTS5 targets."""
    embedder = coco.use_context(EMBEDDER)
    corpus_base = coco.use_context(CORPUS_ROOT)
    schema = await sqlite.TableSchema[ChunkRow].from_class(ChunkRow, primary_key=["chunk_id"])
    chunks_target = await sqlite.mount_table_target(SQLITE_DB, "chunks", schema)
    fts_target = await coco.mount_target(FTS_TABLES.target_state(FtsTableKey(SQLITE_DB.key, "chunk_fts"), FTS_MODE))
    matcher = PatternFilePathMatcher(
        included_patterns=list(included_patterns),
        excluded_patterns=list(excluded_patterns),
    )
    extra_matcher = build_wiki_path_matcher(excluded_patterns) if (has_wiki or has_raw) else None
    roots = _build_corpus_mounts(corpus_base, corpus_subpaths, matcher)
    if has_wiki:
        assert extra_matcher is not None
        roots.append((coco.ComponentSubpath("wiki"), WIKI_ROOT, True, extra_matcher, WIKI_REL_PREFIX))
    if has_raw:
        assert extra_matcher is not None
        roots.append((coco.ComponentSubpath("raw"), RAW_ROOT, True, extra_matcher, RAW_REL_PREFIX))
    mounts = [
        await coco.mount_each(
            subpath,
            _process_file,
            localfs.walk_dir(root_arg, recursive=recursive, path_matcher=path_matcher, live=live).items(),
            chunks_target,
            fts_target,
            embedder,
            chunk_size,
            chunk_overlap,
            min_chunk_size,
            task_mode,
            prefix,
        )
        for subpath, root_arg, recursive, path_matcher, prefix in roots
    ]
    if not live:
        for mh in mounts:
            await mh.ready()
