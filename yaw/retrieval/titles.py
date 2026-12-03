"""Title-key extraction, longest-span title matching, corpus doc streaming, and wiki frontmatter parsing."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from yaw.core import (
    DASH_RE,
    ChunkPointer,
    YawRuntimeError,
    advance_markdown_fence,
    is_wiki_rel_path,
    leading_frontmatter_end,
    resolve_h1_at,
)
from yaw.retrieval.db import norm_entity_text
from yaw.retrieval.hydration import FileCache, hydrate_passage, read_corpus_file_lines, verify_source_fingerprint
from yaw.retrieval.operators import build_dc_csr
from yaw.retrieval.pointers import fetch_chunk_pointers
from yaw.retrieval.types import CJK_RUN_RE, SENT_SPLIT_RE, WORD_TOK_RE, ChunkColumns


def extract_title_keys(
    title: str,
    *,
    prop_nouns: Collection[str] | None = None,
) -> list[tuple[str, ...]]:
    """Extract normalized word-tuple and CJK keys for matching a document title."""
    t_norm = DASH_RE.sub("-", title) if prop_nouns is not None else title
    t_cf = t_norm.casefold().strip()
    if not t_cf:
        return []
    keys: list[tuple[str, ...]] = []
    seen: set[tuple[str, ...]] = set()

    def _emit(tok_seq: tuple[str, ...]) -> None:
        if 1 <= len(tok_seq) <= 8 and tok_seq not in seen:
            seen.add(tok_seq)
            keys.append(tok_seq)

    toks = tuple(WORD_TOK_RE.findall(t_cf))
    if toks:
        _emit(toks)
        if "(" in t_cf:
            base = t_cf.split("(", 1)[0].strip()
            base_toks = tuple(WORD_TOK_RE.findall(base))
            if base_toks and (prop_nouns is None or len(base_toks) >= 2 or base_toks[0] in prop_nouns):
                _emit(base_toks)
    for run in CJK_RUN_RE.findall(t_cf):
        if len(run) >= 2:
            _emit((run,))
    return keys


def build_title_index(
    path_idx_arr: NDArray[np.uint32],
    distinct_paths: Sequence[str],
    doc_titles: Mapping[str, str],
    *,
    prop_nouns: Collection[str] | None = None,
    dc_csr: tuple[NDArray[np.int32], NDArray[np.int32]] | None = None,
) -> dict[str, tuple[int, dict[tuple[str, ...], tuple[int, ...]]]]:
    """Index title key sequences by leading token for longest-span title matching."""
    nd = len(distinct_paths)
    dc_indptr, dc_indices = build_dc_csr(path_idx_arr, nd) if dc_csr is None else dc_csr
    raw_by_first: dict[str, dict[tuple[str, ...], list[tuple[int, ...]]]] = {}
    max_len_by_first: dict[str, int] = {}
    for doc_i in range(nd):
        if not (title := doc_titles.get(distinct_paths[doc_i], "")):
            continue
        tks = extract_title_keys(title, prop_nouns=prop_nouns)
        s, e = int(dc_indptr[doc_i]), int(dc_indptr[doc_i + 1])
        if not tks or s >= e:
            continue
        pos_tup = tuple(dc_indices[s:e].tolist())
        for tk in tks:
            first = tk[0]
            raw_by_first.setdefault(first, {}).setdefault(tk, []).append(pos_tup)
            if len(tk) > max_len_by_first.get(first, 0):
                max_len_by_first[first] = len(tk)
    return {
        first: (
            max_len_by_first[first],
            {
                tk: (chunks[0] if len(chunks) == 1 else tuple(sorted({p for c in chunks for p in c})))
                for tk, chunks in tbl.items()
            },
        )
        for first, tbl in raw_by_first.items()
    }


def _collect_word_title_spans(
    toks: Sequence[str],
    title_tbl: dict[str, tuple[int, dict[tuple[str, ...], tuple[int, ...]]]],
    seen: set[tuple[str, ...]],
    matched: list[tuple[str, ...]],
) -> None:
    i = 0
    n_toks = len(toks)
    while i < n_toks:
        entry = title_tbl.get(toks[i])
        hit_len = 0
        if entry is not None:
            max_len, sub_tbl = entry
            for span_len in range(min(max_len, n_toks - i), 0, -1):
                cand = tuple(toks[i : i + span_len])
                if cand in sub_tbl:
                    if cand not in seen:
                        seen.add(cand)
                        matched.append(cand)
                    hit_len = span_len
                    break
        i += hit_len if hit_len > 0 else 1


def _collect_cjk_title_spans(
    text_cf: str,
    title_tbl: dict[str, tuple[int, dict[tuple[str, ...], tuple[int, ...]]]],
    seen: set[tuple[str, ...]],
    matched: list[tuple[str, ...]],
) -> None:
    for run in CJK_RUN_RE.findall(text_cf):
        rlen = len(run)
        for j in range(rlen):
            for span_len in range(min(8, rlen - j), 1, -1):
                sub = run[j : j + span_len]
                entry = title_tbl.get(sub)
                if entry is not None and (sub,) in entry[1]:
                    cand = (sub,)
                    if cand not in seen:
                        seen.add(cand)
                        matched.append(cand)
                    break


def match_title_keys(
    text_cf: str,
    title_tbl: dict[str, tuple[int, dict[tuple[str, ...], tuple[int, ...]]]],
) -> list[tuple[str, ...]]:
    """Extract deduplicated longest-span word-tuple and CJK title keys matched in casefolded text."""
    matched: list[tuple[str, ...]] = []
    seen: set[tuple[str, ...]] = set()
    _collect_word_title_spans(WORD_TOK_RE.findall(text_cf), title_tbl, seen, matched)
    if not text_cf.isascii():
        _collect_cjk_title_spans(text_cf, title_tbl, seen, matched)
    return matched


def collect_chunk_targets(
    raw_chunk: str,
    doc_pos: int,
    tbfw_clean: dict[str, tuple[int, dict[tuple[str, ...], tuple[int, ...]]]],
    tk_to_docs: Mapping[tuple[str, ...], tuple[int, ...]],
) -> set[int]:
    """Return distinct cited document indices referenced by title spans in `raw_chunk`."""
    targets: set[int] = set()
    for sent_cf in SENT_SPLIT_RE.split(norm_entity_text(raw_chunk).casefold()):
        for cand in match_title_keys(sent_cf, tbfw_clean):
            if (docs := tk_to_docs.get(cand)) is not None:
                targets.update(docs)
    targets.discard(doc_pos)
    return targets


def _unquote_yaml_scalar(raw: str) -> str:
    s = raw.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        inner = s[1:-1]
        return inner.replace("''", "'") if s[0] == "'" else inner.replace('\\"', '"').replace("\\\\", "\\")
    if " #" in s:
        s = s.split(" #", 1)[0].rstrip()
    return s


def _parse_yaml_kv(line: str) -> tuple[str, str] | None:
    if ":" not in line:
        return None
    key, val = line.split(":", 1)
    k = key.strip()
    return (k, _unquote_yaml_scalar(val)) if k else None


def _finalize_source_item(cur: dict[str, str]) -> tuple[str, int, int, str] | None:
    rel = cur.get("rel_path", "").replace("\\", "/").strip()
    sl_s, el_s, sh = cur.get("start_line", ""), cur.get("end_line", ""), cur.get("source_hash", "")
    if not rel or not sh or not sl_s.isdigit() or not el_s.isdigit():
        return None
    sl, el = int(sl_s), int(el_s)
    return (rel, sl, el, sh) if 1 <= sl <= el else None


def _flush_source_item(cur: dict[str, str], out: list[tuple[str, int, int, str]]) -> dict[str, str]:
    if cur and (item := _finalize_source_item(cur)) is not None:
        out.append(item)
    return {}


def _split_flow_yaml_items(inner: str) -> list[str]:
    parts: list[str] = []
    start = 0
    quote: str | None = None
    escape = False
    for idx, ch in enumerate(inner):
        if escape:
            escape = False
            continue
        if quote is not None:
            if quote == '"' and ch == "\\":
                escape = True
            elif ch == quote:
                if quote == "'" and idx + 1 < len(inner) and inner[idx + 1] == "'":
                    escape = True
                else:
                    quote = None
            continue
        if ch in ('"', "'"):
            quote = ch
        elif ch == ",":
            parts.append(inner[start:idx])
            start = idx + 1
    parts.append(inner[start:])
    return parts


def _consume_source_line(
    stripped: str,
    indent: int,
    src_indent: int,
    cur: dict[str, str],
    out: list[tuple[str, int, int, str]],
) -> tuple[int, dict[str, str]]:
    if stripped.startswith("-"):
        cur = _flush_source_item(cur, out)
        rest = stripped[1:].strip()
        if rest.startswith("{") and rest.endswith("}"):
            for part in _split_flow_yaml_items(rest[1:-1]):
                if (kv := _parse_yaml_kv(part)) is not None:
                    cur[kv[0]] = kv[1]
            cur = _flush_source_item(cur, out)
        elif (kv := _parse_yaml_kv(rest)) is not None:
            cur[kv[0]] = kv[1]
        return indent, cur
    if indent > src_indent and (kv := _parse_yaml_kv(stripped)) is not None:
        cur[kv[0]] = kv[1]
    return src_indent, cur


def _parse_wiki_frontmatter_sources(lines: Sequence[str]) -> tuple[tuple[str, int, int, str], ...]:
    fm_end = leading_frontmatter_end(lines)
    if fm_end <= 2:
        return ()
    first_idx = next((i for i in range(fm_end) if lines[i].strip() == "---"), -1)
    if first_idx < 0 or first_idx + 1 >= fm_end - 1:
        return ()
    in_sources = False
    src_indent = -1
    cur: dict[str, str] = {}
    out: list[tuple[str, int, int, str]] = []
    for raw_ln in lines[first_idx + 1 : fm_end - 1]:
        stripped = raw_ln.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw_ln) - len(raw_ln.lstrip(" "))
        if indent == 0 and not stripped.startswith("-"):
            cur = _flush_source_item(cur, out)
            kv = _parse_yaml_kv(stripped)
            if kv is None:
                in_sources = False
                continue
            if kv[0] == "stale" and kv[1].lower() in ("true", "yes"):
                return ()
            in_sources = kv[0] in ("sources", "relations") and kv[1] != "[]"
            src_indent = -1
        elif in_sources:
            src_indent, cur = _consume_source_line(stripped, indent, src_indent, cur, out)
    _flush_source_item(cur, out)
    return tuple(out)


def verified_wiki_source_docs(
    lines: Sequence[str],
    doc_pos: int,
    path_to_doc: Mapping[str, int],
    wiki_doc_indices: Collection[int],
    c_root: Path,
    w_root: Path | None,
    r_root: Path | None,
    verify_file_cache: FileCache,
    verify_path_cache: dict[tuple[Path, str], Path],
) -> set[int]:
    """Return disk-verified primary document indices cited by a wiki card's frontmatter."""
    targets: set[int] = set()
    for src_rel, sl, el, sh in _parse_wiki_frontmatter_sources(lines):
        if is_wiki_rel_path(src_rel):
            continue
        if (di := path_to_doc.get(src_rel)) is None or di == doc_pos or di in wiki_doc_indices:
            continue
        ok, _ = verify_source_fingerprint(
            c_root,
            src_rel,
            sl,
            el,
            sh,
            wiki_root=w_root,
            raw_root=r_root,
            file_cache=verify_file_cache,
            path_cache=verify_path_cache,
        )
        if ok:
            targets.add(di)
    return targets


def collect_wiki_only_edges(
    cols: ChunkColumns,
    dc_indptr: NDArray[np.int32],
    dc_indices: NDArray[np.int32],
    wiki_doc_indices: Collection[int],
    path_to_doc: Mapping[str, int],
    c_root: Path,
    w_root: Path | None,
    r_root: Path | None,
    verify_file_cache: FileCache,
    verify_path_cache: dict[tuple[Path, str], Path],
    fwd_u: list[int],
    fwd_d: list[int],
) -> None:
    """Emit verified wiki-to-primary citation edges when no primary title matches exist."""
    for doc_pos in sorted(wiki_doc_indices):
        rel = cols.distinct_paths[doc_pos]
        s, e = int(dc_indptr[doc_pos]), int(dc_indptr[doc_pos + 1])
        if s >= e:
            continue
        lines = read_corpus_file_lines(rel, c_root, wiki_root=w_root, raw_root=r_root, path_cache=verify_path_cache)
        if lines is None:
            raise YawRuntimeError("CONSISTENCY_ERROR", f"Missing corpus source file: {rel}")
        wiki_srcs = verified_wiki_source_docs(
            lines,
            doc_pos,
            path_to_doc,
            wiki_doc_indices,
            c_root,
            w_root,
            r_root,
            verify_file_cache,
            verify_path_cache,
        )
        for u in dc_indices[s:e].tolist():
            for di in wiki_srcs:
                fwd_u.append(u)
                fwd_d.append(di)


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
        local_cache: FileCache = {}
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
