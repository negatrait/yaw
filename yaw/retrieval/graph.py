"""Citation graph construction and 64-way radix PMI aggregation."""

from __future__ import annotations

import contextlib
import math
import re
import sqlite3
import struct
import tempfile
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import BinaryIO

import numpy as np
from numpy.typing import NDArray

from yaw.core import DASH_RE, is_wiki_rel_path, leading_frontmatter_end, require_corpus_dir
from yaw.retrieval.db import norm_entity_text, snapshot_tx
from yaw.retrieval.hydration import FileCache, is_markdown_path
from yaw.retrieval.operators import build_dc_csr, csr_indptr
from yaw.retrieval.titles import (
    build_title_index,
    collect_chunk_targets,
    collect_wiki_only_edges,
    hydrate_doc_chunks_iter,
    verified_wiki_source_docs,
)
from yaw.retrieval.types import CJK_RUN_RE, SENT_SPLIT_RE, WORD_TOK_RE, ChunkColumns, CitationGraph, CodeEdgeFn

_RADIX_BUCKETS = 64
_RADIX_BUF_BYTES = 262_144
_SPILL_MEM_LIMIT = 8 * 1024 * 1024
_REC_STRUCT = struct.Struct("<III")
_REC_DTYPE = np.dtype([("a", "<u4"), ("b", "<u4"), ("u", "<u4")])
_WIKI_SKOS_LINE_RE = re.compile(r"(?im)^\*\*(?:Aliases|Related)\s*\(`?skos:(?:altLabel|related)`?\):\*\*.*$")
_WIKI_SOURCE_DEF_RE = re.compile(r"(?m)^\[\d+\]:\s+\S+.*$")
_WIKI_SECTION_HDR_RE = re.compile(r"(?im)^##\s+(?:Facts|Aliases|Sources)\s*$")
_WIKI_CHUNK_CITE_RE = re.compile(r"\[chunk_id=\d+\]")
_WIKI_REF_CITE_RE = re.compile(r"\[\d+\]")


def _clean_wiki_pmi_chunk(raw_chunk: str, start_line: int, end_line: int, fm_end: int) -> str:
    body = raw_chunk
    if fm_end > 0 and start_line <= fm_end:
        if end_line <= fm_end:
            return ""
        body = "\n".join(raw_chunk.splitlines()[fm_end - start_line + 1 :])
    body = _WIKI_SKOS_LINE_RE.sub("", body)
    body = _WIKI_SOURCE_DEF_RE.sub("", body)
    body = _WIKI_SECTION_HDR_RE.sub("", body)
    body = _WIKI_CHUNK_CITE_RE.sub("", body)
    return _WIKI_REF_CITE_RE.sub("", body)


def _intern_token(
    tok: str,
    token_to_id: dict[str, int],
    id_to_token: list[str],
    tot_cnt: list[int],
    cap_cnt: list[int],
    w_df: list[int],
) -> int:
    wid = len(id_to_token)
    token_to_id[tok] = wid
    id_to_token.append(tok)
    tot_cnt.append(0)
    cap_cnt.append(0)
    w_df.append(0)
    return wid


def _accum_sentence_cap_stats(
    raw_t: str,
    token_to_id: dict[str, int],
    id_to_token: list[str],
    tot_cnt: list[int],
    cap_cnt: list[int],
    w_df: list[int],
) -> None:
    t2i_get = token_to_id.get
    tok_findall = WORD_TOK_RE.findall
    for sent in SENT_SPLIT_RE.split(raw_t):
        for ti, tok in enumerate(tok_findall(sent)):
            is_acronym = len(tok) >= 2 and tok.isupper()
            if ti == 0 and not is_acronym:
                continue
            w = tok.casefold()
            if len(w) < 3:
                continue
            if (wid := t2i_get(w)) is None:
                wid = _intern_token(w, token_to_id, id_to_token, tot_cnt, cap_cnt, w_df)
            tot_cnt[wid] += 1
            if tok[0].isupper() or is_acronym:
                cap_cnt[wid] += 1


def _emit_pair(
    wa: int,
    wb: int,
    u: int,
    seen_bg: set[int],
    buckets: list[bytearray],
    spill_fn: Callable[[int], None],
) -> int:
    key = (wa << 32) | wb
    if key in seen_bg:
        return 0
    seen_bg.add(key)
    b_idx = ((wa * 0x9E3779B1) ^ wb) & (_RADIX_BUCKETS - 1)
    buf = buckets[b_idx]
    buf.extend(_REC_STRUCT.pack(wa, wb, u))
    if len(buf) >= _RADIX_BUF_BYTES:
        spill_fn(b_idx)
    return 12


def _process_pass1_chunk(
    u: int,
    raw_chunk: str,
    token_to_id: dict[str, int],
    id_to_token: list[str],
    tot_cnt: list[int],
    cap_cnt: list[int],
    w_df: list[int],
    buckets: list[bytearray],
    spill_fn: Callable[[int], None],
) -> int:
    raw_t = norm_entity_text(raw_chunk)
    _accum_sentence_cap_stats(raw_t, token_to_id, id_to_token, tot_cnt, cap_cnt, w_df)
    raw_cf = raw_t.casefold()
    cf_toks = WORD_TOK_RE.findall(raw_cf)
    t2i_get = token_to_id.get
    for w in set(cf_toks):
        if (wid := t2i_get(w)) is None:
            wid = _intern_token(w, token_to_id, id_to_token, tot_cnt, cap_cnt, w_df)
        w_df[wid] += 1
    seen_bg: set[int] = set()
    added = 0
    if len(cf_toks) >= 2:
        prev = token_to_id[cf_toks[0]]
        for tok in cf_toks[1:]:
            cur = token_to_id[tok]
            added += _emit_pair(prev, cur, u, seen_bg, buckets, spill_fn)
            prev = cur
    if not raw_cf.isascii():
        for run in CJK_RUN_RE.findall(raw_cf):
            if len(run) < 2:
                continue
            for bg in {run[k : k + 2] for k in range(len(run) - 1)}:
                if (wid := t2i_get(bg)) is None:
                    wid = _intern_token(bg, token_to_id, id_to_token, tot_cnt, cap_cnt, w_df)
                w_df[wid] += 1
            for k in range(len(run) - 3):
                added += _emit_pair(
                    token_to_id[run[k : k + 2]], token_to_id[run[k + 2 : k + 4]], u, seen_bg, buckets, spill_fn
                )
    return added


def _aggregate_pmi_recs(
    recs: NDArray[np.void],
    id_to_token: Sequence[str],
    w_df_arr: NDArray[np.int64],
    path_idx_arr: NDArray[np.uint32],
    n64: np.int64,
    db: int,
    surviving: list[tuple[int, str, NDArray[np.int32]]],
    *,
    wiki_doc_mask: NDArray[np.bool_] | None = None,
) -> None:
    if recs.size < 2:
        return
    recs.sort(order=("a", "b", "u"))
    a_col = recs["a"]
    b_col = recs["b"]
    u_col = recs["u"]
    diff_ab = np.empty(recs.size, dtype=bool)
    diff_ab[0] = True
    diff_ab[1:] = (a_col[1:] != a_col[:-1]) | (b_col[1:] != b_col[:-1])
    starts = np.flatnonzero(diff_ab)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = recs.size
    counts = (ends - starts).astype(np.int64)
    run_a = a_col[starts].astype(np.intp)
    run_b = b_col[starts].astype(np.intp)
    keep = (counts >= 2) & (counts <= db) & (counts * n64 >= np.int64(2) * w_df_arr[run_a] * w_df_arr[run_b])
    for r_idx in np.flatnonzero(keep).tolist():
        s_i, e_i = int(starts[r_idx]), int(ends[r_idx])
        u_slice = u_col[s_i:e_i].astype(np.int32, copy=False)
        d_slice = path_idx_arr[u_slice]
        has_primary = wiki_doc_mask is None or bool(np.any(~wiki_doc_mask[d_slice]))
        if bool(np.any(d_slice[1:] != d_slice[0])) and has_primary:
            term = f"{id_to_token[int(run_a[r_idx])]} {id_to_token[int(run_b[r_idx])]}"
            surviving.append((int(u_slice.size), term, u_slice.copy()))


def _aggregate_pmi_bucket(
    bpath: Path,
    id_to_token: Sequence[str],
    w_df_arr: NDArray[np.int64],
    path_idx_arr: NDArray[np.uint32],
    n64: np.int64,
    db: int,
    surviving: list[tuple[int, str, NDArray[np.int32]]],
    *,
    wiki_doc_mask: NDArray[np.bool_] | None = None,
) -> None:
    try:
        if bpath.stat().st_size == 0:
            bpath.unlink()
            return
    except FileNotFoundError:
        return
    recs = np.fromfile(bpath, dtype=_REC_DTYPE)
    bpath.unlink()
    _aggregate_pmi_recs(recs, id_to_token, w_df_arr, path_idx_arr, n64, db, surviving, wiki_doc_mask=wiki_doc_mask)


def _finalize_pmi_csr(
    surviving: list[tuple[int, str, NDArray[np.int32]]],
    n: int,
) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int32], NDArray[np.int32], tuple[str, ...]]:
    if not surviving:
        empty = np.zeros(0, dtype=np.int32)
        return np.zeros(1, dtype=np.int32), empty, np.zeros(n + 1, dtype=np.int32), empty, ()
    surviving.sort(key=lambda item: (item[0], item[1]))
    n_terms = len(surviving)
    pmi_terms = tuple(item[1] for item in surviving)
    counts = np.fromiter((item[0] for item in surviving), dtype=np.int32, count=n_terms)
    pmi_indptr = csr_indptr(counts, n_terms)
    pmi_indices = np.concatenate([item[2] for item in surviving]).astype(np.int32, copy=False)
    surviving.clear()

    eid_per_edge = np.repeat(np.arange(n_terms, dtype=np.int32), counts)
    order = np.argsort(pmi_indices, kind="stable")
    cpmi_indices = eid_per_edge[order].astype(np.int32, copy=False)
    cpmi_indptr = csr_indptr(np.bincount(pmi_indices, minlength=n), n)
    return pmi_indptr, pmi_indices, cpmi_indptr, cpmi_indices, pmi_terms


def _merge_capped_code_edges(
    targets_by_chunk: dict[int, set[int]],
    code_targets_by_doc: Mapping[int, Mapping[int, set[int]]],
    path_idx: NDArray[np.uint32],
    wiki_doc_indices: Collection[int],
    nd: int,
    n: int,
) -> None:
    citing_docs: dict[int, set[int]] = {}
    clean_edges: list[tuple[int, int]] = []
    for src_doc, chunk_map in code_targets_by_doc.items():
        for u, dst_set in chunk_map.items():
            if not (0 <= u < n) or int(path_idx[u]) != src_doc:
                continue
            for dst in dst_set:
                if 0 <= dst < nd and dst != src_doc and dst not in wiki_doc_indices:
                    citing_docs.setdefault(dst, set()).add(src_doc)
                    clean_edges.append((u, dst))
    db_code = max(4, math.ceil(math.sqrt(max(1, nd))))
    allowed_dsts = {dst for dst, srcs in citing_docs.items() if len(srcs) <= db_code}
    for u, dst in clean_edges:
        if dst in allowed_dsts:
            targets_by_chunk.setdefault(u, set()).add(dst)


def _stream_doc_citation_targets(
    conn: sqlite3.Connection,
    cols: ChunkColumns,
    dc_indptr: NDArray[np.int32],
    dc_indices: NDArray[np.int32],
    c_root: Path,
    w_root: Path | None,
    r_root: Path | None,
    tbfw_clean: dict[str, tuple[int, dict[tuple[str, ...], tuple[int, ...]]]],
    tk_to_docs: Mapping[tuple[str, ...], tuple[int, ...]],
    wiki_doc_indices: set[int],
    path_to_doc: Mapping[str, int],
    verify_file_cache: FileCache,
    verify_path_cache: dict[tuple[Path, str], Path],
    code_edge_fn: CodeEdgeFn | None,
) -> dict[int, set[int]]:
    wiki_targets_by_doc: dict[int, set[int]] = {}
    code_targets_by_doc: dict[int, Mapping[int, set[int]]] = {}

    def _on_doc_lines(doc_pos: int, rel: str, lines: Sequence[str]) -> None:
        if doc_pos in wiki_doc_indices:
            wiki_targets_by_doc[doc_pos] = verified_wiki_source_docs(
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
        elif code_edge_fn is not None:
            s_d, e_d = int(dc_indptr[doc_pos]), int(dc_indptr[doc_pos + 1])
            chunk_spans = [
                (int(u), int(cols.start_line[u]), int(cols.end_line[u])) for u in dc_indices[s_d:e_d].tolist()
            ]
            if edges := code_edge_fn(doc_pos, rel, lines, chunk_spans, path_to_doc):
                code_targets_by_doc[doc_pos] = edges

    targets_by_chunk: dict[int, set[int]] = {}
    for doc_pos, _rel, _title, chunk_texts in hydrate_doc_chunks_iter(
        conn,
        cols,
        dc_indptr,
        dc_indices,
        c_root,
        wiki_root=w_root,
        raw_root=r_root,
        on_doc_lines=_on_doc_lines if (wiki_doc_indices or code_edge_fn is not None) else None,
    ):
        wiki_srcs = wiki_targets_by_doc.get(doc_pos)
        is_wiki_doc = doc_pos in wiki_doc_indices
        for u, raw_chunk in chunk_texts:
            targets = collect_chunk_targets(raw_chunk, doc_pos, tbfw_clean, tk_to_docs) if tk_to_docs else set()
            if is_wiki_doc:
                if wiki_srcs is not None:
                    targets.update(wiki_srcs)
                targets.difference_update(wiki_doc_indices)
            if targets:
                targets_by_chunk[u] = targets
    if code_targets_by_doc:
        _merge_capped_code_edges(
            targets_by_chunk,
            code_targets_by_doc,
            cols.path_idx,
            wiki_doc_indices,
            len(cols.distinct_paths),
            int(cols.chunk_ids.size),
        )
    return targets_by_chunk


def _build_citation_csr_streaming(
    conn: sqlite3.Connection,
    cols: ChunkColumns,
    dc_indptr: NDArray[np.int32],
    dc_indices: NDArray[np.int32],
    c_root: Path,
    w_root: Path | None,
    doc_titles_norm: Mapping[str, str],
    prop_nouns: frozenset[str],
    db: int,
    r_root: Path | None = None,
    code_edge_fn: CodeEdgeFn | None = None,
) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int32], NDArray[np.int32]]:
    n = int(cols.chunk_ids.size)
    nd = len(cols.distinct_paths)
    tbfw_clean = build_title_index(
        cols.path_idx,
        cols.distinct_paths,
        doc_titles_norm,
        prop_nouns=prop_nouns,
        dc_csr=(dc_indptr, dc_indices),
    )
    tk_to_docs = {
        tk: tuple(sorted({int(cols.path_idx[p]) for p in pos_tup}))
        for _, sub_tbl in tbfw_clean.values()
        for tk, pos_tup in sub_tbl.items()
        if len(pos_tup) <= db
    }
    wiki_doc_indices = {i for i, dp in enumerate(cols.distinct_paths) if is_wiki_rel_path(dp)}
    path_to_doc = {dp: i for i, dp in enumerate(cols.distinct_paths)}
    verify_file_cache: FileCache = {}
    verify_path_cache: dict[tuple[Path, str], Path] = {}

    fwd_u: list[int] = []
    fwd_d: list[int] = []
    if tk_to_docs or code_edge_fn is not None:
        targets_by_chunk = _stream_doc_citation_targets(
            conn,
            cols,
            dc_indptr,
            dc_indices,
            c_root,
            w_root,
            r_root,
            tbfw_clean,
            tk_to_docs,
            wiki_doc_indices,
            path_to_doc,
            verify_file_cache,
            verify_path_cache,
            code_edge_fn,
        )
        for u, targets in targets_by_chunk.items():
            for di in targets:
                fwd_u.append(u)
                fwd_d.append(di)
    elif wiki_doc_indices:
        collect_wiki_only_edges(
            cols,
            dc_indptr,
            dc_indices,
            wiki_doc_indices,
            path_to_doc,
            c_root,
            w_root,
            r_root,
            verify_file_cache,
            verify_path_cache,
            fwd_u,
            fwd_d,
        )

    if not fwd_u:
        empty = np.zeros(0, dtype=np.int32)
        return np.zeros(n + 1, dtype=np.int32), empty, np.zeros(nd + 1, dtype=np.int32), empty

    u_arr = np.asarray(fwd_u, dtype=np.int32)
    d_arr = np.asarray(fwd_d, dtype=np.int32)
    fx = d_arr[np.lexsort((d_arr, u_arr))].astype(np.int32, copy=False)
    fi = csr_indptr(np.bincount(u_arr, minlength=n), n)
    rx = u_arr[np.lexsort((u_arr, d_arr))].astype(np.int32, copy=False)
    ri = csr_indptr(np.bincount(d_arr, minlength=nd), nd)
    return fi, fx, ri, rx


def _spill_radix_bucket(
    k: int,
    buckets: list[bytearray],
    writers: list[BinaryIO | None],
    bucket_paths: Sequence[Path],
    stack: contextlib.ExitStack,
) -> int:
    buf = buckets[k]
    if not buf:
        return 0
    if (w := writers[k]) is None:
        w = stack.enter_context(bucket_paths[k].open("wb", buffering=_RADIX_BUF_BYTES))
        writers[k] = w
    w.write(buf)
    spilled = len(buf)
    buf.clear()
    return spilled


def _flush_radix_buckets(
    spill_fn: Callable[[int], None],
    *,
    writers: Sequence[BinaryIO | None] | None = None,
    buckets: Sequence[bytearray] | None = None,
) -> None:
    for k in range(_RADIX_BUCKETS):
        if writers is None or (writers[k] is not None and buckets is not None and buckets[k]):
            spill_fn(k)


def _stream_pass1_chunks(
    conn: sqlite3.Connection,
    cols: ChunkColumns,
    dc_indptr: NDArray[np.int32],
    dc_indices: NDArray[np.int32],
    c_root: Path,
    w_root: Path | None,
    md_targets: Collection[int],
    bucket_paths: Sequence[Path],
    buckets: list[bytearray],
    writers: list[BinaryIO | None],
    doc_titles_list: list[str],
    r_root: Path | None = None,
) -> tuple[list[str], list[int], list[int], list[int]]:
    token_to_id: dict[str, int] = {}
    id_to_token: list[str] = []
    tot_cnt: list[int] = []
    cap_cnt: list[int] = []
    w_df: list[int] = []
    buf_bytes = 0
    wiki_fm_end: dict[int, int] = {}
    has_wiki = any(is_wiki_rel_path(dp) for dp in cols.distinct_paths)

    def _on_wiki_lines(dp: int, rel: str, lines: Sequence[str]) -> None:
        if is_wiki_rel_path(rel):
            wiki_fm_end[dp] = leading_frontmatter_end(lines)

    with contextlib.ExitStack() as stack:

        def _spill_bucket(k: int) -> None:
            nonlocal buf_bytes
            buf_bytes -= _spill_radix_bucket(k, buckets, writers, bucket_paths, stack)

        for doc_pos, rel, doc_title, chunk_texts in hydrate_doc_chunks_iter(
            conn,
            cols,
            dc_indptr,
            dc_indices,
            c_root,
            extract_titles_for=md_targets,
            wiki_root=w_root,
            raw_root=r_root,
            on_doc_lines=_on_wiki_lines if has_wiki else None,
        ):
            if doc_title:
                doc_titles_list[doc_pos] = DASH_RE.sub("-", doc_title)
            is_wiki = is_wiki_rel_path(rel)
            fm_end = wiki_fm_end.get(doc_pos, 0)
            for u, raw_chunk in chunk_texts:
                chunk_for_pmi = (
                    _clean_wiki_pmi_chunk(raw_chunk, int(cols.start_line[u]), int(cols.end_line[u]), fm_end)
                    if is_wiki
                    else raw_chunk
                )
                if is_wiki and not chunk_for_pmi.strip():
                    continue
                buf_bytes += _process_pass1_chunk(
                    u, chunk_for_pmi, token_to_id, id_to_token, tot_cnt, cap_cnt, w_df, buckets, _spill_bucket
                )
                if buf_bytes >= _SPILL_MEM_LIMIT:
                    _flush_radix_buckets(_spill_bucket)
        _flush_radix_buckets(_spill_bucket, writers=writers, buckets=buckets)
    token_to_id.clear()
    return id_to_token, tot_cnt, cap_cnt, w_df


def _run_pmi_pass1(
    conn: sqlite3.Connection,
    cols: ChunkColumns,
    dc_indptr: NDArray[np.int32],
    dc_indices: NDArray[np.int32],
    c_root: Path,
    w_root: Path | None,
    md_targets: Collection[int],
    n: int,
    db: int,
    r_root: Path | None = None,
) -> tuple[frozenset[str], tuple[str, ...], list[tuple[int, str, NDArray[np.int32]]]]:
    nd = len(cols.distinct_paths)
    doc_titles_list = [""] * nd
    wiki_doc_mask = np.fromiter((is_wiki_rel_path(dp) for dp in cols.distinct_paths), dtype=bool, count=nd)
    surviving: list[tuple[int, str, NDArray[np.int32]]] = []
    with tempfile.TemporaryDirectory(prefix="yaw_pmi_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        buckets = [bytearray() for _ in range(_RADIX_BUCKETS)]
        writers: list[BinaryIO | None] = [None] * _RADIX_BUCKETS
        bucket_paths = [tmp_path / f"b_{k:02d}.bin" for k in range(_RADIX_BUCKETS)]
        id_to_token, tot_cnt, cap_cnt, w_df = _stream_pass1_chunks(
            conn,
            cols,
            dc_indptr,
            dc_indices,
            c_root,
            w_root,
            md_targets,
            bucket_paths,
            buckets,
            writers,
            doc_titles_list,
            r_root,
        )
        prop_nouns = frozenset(id_to_token[wid] for wid in range(len(id_to_token)) if 2 * cap_cnt[wid] > tot_cnt[wid])
        del tot_cnt, cap_cnt
        w_df_arr = np.asarray(w_df, dtype=np.int64)
        n64 = np.int64(n)
        for k in range(_RADIX_BUCKETS):
            if writers[k] is not None:
                _aggregate_pmi_bucket(
                    bucket_paths[k],
                    id_to_token,
                    w_df_arr,
                    cols.path_idx,
                    n64,
                    db,
                    surviving,
                    wiki_doc_mask=wiki_doc_mask,
                )
            elif buckets[k]:
                recs = np.frombuffer(buckets[k], dtype=_REC_DTYPE).copy()
                buckets[k].clear()
                _aggregate_pmi_recs(
                    recs,
                    id_to_token,
                    w_df_arr,
                    cols.path_idx,
                    n64,
                    db,
                    surviving,
                    wiki_doc_mask=wiki_doc_mask,
                )
        buckets.clear()
        del id_to_token, w_df, w_df_arr
    return prop_nouns, tuple(doc_titles_list), surviving


def build_citation_graph(
    conn: sqlite3.Connection,
    cols: ChunkColumns,
    corpus_root: Path | str,
    *,
    wiki_root: Path | str | None = None,
    raw_root: Path | str | None = None,
    code_edge_fn: CodeEdgeFn | None = None,
) -> CitationGraph:
    """Stream chunks one file at a time and build CSR title-reference and 64-way radix PMI graphs."""
    c_root = require_corpus_dir(corpus_root)
    w_root = require_corpus_dir(wiki_root) if wiki_root is not None else None
    r_root = require_corpus_dir(raw_root) if raw_root is not None else None
    n = int(cols.chunk_ids.size)
    nd = len(cols.distinct_paths)
    dc_indptr, dc_indices = build_dc_csr(cols.path_idx, nd)
    db = max(4, math.ceil(math.sqrt(max(1, n))))
    md_targets = {i for i, dp in enumerate(cols.distinct_paths) if is_markdown_path(dp)}

    with snapshot_tx(conn, require_fts=False):
        prop_nouns, doc_titles_tup, surviving = _run_pmi_pass1(
            conn, cols, dc_indptr, dc_indices, c_root, w_root, md_targets, n, db, r_root
        )
        pmi_indptr, pmi_indices, cpmi_indptr, cpmi_indices, pmi_terms = _finalize_pmi_csr(surviving, n)
        del surviving
        doc_titles_norm = {dp: dt for dp, dt in zip(cols.distinct_paths, doc_titles_tup, strict=True) if dt}
        fi, fx, ri, rx = _build_citation_csr_streaming(
            conn,
            cols,
            dc_indptr,
            dc_indices,
            c_root,
            w_root,
            doc_titles_norm,
            prop_nouns,
            db,
            r_root,
            code_edge_fn=code_edge_fn,
        )
    return CitationGraph(
        fi=fi,
        fx=fx,
        ri=ri,
        rx=rx,
        dc_indptr=dc_indptr,
        dc_indices=dc_indices,
        pmi_indptr=pmi_indptr,
        pmi_indices=pmi_indices,
        cpmi_indptr=cpmi_indptr,
        cpmi_indices=cpmi_indices,
        pmi_terms=pmi_terms,
        prop_nouns=prop_nouns,
        doc_titles=doc_titles_tup,
    )
