"""Citation graph construction, YCG1 binary serialization, and diffusion operator builders."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import sqlite3
import struct
import tempfile
import zlib
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import BinaryIO

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from yaw.core import DASH_RE, YawRuntimeError, require_corpus_dir

from .db import norm_entity_text, snapshot_tx
from .hydration import hydrate_doc_chunks_iter, is_markdown_path, pack_doc_titles_blob
from .rabitq import (
    build_beta_nats_lut,
    compute_edge_ham_cos,
    compute_rabitq_streaming,
    pack_doc_1bit_codes,
)
from .types import (
    CJK_RUN_RE,
    SENT_SPLIT_RE,
    TANGENT_RHO_CLIP,
    WORD_TOK_RE,
    ChunkColumns,
    CitationGraph,
    DiffusionOperators,
    IndexArtifacts,
)

_CITATION_GRAPH_MAGIC = b"YCG1"
_CITATION_GRAPH_HDR_FMT = "<4s11I"
_RADIX_BUCKETS = 64
_RADIX_BUF_BYTES = 262_144
_SPILL_MEM_LIMIT = 8 * 1024 * 1024
_REC_STRUCT = struct.Struct("<III")
_REC_DTYPE = np.dtype([("a", "<u4"), ("b", "<u4"), ("u", "<u4")])
_MAX_SQLITE_BLOB_BYTES = 512 * 1024 * 1024


def _csr_indptr(counts: NDArray[np.intp] | NDArray[np.int32], size: int) -> NDArray[np.int32]:
    indptr = np.empty(size + 1, dtype=np.int32)
    indptr[0] = 0
    np.cumsum(counts, dtype=np.int32, out=indptr[1:])
    return indptr


def build_dc_csr(path_idx: NDArray[np.uint32], nd: int) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """Build document-to-chunk CSR arrays from chunk path indices."""
    if nd == 0 or path_idx.size == 0:
        return np.zeros(nd + 1, dtype=np.int32), np.zeros(0, dtype=np.int32)
    indptr = _csr_indptr(np.bincount(path_idx, minlength=nd), nd)
    indices = np.argsort(path_idx, kind="stable").astype(np.int32, copy=False)
    return indptr, indices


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


def validate_sqlite_blob_size(name: str, blob: bytes) -> bytes:
    """Reject serialized artifacts exceeding the 512 MiB SQLITE_MAX_LENGTH safety ceiling."""
    if len(blob) > _MAX_SQLITE_BLOB_BYTES:
        raise YawRuntimeError(
            "CONSISTENCY_ERROR",
            f"{name} exceeds 512 MiB SQLite BLOB safety limit ({len(blob)} bytes > {_MAX_SQLITE_BLOB_BYTES}).",
        )
    return blob


def build_title_index(
    path_idx_arr: NDArray[np.uint32],
    distinct_paths: Sequence[str],
    doc_titles: Mapping[str, str],
    *,
    prop_nouns: Collection[str] | None = None,
) -> dict[str, tuple[int, dict[tuple[str, ...], tuple[int, ...]]]]:
    """Index title key sequences by leading token for longest-span title matching."""
    keys_by_doc = [extract_title_keys(doc_titles.get(dp, ""), prop_nouns=prop_nouns) for dp in distinct_paths]
    raw_by_first: dict[str, dict[tuple[str, ...], list[int]]] = {}
    max_len_by_first: dict[str, int] = {}
    for pos, doc_i in enumerate(path_idx_arr.tolist()):
        for tk in keys_by_doc[doc_i]:
            first = tk[0]
            tbl = raw_by_first.setdefault(first, {})
            lst = tbl.get(tk)
            if lst is None:
                tbl[tk] = [pos]
            elif lst[-1] != pos:
                lst.append(pos)
            if len(tk) > max_len_by_first.get(first, 0):
                max_len_by_first[first] = len(tk)
    return {
        first: (max_len_by_first[first], {tk: tuple(lst) for tk, lst in tbl.items()})
        for first, tbl in raw_by_first.items()
    }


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
        if bool(np.any(d_slice[1:] != d_slice[0])):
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
) -> None:
    try:
        if bpath.stat().st_size == 0:
            bpath.unlink()
            return
    except FileNotFoundError:
        return
    recs = np.fromfile(bpath, dtype=_REC_DTYPE)
    bpath.unlink()
    _aggregate_pmi_recs(recs, id_to_token, w_df_arr, path_idx_arr, n64, db, surviving)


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
    pmi_indptr = _csr_indptr(counts, n_terms)
    pmi_indices = np.concatenate([item[2] for item in surviving]).astype(np.int32, copy=False)
    surviving.clear()

    eid_per_edge = np.repeat(np.arange(n_terms, dtype=np.int32), counts)
    order = np.argsort(pmi_indices, kind="stable")
    cpmi_indices = eid_per_edge[order].astype(np.int32, copy=False)
    cpmi_indptr = _csr_indptr(np.bincount(pmi_indices, minlength=n), n)
    return pmi_indptr, pmi_indices, cpmi_indptr, cpmi_indices, pmi_terms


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


def _collect_chunk_targets(
    raw_chunk: str,
    doc_pos: int,
    tbfw_clean: dict[str, tuple[int, dict[tuple[str, ...], tuple[int, ...]]]],
    tk_to_docs: Mapping[tuple[str, ...], tuple[int, ...]],
) -> set[int]:
    targets: set[int] = set()
    for sent_cf in SENT_SPLIT_RE.split(norm_entity_text(raw_chunk).casefold()):
        for cand in match_title_keys(sent_cf, tbfw_clean):
            if (docs := tk_to_docs.get(cand)) is not None:
                targets.update(docs)
    targets.discard(doc_pos)
    return targets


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
) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int32], NDArray[np.int32]]:
    n = int(cols.chunk_ids.size)
    nd = len(cols.distinct_paths)
    tbfw_clean = build_title_index(cols.path_idx, cols.distinct_paths, doc_titles_norm, prop_nouns=prop_nouns)
    tk_to_docs = {
        tk: tuple(sorted({int(cols.path_idx[p]) for p in pos_tup}))
        for _, sub_tbl in tbfw_clean.values()
        for tk, pos_tup in sub_tbl.items()
        if len(pos_tup) <= db
    }

    fwd_u: list[int] = []
    fwd_d: list[int] = []
    if tk_to_docs:
        for doc_pos, _rel, _title, chunk_texts in hydrate_doc_chunks_iter(
            conn, cols, dc_indptr, dc_indices, c_root, wiki_root=w_root, raw_root=r_root
        ):
            for u, raw_chunk in chunk_texts:
                for di in _collect_chunk_targets(raw_chunk, doc_pos, tbfw_clean, tk_to_docs):
                    fwd_u.append(u)
                    fwd_d.append(di)

    if not fwd_u:
        empty = np.zeros(0, dtype=np.int32)
        return np.zeros(n + 1, dtype=np.int32), empty, np.zeros(nd + 1, dtype=np.int32), empty

    u_arr = np.asarray(fwd_u, dtype=np.int32)
    d_arr = np.asarray(fwd_d, dtype=np.int32)
    fx = d_arr[np.lexsort((d_arr, u_arr))].astype(np.int32, copy=False)
    fi = _csr_indptr(np.bincount(u_arr, minlength=n), n)
    rx = u_arr[np.lexsort((u_arr, d_arr))].astype(np.int32, copy=False)
    ri = _csr_indptr(np.bincount(d_arr, minlength=nd), nd)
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
    with contextlib.ExitStack() as stack:

        def _spill_bucket(k: int) -> None:
            nonlocal buf_bytes
            buf_bytes -= _spill_radix_bucket(k, buckets, writers, bucket_paths, stack)

        for doc_pos, _rel, doc_title, chunk_texts in hydrate_doc_chunks_iter(
            conn, cols, dc_indptr, dc_indices, c_root, extract_titles_for=md_targets, wiki_root=w_root, raw_root=r_root
        ):
            if doc_title:
                doc_titles_list[doc_pos] = DASH_RE.sub("-", doc_title)
            for u, raw_chunk in chunk_texts:
                buf_bytes += _process_pass1_chunk(
                    u, raw_chunk, token_to_id, id_to_token, tot_cnt, cap_cnt, w_df, buckets, _spill_bucket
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
                _aggregate_pmi_bucket(bucket_paths[k], id_to_token, w_df_arr, cols.path_idx, n64, db, surviving)
            elif buckets[k]:
                recs = np.frombuffer(buckets[k], dtype=_REC_DTYPE).copy()
                buckets[k].clear()
                _aggregate_pmi_recs(recs, id_to_token, w_df_arr, cols.path_idx, n64, db, surviving)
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
            conn, cols, dc_indptr, dc_indices, c_root, w_root, doc_titles_norm, prop_nouns, db, r_root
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


def pack_citation_graph_blob(cg: CitationGraph) -> bytes:
    """Serialize a CitationGraph into a zlib-compressed YCG1 binary payload."""
    n = int(cg.fi.size) - 1
    nd = int(cg.ri.size) - 1
    meta_bytes = json.dumps(
        [list(cg.pmi_terms), sorted(cg.prop_nouns), list(cg.doc_titles)],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    hdr = struct.pack(
        _CITATION_GRAPH_HDR_FMT,
        _CITATION_GRAPH_MAGIC,
        n,
        nd,
        int(cg.fx.size),
        int(cg.rx.size),
        len(cg.pmi_terms),
        int(cg.pmi_indices.size),
        len(meta_bytes),
        0,
        0,
        0,
        0,
    )
    arrays = (
        cg.fi,
        cg.fx,
        cg.ri,
        cg.rx,
        cg.pmi_indptr,
        cg.pmi_indices,
        cg.cpmi_indptr,
        cg.cpmi_indices,
    )
    payload = b"".join([hdr, *(np.ascontiguousarray(a, dtype="<i4").tobytes() for a in arrays), meta_bytes])
    return validate_sqlite_blob_size("citation_graph.graph_blob", zlib.compress(payload, level=6))


def _decompress_and_parse_cg_header(
    blob: bytes, n_expected: int, nd_expected: int
) -> tuple[bytes, int, int, int, int, int, int, int]:
    if not blob:
        raise YawRuntimeError("CONSISTENCY_ERROR", "Empty graph_blob in citation_graph.")
    try:
        raw = zlib.decompress(blob)
    except zlib.error as exc:
        raise YawRuntimeError("CONSISTENCY_ERROR", f"Corrupt zlib stream in citation_graph.graph_blob: {exc}") from exc
    hdr_sz = struct.calcsize(_CITATION_GRAPH_HDR_FMT)
    if len(raw) < hdr_sz:
        raise YawRuntimeError("CONSISTENCY_ERROR", "Truncated citation_graph.graph_blob header.")
    magic, n, nd, n_fx, n_rx, n_pmi, n_pmi_idx, meta_len, *_ = struct.unpack(_CITATION_GRAPH_HDR_FMT, raw[:hdr_sz])
    if magic != _CITATION_GRAPH_MAGIC:
        raise YawRuntimeError("CONSISTENCY_ERROR", f"Invalid citation_graph.graph_blob magic: {magic!r}")
    if n != n_expected or nd != nd_expected:
        raise YawRuntimeError(
            "CONSISTENCY_ERROR",
            f"citation_graph dimension mismatch: got (n={n}, nd={nd}), expected (n={n_expected}, nd={nd_expected}).",
        )
    expected_ints = (n + 1) + n_fx + (nd + 1) + n_rx + (n_pmi + 1) + n_pmi_idx + (n + 1) + n_pmi_idx
    if len(raw) != hdr_sz + expected_ints * 4 + meta_len:
        raise YawRuntimeError("CONSISTENCY_ERROR", "Corrupt citation_graph.graph_blob byte length.")
    return raw, hdr_sz, n, nd, n_fx, n_rx, n_pmi, n_pmi_idx


def _validate_cg_csr_arrays(
    arrays: tuple[NDArray[np.int32], ...], n: int, nd: int, n_fx: int, n_rx: int, n_pmi: int, n_pmi_idx: int
) -> None:
    fi, fx, ri, rx, pmi_indptr, pmi_indices, cpmi_indptr, cpmi_indices = arrays
    for arr, exp_end in ((fi, n_fx), (ri, n_rx), (pmi_indptr, n_pmi_idx), (cpmi_indptr, n_pmi_idx)):
        if int(arr[0]) != 0 or int(arr[-1]) != exp_end or bool(np.any(arr[1:] < arr[:-1])):
            raise YawRuntimeError("CONSISTENCY_ERROR", "Corrupt CSR indptr bounds in citation_graph.graph_blob.")
    for arr, upper, msg in (
        (fx, nd, "Out-of-range document index in citation_graph.graph_blob."),
        (rx, n, "Out-of-range chunk index in citation_graph.graph_blob."),
        (pmi_indices, n, "Out-of-range chunk index in citation_graph.graph_blob."),
        (cpmi_indices, n_pmi, "Out-of-range PMI term index in citation_graph.graph_blob."),
    ):
        if arr.size and (int(arr.min()) < 0 or int(arr.max()) >= upper):
            raise YawRuntimeError("CONSISTENCY_ERROR", msg)


def _parse_cg_metadata(
    meta_bytes: bytes, n_pmi: int, nd: int
) -> tuple[tuple[str, ...], frozenset[str], tuple[str, ...]]:
    try:
        meta = json.loads(meta_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise YawRuntimeError("CONSISTENCY_ERROR", f"Corrupt citation_graph metadata JSON: {exc}") from exc
    if (
        not isinstance(meta, list)
        or len(meta) != 3
        or not isinstance(meta[0], list)
        or not isinstance(meta[1], list)
        or not isinstance(meta[2], list)
        or len(meta[0]) != n_pmi
        or len(meta[2]) != nd
    ):
        raise YawRuntimeError("CONSISTENCY_ERROR", "Corrupt citation_graph metadata structure.")
    return tuple(str(x) for x in meta[0]), frozenset(str(x) for x in meta[1]), tuple(str(x) for x in meta[2])


def unpack_citation_graph_blob(blob: bytes, path_idx: NDArray[np.uint32], nd_expected: int) -> CitationGraph:
    """Decompress and strictly validate a YCG1 CitationGraph binary blob."""
    raw, off, n, nd, n_fx, n_rx, n_pmi, n_pmi_idx = _decompress_and_parse_cg_header(
        blob, int(path_idx.size), nd_expected
    )
    counts = (n + 1, n_fx, nd + 1, n_rx, n_pmi + 1, n_pmi_idx, n + 1, n_pmi_idx)
    decoded: list[NDArray[np.int32]] = []
    for cnt in counts:
        decoded.append(np.frombuffer(raw, dtype="<i4", count=cnt, offset=off).astype(np.int32, copy=True))
        off += cnt * 4
    arrays = tuple(decoded)
    _validate_cg_csr_arrays(arrays, n, nd, n_fx, n_rx, n_pmi, n_pmi_idx)
    pmi_terms, prop_nouns, doc_titles = _parse_cg_metadata(raw[off:], n_pmi, nd)
    dc_indptr, dc_indices = build_dc_csr(path_idx, nd)
    fi, fx, ri, rx, pmi_indptr, pmi_indices, cpmi_indptr, cpmi_indices = arrays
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
        doc_titles=doc_titles,
    )


def compute_index_artifacts(
    conn: sqlite3.Connection,
    corpus_root: Path | str,
    *,
    wiki_root: Path | str | None = None,
    raw_root: Path | str | None = None,
    batch_size: int = 16_384,
    pass1: tuple[int, int, str, str, NDArray[np.float32]] | None = None,
) -> IndexArtifacts:
    """Stream RaBitQ packing and 64-way radix CitationGraph materialization under bounded RAM."""
    c_root = require_corpus_dir(corpus_root)
    w_root = require_corpus_dir(wiki_root) if wiki_root is not None else None
    r_root = require_corpus_dir(raw_root) if raw_root is not None else None
    with snapshot_tx(conn, require_fts=False):
        n, dim, vec_sha, src_sha, cols, mean_vec, codes, ip_norm, d_shannon = compute_rabitq_streaming(
            conn, batch_size=batch_size, pass1=pass1
        )
        if n == 0:
            empty = hashlib.sha256(b"").hexdigest()
            return IndexArtifacts(0, 0, empty, empty, 0, b"", b"", b"", 0.0, b"", b"")
        w = (dim + 63) // 64
        codes_blob = validate_sqlite_blob_size(
            "rabitq_index.codes_blob", np.ascontiguousarray(codes, dtype=np.uint8).tobytes()
        )
        ip_norm_blob = validate_sqlite_blob_size(
            "rabitq_index.ip_norm_blob", np.ascontiguousarray(ip_norm, dtype="<f4").tobytes()
        )
        mean_blob = validate_sqlite_blob_size(
            "rabitq_index.mean_blob", np.ascontiguousarray(mean_vec, dtype="<f4").tobytes()
        )
        del codes, ip_norm, mean_vec
        cg = build_citation_graph(conn, cols, c_root, wiki_root=w_root, raw_root=r_root)
    doc_titles_map = {dp: dt for dp, dt in zip(cols.distinct_paths, cg.doc_titles, strict=True) if dt}
    doc_titles_blob = validate_sqlite_blob_size("citation_graph.doc_titles_blob", pack_doc_titles_blob(doc_titles_map))
    graph_blob = pack_citation_graph_blob(cg)
    return IndexArtifacts(
        n_chunks=n,
        dim=dim,
        vec_sha256=vec_sha,
        source_sha256=src_sha,
        n_words=w,
        codes_blob=codes_blob,
        ip_norm_blob=ip_norm_blob,
        mean_blob=mean_blob,
        d_eff_shannon=float(d_shannon),
        doc_titles_blob=doc_titles_blob,
        graph_blob=graph_blob,
    )


def _build_citation_edge_buffers(
    cg: CitationGraph,
    u_all: NDArray[np.int32],
    pidx: NDArray[np.int32],
    el: NDArray[np.bool_],
    el_idx: NDArray[np.int32],
    codes: NDArray[np.uint8],
    dim: int,
    d_eff: float,
) -> tuple[
    sp.csr_array | None,
    sp.csr_array | None,
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.int32] | None,
    NDArray[np.int32] | None,
    NDArray[np.float32] | None,
    NDArray[np.float32] | None,
    NDArray[np.int32] | None,
    NDArray[np.int32] | None,
    NDArray[np.int32] | None,
    NDArray[np.int32] | None,
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    float,
    float,
    int,
]:
    n = int(pidx.size)
    nd = len(cg.doc_titles)
    has_fwd = np.zeros(n, dtype=np.float32)
    has_rev = np.zeros(n, dtype=np.float32)
    if n == 0 or nd == 0 or cg.fx.size == 0 or el_idx.size == 0:
        return None, None, has_fwd, has_rev, None, None, None, None, None, None, None, None, None, None, 0.0, 0.0, 0

    doc_sz = np.bincount(pidx[el_idx], minlength=nd).astype(np.float32)
    f_rows_all = np.repeat(u_all, cg.fi[1:] - cg.fi[:-1]).astype(np.int32, copy=False)
    f_cols_all = cg.fx.astype(np.int32, copy=False)
    f_keep = el[f_rows_all] & (doc_sz[f_cols_all] > 0.0)
    f_rows = f_rows_all[f_keep]
    f_cols = f_cols_all[f_keep]
    if f_rows.size == 0:
        return None, None, has_fwd, has_rev, None, None, None, None, None, None, None, None, None, None, 0.0, 0.0, 0

    d_own = sp.csr_array(
        (1.0 / np.maximum(doc_sz[pidx[el_idx]], 1.0), (el_idx, pidx[el_idx])),
        shape=(n, nd),
        dtype=np.float32,
    )
    out_deg = np.bincount(f_rows, minlength=n)
    has_fwd = (out_deg > 0).astype(np.float32)
    if f_rows.size > 1:
        if bool(np.any((f_rows[:-1] == f_rows[1:]) & (f_cols[:-1] > f_cols[1:]))):
            lex_order = np.lexsort((f_cols, f_rows))
            f_rows = f_rows[lex_order]
            f_cols = f_cols[lex_order]
        if bool(np.any((f_rows[:-1] == f_rows[1:]) & (f_cols[:-1] == f_cols[1:]))):
            raise YawRuntimeError("CONSISTENCY_ERROR", "Duplicate (f_rows, f_cols) edge in citation_graph.")
    doc_codes = pack_doc_1bit_codes(codes, dim, el_idx, pidx, nd)
    c_ud_raw = compute_edge_ham_cos(codes, doc_codes, f_rows, f_cols, dim)
    edge_c_ud = np.clip(c_ud_raw, -TANGENT_RHO_CLIP, TANGENT_RHO_CLIP).astype(np.float32)
    edge_inv_s_ud = (1.0 / np.sqrt(np.maximum(1e-6, 1.0 - edge_c_ud.astype(np.float64) ** 2))).astype(np.float32)
    edge_fwd_indptr = _csr_indptr(out_deg, n)
    edge_t_order = np.lexsort((f_rows, f_cols)).astype(np.int32)
    in_deg_doc = np.bincount(f_cols, minlength=nd)
    edge_t_indptr = _csr_indptr(in_deg_doc, nd)
    edge_t_indices = f_rows[edge_t_order].astype(np.int32, copy=False)
    edge_beta_d_tan = max(2.0, float(d_eff) - 1.0)
    edge_beta_lut, edge_beta_lut_diff, edge_beta_scale = build_beta_nats_lut(edge_beta_d_tan)
    d_id_t = sp.csr_array(
        (np.ones(el_idx.size, dtype=np.float32), (pidx[el_idx], el_idx)),
        shape=(nd, n),
        dtype=np.float32,
    )
    has_rev = (el & (in_deg_doc[pidx] > 0)).astype(np.float32)
    return (
        d_own,
        d_id_t,
        has_fwd,
        has_rev,
        f_rows,
        f_cols,
        edge_c_ud,
        edge_inv_s_ud,
        edge_fwd_indptr,
        edge_t_order,
        edge_t_indptr,
        edge_t_indices,
        edge_beta_lut,
        edge_beta_lut_diff,
        edge_beta_scale,
        edge_beta_d_tan,
        nd,
    )


def _build_pmi_buffers(
    cg: CitationGraph,
    u_all: NDArray[np.int32],
    el: NDArray[np.bool_],
    n: int,
    n_elig: int,
) -> tuple[
    sp.csr_array | None,
    sp.csr_array | None,
    NDArray[np.float32] | None,
    NDArray[np.float32] | None,
    NDArray[np.float32],
]:
    has_pmi = np.zeros(n, dtype=np.float32)
    n_pmi = len(cg.pmi_terms)
    if n == 0 or n_pmi == 0 or cg.cpmi_indices.size == 0 or n_elig == 0:
        return None, None, None, None, has_pmi
    p_rows_all = np.repeat(u_all, cg.cpmi_indptr[1:] - cg.cpmi_indptr[:-1]).astype(np.int32, copy=False)
    p_cols_all = cg.cpmi_indices.astype(np.int32, copy=False)
    p_keep = el[p_rows_all]
    p_rows = p_rows_all[p_keep]
    p_cols = p_cols_all[p_keep]
    if p_rows.size == 0:
        return None, None, None, None, has_pmi
    pmi_df = np.bincount(p_cols, minlength=n_pmi).astype(np.float32)
    pmi_idf = np.where(
        pmi_df > 0.0,
        np.log((float(n_elig) + 1.0) / (np.maximum(pmi_df, 1.0) + 0.5)),
        0.0,
    ).astype(np.float32)
    b_pmi = sp.csr_array((pmi_idf[p_cols], (p_rows, p_cols)), shape=(n, n_pmi), dtype=np.float32)
    pr_sum = b_pmi.sum(axis=1).astype(np.float32)
    pc_sum = b_pmi.sum(axis=0).astype(np.float32)
    r_inv = np.where(pr_sum > 0.0, 1.0 / np.maximum(pr_sum, 1e-12), 0.0)
    c_inv = np.where(pc_sum > 0.0, 1.0 / np.maximum(pc_sum, 1e-12), 0.0)
    b_data = b_pmi.data
    b_idx = b_pmi.indices
    b_ptr = b_pmi.indptr
    c2p = sp.csr_array((b_data * np.repeat(r_inv, b_ptr[1:] - b_ptr[:-1]), b_idx, b_ptr), shape=(n, n_pmi), copy=False)
    p2c = sp.csr_array((b_data * c_inv[b_idx], b_idx, b_ptr), shape=(n, n_pmi), copy=False)
    self_pmi = (
        sp.csr_array((c2p.data * p2c.data, b_idx, b_ptr), shape=(n, n_pmi), copy=False).sum(axis=1).astype(np.float32)
    )
    non_self_pmi = np.maximum(1.0 - self_pmi, 0.0).astype(np.float32)
    has_pmi = (el & (non_self_pmi > 1e-6)).astype(np.float32)
    pmi_scale = np.where(has_pmi > 0.0, 1.0 / np.maximum(non_self_pmi, 1e-6), 0.0).astype(np.float32)
    c2p_t = sp.csr_array(c2p.T.tocsr())
    return p2c, c2p_t, self_pmi, pmi_scale, has_pmi


def build_diffusion_operators(
    cg: CitationGraph,
    path_idx: NDArray[np.uint32],
    *,
    codes: NDArray[np.uint8],
    dim: int,
    d_eff: float,
    eligible: NDArray[np.bool_] | None = None,
) -> DiffusionOperators:
    """Build static O(nnz) forward/transpose citation + non-self-loop PMI diffusion operators and Beta LUT."""
    n = int(path_idx.size)
    u_all = np.arange(n, dtype=np.int32)
    pidx = path_idx.astype(np.int32, copy=False)
    el = np.ones(n, dtype=bool) if eligible is None else np.asarray(eligible, dtype=bool).reshape(n)
    el_idx = np.flatnonzero(el).astype(np.int32, copy=False)
    (
        d_own,
        d_id_t,
        has_fwd,
        has_rev,
        edge_f_rows,
        edge_f_cols,
        edge_c_ud,
        edge_inv_s_ud,
        edge_fwd_indptr,
        edge_t_order,
        edge_t_indptr,
        edge_t_indices,
        edge_beta_lut,
        edge_beta_lut_diff,
        edge_beta_scale,
        edge_beta_d_tan,
        edge_nd,
    ) = _build_citation_edge_buffers(cg, u_all, pidx, el, el_idx, codes, dim, d_eff)
    p2c, c2p_t, self_pmi, pmi_scale, has_pmi = _build_pmi_buffers(cg, u_all, el, n, int(el_idx.size))
    m_cnt = has_fwd + has_rev + has_pmi
    inv_m = np.where(el & (m_cnt > 0.0), 1.0 / np.maximum(m_cnt, 1.0), 0.0).astype(np.float32)
    return DiffusionOperators(
        d_own=d_own,
        m_fwd_t=None,
        r_rev=None,
        d_id_t=d_id_t,
        p2c=p2c,
        c2p_t=c2p_t,
        self_pmi=self_pmi,
        pmi_scale=pmi_scale,
        inv_m=inv_m,
        edge_f_rows=edge_f_rows,
        edge_f_cols=edge_f_cols,
        edge_c_ud=edge_c_ud,
        edge_inv_s_ud=edge_inv_s_ud,
        edge_fwd_indptr=edge_fwd_indptr,
        edge_t_order=edge_t_order,
        edge_t_indptr=edge_t_indptr,
        edge_t_indices=edge_t_indices,
        edge_beta_lut=edge_beta_lut,
        edge_beta_lut_diff=edge_beta_lut_diff,
        edge_beta_scale=edge_beta_scale,
        edge_beta_d_tan=edge_beta_d_tan,
        edge_nd=edge_nd,
    )
