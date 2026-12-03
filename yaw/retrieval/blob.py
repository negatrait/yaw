"""YCG1 CitationGraph binary blob serialization, validation, and streaming index artifact builders."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import struct
import zlib
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from yaw.core import YawRuntimeError, require_corpus_dir
from yaw.retrieval.db import snapshot_tx
from yaw.retrieval.graph import build_citation_graph
from yaw.retrieval.operators import build_dc_csr
from yaw.retrieval.pointers import pack_doc_titles_blob
from yaw.retrieval.rabitq import compute_rabitq_streaming
from yaw.retrieval.types import CitationGraph, CodeEdgeFn, IndexArtifacts

_CITATION_GRAPH_MAGIC = b"YCG1"
_CITATION_GRAPH_HDR_FMT = "<4s11I"
_MAX_SQLITE_BLOB_BYTES = 512 * 1024 * 1024


def validate_sqlite_blob_size(name: str, blob: bytes) -> bytes:
    """Reject serialized artifacts exceeding the 512 MiB SQLITE_MAX_LENGTH safety ceiling."""
    if len(blob) > _MAX_SQLITE_BLOB_BYTES:
        raise YawRuntimeError(
            "CONSISTENCY_ERROR",
            f"{name} exceeds 512 MiB SQLite BLOB safety limit ({len(blob)} bytes > {_MAX_SQLITE_BLOB_BYTES}).",
        )
    return blob


def pack_citation_graph_blob(cg: CitationGraph) -> bytes:
    """Serialize a CitationGraph into a zlib-compressed YCG1 binary payload."""
    n = int(cg.fi.size) - 1
    nd = int(cg.ri.size) - 1
    meta_bytes = json.dumps(
        [list(cg.pmi_terms), sorted(cg.prop_nouns)],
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


def _parse_cg_metadata(meta_bytes: bytes, n_pmi: int) -> tuple[tuple[str, ...], frozenset[str]]:
    try:
        meta = json.loads(meta_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise YawRuntimeError("CONSISTENCY_ERROR", f"Corrupt citation_graph metadata JSON: {exc}") from exc
    if (
        not isinstance(meta, list)
        or len(meta) != 2
        or not isinstance(meta[0], list)
        or not isinstance(meta[1], list)
        or len(meta[0]) != n_pmi
    ):
        raise YawRuntimeError("CONSISTENCY_ERROR", "Corrupt citation_graph metadata structure.")
    return tuple(str(x) for x in meta[0]), frozenset(str(x) for x in meta[1])


def unpack_citation_graph_blob(
    blob: bytes,
    path_idx: NDArray[np.uint32],
    nd_expected: int,
    *,
    doc_titles: tuple[str, ...] | None = None,
) -> CitationGraph:
    """Decompress and strictly validate a YCG1 CitationGraph binary blob."""
    raw, off, n, nd, n_fx, n_rx, n_pmi, n_pmi_idx = _decompress_and_parse_cg_header(
        blob, int(path_idx.size), nd_expected
    )
    if doc_titles is not None and len(doc_titles) != nd:
        raise YawRuntimeError("CONSISTENCY_ERROR", "doc_titles length mismatch against citation_graph nd.")
    counts = (n + 1, n_fx, nd + 1, n_rx, n_pmi + 1, n_pmi_idx, n + 1, n_pmi_idx)
    decoded: list[NDArray[np.int32]] = []
    for cnt in counts:
        decoded.append(np.frombuffer(raw, dtype="<i4", count=cnt, offset=off).astype(np.int32, copy=True))
        off += cnt * 4
    arrays = tuple(decoded)
    _validate_cg_csr_arrays(arrays, n, nd, n_fx, n_rx, n_pmi, n_pmi_idx)
    pmi_terms, prop_nouns = _parse_cg_metadata(raw[off:], n_pmi)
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
        doc_titles=("",) * nd if doc_titles is None else doc_titles,
    )


def compute_index_artifacts(
    conn: sqlite3.Connection,
    corpus_root: Path | str,
    *,
    wiki_root: Path | str | None = None,
    raw_root: Path | str | None = None,
    batch_size: int = 16_384,
    pass1: tuple[int, int, str, str, NDArray[np.float32]] | None = None,
    code_edge_fn: CodeEdgeFn | None = None,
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
        cg = build_citation_graph(conn, cols, c_root, wiki_root=w_root, raw_root=r_root, code_edge_fn=code_edge_fn)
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
