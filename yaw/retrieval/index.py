"""Read-only RetrievalIndex loading and SQLite artifact integrity validation."""

from __future__ import annotations

import math
import sqlite3
from typing import Any

import numpy as np
from numpy.typing import NDArray

from yaw.core import YawRuntimeError, is_wiki_rel_path
from yaw.retrieval.blob import unpack_citation_graph_blob
from yaw.retrieval.db import compute_db_fingerprints_and_mean, snapshot_tx
from yaw.retrieval.geometry import build_rotator
from yaw.retrieval.ivf import load_or_build_coarse_ivf
from yaw.retrieval.operators import build_diffusion_operators
from yaw.retrieval.pointers import unpack_doc_titles_blob
from yaw.retrieval.titles import build_title_index
from yaw.retrieval.types import ChunkColumns, RetrievalIndex, empty_retrieval_index


def _fetch_index_rows(
    conn: sqlite3.Connection,
) -> tuple[int, int, str, str, ChunkColumns, tuple[Any, ...], tuple[Any, ...], list[tuple[str, int]]] | None:
    with snapshot_tx(conn, require_fts=False):
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM main.sqlite_master WHERE type='table' "
                "AND name IN ('chunks', 'embedding_meta', 'citation_graph', 'chunk_fts', 'chunk_vocab')"
            ).fetchall()
        }
        if "chunks" not in tables:
            return None
        n, dim, vec_sha, src_sha, cols, _ = compute_db_fingerprints_and_mean(conn)
        if n == 0:
            return None
        for tbl in ("embedding_meta", "citation_graph"):
            if tbl not in tables:
                raise YawRuntimeError("INDEX_NOT_READY", f"Missing {tbl} table in SQLite index.")
        m_row = conn.execute(
            "SELECT n_chunks, dim, embedding_model, task_mode, vec_sha256, source_sha256, mean_blob, d_eff_shannon "
            "FROM embedding_meta WHERE id = 1"
        ).fetchone()
        if m_row is None:
            raise YawRuntimeError("INDEX_NOT_READY", "Missing persisted row id=1 in embedding_meta.")
        g_row = conn.execute(
            "SELECT n_chunks, vec_sha256, source_sha256, doc_titles_blob, graph_blob FROM citation_graph WHERE id = 1"
        ).fetchone()
        if g_row is None:
            raise YawRuntimeError("INDEX_NOT_READY", "Missing persisted row id=1 in citation_graph.")
        vocab_rows: list[tuple[str, int]] = []
        if "chunk_fts" in tables and "chunk_vocab" in tables:
            vocab_rows = [
                (str(t), int(d))
                for t, d in conn.execute("SELECT term, doc FROM main.chunk_vocab ORDER BY term ASC").fetchall()
            ]
    return n, dim, vec_sha, src_sha, cols, m_row, g_row, vocab_rows


def _validate_embedding_meta(
    m_row: tuple[Any, ...],
    n: int,
    dim: int,
    vec_sha: str,
    src_sha: str,
    expected_embedding_model: str | None,
    expected_task_mode: str | None,
) -> tuple[NDArray[np.float32], float]:
    r_n, r_dim, r_model, r_mode, r_vsha, r_ssha = m_row[:6]
    if (int(r_n), int(r_dim), str(r_vsha), str(r_ssha)) != (n, dim, vec_sha, src_sha):
        raise YawRuntimeError("INDEX_NOT_READY", "Stale embedding_meta fingerprint against chunks table.")
    if expected_embedding_model is not None and str(r_model) != expected_embedding_model:
        raise YawRuntimeError(
            "INDEX_NOT_READY",
            f"Embedding model mismatch in embedding_meta: {r_model!r} != {expected_embedding_model!r}.",
        )
    if expected_task_mode is not None and str(r_mode) != expected_task_mode:
        raise YawRuntimeError(
            "INDEX_NOT_READY", f"Task mode mismatch in embedding_meta: {r_mode!r} != {expected_task_mode!r}."
        )
    mean_raw = m_row[6]
    if len(mean_raw) != dim * 4:
        raise YawRuntimeError("CONSISTENCY_ERROR", "Corrupt mean_blob length in embedding_meta.")
    d_eff = float(m_row[7])
    if not math.isfinite(d_eff) or d_eff < 2.0:
        raise YawRuntimeError("CONSISTENCY_ERROR", f"Invalid d_eff_shannon={d_eff!r} in embedding_meta.")
    mean_vec = np.frombuffer(mean_raw, dtype="<f4").astype(np.float32, copy=True)
    if not np.isfinite(mean_vec).all():
        raise YawRuntimeError("CONSISTENCY_ERROR", "Non-finite or invalid numeric values in embedding_meta blobs.")
    return mean_vec, d_eff


def build_retrieval_index(
    conn: sqlite3.Connection,
    *,
    expected_embedding_model: str | None = None,
    expected_task_mode: str | None = None,
) -> RetrievalIndex:
    """Load persisted `embedding_meta`, `citation_graph`, 4-bit IVF sidecar, and preloaded vocabulary."""
    with snapshot_tx(conn, require_fts=False):
        fetched = _fetch_index_rows(conn)
        if fetched is None:
            return empty_retrieval_index()
        n, dim, vec_sha, src_sha, cols, m_row, g_row, vocab_rows = fetched

        mean_vec, d_eff = _validate_embedding_meta(
            m_row, n, dim, vec_sha, src_sha, expected_embedding_model, expected_task_mode
        )
        g_n, g_vsha, g_ssha = g_row[:3]
        if (int(g_n), str(g_vsha), str(g_ssha)) != (n, vec_sha, src_sha):
            raise YawRuntimeError("INDEX_NOT_READY", "Stale citation_graph fingerprint against chunks table.")
        doc_titles = unpack_doc_titles_blob(bytes(g_row[3] or b""))
        doc_titles_tup = tuple(doc_titles.get(dp, "") for dp in cols.distinct_paths)
        cg = unpack_citation_graph_blob(
            bytes(g_row[4]),
            cols.path_idx,
            len(cols.distinct_paths),
            doc_titles=doc_titles_tup,
        )
        title_idx = build_title_index(
            cols.path_idx,
            cols.distinct_paths,
            doc_titles,
            prop_nouns=cg.prop_nouns,
            dc_csr=(cg.dc_indptr, cg.dc_indices),
        )
        diffusion_ops = build_diffusion_operators(
            cg,
            cols.path_idx,
            chunk_ids=cols.chunk_ids,
            conn=conn,
            mean_vec=mean_vec,
        )
        ivf_index = load_or_build_coarse_ivf(conn, n, dim, mean_vec, cols.chunk_ids, vec_sha)

    vocab_terms = tuple(t for t, _ in vocab_rows)
    vocab_docs = tuple(d for _, d in vocab_rows)
    vocab_doc_cache = dict(vocab_rows)
    chunk_out_deg = (cg.fi[1:] - cg.fi[:-1]).astype(np.int32, copy=False)
    doc_out_deg = np.bincount(cols.path_idx, weights=chunk_out_deg, minlength=len(cols.distinct_paths)).astype(np.int32)
    nonwiki_mask = np.array([not is_wiki_rel_path(p) for p in cols.distinct_paths], dtype=bool)[cols.path_idx]

    return RetrievalIndex(
        chunk_ids=cols.chunk_ids,
        path_idx=cols.path_idx,
        distinct_paths=cols.distinct_paths,
        start_line=cols.start_line,
        end_line=cols.end_line,
        char_start=cols.char_start,
        char_end=cols.char_end,
        ast_island_start=cols.ast_island_start,
        ast_island_end=cols.ast_island_end,
        dim=dim,
        mean_vec=mean_vec,
        d_eff=d_eff,
        rotator=build_rotator(dim),
        doc_titles=doc_titles,
        title_by_first_word=title_idx,
        citation_graph=cg,
        diffusion_ops=diffusion_ops,
        ivf_index=ivf_index,
        vocab_terms=vocab_terms,
        vocab_docs=vocab_docs,
        doc_out_deg=doc_out_deg,
        nonwiki_mask=nonwiki_mask,
        vocab_doc_cache=vocab_doc_cache,
    )
