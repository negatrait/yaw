"""Read-only RetrievalIndex loading and SQLite artifact integrity validation."""

from __future__ import annotations

import math
import sqlite3
from typing import Any

import numpy as np
from numpy.typing import NDArray

from yaw.core import YawRuntimeError
from yaw.retrieval.blob import unpack_citation_graph_blob
from yaw.retrieval.db import compute_db_fingerprints_and_mean, snapshot_tx
from yaw.retrieval.ivf import load_or_build_coarse_ivf
from yaw.retrieval.operators import build_diffusion_operators
from yaw.retrieval.pointers import unpack_doc_titles_blob
from yaw.retrieval.rabitq import build_beta_nats_lut, build_rotator
from yaw.retrieval.titles import build_title_index
from yaw.retrieval.types import ChunkColumns, RetrievalIndex, empty_retrieval_index


def _fetch_index_rows(
    conn: sqlite3.Connection,
) -> tuple[int, int, str, str, ChunkColumns, tuple[Any, ...], tuple[Any, ...]] | None:
    with snapshot_tx(conn, require_fts=False):
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM main.sqlite_master WHERE type='table' "
                "AND name IN ('chunks', 'rabitq_index', 'citation_graph')"
            ).fetchall()
        }
        if "chunks" not in tables:
            return None
        n, dim, vec_sha, src_sha, cols, _ = compute_db_fingerprints_and_mean(conn)
        if n == 0:
            return None
        for tbl in ("rabitq_index", "citation_graph"):
            if tbl not in tables:
                raise YawRuntimeError("INDEX_NOT_READY", f"Missing {tbl} table in SQLite index.")
        r_row = conn.execute(
            "SELECT n_chunks, dim, embedding_model, task_mode, vec_sha256, source_sha256, "
            "n_words, codes_blob, ip_norm_blob, mean_blob, d_eff_shannon "
            "FROM rabitq_index WHERE id = 1"
        ).fetchone()
        if r_row is None:
            raise YawRuntimeError("INDEX_NOT_READY", "Missing persisted row id=1 in rabitq_index.")
        g_row = conn.execute(
            "SELECT n_chunks, vec_sha256, source_sha256, doc_titles_blob, graph_blob FROM citation_graph WHERE id = 1"
        ).fetchone()
        if g_row is None:
            raise YawRuntimeError("INDEX_NOT_READY", "Missing persisted row id=1 in citation_graph.")
    return n, dim, vec_sha, src_sha, cols, r_row, g_row


def _validate_rabitq_blobs(
    r_row: tuple[Any, ...],
    n: int,
    dim: int,
    vec_sha: str,
    src_sha: str,
    expected_embedding_model: str | None,
    expected_task_mode: str | None,
) -> tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.float32], float]:
    r_n, r_dim, r_model, r_mode, r_vsha, r_ssha = r_row[:6]
    if (int(r_n), int(r_dim), str(r_vsha), str(r_ssha)) != (n, dim, vec_sha, src_sha):
        raise YawRuntimeError("INDEX_NOT_READY", "Stale rabitq_index fingerprint against chunks table.")
    if expected_embedding_model is not None and str(r_model) != expected_embedding_model:
        raise YawRuntimeError(
            "INDEX_NOT_READY", f"Embedding model mismatch in rabitq_index: {r_model!r} != {expected_embedding_model!r}."
        )
    if expected_task_mode is not None and str(r_mode) != expected_task_mode:
        raise YawRuntimeError(
            "INDEX_NOT_READY", f"Task mode mismatch in rabitq_index: {r_mode!r} != {expected_task_mode!r}."
        )
    n_words = int(r_row[6])
    expected_words = (dim + 63) // 64
    if n_words != expected_words:
        raise YawRuntimeError(
            "CONSISTENCY_ERROR", f"Invalid n_words={n_words} in rabitq_index (expected {expected_words})."
        )
    codes_raw = r_row[7] if isinstance(r_row[7], bytes) else bytes(r_row[7])
    ip_norm_raw, mean_raw = r_row[8], r_row[9]
    for name, actual, expected in (
        ("codes_blob", len(codes_raw), n_words * 8 * n),
        ("ip_norm_blob", len(ip_norm_raw), n * 4),
        ("mean_blob", len(mean_raw), dim * 4),
    ):
        if actual != expected:
            raise YawRuntimeError("CONSISTENCY_ERROR", f"Corrupt {name} length in rabitq_index.")
    d_eff = float(r_row[10])
    if not math.isfinite(d_eff) or d_eff < 2.0:
        raise YawRuntimeError("CONSISTENCY_ERROR", f"Invalid d_eff_shannon={d_eff!r} in rabitq_index.")

    # Zero-copy read-only view over SQLite bytes buffer avoids duplicating 191+ MiB at 2M scale.
    codes = np.frombuffer(codes_raw, dtype=np.uint8).reshape(n_words * 8, n)
    ip_norm = np.frombuffer(ip_norm_raw, dtype="<f4").astype(np.float32, copy=True)
    mean_vec = np.frombuffer(mean_raw, dtype="<f4").astype(np.float32, copy=True)
    if not (np.isfinite(ip_norm).all() and float(ip_norm.min()) > 0.0 and np.isfinite(mean_vec).all()):
        raise YawRuntimeError("CONSISTENCY_ERROR", "Non-finite or invalid numeric values in rabitq_index blobs.")
    return codes, ip_norm, mean_vec, d_eff


def build_retrieval_index(
    conn: sqlite3.Connection,
    *,
    expected_embedding_model: str | None = None,
    expected_task_mode: str | None = None,
) -> RetrievalIndex:
    """Load persisted 1-bit SoA RaBitQ codes and CitationGraph from SQLite into a columnar RetrievalIndex."""
    with snapshot_tx(conn, require_fts=False):
        fetched = _fetch_index_rows(conn)
        if fetched is None:
            return empty_retrieval_index()
        n, dim, vec_sha, src_sha, cols, r_row, g_row = fetched

        codes, ip_norm, mean_vec, d_eff = _validate_rabitq_blobs(
            r_row, n, dim, vec_sha, src_sha, expected_embedding_model, expected_task_mode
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
        diffusion_ops = build_diffusion_operators(cg, cols.path_idx, codes=codes, dim=dim, d_eff=d_eff)
        sem_beta_lut, sem_beta_lut_diff, sem_beta_scale = build_beta_nats_lut(d_eff)
        ivf_index = load_or_build_coarse_ivf(conn, n, dim, mean_vec, cols.chunk_ids, vec_sha)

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
        codes=codes,
        ip_norm=ip_norm,
        rotator=build_rotator(dim),
        doc_titles=doc_titles,
        title_by_first_word=title_idx,
        citation_graph=cg,
        diffusion_ops=diffusion_ops,
        sem_beta_lut=sem_beta_lut,
        sem_beta_lut_diff=sem_beta_lut_diff,
        sem_beta_scale=sem_beta_scale,
        ivf_index=ivf_index,
    )
