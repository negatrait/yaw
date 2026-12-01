"""Shared unmocked real-substrate fixtures and builders for retrieval tests."""

from __future__ import annotations

import contextlib
import functools
import json
import math
import sqlite3
import struct
import zlib
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

import yaw.retrieval as retrieval_mod
import yaw.retrieval.fts_query as retrieval_fts_query
import yaw.retrieval.search as retrieval_search
from tests.wire_replay import topic_embed
from yaw.core import YawConfig
from yaw.pipeline import (
    close_pipeline,
    start_pipeline,
    update_pipeline_once,
)

_EMBED_64 = functools.partial(topic_embed, dim=64, noise_scale=0.001)


def _identical_embed(texts: list[str], *, dim: int = 64) -> NDArray[np.float32]:
    out = np.zeros((len(texts), dim), dtype=np.float32)
    out[:, 0] = 1.0
    return out


def _index_corpus(
    cfg: YawConfig,
    *,
    embed_fn=_EMBED_64,
) -> None:
    session = start_pipeline(cfg, embed_fn=embed_fn, live=False)
    try:
        update_pipeline_once(session)
    finally:
        close_pipeline(session)


def _compute_exact_post(
    idx: retrieval_mod.RetrievalIndex,
    q_vec: NDArray[np.float32],
    query_text: str,
    conn: sqlite3.Connection,
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    eligible = retrieval_fts_query.eligible_mask(idx)
    n_eff = int(np.sum(eligible))
    t_path = math.sqrt(max(1.0, idx.d_eff) / max(1.0, math.log(float(n_eff) + 1.0)))
    assert idx.diffusion_ops is not None
    _, _, post, _, _, _, _, _, _ = retrieval_search._score_query_evidence(
        idx, q_vec, query_text, conn, eligible, [], n_eff, t_path, idx.diffusion_ops
    )
    return post, eligible


def _populate_synthetic_f16_db(db_path: Path, n_rows: int, dim: int, *, seed: int = 7) -> NDArray[np.float32]:
    rng = np.random.default_rng(seed)
    vecs = rng.standard_normal((n_rows, dim)).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = (vecs / np.maximum(norms, 1e-12)).astype(np.float32)
    f16_vecs = vecs.astype("<f2")
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE chunks (
                chunk_id INTEGER PRIMARY KEY,
                embedding_f16 BLOB NOT NULL,
                rel_path TEXT NOT NULL,
                source_hash TEXT NOT NULL,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                char_start INTEGER NOT NULL,
                char_end INTEGER NOT NULL,
                ast_island_start INTEGER NOT NULL,
                ast_island_end INTEGER NOT NULL,
                title TEXT NOT NULL
            )
            """
        )
        rows = [
            (
                (i + 1) * 3,
                f16_vecs[i].tobytes(),
                f"doc_{i % 5}.md",
                f"hash_{i}",
                1,
                2,
                0,
                20,
                1,
                2,
                f"Title {i}",
            )
            for i in range(n_rows)
        ]
        conn.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
        conn.commit()
    return f16_vecs.astype(np.float32)


def _pack_custom_cg_blob(
    cg: retrieval_mod.CitationGraph,
    *,
    magic: bytes = b"YCG1",
    n_override: int | None = None,
    nd_override: int | None = None,
    meta_bytes_override: bytes | None = None,
    fi_override: NDArray[np.int32] | None = None,
    fx_override: NDArray[np.int32] | None = None,
    rx_override: NDArray[np.int32] | None = None,
    pmi_indices_override: NDArray[np.int32] | None = None,
    cpmi_indices_override: NDArray[np.int32] | None = None,
) -> bytes:
    n = (int(cg.fi.size) - 1) if n_override is None else n_override
    nd = (int(cg.ri.size) - 1) if nd_override is None else nd_override
    fi = cg.fi if fi_override is None else fi_override
    fx = cg.fx if fx_override is None else fx_override
    rx = cg.rx if rx_override is None else rx_override
    pmi_ind = cg.pmi_indices if pmi_indices_override is None else pmi_indices_override
    cpmi_ind = cg.cpmi_indices if cpmi_indices_override is None else cpmi_indices_override
    meta_bytes = (
        json.dumps(
            [list(cg.pmi_terms), sorted(cg.prop_nouns)],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        if meta_bytes_override is None
        else meta_bytes_override
    )
    hdr = struct.pack(
        "<4s11I",
        magic,
        n,
        nd,
        int(fx.size),
        int(rx.size),
        len(cg.pmi_terms),
        int(pmi_ind.size),
        len(meta_bytes),
        0,
        0,
        0,
        0,
    )
    arrays = (fi, fx, cg.ri, rx, cg.pmi_indptr, pmi_ind, cg.cpmi_indptr, cpmi_ind)
    payload = b"".join([hdr, *(np.ascontiguousarray(a, dtype="<i4").tobytes() for a in arrays), meta_bytes])
    return zlib.compress(payload, level=6)
