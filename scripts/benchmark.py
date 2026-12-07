"""Live Native YAW RetrievalIndex & ReAct QA benchmark runner.

Tier 0 (sample):
  uv run --locked python -m scripts.benchmark --dataset sample --mode all
Tier 1 (calibration slice with pooled candidate passages):
  uv run --locked python -m scripts.benchmark --dataset musique --max-queries 10
  uv run --locked python -m scripts.benchmark --dataset 2wikimultihopqa --max-queries 10
  uv run --locked python -m scripts.benchmark --dataset hotpotqa --max-queries 10
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any

import yaw.core as yc
import yaw.datasets as yds
from scripts.evaluation import check_benchmark_integrity
from yaw.datasets import (
    BASELINES,
    DATASET_REGISTRY,
    DATASETS,
    PINNED_COMMIT,
    build_benchmark_slice,
    get_gold_answers,
    get_gold_docs,
)

if TYPE_CHECKING:
    import sqlite3

    import numpy as np
    from numpy.typing import NDArray

    from yaw.core import ChunkPointer, EmbedFn, YawConfig
    from yaw.datasets import DatasetBundle
    from yaw.retrieval import FileCache, RetrievalIndex
    from yaw.runtime import YawRuntime

PROJECT_ROOT = Path(__file__).resolve().parent.parent

__all__ = [
    "BASELINES",
    "DATASET_REGISTRY",
    "DATASETS",
    "PINNED_COMMIT",
    "PROJECT_ROOT",
    "QA_TOP_K",
    "RETRIEVAL_TOP_K",
    "benchmark_config_fingerprint",
    "build_benchmark_slice",
    "check_benchmark_integrity",
    "clean_qa_answer",
    "get_gold_answers",
    "get_gold_docs",
    "load_dataset_files",
    "main",
    "print_benchmark_summary",
    "run_yaw_benchmark",
    "verify_embeddings",
]

QA_TOP_K = 5
RETRIEVAL_TOP_K = 20
_RECALL_KS = (1, 2, 5, 10, 20)
_U61_TOK_RE = re.compile(r"[^\W_]+")


def _config_sha256(cfg: YawConfig, **extra: Any) -> str:
    payload = {
        "corpus_root": str(cfg.corpus_root) if cfg.corpus_root is not None else None,
        "wiki_root": str(cfg.wiki_root) if cfg.wiki_root is not None else None,
        "included_patterns": list(cfg.included_patterns),
        "excluded_patterns": list(cfg.excluded_patterns),
        "chunk_size": int(cfg.chunk_size),
        "chunk_overlap": int(cfg.chunk_overlap),
        "min_chunk_size": int(cfg.min_chunk_size),
        "embedding_model": cfg.embedding_model,
        "embedding_task_mode": cfg.embedding_task_mode,
        **extra,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def benchmark_config_fingerprint(cfg: YawConfig) -> str:
    """Return a deterministic SHA-256 fingerprint over live index and runtime config fields."""
    return _config_sha256(
        cfg,
        qa_model=cfg.qa_model,
        max_output_tokens=cfg.max_output_tokens,
        react_max_iters=int(cfg.react_max_iters),
    )


def clean_qa_answer(raw_ans: str) -> str:
    """Normalize extracted QA answer by stripping conversational prefixes and enclosing quotes."""
    ans = str(raw_ans or "").strip()
    if "Answer:" in ans:
        ans = ans.split("Answer:")[-1].strip()
    if (ans.startswith('"') and ans.endswith('"')) or (ans.startswith("'") and ans.endswith("'")):
        ans = ans[1:-1].strip()
    return ans


def load_dataset_files(
    dataset_name: str,
    dataset_dir: Path | None = None,
    *,
    max_queries: int | None = None,
    include_corpus: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load dataset and (when needed) corpus JSON files from local cache."""
    return yds.load_dataset_files(
        dataset_name, dataset_dir, max_queries=max_queries, include_corpus=include_corpus, project_root=PROJECT_ROOT
    )


def _default_embedder(config: YawConfig) -> Any:
    from yaw.pipeline import OpenAIBatchEmbedder

    return OpenAIBatchEmbedder(config)


def verify_embeddings(
    embed_fn: EmbedFn, queries: Sequence[str], docs: Sequence[str], *, task_mode: str = "distinct-titled"
) -> list[dict[str, Any]]:
    """Five repeats of batch, individual, and reversed inputs across all active formatted roles."""
    probe_queries = [str(q) for q in queries[:3]]
    probe_docs = [str(d) for d in docs[:3]]
    roles: list[tuple[str, list[str]]] = []
    if probe_queries:
        roles.append(("query", [yc.format_query_for_embedding(q, task_mode=task_mode) for q in probe_queries]))
        if task_mode in ("distinct", "distinct-titled"):
            roles.append(("fact_query", [yc.format_query_for_embedding(q, task_mode="fact") for q in probe_queries]))
    if probe_docs:
        roles.append(
            (
                "document",
                [
                    yc.format_doc_for_embedding(d.split("\n", 1)[-1].replace("\n", " "), title="", task_mode="search")
                    for d in probe_docs
                ],
            )
        )
        if task_mode in ("titled", "distinct-titled"):
            roles.append(
                (
                    "titled_document",
                    [
                        yc.format_doc_for_embedding(p[1], title=p[0].strip(), task_mode=task_mode)
                        if len(p := d.split("\n", 1)) == 2
                        else yc.format_doc_for_embedding(d, title="", task_mode=task_mode)
                        for d in probe_docs
                    ],
                )
            )

    import numpy as np

    from yaw.retrieval import normalize_embedding_batch

    probes: list[dict[str, Any]] = []
    for role, formatted in roles:
        observations: list[NDArray[np.float32]] = []
        for _ in range(5):
            observations.extend(
                [
                    normalize_embedding_batch(embed_fn(formatted), label="Embedder"),
                    np.concatenate(
                        [normalize_embedding_batch(embed_fn([t]), label="Embedder") for t in formatted], axis=0
                    ),
                    normalize_embedding_batch(embed_fn(formatted[::-1]), label="Embedder")[::-1],
                ]
            )
        samples = np.stack(observations)
        minimum = float(np.einsum("rid,sid->irs", samples, samples).min())
        probes.append(
            {
                "role": role,
                "inputs": formatted,
                "repeats": 5,
                "dimensions": int(samples.shape[-1]),
                "min_pairwise_cosine": minimum,
            }
        )
        if minimum < 0.999:
            raise RuntimeError(f"{role} embeddings are unstable: min cosine {minimum:.6f} < 0.999")
    return probes


def print_benchmark_summary(
    dataset: str, num_docs: int, records: list[dict[str, Any]], metrics: dict[str, Any]
) -> None:
    bar = "=" * 72
    hdr = f"=== Benchmark Summary [NATIVE YAW ENGINE]: {dataset} ({len(records)} queries, {num_docs} passages) ==="
    print(f"\n{bar}\n{hdr}\n{bar}")
    print("Native YAW Retrieval:   ", metrics["hipporag"]["retrieval"])
    print("Standard DPR Retrieval: ", metrics["standard_dpr"]["retrieval"])
    if (hybrid_rrf := metrics.get("hybrid_rrf")) is not None:
        print("Hybrid RRF Retrieval:   ", hybrid_rrf["retrieval"])
    if metrics["hipporag"]["qa"] is not None:
        print("Native YAW QA:          ", metrics["hipporag"]["qa"])
    print("Delta (YAW - DPR):      ", metrics["delta_vs_dpr"])
    if "delta_vs_rrf" in metrics:
        print("Delta (YAW - RRF):      ", metrics["delta_vs_rrf"])
    print("Recognition Memory:     ", metrics["recognition_memory"])
    if "monkeypatched_hipporag_baseline" in metrics:
        print("Target 1 (Monkeypatched Baseline):", metrics["monkeypatched_hipporag_baseline"])
    if (pb := metrics.get("paper_baselines")) and "hipporag2_llama3.3_70b_nvembed_v2" in pb:
        print("Target 2 (Paper Reference arXiv:2502.14802):", pb["hipporag2_llama3.3_70b_nvembed_v2"])
    print(f"{bar}\n", flush=True)


def _decode_dpr_block(rows: Sequence[Any], dim: int, expected_bytes: int) -> NDArray[np.float32]:
    import numpy as np

    n_rows = len(rows)
    buf = bytearray(n_rows * expected_bytes)
    with memoryview(buf) as mv:
        off_b = 0
        for (raw_emb,) in rows:
            if raw_emb is None:
                raise RuntimeError("NULL embedding_f16 BLOB in chunks table.")
            if len(raw_emb) != expected_bytes:
                raise RuntimeError(f"Chunk embedding byte length mismatch: {len(raw_emb)} != {expected_bytes}")
            mv[off_b : off_b + expected_bytes] = raw_emb
            off_b += expected_bytes
    block_f32 = np.frombuffer(buf, dtype="<f2").reshape(n_rows, dim).astype(np.float32)
    block_norms = np.linalg.norm(block_f32, axis=1, keepdims=True)
    if np.any(block_norms <= 1e-12) or not np.all(np.isfinite(block_f32)):
        raise RuntimeError("Indexed float16 embeddings contain zero-norm or non-finite vectors")
    block_f32 /= block_norms
    return block_f32


def _block_top_k_tile(scores_q: NDArray[np.float32], k_blk: int) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
    import numpy as np

    nq_t, m = scores_q.shape
    if k_blk >= m:
        return np.broadcast_to(np.arange(m, dtype=np.int64), (nq_t, m)).copy(), scores_q
    idx_blk = np.argpartition(scores_q, m - k_blk, axis=1)[:, -k_blk:]
    sc_blk = np.take_along_axis(scores_q, idx_blk, axis=1)
    cuts = sc_blk.min(axis=1)
    tie_mask = (scores_q >= cuts[:, None]).sum(axis=1) > k_blk
    if np.any(tie_mask):
        cols = np.arange(m, dtype=np.int64)
        for qi in np.flatnonzero(tie_mask):
            row_sc = scores_q[qi]
            elig = np.flatnonzero(row_sc >= cuts[qi])
            order = elig[np.lexsort((cols[elig], -row_sc[elig]))[:k_blk]]
            idx_blk[qi], sc_blk[qi] = order, row_sc[order]
    return idx_blk, sc_blk


def _score_dpr_batched(
    conn: sqlite3.Connection,
    index: RetrievalIndex,
    q_vecs: NDArray[np.float32],
    pool_k: int,
    *,
    batch_size: int = 65_536,
    query_tile: int = 256,
) -> list[list[tuple[int, float]]]:
    """Stream normalized float16 DPR scoring across all chunks without full-matrix stacking."""
    import numpy as np

    n_q = int(q_vecs.shape[0])
    if n_q == 0 or index.size <= 0:
        return [[] for _ in range(n_q)]
    if isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    if isinstance(query_tile, bool) or query_tile <= 0:
        raise ValueError(f"query_tile must be a positive integer, got {query_tile!r}")

    dpr_k = min(index.size, pool_k)
    expected_bytes = index.dim * 2
    top_pos_all: NDArray[np.int64] | None = None
    top_sc_all: NDArray[np.float32] | None = None
    cur = conn.execute("SELECT embedding_f16 FROM chunks ORDER BY chunk_id ASC")
    off = 0
    while rows := cur.fetchmany(batch_size):
        m = len(rows)
        block_f32 = _decode_dpr_block(rows, index.dim, expected_bytes)
        k_blk = min(m, dpr_k)
        cand_pos = np.empty((n_q, k_blk), dtype=np.int64)
        cand_sc = np.empty((n_q, k_blk), dtype=np.float32)
        for q0 in range(0, n_q, query_tile):
            q1 = min(n_q, q0 + query_tile)
            idx_blk, sc_blk = _block_top_k_tile((block_f32 @ q_vecs[q0:q1].T).T, k_blk)
            cand_pos[q0:q1], cand_sc[q0:q1] = idx_blk + off, sc_blk
        if top_pos_all is None or top_sc_all is None:
            top_pos_all, top_sc_all = cand_pos, cand_sc
        else:
            m_pos, m_sc = np.concatenate((top_pos_all, cand_pos), axis=1), np.concatenate((top_sc_all, cand_sc), axis=1)
            if m_pos.shape[1] > dpr_k:
                top_pos_all = np.empty((n_q, dpr_k), dtype=np.int64)
                top_sc_all = np.empty((n_q, dpr_k), dtype=np.float32)
                for qi in range(n_q):
                    order = np.lexsort((m_pos[qi], -m_sc[qi]))[:dpr_k]
                    top_pos_all[qi], top_sc_all[qi] = m_pos[qi, order], m_sc[qi, order]
            else:
                top_pos_all, top_sc_all = m_pos, m_sc
        off += m
    if off != index.size:
        raise RuntimeError(f"Chunk embedding row count mismatch: {off} != {index.size}")
    assert top_pos_all is not None and top_sc_all is not None
    top_cids = index.chunk_ids[top_pos_all]
    out: list[list[tuple[int, float]]] = []
    for qi in range(n_q):
        order = np.lexsort((top_pos_all[qi], -top_sc_all[qi]))
        out.append(list(zip(top_cids[qi, order].tolist(), top_sc_all[qi, order].tolist(), strict=True)))
    return out


def _score_bm25_query(
    conn: sqlite3.Connection,
    index: RetrievalIndex,
    query_text: str,
    pool_k: int,
) -> list[tuple[int, float]]:
    """Score non-wiki chunks against `chunk_fts` via unicode61 OR query and FTS5 `bm25(chunk_fts)`."""
    if pool_k <= 0 or index.size <= 0:
        return []
    from yaw.retrieval import fts_quote, norm_entity_text, normalize_fts_unicode61, u61_vocab_key

    toks = list(
        dict.fromkeys(
            u61_vocab_key(t) for t in _U61_TOK_RE.findall(normalize_fts_unicode61(norm_entity_text(query_text)))
        )
    )
    if not toks:
        return []
    expr = " OR ".join(fts_quote(tok) for tok in toks)
    rows = conn.execute(
        "SELECT rowid, bm25(chunk_fts) FROM chunk_fts WHERE chunk_fts MATCH ? "
        "ORDER BY bm25(chunk_fts) ASC, rowid ASC LIMIT ?",
        (expr, max(pool_k * 4, 256)),
    ).fetchall()
    out: list[tuple[int, float]] = []
    for raw_cid, raw_sc in rows:
        cid = int(raw_cid)
        pos = index.pos_of(cid)
        if pos is None or yc.is_wiki_rel_path(index.rel_path_at(pos)):
            continue
        out.append((cid, float(raw_sc)))
        if len(out) >= pool_k:
            break
    return out


def _fuse_rrf_rankings(
    dpr_ranked: Sequence[tuple[int, float]],
    bm25_ranked: Sequence[tuple[int, float]],
    *,
    k_rrf: int = 60,
    pool_k: int = 80,
) -> list[tuple[int, float]]:
    """Fuse DPR and BM25 rankings with Reciprocal Rank Fusion (`1 / (k_rrf + rank)`) and `(-score, cid)` ties."""
    if isinstance(k_rrf, bool) or k_rrf < 0:
        raise ValueError(f"k_rrf must be a non-negative integer, got {k_rrf!r}")
    if pool_k <= 0:
        return []
    scores: dict[int, float] = {}
    for ranked in (dpr_ranked[:pool_k], bm25_ranked[:pool_k]):
        for rank, (cid, _sc) in enumerate(ranked, start=1):
            cid_int = int(cid)
            scores[cid_int] = scores.get(cid_int, 0.0) + 1.0 / (k_rrf + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:pool_k]


def _mean_recalls(lists: Mapping[str, list[float]]) -> dict[str, float]:
    return {f"Recall{k}": round(sum(vals) / len(vals), 4) if vals else 0.0 for k, vals in lists.items()}


def _assemble_benchmark_metrics(
    dataset: str,
    records: Sequence[Mapping[str, Any]],
    ret_lists: Mapping[str, list[float]],
    dpr_lists: Mapping[str, list[float]],
    qa_metrics: dict[str, Any] | None,
    *,
    has_gold_docs: bool,
    active_queries: int,
    rrf_lists: Mapping[str, list[float]] | None = None,
) -> dict[str, Any]:
    fallback_count = len(records) - active_queries
    hipporag_ret = _mean_recalls(ret_lists) if has_gold_docs else {}
    dpr_ret = _mean_recalls(dpr_lists) if has_gold_docs else {}
    rrf_ret = _mean_recalls(rrf_lists) if (has_gold_docs and rrf_lists is not None and any(rrf_lists.values())) else {}
    metrics: dict[str, Any] = {
        "hipporag": {"retrieval": hipporag_ret, "qa": qa_metrics},
        "standard_dpr": {"retrieval": dpr_ret, "qa": None},
        "hybrid_rrf": {"retrieval": rrf_ret, "qa": None},
        "delta_vs_dpr": {k: round(hipporag_ret[k] - dpr_ret[k], 4) for k in hipporag_ret} if has_gold_docs else {},
        "delta_vs_rrf": {k: round(hipporag_ret[k] - rrf_ret[k], 4) for k in hipporag_ret} if rrf_ret else {},
        "recognition_memory": {
            "queries_with_graph_seeds": active_queries,
            "dpr_fallback_count": fallback_count,
            "dpr_fallback_rate": round(fallback_count / len(records), 4) if records else 0.0,
        },
    }
    ds_baselines = BASELINES.get(dataset, {})
    if isinstance(mp := ds_baselines.get("monkeypatched_hipporag"), dict):
        metrics["monkeypatched_hipporag_baseline"] = mp
        src_vals = {
            **{k: hipporag_ret.get(k) for k in ("Recall@1", "Recall@2", "Recall@5")},
            **({k: qa_metrics.get(k) for k in ("ExactMatch", "F1")} if qa_metrics is not None else {}),
        }
        deltas: dict[str, float | None] = {}
        for k in ("Recall@1", "Recall@2", "Recall@5", "ExactMatch", "F1"):
            sv, mv = src_vals.get(k), mp.get(k)
            deltas[k] = round(float(sv) - float(mv), 4) if sv is not None and mv is not None else None
        metrics["delta_vs_monkeypatched_hipporag"] = deltas
    if paper_baselines := {k: v for k, v in ds_baselines.items() if k != "monkeypatched_hipporag"}:
        metrics["paper_baselines"] = paper_baselines
    return metrics


def _query_graph_counts(conn: sqlite3.Connection, index: RetrievalIndex) -> dict[str, int]:
    n_docs, n_wiki = (
        conn.execute(
            "SELECT COUNT(DISTINCT CASE WHEN rel_path NOT LIKE 'wiki:%' THEN rel_path END), "
            "COUNT(DISTINCT CASE WHEN rel_path LIKE 'wiki:%' THEN rel_path END) FROM chunks"
        ).fetchone()
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks'").fetchone()
        else (0, 0)
    )
    return {
        "num_passage_nodes": index.size,
        "num_indexed_docs": int(n_docs),
        "num_wiki_docs": int(n_wiki),
        "num_entity_nodes": index.num_pmi_terms,
        "num_edges": index.num_citation_edges,
    }


def _sum_tracked_usage(totals_by_lm: Any) -> tuple[int, int, int]:
    if not isinstance(totals_by_lm, Mapping):
        return 0, 0, 0
    p_sum = c_sum = t_sum = 0
    for usage in totals_by_lm.values():
        if isinstance(usage, Mapping):
            p = int(usage.get("prompt_tokens") or 0)
            c = int(usage.get("completion_tokens") or 0)
            p_sum, c_sum, t_sum = p_sum + p, c_sum + c, t_sum + int(usage.get("total_tokens") or (p + c))
    return p_sum, c_sum, t_sum


def _load_resumed_records(
    resume_path: Path | None, queries: Sequence[str], *, include_qa: bool
) -> dict[int, dict[str, Any]]:
    if resume_path is None or not resume_path.is_file():
        return {}
    loaded: dict[int, dict[str, Any]] = {}
    for line_no, raw in enumerate(resume_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not (stripped := raw.strip()):
            continue
        rec = json.loads(stripped)
        if not isinstance(rec, dict):
            raise ValueError(f"Resume checkpoint {resume_path}:{line_no} must be a JSON object")
        q_idx = rec.get("query_index")
        if isinstance(q_idx, bool) or not isinstance(q_idx, int) or not (0 <= q_idx < len(queries)):
            raise ValueError(f"Resume checkpoint {resume_path}:{line_no} has invalid query_index={q_idx!r}")
        if rec.get("question") != queries[q_idx]:
            raise ValueError(f"Resume checkpoint {resume_path}:{line_no} question mismatch for query_index={q_idx}")
        if include_qa and (rec.get("exact_match") is None or "total_tokens" not in rec):
            raise ValueError(f"Resume checkpoint {resume_path}:{line_no} is missing QA fields for eval mode")
        loaded[q_idx] = rec
    return loaded


def _score_passage_recall(g_norm: list[list[str]], passages: Sequence[str]) -> dict[str, float]:
    _, per = yds.score_retrieval_recalls(g_norm, [[p.strip() for p in passages]], k_list=_RECALL_KS)
    return {f"@{k}": round(float(per[0][f"Recall@{k}"]), 4) for k in _RECALL_KS}


def _score_single_query_recall(
    gold: Sequence[str] | None,
    ret_passages: Sequence[str],
    dpr_passages: Sequence[str],
    rrf_passages: Sequence[str] = (),
) -> tuple[dict[str, float] | None, dict[str, float] | None, dict[str, float] | None]:
    if gold is None:
        return None, None, None
    g_norm = [[d.strip() for d in gold]]
    return (
        _score_passage_recall(g_norm, ret_passages),
        _score_passage_recall(g_norm, dpr_passages),
        _score_passage_recall(g_norm, rrf_passages),
    )


def _validate_passes(passes: int) -> int:
    if isinstance(passes, bool) or not isinstance(passes, int) or passes < 1:
        raise ValueError(f"passes must be an integer >= 1, got {passes!r}")
    return passes


def _resolve_resume_path(resume_dir: Path | None, dataset: str, pass_idx: int, passes: int) -> Path | None:
    if resume_dir is None:
        return None
    suffix = f"{dataset}_records.jsonl" if passes == 1 else f"{dataset}_pass{pass_idx}_records.jsonl"
    return Path(resume_dir) / suffix


async def _embed_pending_queries(active_embed: EmbedFn, pending_texts: list[str]) -> NDArray[np.float32]:
    from yaw.pipeline import OpenAIBatchEmbedder
    from yaw.retrieval import normalize_embedding_batch

    if isinstance(active_embed, OpenAIBatchEmbedder):
        return await active_embed.acall(pending_texts)
    return normalize_embedding_batch(await asyncio.to_thread(active_embed, pending_texts), label="Embedder")


def _hydrate_nonwiki_passages(
    index: RetrievalIndex,
    ranked: Sequence[tuple[int, float]],
    corpus_dir: Path,
    *,
    conn: sqlite3.Connection,
    wiki_root: Path | None,
    file_cache: FileCache,
    ptr_by_pos: Mapping[int, ChunkPointer],
) -> list[str]:
    from yaw.retrieval import hydrate_ranked_passages

    return [
        hp.text
        for hp in hydrate_ranked_passages(
            index,
            ranked,
            corpus_dir,
            conn=conn,
            top_k=RETRIEVAL_TOP_K,
            include_island=True,
            wiki_root=wiki_root,
            file_cache=file_cache,
            ptr_by_pos=ptr_by_pos,
        )
        if not hp.stale_on_disk and not yc.is_wiki_rel_path(hp.pointer.rel_posix_path)
    ]


def _prepare_pass_dpr_and_graph(
    db_path: Path,
    index: RetrievalIndex,
    corpus_dir: Path,
    wiki_root: Path | None,
    pending_vecs: NDArray[np.float32] | None,
    pending_queries: Sequence[str],
) -> tuple[dict[str, int], list[list[str]], list[list[str]]]:
    from yaw.retrieval import fetch_chunk_pointers, open_readonly_db, recall_pool_k, snapshot_tx

    n_q = 0 if pending_vecs is None else int(pending_vecs.shape[0])
    if len(pending_queries) != n_q:
        raise ValueError(f"pending_queries length ({len(pending_queries)}) != pending_vecs rows ({n_q})")
    with contextlib.closing(open_readonly_db(db_path)) as conn, snapshot_tx(conn, require_fts=True):
        graph_info = _query_graph_counts(conn, index)
        if pending_vecs is None or n_q == 0:
            return graph_info, [], []
        pool_k = recall_pool_k(RETRIEVAL_TOP_K)
        dpr_ranked_all = _score_dpr_batched(conn, index, pending_vecs, pool_k)
        rrf_ranked_all = [
            _fuse_rrf_rankings(
                dpr_ranked,
                _score_bm25_query(conn, index, pending_queries[qi], pool_k),
                k_rrf=60,
                pool_k=pool_k,
            )
            for qi, dpr_ranked in enumerate(dpr_ranked_all)
        ]
        needed_pos = [
            pos
            for ranked in (*dpr_ranked_all, *rrf_ranked_all)
            for cid, _ in ranked
            if (pos := index.pos_of(cid)) is not None
        ]
        ptr_by_pos = fetch_chunk_pointers(conn, index, needed_pos, strict=False)
        file_cache: FileCache = {}
        dpr_passages_all = [
            _hydrate_nonwiki_passages(
                index, r, corpus_dir, conn=conn, wiki_root=wiki_root, file_cache=file_cache, ptr_by_pos=ptr_by_pos
            )
            for r in dpr_ranked_all
        ]
        rrf_passages_all = [
            _hydrate_nonwiki_passages(
                index, r, corpus_dir, conn=conn, wiki_root=wiki_root, file_cache=file_cache, ptr_by_pos=ptr_by_pos
            )
            for r in rrf_ranked_all
        ]
        return graph_info, dpr_passages_all, rrf_passages_all


async def _arun_single_query(
    rt: YawRuntime,
    q_idx: int,
    query: str,
    gold_doc: Sequence[str] | None,
    gold_answer: Sequence[str],
    dpr_passages: Sequence[str],
    include_qa: bool,
    compiled_path: Path | None,
    allow_scout: bool,
    rrf_passages: Sequence[str] = (),
) -> dict[str, Any]:
    from yaw.runtime import arecall_payload

    t_q0 = perf_counter()
    rec_payload = await arecall_payload(rt, query, top_k=RETRIEVAL_TOP_K, allow_scout=allow_scout, include_wiki=False)
    retrieval_elapsed = perf_counter() - t_q0
    results = rec_payload.get("results") or ()
    ret_passages = [
        str(item["text"])
        for item in results
        if not item.get("stale") and not str(item.get("source", {}).get("rel_posix_path", "")).startswith("wiki:")
    ]
    recall_map, dpr_recall_map, rrf_recall_map = _score_single_query_recall(
        gold_doc, ret_passages, dpr_passages, rrf_passages
    )
    record: dict[str, Any] = {
        "query_index": q_idx,
        "question": query,
        "answer": "",
        "gold_answers": list(gold_answer),
        "gold_docs": list(gold_doc) if gold_doc is not None else None,
        "qa_evidence": ret_passages[:QA_TOP_K],
        "dpr_evidence": list(dpr_passages[:QA_TOP_K]),
        "recall": recall_map,
        "dpr_recall": dpr_recall_map,
        "rrf_recall": rrf_recall_map,
        "retrieved_chunk_ids": [int(item["chunk_id"]) for item in results],
        "exact_match": None,
        "f1": None,
        "retrieval_seconds": round(retrieval_elapsed, 4),
        "qa_seconds": 0.0,
    }
    if include_qa:
        import dspy

        from yaw.qa import aask_runtime

        t_qa0 = perf_counter()
        with dspy.track_usage() as usage_tracker:
            qa_res = await aask_runtime(rt, query, artifact_path=compiled_path, allow_scout=allow_scout)
        qa_elapsed = perf_counter() - t_qa0
        p_tok, c_tok, t_tok = _sum_tracked_usage(usage_tracker.get_total_tokens())
        answer = clean_qa_answer(yc.strip_inline_citations(qa_res.answer))
        em_val, f1_val = yds.compute_qa_em_f1(answer, list(gold_answer))
        record.update(
            answer=answer,
            exact_match=float(em_val),
            f1=float(f1_val),
            qa_seconds=round(qa_elapsed, 4),
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            turns=int(qa_res.turns),
        )
    return record


async def _run_benchmark_pass(
    *,
    rt: YawRuntime,
    dataset: str,
    queries: Sequence[str],
    gold_docs: list[list[str]] | None,
    gold_answers: list[list[str]],
    idx_cfg: YawConfig,
    active_embed: EmbedFn,
    include_qa: bool,
    compiled_path: Path | None,
    allow_scout: bool,
    resume_path: Path | None,
) -> tuple[list[dict[str, Any]], dict[str, int], float]:
    from yaw.runtime import get_retrieval_index

    assert idx_cfg.db_path is not None and idx_cfg.corpus_root is not None
    completed_by_idx = _load_resumed_records(resume_path, queries, include_qa=include_qa)
    pending_indices = [q_idx for q_idx in range(len(queries)) if q_idx not in completed_by_idx]
    eval_start = perf_counter()
    index = get_retrieval_index(rt)
    raw_pending_q = [queries[i] for i in pending_indices]
    pending_q = [yc.format_query_for_embedding(q, task_mode=idx_cfg.embedding_task_mode) for q in raw_pending_q]
    pending_vecs = await _embed_pending_queries(active_embed, pending_q) if pending_q else None
    graph_info, dpr_passages_all, rrf_passages_all = await asyncio.to_thread(
        _prepare_pass_dpr_and_graph,
        idx_cfg.db_path,
        index,
        idx_cfg.corpus_root,
        idx_cfg.wiki_root,
        pending_vecs,
        raw_pending_q,
    )
    if pending_indices:
        total_queries = len(queries)
        if resume_path is not None:
            resume_path.parent.mkdir(parents=True, exist_ok=True)
        with (
            resume_path.open("a", encoding="utf-8", newline="\n")
            if resume_path is not None
            else contextlib.nullcontext() as resume_fh
        ):
            for vec_pos, q_idx in enumerate(pending_indices):
                gd_q = gold_docs[q_idx] if gold_docs is not None else None
                record = await _arun_single_query(
                    rt,
                    q_idx,
                    queries[q_idx],
                    gd_q,
                    gold_answers[q_idx],
                    dpr_passages_all[vec_pos],
                    include_qa,
                    compiled_path,
                    allow_scout,
                    rrf_passages=rrf_passages_all[vec_pos],
                )
                completed_by_idx[q_idx] = record
                if resume_fh is not None:
                    resume_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                    resume_fh.flush()
                if (q_idx + 1) % 5 == 0 or (q_idx + 1) == total_queries:
                    print(
                        f"[Native YAW] [{dataset}] Query {q_idx + 1}/{total_queries} completed "
                        f"(retrieval={record['retrieval_seconds']:.2f}s, qa={record['qa_seconds']:.2f}s)",
                        flush=True,
                    )
    return [completed_by_idx[i] for i in range(len(queries))], graph_info, round(perf_counter() - eval_start, 2)


def _compute_pass_delta(first_pass: Mapping[str, Any], final_pass: Mapping[str, Any]) -> dict[str, float | int | None]:
    r0, r1 = first_pass.get("retrieval", {}), final_pass.get("retrieval", {})
    q0, q1 = first_pass.get("qa"), final_pass.get("qa")
    qa_delta = (
        {k: round(float(q1[k]) - float(q0[k]), 4) for k in ("ExactMatch", "F1")}
        if isinstance(q0, Mapping) and isinstance(q1, Mapping)
        else {"ExactMatch": None, "F1": None}
    )
    return {
        **{
            k: (round(float(r1[k]) - float(r0[k]), 4) if k in r1 and k in r0 else None)
            for k in ("Recall@1", "Recall@2", "Recall@5")
        },
        **qa_delta,
        "num_wiki_docs": int(final_pass["graph"]["num_wiki_docs"]) - int(first_pass["graph"]["num_wiki_docs"]),
    }


def _build_qa_metrics(records: Sequence[Mapping[str, Any]], include_qa: bool) -> dict[str, Any] | None:
    if not include_qa:
        return None
    em_sum = f1_sum = 0.0
    turns_sum = tot_tok = p_tok = c_tok = 0
    for r in records:
        em_sum += float(r["exact_match"])
        f1_sum += float(r["f1"])
        turns_sum += int(r.get("turns", 0))
        tot_tok += int(r.get("total_tokens", 0))
        p_tok += int(r.get("prompt_tokens", 0))
        c_tok += int(r.get("completion_tokens", 0))
    denom = max(1, len(records))
    return {
        "ExactMatch": round(em_sum / denom, 4),
        "F1": round(f1_sum / denom, 4),
        "total_episode_tokens": tot_tok,
        "total_prompt_tokens": p_tok,
        "total_completion_tokens": c_tok,
        "mean_turns": round(turns_sum / denom, 4),
    }


def _collect_records_recall(
    records: Sequence[Mapping[str, Any]], has_gold_docs: bool
) -> tuple[dict[str, list[float]], dict[str, list[float]], dict[str, list[float]]]:
    ret: dict[str, list[float]] = {f"@{k}": [] for k in _RECALL_KS}
    dpr: dict[str, list[float]] = {f"@{k}": [] for k in _RECALL_KS}
    rrf: dict[str, list[float]] = {f"@{k}": [] for k in _RECALL_KS}
    if not has_gold_docs:
        return ret, dpr, rrf
    has_rrf = bool(records) and all(isinstance(r.get("rrf_recall"), Mapping) for r in records)
    for r in records:
        rec_map, dpr_map = r["recall"], r["dpr_recall"]
        rrf_map = r["rrf_recall"] if has_rrf else None
        for k in _RECALL_KS:
            key = f"@{k}"
            ret[key].append(float(rec_map[key]))
            dpr[key].append(float(dpr_map[key]))
            if rrf_map is not None:
                rrf[key].append(float(rrf_map[key]))
    return ret, dpr, rrf


def run_yaw_benchmark(
    *,
    dataset: str,
    document_ids: Sequence[str],
    queries: Sequence[str],
    gold_docs: list[list[str]] | None,
    gold_answers: list[list[str]],
    config: YawConfig,
    include_qa: bool = True,
    compiled_program: str | Path | None = None,
    index_dir: Path,
    report: dict[str, Any],
    embed_fn: EmbedFn | None = None,
    lm: Any = None,
    bundle: DatasetBundle | None = None,
    resume_dir: Path | None = None,
    passes: int = 1,
    enable_scout: bool | None = None,
) -> dict[str, Any]:
    """Execute live benchmark over canonical `runtime_lifespan`, `arecall_payload`, and `aask_runtime`."""
    _validate_passes(passes)
    active_bundle = bundle if bundle is not None else yds.resolve_dataset_bundle(dataset, workspace_root=PROJECT_ROOT)
    selected_ids = (
        list(dict.fromkeys(document_ids)) if document_ids else [d.document_id for d in active_bundle.documents]
    )
    corpus_dir, slice_patterns = yds.resolve_slice_corpus_scope([(active_bundle, selected_ids)])
    num_docs = len(selected_ids)

    index_dir.mkdir(parents=True, exist_ok=True)
    db_path = index_dir / "yaw.db"
    eff_enable_scout = bool(enable_scout) if enable_scout is not None else (include_qa or passes > 1)
    eff_wiki_root = (
        Path(config.wiki_root).resolve()
        if config.wiki_root is not None
        else ((index_dir / "wiki").resolve() if (passes > 1 or enable_scout is True) else None)
    )
    if eff_wiki_root is not None:
        eff_wiki_root.mkdir(parents=True, exist_ok=True)
        report["wiki_root"] = str(eff_wiki_root)

    active_embed = embed_fn if embed_fn is not None else _default_embedder(config)
    idx_cfg = replace(
        config,
        db_path=db_path,
        corpus_root=corpus_dir,
        corpus_subpaths=(),
        included_patterns=slice_patterns,
        wiki_root=eff_wiki_root,
        state_dir=index_dir / "coco_lmdb",
        lock_path=index_dir / "yaw.db.lock",
    )
    compiled_path = Path(compiled_program) if compiled_program is not None and bool(compiled_program) else None
    scout_timeout: float | None = None
    pass_history: list[dict[str, Any]] = []

    async def _run_passes() -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, int], float]:
        from yaw.runtime import runtime_lifespan, wait_for_scout_idle

        t_boot0 = perf_counter()
        total_eval = 0.0
        async with runtime_lifespan(
            idx_cfg,
            live=True,
            wait_for_ready=True,
            ready_timeout=None,
            embed_fn=active_embed,
            lm=lm,
            enable_scout=eff_enable_scout,
        ) as rt:
            report["indexing_seconds"] = round(perf_counter() - t_boot0, 2)
            for pass_idx in range(1, passes + 1):
                pass_records, graph_info, pass_eval_secs = await _run_benchmark_pass(
                    rt=rt,
                    dataset=dataset,
                    queries=queries,
                    gold_docs=gold_docs,
                    gold_answers=gold_answers,
                    idx_cfg=idx_cfg,
                    active_embed=active_embed,
                    include_qa=include_qa,
                    compiled_path=compiled_path,
                    allow_scout=(eff_enable_scout and pass_idx < passes),
                    resume_path=_resolve_resume_path(resume_dir, dataset, pass_idx, passes),
                )
                ret_lists, dpr_lists, rrf_lists = _collect_records_recall(pass_records, gold_docs is not None)
                pass_metrics = _assemble_benchmark_metrics(
                    dataset,
                    pass_records,
                    ret_lists,
                    dpr_lists,
                    _build_qa_metrics(pass_records, include_qa),
                    has_gold_docs=gold_docs is not None,
                    active_queries=sum(1 for r in pass_records if r["retrieved_chunk_ids"]),
                    rrf_lists=rrf_lists,
                )
                pass_history.append(
                    {
                        "pass": pass_idx,
                        "retrieval": pass_metrics["hipporag"]["retrieval"],
                        "qa": pass_metrics["hipporag"]["qa"],
                        "standard_dpr": pass_metrics["standard_dpr"]["retrieval"],
                        "hybrid_rrf": pass_metrics["hybrid_rrf"]["retrieval"],
                        "graph": dict(graph_info),
                        "evaluation_seconds": pass_eval_secs,
                    }
                )
                total_eval = round(total_eval + pass_eval_secs, 2)
                if pass_idx == passes:
                    return pass_records, pass_metrics, graph_info, total_eval
                await wait_for_scout_idle(rt, timeout=scout_timeout)
        raise AssertionError("passes must be >= 1")

    final_records, final_metrics, final_graph, total_eval_seconds = asyncio.run(_run_passes())
    integrity_errors = check_benchmark_integrity(
        final_records, final_graph, expected_doc_count=num_docs, include_qa=include_qa
    )
    report.update(
        graph=final_graph,
        evaluation_seconds=total_eval_seconds,
        integrity={"passed": not integrity_errors, "errors": integrity_errors},
        evaluation_metrics=final_metrics,
        records=final_records,
    )
    if passes > 1:
        report["pass_history"] = pass_history
        report["pass_delta"] = _compute_pass_delta(pass_history[0], pass_history[-1])
        print("Pass Delta (Final - P1):", report["pass_delta"], flush=True)
    print_benchmark_summary(dataset, num_docs, final_records, final_metrics)
    return report


def main(
    dataset: str = "sample",
    max_queries: int | None = None,
    index_queries: int | None = None,
    full_corpus: bool = False,
    mode: str = "eval",
    query_offset: int = 0,
    compiled_program: str | None = None,
    qa_model: str | None = None,
    embedding_model: str | None = None,
    embedding_task_mode: str | None = None,
    fresh_index: bool = False,
    config_path: Path | str | None = None,
    wiki_root: Path | str | None = None,
    react_max_iters: int | None = None,
    resume_dir: Path | str | None = None,
    passes: int = 1,
    enable_scout: bool | None = None,
    disjoint: bool = False,
) -> dict[str, Any]:
    _validate_passes(passes)
    base_cfg = yc.load_config(config_path, workspace_override=PROJECT_ROOT if config_path is None else None)
    config = replace(
        base_cfg,
        wiki_root=wiki_root,
        raw_root=None,
        embedding_model=embedding_model if embedding_model is not None else base_cfg.embedding_model,
        qa_model=qa_model if qa_model is not None else base_cfg.qa_model,
        embedding_task_mode=embedding_task_mode if embedding_task_mode is not None else base_cfg.embedding_task_mode,
        react_max_iters=react_max_iters if react_max_iters is not None else base_cfg.react_max_iters,
    )
    include_qa = mode not in ("embeddings", "retrieval")
    bundle = yds.resolve_dataset_bundle(dataset, workspace_root=PROJECT_ROOT)
    exclude_indices = [i for p in yds.select_disjoint_dev_indices(bundle, 5, 1) for i in p] if disjoint else None
    docs, queries, gold_docs, gold_answers, embedding_probe_docs = yds.build_bundle_benchmark_slice(
        bundle,
        max_queries=max_queries,
        query_offset=query_offset,
        full_corpus=full_corpus,
        index_queries=index_queries,
        exclude_indices=exclude_indices,
    )
    num_docs = len(docs)
    started = perf_counter()
    root = PROJECT_ROOT / "outputs" / "benchmarks"
    root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix=f"run-{dataset}-", dir=root))
    slice_hash = hashlib.sha256("\n".join(docs).encode("utf-8")).hexdigest()[:10]
    cfg_hash = _config_sha256(config, provider=config.provider, base_url=config.base_url)[:10]
    idx_tag = f"{dataset}_d{num_docs}_{slice_hash}_{cfg_hash}"
    index_dir = run_dir / "index" if fresh_index else root / "indexes" / idx_tag
    yc.configure_logging(log_file=run_dir / "run.log", max_lines=500)
    report: dict[str, Any] = {
        "status": "running",
        "dataset": dataset,
        "engine": "yaw",
        "query_offset": query_offset,
        "num_queries": len(queries),
        "index_queries": index_queries,
        "num_docs": num_docs,
        "full_corpus": full_corpus,
        "disjoint": disjoint,
        "passes": passes,
        "enable_scout": enable_scout,
        "wiki_root": str(config.wiki_root) if config.wiki_root is not None else None,
        "embedding_model": config.embedding_model,
        "embedding_task_mode": config.embedding_task_mode,
        "qa_model": config.qa_model if include_qa else None,
        "max_output_tokens": config.max_output_tokens,
        "react_max_iters": config.react_max_iters,
        "config_fingerprint": benchmark_config_fingerprint(config),
        "base_url": config.base_url,
        "index_dir": str(index_dir),
        "run_dir": str(run_dir),
        "mode": mode,
    }
    print(
        f"\n[Native YAW] Benchmark run: {run_dir} (dataset={dataset}, queries={len(queries)}, docs={num_docs})",
        flush=True,
    )
    try:
        active_embed = _default_embedder(config)
        try:
            if mode in ("embeddings", "all"):
                report["embedding_probes"] = verify_embeddings(
                    active_embed, queries, embedding_probe_docs, task_mode=config.embedding_task_mode
                )
                if mode == "embeddings":
                    report["status"] = "passed"
                    return report
            result = run_yaw_benchmark(
                dataset=dataset,
                document_ids=docs,
                queries=queries,
                gold_docs=gold_docs,
                gold_answers=gold_answers,
                config=config,
                include_qa=include_qa,
                compiled_program=compiled_program,
                index_dir=index_dir,
                report=report,
                embed_fn=active_embed,
                bundle=bundle,
                passes=passes,
                enable_scout=enable_scout,
                resume_dir=Path(resume_dir) if resume_dir is not None else None,
            )
            report["status"] = "passed" if result["integrity"]["passed"] else "failed"
            if not result["integrity"]["passed"]:
                raise RuntimeError(f"Benchmark integrity failed: {result['integrity']['errors']}")
            return result
        finally:
            asyncio.run(active_embed.aclose())
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = yc.redact_secrets(f"{type(error).__name__}: {error}", config.api_key)
        raise
    finally:
        report["elapsed_seconds"] = round(perf_counter() - started, 2)
        yc.write_text_atomic(
            run_dir / "report.json", json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", newline="\n"
        )
        print(f"\n{report['status'].upper()}: {run_dir / 'report.json'}", flush=True)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add = parser.add_argument
    add("--dataset", choices=DATASETS, default="sample")
    add("--mode", choices=("eval", "retrieval", "all", "embeddings"), default="eval", help="Benchmark mode.")
    add("--embedding-task-mode", choices=sorted(yc.EMBEDDING_TASK_MODES))
    add("--query-offset", type=int, default=0, help="Starting index offset into dataset queries.")
    add("--passes", type=int, default=1, help="Number of sequential benchmark passes.")
    add("--enable-scout", action=argparse.BooleanOptionalAction, default=None, help="Override lazy wiki scout.")
    for flag in ("--qa-model", "--embedding-model", "--compiled-program"):
        add(flag)
    for flag in ("--config", "--wiki-root", "--resume-dir"):
        add(flag, type=Path)
    for flag in ("--max-queries", "--index-queries", "--react-max-iters"):
        add(flag, type=int)
    for flag in ("--full-corpus", "--fresh-index", "--disjoint"):
        add(flag, action="store_true")
    return parser


if __name__ == "__main__":
    ns = vars(_build_arg_parser().parse_args())
    ns["config_path"] = ns.pop("config")
    main(**ns)
