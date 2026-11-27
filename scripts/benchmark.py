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
import sqlite3
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any

import dspy
import numpy as np
from numpy.typing import NDArray

from scripts.evaluation import check_benchmark_integrity
from yaw.core import (
    EMBEDDING_TASK_MODES,
    EmbedFn,
    YawConfig,
    configure_logging,
    format_doc_for_embedding,
    format_query_for_embedding,
    load_config,
    redact_secrets,
    strip_inline_citations,
    write_text_atomic,
)
from yaw.datasets import (
    BASELINES,
    DATASET_REGISTRY,
    DATASETS,
    PINNED_COMMIT,
    DatasetBundle,
    build_benchmark_slice,
    build_bundle_benchmark_slice,
    compute_qa_em_f1,
    get_gold_answers,
    get_gold_docs,
    resolve_dataset_bundle,
    resolve_slice_corpus_scope,
    score_retrieval_recalls,
    select_disjoint_dev_indices,
)
from yaw.datasets import load_dataset_files as _datasets_load_dataset_files
from yaw.pipeline import DspyBatchEmbedder
from yaw.qa import aask_runtime
from yaw.retrieval import (
    RetrievalIndex,
    hydrate_ranked_passages,
    normalize_embedding_batch,
    open_readonly_db,
    recall_pool_k,
)
from yaw.runtime import YawRuntime, arecall_payload, get_retrieval_index, runtime_lifespan, wait_for_scout_idle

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


def _index_cache_fingerprint(cfg: YawConfig) -> str:
    """Return a deterministic SHA-256 fingerprint over index-affecting config fields only."""
    return _config_sha256(cfg, provider=cfg.provider, base_url=cfg.base_url)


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
    return _datasets_load_dataset_files(
        dataset_name, dataset_dir, max_queries=max_queries, include_corpus=include_corpus, project_root=PROJECT_ROOT
    )


def _split_doc_for_probe(doc: str) -> tuple[str, str]:
    if "\n" in doc:
        title, body = doc.split("\n", 1)
        return title.strip(), body
    return "", doc


def verify_embeddings(
    embed_fn: EmbedFn, queries: Sequence[str], docs: Sequence[str], *, task_mode: str = "distinct-titled"
) -> list[dict[str, Any]]:
    """Five repeats of batch, individual, and reversed inputs across all active formatted roles."""
    probe_queries = [str(q) for q in queries[:3]]
    probe_docs = [str(d) for d in docs[:3]]
    roles: list[tuple[str, list[str]]] = []
    if probe_queries:
        roles.append(("query", [format_query_for_embedding(q, task_mode=task_mode) for q in probe_queries]))
        if task_mode in ("distinct", "distinct-titled"):
            roles.append(("fact_query", [format_query_for_embedding(q, task_mode="fact") for q in probe_queries]))
    if probe_docs:
        untitle = [
            format_doc_for_embedding(d.split("\n", 1)[-1].replace("\n", " "), title="", task_mode="search")
            for d in probe_docs
        ]
        roles.append(("document", untitle))
        if task_mode in ("titled", "distinct-titled"):
            roles.append(
                (
                    "titled_document",
                    [
                        format_doc_for_embedding(b, title=t, task_mode=task_mode)
                        for t, b in (_split_doc_for_probe(d) for d in probe_docs)
                    ],
                )
            )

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
    print(
        f"\n{bar}\n=== Benchmark Summary [NATIVE YAW ENGINE]: {dataset} "
        f"({len(records)} queries, {num_docs} passages) ===\n{bar}"
    )
    print("Native YAW Retrieval:   ", metrics["hipporag"]["retrieval"])
    print("Standard DPR Retrieval: ", metrics["standard_dpr"]["retrieval"])
    if metrics["hipporag"]["qa"] is not None:
        print("Native YAW QA:          ", metrics["hipporag"]["qa"])
    print("Delta (YAW - DPR):      ", metrics["delta_vs_dpr"])
    print("Recognition Memory:     ", metrics["recognition_memory"])
    if "monkeypatched_hipporag_baseline" in metrics:
        print("Target 1 (Monkeypatched Baseline):", metrics["monkeypatched_hipporag_baseline"])
    if "paper_baselines" in metrics and "hipporag2_llama3.3_70b_nvembed_v2" in metrics["paper_baselines"]:
        print(
            "Target 2 (Paper Reference arXiv:2502.14802):",
            metrics["paper_baselines"]["hipporag2_llama3.3_70b_nvembed_v2"],
        )
    print(f"{bar}\n", flush=True)


def _decode_dpr_block(rows: Sequence[Any], dim: int, expected_bytes: int) -> NDArray[np.float32]:
    buf = bytearray()
    for (raw_emb,) in rows:
        if raw_emb is None:
            raise RuntimeError("NULL embedding_f16 BLOB in chunks table.")
        ebytes = bytes(raw_emb)
        if len(ebytes) != expected_bytes:
            raise RuntimeError(f"Chunk embedding byte length mismatch: {len(ebytes)} != {expected_bytes}")
        buf.extend(ebytes)
    block_f32 = np.frombuffer(buf, dtype="<f2").reshape(len(rows), dim).astype(np.float32)
    block_norms = np.linalg.norm(block_f32, axis=1, keepdims=True)
    if np.any(block_norms <= 1e-12) or not np.all(np.isfinite(block_f32)):
        raise RuntimeError("Indexed float16 embeddings contain zero-norm or non-finite vectors")
    block_f32 /= block_norms
    return block_f32


def _block_top_k_tile(scores_q: NDArray[np.float32], k_blk: int) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
    nq_t, m = scores_q.shape
    if k_blk >= m:
        return np.broadcast_to(np.arange(m, dtype=np.int64), (nq_t, m)).copy(), scores_q
    idx_blk = np.argpartition(-scores_q, k_blk - 1, axis=1)[:, :k_blk]
    sc_blk = np.take_along_axis(scores_q, idx_blk, axis=1)
    cuts = sc_blk.min(axis=1)
    tie_mask = (scores_q >= cuts[:, None]).sum(axis=1) > k_blk
    if np.any(tie_mask):
        cols = np.arange(m, dtype=np.int64)
        for qi in np.flatnonzero(tie_mask):
            row_sc = scores_q[qi]
            elig = np.flatnonzero(row_sc >= cuts[qi])
            order = elig[np.lexsort((cols[elig], -row_sc[elig]))[:k_blk]]
            idx_blk[qi] = order
            sc_blk[qi] = row_sc[order]
    return idx_blk, sc_blk


def _merge_dpr_top_k(
    top_pos_all: NDArray[np.int64],
    top_sc_all: NDArray[np.float32],
    cand_pos: NDArray[np.int64],
    cand_sc: NDArray[np.float32],
    dpr_k: int,
) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
    merged_pos = np.concatenate((top_pos_all, cand_pos), axis=1)
    merged_sc = np.concatenate((top_sc_all, cand_sc), axis=1)
    if merged_pos.shape[1] <= dpr_k:
        return merged_pos, merged_sc
    n_q = merged_pos.shape[0]
    keep_pos = np.empty((n_q, dpr_k), dtype=np.int64)
    keep_sc = np.empty((n_q, dpr_k), dtype=np.float32)
    for qi in range(n_q):
        order = np.lexsort((merged_pos[qi], -merged_sc[qi]))[:dpr_k]
        keep_pos[qi] = merged_pos[qi, order]
        keep_sc[qi] = merged_sc[qi, order]
    return keep_pos, keep_sc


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
    n_q = int(q_vecs.shape[0])
    if n_q == 0 or index.size <= 0:
        return [[] for _ in range(n_q)]
    if isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    if isinstance(query_tile, bool) or query_tile <= 0:
        raise ValueError(f"query_tile must be a positive integer, got {query_tile!r}")

    dpr_k = min(index.size, pool_k)
    expected_bytes = index.dim * 2
    top_pos_all = np.empty((n_q, 0), dtype=np.int64)
    top_sc_all = np.full((n_q, 0), -np.inf, dtype=np.float32)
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
        top_pos_all, top_sc_all = _merge_dpr_top_k(top_pos_all, top_sc_all, cand_pos, cand_sc, dpr_k)
        off += m
    if off != index.size:
        raise RuntimeError(f"Chunk embedding row count mismatch: {off} != {index.size}")
    out: list[list[tuple[int, float]]] = []
    for qi in range(n_q):
        order = np.lexsort((top_pos_all[qi], -top_sc_all[qi]))
        out.append([(int(index.chunk_ids[int(top_pos_all[qi, j])]), float(top_sc_all[qi, j])) for j in order])
    return out


def _mean_recalls(lists: Mapping[str, list[float]]) -> dict[str, float]:
    return {f"Recall{k}": round(float(np.mean(vals)), 4) if vals else 0.0 for k, vals in lists.items()}


def _assemble_benchmark_metrics(
    dataset: str,
    records: Sequence[Mapping[str, Any]],
    ret_lists: Mapping[str, list[float]],
    dpr_lists: Mapping[str, list[float]],
    qa_metrics: dict[str, Any] | None,
    *,
    has_gold_docs: bool,
    active_queries: int,
) -> dict[str, Any]:
    fallback_count = len(records) - active_queries
    hipporag_ret = _mean_recalls(ret_lists) if has_gold_docs else {}
    dpr_ret = _mean_recalls(dpr_lists) if has_gold_docs else {}
    metrics: dict[str, Any] = {
        "hipporag": {"retrieval": hipporag_ret, "qa": qa_metrics},
        "standard_dpr": {"retrieval": dpr_ret, "qa": None},
        "delta_vs_dpr": {k: round(hipporag_ret[k] - dpr_ret[k], 4) for k in hipporag_ret} if has_gold_docs else {},
        "recognition_memory": {
            "queries_with_graph_seeds": active_queries,
            "dpr_fallback_count": fallback_count,
            "dpr_fallback_rate": round(fallback_count / len(records), 4) if records else 0.0,
        },
    }
    ds_baselines = BASELINES.get(dataset, {})
    if isinstance(mp := ds_baselines.get("monkeypatched_hipporag"), dict):
        metrics["monkeypatched_hipporag_baseline"] = mp
        metrics["delta_vs_monkeypatched_hipporag"] = {
            **{
                k: (round(hipporag_ret[k] - float(mp[k]), 4) if k in hipporag_ret and mp.get(k) is not None else None)
                for k in ("Recall@1", "Recall@2", "Recall@5")
            },
            **{
                k: (
                    round(float(qa_metrics[k]) - float(mp[k]), 4)
                    if qa_metrics is not None and mp.get(k) is not None
                    else None
                )
                for k in ("ExactMatch", "F1")
            },
        }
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


def _score_single_query_recall(
    gold: Sequence[str] | None, ret_passages: Sequence[str], dpr_passages: Sequence[str]
) -> tuple[dict[str, float] | None, dict[str, float] | None]:
    if gold is None:
        return None, None
    g_norm = [[d.strip() for d in gold]]
    _, r_per = score_retrieval_recalls(g_norm, [[p.strip() for p in ret_passages]], k_list=_RECALL_KS)
    _, d_per = score_retrieval_recalls(g_norm, [[p.strip() for p in dpr_passages]], k_list=_RECALL_KS)
    return (
        {f"@{k}": round(float(r_per[0][f"Recall@{k}"]), 4) for k in _RECALL_KS},
        {f"@{k}": round(float(d_per[0][f"Recall@{k}"]), 4) for k in _RECALL_KS},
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
    if isinstance(active_embed, DspyBatchEmbedder):
        return await active_embed.acall(pending_texts)
    return normalize_embedding_batch(await asyncio.to_thread(active_embed, pending_texts), label="Embedder")


def _prepare_pass_dpr_and_graph(
    db_path: Path,
    index: RetrievalIndex,
    corpus_dir: Path,
    wiki_root: Path | None,
    pending_vecs: NDArray[np.float32] | None,
) -> tuple[dict[str, int], list[list[str]]]:
    with contextlib.closing(open_readonly_db(db_path)) as conn:
        graph_info = _query_graph_counts(conn, index)
        if pending_vecs is None or int(pending_vecs.shape[0]) == 0:
            return graph_info, []
        dpr_ranked_all = _score_dpr_batched(conn, index, pending_vecs, recall_pool_k(RETRIEVAL_TOP_K))
        dpr_passages_all = [
            [
                hp.text
                for hp in hydrate_ranked_passages(
                    index,
                    dpr_ranked,
                    corpus_dir,
                    conn=conn,
                    top_k=RETRIEVAL_TOP_K,
                    include_island=True,
                    wiki_root=wiki_root,
                )
                if not hp.stale_on_disk and not hp.pointer.rel_posix_path.startswith("wiki:")
            ]
            for dpr_ranked in dpr_ranked_all
        ]
        return graph_info, dpr_passages_all


async def _arun_single_query(
    *,
    rt: YawRuntime,
    q_idx: int,
    query: str,
    gold_doc: Sequence[str] | None,
    gold_answer: Sequence[str],
    dpr_passages: Sequence[str],
    include_qa: bool,
    compiled_path: Path | None,
    allow_scout: bool,
) -> dict[str, Any]:
    t_q0 = perf_counter()
    rec_payload = await arecall_payload(rt, query, top_k=RETRIEVAL_TOP_K, allow_scout=allow_scout)
    retrieval_elapsed = perf_counter() - t_q0
    results = rec_payload.get("results") or ()
    ret_passages = [
        str(item["text"])
        for item in results
        if not item.get("stale") and not str(item.get("source", {}).get("rel_posix_path", "")).startswith("wiki:")
    ]
    recall_map, dpr_recall_map = _score_single_query_recall(gold_doc, ret_passages, dpr_passages)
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
        "retrieved_chunk_ids": [int(item["chunk_id"]) for item in results],
        "exact_match": None,
        "f1": None,
        "retrieval_seconds": round(retrieval_elapsed, 4),
        "qa_seconds": 0.0,
    }
    if include_qa:
        t_qa0 = perf_counter()
        with dspy.track_usage() as usage_tracker:
            qa_res = await aask_runtime(rt, query, artifact_path=compiled_path, allow_scout=allow_scout)
        qa_elapsed = perf_counter() - t_qa0
        p_tok, c_tok, t_tok = _sum_tracked_usage(usage_tracker.get_total_tokens())
        answer = clean_qa_answer(strip_inline_citations(qa_res.answer))
        em_val, f1_val = compute_qa_em_f1(answer, list(gold_answer))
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
    db_path: Path,
    corpus_dir: Path,
    wiki_root: Path | None,
    task_mode: str,
    active_embed: EmbedFn,
    include_qa: bool,
    compiled_path: Path | None,
    allow_scout: bool,
    resume_path: Path | None,
) -> tuple[list[dict[str, Any]], dict[str, int], float]:
    completed_by_idx = _load_resumed_records(resume_path, queries, include_qa=include_qa)
    pending_indices = [q_idx for q_idx in range(len(queries)) if q_idx not in completed_by_idx]
    eval_start = perf_counter()
    index = get_retrieval_index(rt)
    pending_vecs = (
        await _embed_pending_queries(
            active_embed, [format_query_for_embedding(queries[i], task_mode=task_mode) for i in pending_indices]
        )
        if pending_indices
        else None
    )
    graph_info, dpr_passages_all = await asyncio.to_thread(
        _prepare_pass_dpr_and_graph, db_path, index, corpus_dir, wiki_root, pending_vecs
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
                record = await _arun_single_query(
                    rt=rt,
                    q_idx=q_idx,
                    query=queries[q_idx],
                    gold_doc=gold_docs[q_idx] if gold_docs is not None else None,
                    gold_answer=gold_answers[q_idx],
                    dpr_passages=dpr_passages_all[vec_pos],
                    include_qa=include_qa,
                    compiled_path=compiled_path,
                    allow_scout=allow_scout,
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
    em_vals = [float(r["exact_match"]) for r in records]
    f1_vals = [float(r["f1"]) for r in records]
    turns_vals = [int(r.get("turns", 0)) for r in records]
    return {
        "ExactMatch": round(float(np.mean(em_vals)), 4) if em_vals else 0.0,
        "F1": round(float(np.mean(f1_vals)), 4) if f1_vals else 0.0,
        "total_episode_tokens": sum(int(r.get("total_tokens", 0)) for r in records),
        "total_prompt_tokens": sum(int(r.get("prompt_tokens", 0)) for r in records),
        "total_completion_tokens": sum(int(r.get("completion_tokens", 0)) for r in records),
        "mean_turns": round(float(np.mean(turns_vals)), 4) if turns_vals else 0.0,
    }


def _collect_records_recall(
    records: Sequence[Mapping[str, Any]], has_gold_docs: bool
) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    if not has_gold_docs:
        return {f"@{k}": [] for k in _RECALL_KS}, {f"@{k}": [] for k in _RECALL_KS}
    return (
        {f"@{k}": [float(r["recall"][f"@{k}"]) for r in records] for k in _RECALL_KS},
        {f"@{k}": [float(r["dpr_recall"][f"@{k}"]) for r in records] for k in _RECALL_KS},
    )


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
    active_bundle = bundle if bundle is not None else resolve_dataset_bundle(dataset, workspace_root=PROJECT_ROOT)
    selected_ids = (
        list(dict.fromkeys(document_ids)) if document_ids else [d.document_id for d in active_bundle.documents]
    )
    corpus_dir, slice_patterns = resolve_slice_corpus_scope([(active_bundle, selected_ids)])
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

    active_embed = embed_fn or DspyBatchEmbedder(config)
    idx_cfg = replace(
        config,
        db_path=db_path,
        corpus_root=corpus_dir,
        included_patterns=slice_patterns,
        wiki_root=eff_wiki_root,
        state_dir=index_dir / "coco_lmdb",
        lock_path=index_dir / "yaw.db.lock",
    )
    compiled_path = Path(compiled_program) if compiled_program is not None and bool(compiled_program) else None
    scout_timeout = max(60.0, 15.0 * max(1, len(queries)))
    pass_history: list[dict[str, Any]] = []
    final_records: list[dict[str, Any]] = []
    final_metrics: dict[str, Any] = {}
    final_graph: dict[str, int] = {}
    total_eval_seconds = 0.0

    async def _run_passes() -> None:
        nonlocal final_records, final_metrics, final_graph, total_eval_seconds
        t_boot0 = perf_counter()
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
                    db_path=db_path,
                    corpus_dir=corpus_dir,
                    wiki_root=eff_wiki_root,
                    task_mode=config.embedding_task_mode,
                    active_embed=active_embed,
                    include_qa=include_qa,
                    compiled_path=compiled_path,
                    allow_scout=eff_enable_scout,
                    resume_path=_resolve_resume_path(resume_dir, dataset, pass_idx, passes),
                )
                ret_lists, dpr_lists = _collect_records_recall(pass_records, gold_docs is not None)
                pass_metrics = _assemble_benchmark_metrics(
                    dataset,
                    pass_records,
                    ret_lists,
                    dpr_lists,
                    _build_qa_metrics(pass_records, include_qa),
                    has_gold_docs=gold_docs is not None,
                    active_queries=sum(1 for r in pass_records if r["retrieved_chunk_ids"]),
                )
                pass_history.append(
                    {
                        "pass": pass_idx,
                        "retrieval": pass_metrics["hipporag"]["retrieval"],
                        "qa": pass_metrics["hipporag"]["qa"],
                        "standard_dpr": pass_metrics["standard_dpr"]["retrieval"],
                        "graph": dict(graph_info),
                        "evaluation_seconds": pass_eval_secs,
                    }
                )
                final_records, final_metrics, final_graph = pass_records, pass_metrics, graph_info
                total_eval_seconds = round(total_eval_seconds + pass_eval_secs, 2)
                if pass_idx < passes:
                    await wait_for_scout_idle(rt, timeout=scout_timeout)

    asyncio.run(_run_passes())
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
    base_cfg = load_config(config_path, workspace_override=PROJECT_ROOT if config_path is None else None)
    config = replace(
        base_cfg,
        wiki_root=wiki_root,
        embedding_model=embedding_model if embedding_model is not None else base_cfg.embedding_model,
        qa_model=qa_model if qa_model is not None else base_cfg.qa_model,
        embedding_task_mode=embedding_task_mode if embedding_task_mode is not None else base_cfg.embedding_task_mode,
        react_max_iters=react_max_iters if react_max_iters is not None else base_cfg.react_max_iters,
    )
    include_qa = mode not in ("embeddings", "retrieval")
    bundle = resolve_dataset_bundle(dataset, workspace_root=PROJECT_ROOT)
    exclude_indices = [i for p in select_disjoint_dev_indices(bundle, 5, 1) for i in p] if disjoint else None
    docs, queries, gold_docs, gold_answers, embedding_probe_docs = build_bundle_benchmark_slice(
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
    idx_tag = f"{dataset}_d{num_docs}_{slice_hash}_{_index_cache_fingerprint(config)[:10]}"
    index_dir = run_dir / "index" if fresh_index else root / "indexes" / idx_tag
    configure_logging(log_file=run_dir / "run.log", max_lines=500)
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
        active_embed = DspyBatchEmbedder(config)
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
                resume_dir=Path(resume_dir) if resume_dir is not None else None,
                passes=passes,
                enable_scout=enable_scout,
            )
            report["status"] = "passed" if result["integrity"]["passed"] else "failed"
            if not result["integrity"]["passed"]:
                raise RuntimeError(f"Benchmark integrity failed: {result['integrity']['errors']}")
            return result
        finally:
            asyncio.run(active_embed.aclose())
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = redact_secrets(f"{type(error).__name__}: {error}", config.api_key)
        raise
    finally:
        report["elapsed_seconds"] = round(perf_counter() - started, 2)
        write_text_atomic(
            run_dir / "report.json", json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", newline="\n"
        )
        print(f"\n{report['status'].upper()}: {run_dir / 'report.json'}", flush=True)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add = parser.add_argument
    add("--dataset", choices=DATASETS, default="sample")
    add("--config", type=Path, default=None, help="Inference and ingestion settings (default: yaw.toml).")
    add("--max-queries", type=int, default=None, help="Number of queries to evaluate.")
    add("--index-queries", type=int, default=None, help="Queries from which to pool candidate passages.")
    add("--full-corpus", action="store_true", help="Index the full dataset corpus even when --max-queries is set.")
    add("--mode", choices=("eval", "retrieval", "all", "embeddings"), default="eval", help="Benchmark mode.")
    add("--qa-model", type=str, default=None)
    add("--embedding-model", type=str, default=None)
    add("--embedding-task-mode", choices=sorted(EMBEDDING_TASK_MODES), default=None)
    add("--fresh-index", action="store_true", help="Force indexing in a fresh directory.")
    add("--query-offset", type=int, default=0, help="Starting index offset into dataset queries.")
    add("--compiled-program", type=str, default=None, help="Path to load compiled DSPy QA ReAct state.")
    add("--wiki-root", type=Path, default=None, help="Optional librarian wiki Markdown directory.")
    add("--react-max-iters", type=int, default=None, help="Override config react_max_iters for ReAct QA.")
    add("--resume-dir", type=Path, default=None, help="Directory for per-query JSONL resume checkpoints.")
    add("--passes", type=int, default=1, help="Number of sequential benchmark passes.")
    add("--enable-scout", action=argparse.BooleanOptionalAction, default=None, help="Override lazy wiki scout.")
    add("--disjoint", action="store_true", help="Exclude SSOT singleton dev indices.")
    return parser


if __name__ == "__main__":
    ns = vars(_build_arg_parser().parse_args())
    ns["config_path"] = ns.pop("config")
    main(**ns)
