"""EnterpriseRAG-Bench connected-component partitioning and weighted remainder quotas."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from yaw.datasets.bundles import dataset_spec, normalize_category_key


def weighted_largest_remainder(weights: Sequence[float], caps: Sequence[int], target: int) -> list[int]:
    """Allocate `target` integer units across weighted buckets without exceeding per-bucket `caps`."""
    if target <= 0 or not weights:
        return [0] * len(weights)
    alloc = [0] * len(weights)
    active = [i for i, (w, cap) in enumerate(zip(weights, caps, strict=True)) if w > 0 and cap > 0]
    remaining = min(target, sum(caps[i] for i in active))
    while remaining > 0 and active:
        total_w = sum(weights[i] for i in active)
        remainders: list[tuple[float, int]] = []
        added = 0
        for i in active:
            exact = weights[i] * remaining / total_w
            give = min(caps[i] - alloc[i], int(exact))
            alloc[i] += give
            added += give
            if alloc[i] < caps[i]:
                remainders.append((exact - int(exact), i))
        leftover = remaining - added
        if added == 0:
            remainders.sort(key=lambda pair: (-pair[0], pair[1]))
            for _, i in remainders[:leftover]:
                alloc[i] += 1
            break
        remaining = leftover
        active = [i for i in active if alloc[i] < caps[i]]
    return alloc


def _normalize_erb_question(q: Mapping[str, Any]) -> dict[str, Any]:
    raw_id = q.get("id") if "id" in q else q.get("question_id")
    raw_ans = q["answer"] if "answer" in q else q["gold_answer"]
    raw_type = q.get("question_type")
    if raw_type is None:
        raw_type = q.get("category")
    if raw_type is None:
        raise ValueError("EnterpriseRAG-Bench question missing question_type")
    return {
        "id": "" if raw_id is None else str(raw_id),
        "question": str(q["question"]),
        "answer": raw_ans if isinstance(raw_ans, list) else str(raw_ans),
        "question_type": normalize_category_key(str(raw_type)),
        "expected_doc_ids": [str(d) for d in (q.get("expected_doc_ids") or ())],
        "answer_facts": list(q["answer_facts"]) if q.get("answer_facts") is not None else [],
        "source_types": list(q["source_types"]) if q.get("source_types") is not None else [],
    }


def _dedup_erb_documents(documents: Iterable[Mapping[str, Any]]) -> tuple[list[str], dict[str, dict[str, Any]]]:
    doc_order: list[str] = []
    docs_by_id: dict[str, dict[str, Any]] = {}
    for row in documents:
        doc_id = str(row.get("doc_id") or row.get("idx") or row.get("id") or "")
        if not doc_id:
            raise ValueError("EnterpriseRAG-Bench document missing doc_id")
        if doc_id not in docs_by_id:
            body = row["text"] if "text" in row else row.get("content", "")
            doc_order.append(doc_id)
            docs_by_id[doc_id] = {
                "idx": doc_id,
                "title": str(row.get("title") or ""),
                "text": str(body or ""),
                "source_type": str(row.get("source_type") or ""),
            }
    return doc_order, docs_by_id


def _collect_component(
    start: int,
    questions: Sequence[Mapping[str, Any]],
    doc_to_qs: Mapping[str, Sequence[int]],
    visited: list[bool],
) -> list[int]:
    visited[start] = True
    stack = [start]
    comp: list[int] = []
    while stack:
        cur = stack.pop()
        comp.append(cur)
        for did in questions[cur]["expected_doc_ids"]:
            for nbr in doc_to_qs.get(str(did), ()):
                if not visited[nbr]:
                    visited[nbr] = True
                    stack.append(nbr)
    return sorted(comp)


def _bipartite_question_components(questions: Sequence[Mapping[str, Any]]) -> list[list[int]]:
    doc_to_qs: dict[str, list[int]] = {}
    for q_idx, q in enumerate(questions):
        for did in q["expected_doc_ids"]:
            doc_to_qs.setdefault(str(did), []).append(q_idx)
    visited = [False] * len(questions)
    return [
        _collect_component(start, questions, doc_to_qs, visited)
        for start in range(len(questions))
        if not visited[start]
    ]


def _assign_erb_components(
    components: list[list[int]], questions: Sequence[Mapping[str, Any]], quotas: Mapping[str, Sequence[int]], seed: int
) -> tuple[list[int], list[int], list[int]]:
    train_rem = {k: int(v[0]) for k, v in quotas.items()}
    val_rem = {k: int(v[1]) for k, v in quotas.items()}
    ordered = list(components)
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=lambda comp: -len(comp))
    train_idx: list[int] = []
    val_idx: list[int] = []
    bench_idx: list[int] = []
    for comp in ordered:
        cats = Counter(questions[i]["question_type"] for i in comp)
        for rem, bucket in ((train_rem, train_idx), (val_rem, val_idx)):
            if all(rem.get(c, 0) >= n for c, n in cats.items()):
                for c, n in cats.items():
                    rem[c] -= n
                bucket.extend(comp)
                break
        else:
            bench_idx.extend(comp)
    if any(v != 0 for v in (*train_rem.values(), *val_rem.values())):
        raise ValueError("Questions cannot satisfy category_quotas across connected components")
    return sorted(train_idx), sorted(val_idx), sorted(bench_idx)


def _split_non_gold_doc_ids(
    non_gold_meta: Sequence[tuple[str, str]], dev_ratio: float, seed: int, max_distractors: int | None
) -> tuple[set[str], set[str]]:
    if max_distractors is not None and max_distractors < 0:
        raise ValueError("max_distractors must be non-negative")
    by_source: dict[str, list[str]] = {}
    for did, stype in non_gold_meta:
        by_source.setdefault(stype, []).append(did)
    rng = random.Random(seed)
    strata = [by_source[key] for key in sorted(by_source)]
    for group in strata:
        rng.shuffle(group)
    if max_distractors is not None:
        caps = [len(g) for g in strata]
        d_counts = weighted_largest_remainder([float(c) for c in caps], caps, max_distractors)
        strata = [g[:k] for g, k in zip(strata, d_counts, strict=True)]
    caps = [len(g) for g in strata]
    dev_counts = weighted_largest_remainder([float(c) for c in caps], caps, round(sum(caps) * dev_ratio))
    dev_ids: set[str] = set()
    bench_ids: set[str] = set()
    for group, k in zip(strata, dev_counts, strict=True):
        dev_ids.update(group[:k])
        bench_ids.update(group[k:])
    return dev_ids, bench_ids


def partition_enterprise_rag_bench(
    documents: Iterable[Mapping[str, Any]],
    questions: Sequence[Mapping[str, Any]],
    category_quotas: Mapping[str, Sequence[int]] | None = None,
    seed: int = 42,
    max_distractors: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition EnterpriseRAG-Bench into disjoint `(dev_docs, dev_questions, bench_docs, bench_questions)`."""
    if not questions:
        raise ValueError("questions must not be empty")
    quotas = (
        category_quotas
        if category_quotas is not None
        else dataset_spec("enterprise_rag_bench_dev").get("category_quotas", {})
    )
    norm_qs = [_normalize_erb_question(q) for q in questions]
    doc_order, docs_by_id = _dedup_erb_documents(documents)
    train_idx, val_idx, bench_idx = _assign_erb_components(
        _bipartite_question_components(norm_qs), norm_qs, quotas, seed
    )
    dev_questions = [
        {**norm_qs[i], "split": split} for split, idxs in (("train", train_idx), ("val", val_idx)) for i in idxs
    ]
    bench_questions = [{**norm_qs[i], "split": "bench"} for i in bench_idx]

    gold_dev_ids = {did for q in dev_questions for did in q["expected_doc_ids"]}
    gold_bench_ids = {did for q in bench_questions for did in q["expected_doc_ids"]}
    if not gold_dev_ids.isdisjoint(gold_bench_ids):
        raise ValueError("Connected-component invariant violated: shared gold document between dev and bench")
    all_gold_ids = gold_dev_ids | gold_bench_ids
    missing_gold = all_gold_ids - docs_by_id.keys()
    if missing_gold:
        raise ValueError(f"Questions reference missing document IDs: {sorted(missing_gold)[:5]}")

    non_gold_meta = [(did, str(docs_by_id[did]["source_type"])) for did in doc_order if did not in all_gold_ids]
    dev_non_gold, bench_non_gold = _split_non_gold_doc_ids(
        non_gold_meta, len(dev_questions) / len(norm_qs), seed, max_distractors
    )
    dev_id_set, bench_id_set = gold_dev_ids | dev_non_gold, gold_bench_ids | bench_non_gold
    dev_docs = [docs_by_id[did] for did in doc_order if did in dev_id_set]
    bench_docs = [docs_by_id[did] for did in doc_order if did in bench_id_set]
    return dev_docs, dev_questions, bench_docs, bench_questions
