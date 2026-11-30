"""Gold answer/doc extraction, EnterpriseRAG-Bench partitioning, and disjoint benchmark slicing."""

from __future__ import annotations

import hashlib
import json
import os
import random
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from yaw.core import render_document_text

from .bundles import (
    DATASETS,
    DatasetBundle,
    DatasetDocument,
    dataset_spec,
    document_identity,
    normalize_category_key,
    render_document_markdown,
)

DEFAULT_GEPA_DATASETS: tuple[str, ...] = (
    "enterprise_rag_bench_dev",
    "musique",
    "nq",
    "popqa",
    "hotpotqa",
    "2wikimultihopqa",
    "narrativeqa",
)
HELD_OUT_DATASETS: frozenset[str] = frozenset(k for k in DATASETS if dataset_spec(k).get("held_out"))

_INLINE_PASSAGE_KEYS: frozenset[str] = frozenset(("gold_docs", "supporting_facts", "contexts", "paragraphs", "context"))


def _parse_slice_int(tok: str, raw: str) -> int:
    if not tok or not tok.isascii() or not tok.isdigit():
        raise ValueError(f"Expected non-negative integer in dataset slice spec: {raw!r}")
    return int(tok)


def parse_dataset_slice_spec(raw: str) -> tuple[str, str | None, int | None, int | None]:
    """Parse `<dataset|path>[@disjoint:<train>:<val> | :disjoint:<train>:<val> | :<offset>:<count>]`.

    Preserves existing filesystem paths and Windows drive prefixes (`C:\\...`) before splitting on `:`.
    """
    s = raw.strip()
    if not s or "\x00" in s:
        raise ValueError(f"Invalid dataset slice spec: {raw!r}")
    if Path(s).exists():
        return s, None, None, None
    has_drive = len(s) >= 2 and s[0].isascii() and s[0].isalpha() and s[1] == ":"
    prefix, rest = (s[:2], s[2:]) if has_drive else ("", s)
    for marker in ("@disjoint:", ":disjoint:"):
        if marker in rest:
            target_tail, counts = rest.split(marker, 1)
            parts = counts.split(":")
            if not target_tail.strip() or len(parts) != 2:
                raise ValueError(f"Malformed dataset slice spec: {raw!r}")
            return (
                f"{prefix}{target_tail.strip()}",
                "disjoint",
                _parse_slice_int(parts[0], raw),
                _parse_slice_int(parts[1], raw),
            )
    if "@" in rest:
        raise ValueError(f"Malformed dataset slice spec: {raw!r}")
    if ":" not in rest:
        return s, None, None, None
    parts = rest.split(":")
    target_tail = parts[0].strip()
    if not target_tail or len(parts) != 3:
        raise ValueError(f"Malformed dataset slice spec: {raw!r}")
    offset, count = _parse_slice_int(parts[1], raw), _parse_slice_int(parts[2], raw)
    if count < 1:
        raise ValueError(f"Slice count must be positive in dataset slice spec: {raw!r}")
    return f"{prefix}{target_tail}", "slice", offset, count


def _parse_obj_field_values(value: Any) -> list[Any]:
    if isinstance(value, str) and value.lstrip().startswith(("[", "{")):
        parsed = json.loads(value)
        if isinstance(parsed, list):
            return parsed
        return [parsed] if parsed else []
    if isinstance(value, list):
        return value
    return [value] if value else []


def _extract_obj_answers(sample: Mapping[str, Any]) -> list[Any]:
    out: list[Any] = [sample["obj"]]
    if sample.get("o_wiki_title"):
        out.append(sample["o_wiki_title"])
    for field in ("possible_answers", "o_aliases"):
        out.extend(_parse_obj_field_values(sample.get(field, [])))
    return out


def _raw_gold_answer(sample: Mapping[str, Any]) -> Any:
    if sample.get("answers") is not None:
        return sample["answers"]
    for key in ("answer", "gold_ans", "gold_answer"):
        if key in sample:
            return sample[key]
    if sample.get("gold_answers") is not None:
        return sample["gold_answers"]
    if "reference" in sample:
        return sample["reference"]
    if "obj" in sample:
        return _extract_obj_answers(sample)
    raise ValueError("Each query sample must contain an answer field")


def extract_gold_answers(sample: Mapping[str, Any]) -> list[str]:
    """Extract deduplicated gold answers and aliases from a single QA sample."""
    gold_answer = _raw_gold_answer(sample)
    if gold_answer is None:
        raise ValueError("Answer fields must not be null")
    base = [gold_answer] if isinstance(gold_answer, str) else list(gold_answer)
    answers = [*base, *sample.get("answer_aliases", [])]
    return list(dict.fromkeys(str(ans) for ans in answers))


def get_gold_answers(samples: Sequence[Mapping[str, Any]]) -> list[list[str]]:
    """Extract gold answer lists across a sequence of dataset samples."""
    return [extract_gold_answers(sample) for sample in samples]


def _rendered_row_text(row: Mapping[str, Any]) -> str:
    title = str(row.get("title", "")).strip()
    raw_body = row["text"] if "text" in row else row.get("content", "")
    body = str(raw_body).strip()
    return render_document_text(title, body)


def _corpus_lookup(corpus: Sequence[Mapping[str, Any]] | None) -> dict[str, str]:
    return {
        cid: _rendered_row_text(row)
        for row in (corpus or ())
        if (cid := str(row.get("idx") or row.get("id") or row.get("doc_id") or ""))
    }


def _passage_body(item: Mapping[str, Any], fallback_key: str) -> str:
    if "text" in item:
        return str(item["text"]).strip()
    if fallback_key:
        return str(item.get(fallback_key, "")).strip()
    return ""


def _extract_sample_passages(
    sample: Mapping[str, Any],
    *,
    separator: str = " ",
    supporting_only: bool = False,
    corpus_by_id: Mapping[str, str] | None = None,
) -> list[str]:
    if sample.get("gold_docs"):
        return [
            render_document_text(str(it.get("title", "")).strip(), str(it.get("text", "")).strip())
            if isinstance(it, Mapping)
            else str(it)
            for it in sample["gold_docs"]
        ]
    if supporting_only and "supporting_facts" in sample:
        titles = {item[0] for item in sample["supporting_facts"]}
        return [
            render_document_text(str(it[0]).strip(), separator.join(it[1]).strip())
            for it in sample["context"]
            if it[0] in titles
        ]
    for key, fb_key, def_sup in (("contexts", "", False), ("paragraphs", "paragraph_text", True)):
        if key in sample:
            return [
                render_document_text(str(it.get("title", "")).strip(), _passage_body(it, fb_key))
                for it in sample[key]
                if not supporting_only or it.get("is_supporting", def_sup)
            ]
    if isinstance(sample.get("context"), list):
        return [render_document_text(str(it[0]).strip(), separator.join(it[1]).strip()) for it in sample["context"]]
    if "expected_doc_ids" in sample:
        lookup = corpus_by_id or {}
        return [lookup[str(did)] for did in sample.get("expected_doc_ids", []) if supporting_only or str(did) in lookup]
    if supporting_only:
        raise ValueError("Sample needs supporting_facts, contexts, paragraphs, context, or expected_doc_ids")
    return []


def get_gold_docs(
    samples: Sequence[Mapping[str, Any]],
    dataset_name: str | Path | None = None,
    corpus: Sequence[Mapping[str, Any]] | None = None,
    *,
    corpus_by_id: Mapping[str, str] | None = None,
) -> list[list[str]] | None:
    """Extract deduplicated supporting gold passages, or `None` for QA-only datasets."""
    spec = dataset_spec(dataset_name)
    if spec.get("qa_only"):
        return None
    separator = str(spec.get("sentence_separator", " "))
    id_map = dict(corpus_by_id) if corpus_by_id is not None and bool(corpus_by_id) else _corpus_lookup(corpus)
    return [
        list(dict.fromkeys(_extract_sample_passages(s, separator=separator, supporting_only=True, corpus_by_id=id_map)))
        for s in samples
    ]


def _weighted_largest_remainder(weights: Sequence[float], caps: Sequence[int], target: int) -> list[int]:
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


def _select_slice_samples(
    samples: Sequence[Mapping[str, Any]],
    spec: Mapping[str, Any],
    *,
    max_queries: int | None,
    query_offset: int,
) -> list[Mapping[str, Any]]:
    quotas = spec.get("category_quotas")
    if (
        not isinstance(quotas, Mapping)
        or not quotas
        or query_offset != 0
        or max_queries is None
        or max_queries >= len(samples)
    ):
        end = None if max_queries is None else query_offset + max_queries
        return list(samples[query_offset:end])

    by_cat: dict[str, list[int]] = {}
    for idx, sample in enumerate(samples):
        raw_cat = sample.get("question_type") if sample.get("question_type") is not None else sample.get("category")
        if raw_cat is not None:
            by_cat.setdefault(normalize_category_key(str(raw_cat)), []).append(idx)
    matched_cats = [cat for cat in quotas if cat in by_cat]
    if not matched_cats:
        return list(samples[:max_queries])

    rng = random.Random(int(spec.get("seed", 42)))
    weights = [float(sum(int(x) for x in quotas[cat])) for cat in matched_cats]
    counts = _weighted_largest_remainder(weights, [len(by_cat[cat]) for cat in matched_cats], max_queries)
    picked = [
        idx for cat, cnt in zip(matched_cats, counts, strict=True) if cnt > 0 for idx in rng.sample(by_cat[cat], cnt)
    ]
    if len(picked) < max_queries:
        picked_set = set(picked)
        remaining = [i for i in range(len(samples)) if i not in picked_set]
        picked.extend(rng.sample(remaining, min(max_queries - len(picked), len(remaining))))
    return [samples[i] for i in sorted(picked)]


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
        d_counts = _weighted_largest_remainder([float(c) for c in caps], caps, max_distractors)
        strata = [g[:k] for g, k in zip(strata, d_counts, strict=True)]
    caps = [len(g) for g in strata]
    dev_counts = _weighted_largest_remainder([float(c) for c in caps], caps, round(sum(caps) * dev_ratio))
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


def _collect_slice_texts(
    samples: Sequence[Mapping[str, Any]],
    corpus: Sequence[Mapping[str, Any]],
    spec: Mapping[str, Any],
    id_map: Mapping[str, str],
    *,
    start: int,
    max_queries: int | None,
    full_corpus: bool,
    index_queries: int | None,
) -> tuple[list[str], int]:
    if full_corpus or max_queries is None or bool(spec.get("full_corpus_slice")):
        return [_rendered_row_text(doc) for doc in corpus], 0

    eff_iq = int(max_queries * 1.4) if index_queries is None else index_queries
    pooled_end = start + eff_iq
    sep = str(spec.get("sentence_separator", " "))
    docs = [
        p for s in samples[start:pooled_end] for p in _extract_sample_passages(s, separator=sep, corpus_by_id=id_map)
    ]
    min_per_q = int(spec.get("min_docs_per_query", 0))
    if min_per_q <= 0:
        return docs, 0
    minimum_docs = eff_iq * min_per_q
    docs = list(dict.fromkeys(docs))
    seen_docs = set(docs)
    for s in samples[pooled_end:]:
        for cand in _extract_sample_passages(s, separator=sep, corpus_by_id=id_map):
            if len(docs) >= minimum_docs:
                return docs, minimum_docs
            if cand not in seen_docs:
                docs.append(cand)
                seen_docs.add(cand)
    return docs, minimum_docs


def _select_slice_doc_ids(
    corpus: Sequence[Mapping[str, Any]], selected_text: set[str], minimum_docs: int, spec: Mapping[str, Any]
) -> list[str]:
    sf = spec.get("source_fields", {})
    id_k, t_k, b_k = sf.get("id_key", "idx"), str(sf.get("title_key", "title")), str(sf.get("body_key", "text"))
    doc_ids: list[str] = []
    extra_ids: list[str] = []
    seen_ids: set[str] = set()
    for r in corpus:
        did = document_identity(r, id_key=id_k, title_key=t_k, body_key=b_k)
        if _rendered_row_text(r) in selected_text:
            doc_ids.append(did)
            seen_ids.add(did)
        elif len(extra_ids) < minimum_docs and did not in seen_ids:
            extra_ids.append(did)
            seen_ids.add(did)
    if len(doc_ids) < minimum_docs:
        doc_ids.extend(extra_ids[: minimum_docs - len(doc_ids)])
    return doc_ids


def _validate_slice_bounds(max_queries: int | None, query_offset: int, index_queries: int | None) -> None:
    if (max_queries is not None and max_queries < 1) or (index_queries is not None and index_queries < 1):
        raise ValueError("max_queries and index_queries must be positive integers when specified.")
    if query_offset < 0:
        raise ValueError("query_offset must be non-negative.")


def build_benchmark_slice(
    dataset_name: str,
    samples: Sequence[Mapping[str, Any]],
    corpus: Sequence[Mapping[str, Any]],
    max_queries: int | None = None,
    query_offset: int = 0,
    full_corpus: bool = False,
    index_queries: int | None = None,
) -> tuple[list[str], list[str], list[list[str]] | None, list[list[str]]]:
    """Select slice document IDs, queries, gold passages, and gold answers."""
    _validate_slice_bounds(max_queries, query_offset, index_queries)
    start = max(0, query_offset)
    spec = dataset_spec(dataset_name)
    selected = _select_slice_samples(samples, spec, max_queries=max_queries, query_offset=start)
    id_map = _corpus_lookup(corpus)
    gold_docs = get_gold_docs(selected, dataset_name, corpus=corpus, corpus_by_id=id_map)
    docs, minimum_docs = _collect_slice_texts(
        samples,
        corpus,
        spec,
        id_map,
        start=start,
        max_queries=max_queries,
        full_corpus=full_corpus,
        index_queries=index_queries,
    )
    if gold_docs is not None:
        docs.extend(g for glist in gold_docs for g in glist)
    return (
        _select_slice_doc_ids(corpus, set(docs), minimum_docs, spec),
        [str(s["question"]) for s in selected],
        gold_docs,
        get_gold_answers(selected),
    )


def _select_narrativeqa_dev_indices(
    samples: Sequence[Mapping[str, Any]], train_count: int, val_count: int
) -> tuple[list[int], list[int]]:
    story_groups: dict[str, list[int]] = {}
    for idx, q in enumerate(samples):
        doc_meta = q.get("document")
        if not isinstance(doc_meta, Mapping) or not doc_meta.get("id"):
            raise ValueError(f"narrativeqa question {idx} missing document.id")
        story_groups.setdefault(str(doc_meta["id"]), []).append(idx)
    stories = list(story_groups.values())
    if len(stories) < 2:
        raise ValueError(f"narrativeqa requires at least 2 distinct stories, found {len(stories)}")
    if len(stories[0]) < train_count or len(stories[1]) < val_count:
        raise ValueError(
            f"narrativeqa insufficient questions in first two stories: "
            f"story0={len(stories[0])} (need {train_count}), story1={len(stories[1])} (need {val_count})"
        )
    return stories[0][:train_count], stories[1][:val_count]


def select_disjoint_dev_indices(
    bundle: DatasetBundle, train_count: int = 5, val_count: int = 1
) -> tuple[list[int], list[int]]:
    """Select `(train_indices, val_indices)` with zero shared gold documents or stories across splits."""
    for name, val in (("train_count", train_count), ("val_count", val_count)):
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
    canonical, samples = bundle.dataset.strip().lower(), bundle.read_questions()
    if canonical == "enterprise_rag_bench_dev":
        train_idx = [i for i, q in enumerate(samples) if q.get("split") == "train"]
        val_idx = [i for i, q in enumerate(samples) if q.get("split") == "val"]
        if not train_idx or not val_idx:
            raise ValueError("enterprise_rag_bench_dev questions must include both 'train' and 'val' splits")
        return train_idx, val_idx
    if canonical == "narrativeqa":
        return _select_narrativeqa_dev_indices(samples, train_count, val_count)
    if dataset_spec(bundle.dataset).get("qa_only"):
        raise ValueError(f"Cannot select disjoint indices for qa_only dataset {bundle.dataset!r}")
    if samples and all("expected_doc_ids" in q and _INLINE_PASSAGE_KEYS.isdisjoint(q) for q in samples):
        by_hash = {d.document_id: d.content_hash for d in bundle.documents}
        doc_sets: list[Collection[str]] = [
            frozenset(by_hash[str(did)] for did in q["expected_doc_ids"]) for q in samples
        ]
    else:
        needed_ids = list(dict.fromkeys(str(did) for q in samples for did in q.get("expected_doc_ids", ())))
        gold_docs = get_gold_docs(
            samples, bundle.dataset, corpus_by_id=bundle.corpus_texts_by_ids(needed_ids) if needed_ids else None
        )
        assert gold_docs is not None
        doc_sets = [set(row) for row in gold_docs]
    doc_cnt = Counter(doc for row in doc_sets for doc in row)
    singletons = [i for i, row in enumerate(doc_sets) if row and all(doc_cnt[doc] == 1 for doc in row)]
    needed = train_count + val_count
    if len(singletons) < needed:
        raise ValueError(f"Dataset {bundle.dataset!r} has only {len(singletons)} singleton questions; need {needed}")
    return singletons[:train_count], singletons[train_count:needed]


def _validate_index_selection(
    num_samples: int,
    selected_indices: Sequence[int] | None,
    exclude_indices: Collection[int] | None,
    *,
    max_queries: int | None,
    query_offset: int,
) -> tuple[list[int] | None, set[int] | None]:
    if selected_indices is not None and exclude_indices is not None:
        raise ValueError("selected_indices and exclude_indices are mutually exclusive.")
    if selected_indices is None and exclude_indices is None:
        return None, None
    is_sel = selected_indices is not None
    if is_sel and (max_queries is not None or query_offset != 0):
        raise ValueError("selected_indices cannot be combined with max_queries or query_offset.")
    label = "selected_indices" if is_sel else "exclude_indices"
    raw_idx = selected_indices if selected_indices is not None else exclude_indices
    assert raw_idx is not None
    checked: list[int] = []
    seen: set[int] = set()
    for idx in raw_idx:
        if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0 or idx >= num_samples:
            raise ValueError(f"{label} index {idx!r} out of range for {num_samples} samples.")
        if is_sel and idx in seen:
            raise ValueError(f"selected_indices contains duplicate index {idx}.")
        seen.add(idx)
        checked.append(idx)
    return (checked, None) if is_sel else (None, seen)


def _narrativeqa_doc_prefixes(selected: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    prefixes: dict[str, None] = {}
    for sample in selected:
        doc_meta = sample.get("document")
        if isinstance(doc_meta, Mapping) and doc_meta.get("id"):
            prefixes[f"{doc_meta['id']}_"] = None
    return tuple(prefixes)


def _slice_full_corpus_bundle(
    bundle: DatasetBundle,
    active: Sequence[Mapping[str, Any]],
    spec: Mapping[str, Any],
    *,
    sel_idx: list[int] | None,
    excl_set: set[int] | None,
    max_queries: int | None,
    query_offset: int,
    full_corpus: bool,
) -> tuple[list[str], list[str], list[list[str]] | None, list[list[str]], list[str]]:
    if sel_idx is not None:
        selected = list(active)
    else:
        selected = _select_slice_samples(active, spec, max_queries=max_queries, query_offset=query_offset)
    is_nqa = (
        bundle.dataset.strip().lower() == "narrativeqa"
        and not full_corpus
        and (sel_idx is not None or excl_set is not None or max_queries is not None or query_offset != 0)
    )
    if is_nqa:
        pfxs = _narrativeqa_doc_prefixes(selected)
        document_ids = [d.document_id for d in bundle.documents if d.document_id.startswith(pfxs)]
    else:
        document_ids = [d.document_id for d in bundle.documents]
    probe_ids = document_ids[:3]
    needed_ids = [str(did) for s in selected for did in s.get("expected_doc_ids", ())] + probe_ids
    id_map = bundle.corpus_texts_by_ids(needed_ids)
    queries = [str(s["question"]) for s in selected]
    gold_docs = get_gold_docs(selected, bundle.dataset, corpus_by_id=id_map)
    gold_answers = get_gold_answers(selected)
    return document_ids, queries, gold_docs, gold_answers, [id_map[did] for did in probe_ids if did in id_map]


def _candidate_markdown_hashes(text: str) -> tuple[str, ...]:
    plain = hashlib.sha256(render_document_markdown("", text).encode("utf-8")).hexdigest()
    if "\n" not in text:
        return (plain,)
    title, body = text.split("\n", 1)
    titled = hashlib.sha256(render_document_markdown(title, body).encode("utf-8")).hexdigest()
    return (plain,) if titled == plain else (plain, titled)


def _select_bundle_doc_ids_by_hash(bundle: DatasetBundle, selected_text: set[str], minimum_docs: int) -> list[str]:
    target_hashes = {h for text in selected_text for h in _candidate_markdown_hashes(text)}
    doc_ids: list[str] = []
    extra_ids: list[str] = []
    seen_ids: set[str] = set()
    for doc in bundle.documents:
        if doc.content_hash in target_hashes:
            doc_ids.append(doc.document_id)
            seen_ids.add(doc.document_id)
        elif len(extra_ids) < minimum_docs and doc.document_id not in seen_ids:
            extra_ids.append(doc.document_id)
            seen_ids.add(doc.document_id)
    if len(doc_ids) < minimum_docs:
        doc_ids.extend(extra_ids[: minimum_docs - len(doc_ids)])
    return doc_ids


def _needed_expected_doc_ids(
    active: Sequence[Mapping[str, Any]],
    selected: Sequence[Mapping[str, Any]],
    spec: Mapping[str, Any],
    *,
    start: int,
    max_queries: int | None,
    index_queries: int | None,
) -> list[str]:
    eff_iq = int(max_queries * 1.4) if (max_queries is not None and index_queries is None) else index_queries
    pool = active if (eff_iq is None or int(spec.get("min_docs_per_query", 0)) > 0) else active[start : start + eff_iq]
    return list(dict.fromkeys(str(did) for s in (*selected, *pool) for did in s.get("expected_doc_ids", ())))


def build_bundle_benchmark_slice(
    bundle: DatasetBundle,
    *,
    max_queries: int | None = None,
    query_offset: int = 0,
    full_corpus: bool = False,
    index_queries: int | None = None,
    selected_indices: Sequence[int] | None = None,
    exclude_indices: Collection[int] | None = None,
) -> tuple[list[str], list[str], list[list[str]] | None, list[list[str]], list[str]]:
    """Select slice document IDs, queries, gold passages, gold answers, and probe docs directly from a bundle."""
    _validate_slice_bounds(max_queries, query_offset, index_queries)
    samples = bundle.read_questions()
    sel_idx, excl_set = _validate_index_selection(
        len(samples), selected_indices, exclude_indices, max_queries=max_queries, query_offset=query_offset
    )
    if sel_idx is not None:
        active = [samples[i] for i in sel_idx]
    else:
        active = [q for i, q in enumerate(samples) if excl_set is None or i not in excl_set]
    spec = dataset_spec(bundle.dataset)
    if full_corpus or bool(spec.get("full_corpus_slice")):
        return _slice_full_corpus_bundle(
            bundle,
            active,
            spec,
            sel_idx=sel_idx,
            excl_set=excl_set,
            max_queries=max_queries,
            query_offset=query_offset,
            full_corpus=full_corpus,
        )
    if not active:
        return [], [], (None if spec.get("qa_only") else []), [], []
    if sel_idx is not None or (excl_set is not None and max_queries is None):
        eff_max: int | None = len(active)
    else:
        eff_max = max_queries
    selected = _select_slice_samples(active, spec, max_queries=eff_max, query_offset=query_offset)
    needed_ids = _needed_expected_doc_ids(
        active, selected, spec, start=query_offset, max_queries=eff_max, index_queries=index_queries
    )
    id_map = bundle.corpus_texts_by_ids(needed_ids) if needed_ids else {}
    gold_docs = get_gold_docs(selected, bundle.dataset, corpus_by_id=id_map)
    if eff_max is None:
        document_ids = [doc.document_id for doc in bundle.documents]
    else:
        docs, minimum_docs = _collect_slice_texts(
            active,
            (),
            spec,
            id_map,
            start=query_offset,
            max_queries=eff_max,
            full_corpus=False,
            index_queries=index_queries,
        )
        if gold_docs is not None:
            docs.extend(g for glist in gold_docs for g in glist)
        document_ids = _select_bundle_doc_ids_by_hash(bundle, set(docs), minimum_docs)
    probe_ids = document_ids[:3]
    missing_probes = [did for did in probe_ids if did not in id_map]
    if missing_probes:
        id_map = {**id_map, **bundle.corpus_texts_by_ids(missing_probes)}
    return (
        document_ids,
        [str(s["question"]) for s in selected],
        gold_docs,
        get_gold_answers(selected),
        [id_map[did] for did in probe_ids if did in id_map],
    )


def resolve_slice_corpus_scope(
    bundle_slices: Sequence[tuple[DatasetBundle, Sequence[str]]],
) -> tuple[Path, tuple[str, ...]]:
    """Return `(corpus_root, included_patterns)` indexing prepared `.md` files directly."""
    if not bundle_slices:
        raise ValueError("At least one bundle slice is required.")
    selected: list[tuple[DatasetBundle, list[DatasetDocument]]] = []
    for bundle, doc_ids in bundle_slices:
        by_id = {doc.document_id: doc for doc in bundle.documents}
        selected.append((bundle, [by_id[str(did)] for did in dict.fromkeys(doc_ids) if str(did) in by_id]))
    if len(selected) == 1:
        bundle, matched = selected[0]
        if not matched:
            raise ValueError(f"Dataset slice {bundle.dataset!r} matched zero bundle documents.")
        if len(matched) == len(bundle.documents):
            pats: tuple[str, ...] = ("**/*.md",)
        else:
            pats = tuple(Path(d.path).relative_to("documents").as_posix() for d in matched)
        return bundle.documents_root.resolve(), pats
    common_root = Path(os.path.commonpath([str(b.documents_root.resolve()) for b, _ in selected])).resolve()
    patterns = tuple(
        dict.fromkeys((b.root / d.path).resolve().relative_to(common_root).as_posix() for b, m in selected for d in m)
    )
    if not patterns:
        raise ValueError("Selected bundle slices matched zero documents.")
    return common_root, patterns
