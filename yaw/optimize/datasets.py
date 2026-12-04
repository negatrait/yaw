"""Dataset slice loading, train/val splitting, and Scout candidate assembly."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaw.core as yc
import yaw.datasets as yds
import yaw.qa as yqa
import yaw.retrieval as yret
import yaw.runtime as yrt
import yaw.wiki as ywiki

if TYPE_CHECKING:
    import dspy

VALID_STAGES: frozenset[str] = frozenset({"all", "scout", "qa"})
_REFUSAL_MARKERS: tuple[str, ...] = (
    "insufficient references in corpus",
    "info not found",
    "information not found",
    "not fully answerable",
    "not answerable",
    "cannot be answered",
)


@dataclass(frozen=True, slots=True)
class DatasetSpecRef:
    """Resolved dataset specification and slice bounds for GEPA optimization."""

    canonical: str
    bundle: yds.DatasetBundle
    mode: str | None = None
    first: int | None = None
    second: int | None = None


def int_seq(raw: object) -> list[int] | None:
    """Coerce a non-string sequence into a list of integers, or return None."""
    return [int(c) for c in raw] if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) else None


def is_refusal_gold(gold_docs: Sequence[str] | None, gold_answers: Sequence[str]) -> bool:
    """Return True when gold metadata indicates an unanswerable refusal example."""
    if gold_docs is None or len(gold_docs) != 0:
        return False
    ga_lows = [a.casefold() for a in gold_answers]
    return any(m in a for a in ga_lows for m in _REFUSAL_MARKERS)


def extract_passage_blocks(text: str) -> list[tuple[int, str]]:
    """Parse `(chunk_id, body)` blocks from formatted passage text."""
    matches = list(yqa.PASSAGE_HEAD_RE.finditer(text))
    blocks: list[tuple[int, str]] = []
    for idx, m in enumerate(matches):
        body = (
            text[m.end() : (matches[idx + 1].start() if idx + 1 < len(matches) else len(text))]
            .split("\ngaps:", 1)[0]
            .split("\nnext:", 1)[0]
            .split("\nlinks:", 1)[0]
            .split("\nscout:", 1)[0]
            .strip()
        )
        blocks.append((int(m.group(1)), body))
    return blocks


def extract_gold_strings(gold: dspy.Example) -> tuple[list[str] | None, list[str]]:
    """Extract normalized `(gold_docs, gold_answers)` lists from a DSPy Example."""
    raw_ans = x if (x := getattr(gold, "gold_answers", None)) is not None else getattr(gold, "answer", None)
    ans: list[str]
    if isinstance(raw_ans, str):
        ans = [s] if (s := raw_ans.strip()) else []
    elif isinstance(raw_ans, Sequence):
        ans = [s for a in raw_ans if a is not None and (s := str(a).strip())]
    else:
        ans = []
    raw_docs = getattr(gold, "gold_docs", None)
    docs = (
        [s for d in raw_docs if d is not None and (s := str(d).strip())]
        if isinstance(raw_docs, Sequence) and not isinstance(raw_docs, (str, bytes))
        else None
    )
    return docs, ans


def _guard_slice_spec(canonical: str, mode: str | None, first: int | None, second: int | None) -> None:
    if canonical == "enterprise_rag_bench_bench" or (canonical in yds.HELD_OUT_DATASETS and mode != "disjoint"):
        raise yc.YawRuntimeError(
            "INVALID_INPUT", f"Optimization cannot run on held-out evaluation dataset(s): {canonical}."
        )
    if mode == "disjoint":
        train_c, val_c = (0 if first is None else first), (0 if second is None else second)
        if train_c < 1 or train_c + val_c < 2:
            raise yc.YawRuntimeError(
                "INVALID_INPUT", f"Disjoint slice for {canonical!r} requires train_count >= 1 and total >= 2."
            )
        return
    offset, max_q = (0 if first is None else first), (1 if second is None else second)
    if canonical == "enterprise_rag_bench_dev" and (offset != 0 or offset + max_q > 162):
        raise yc.YawRuntimeError(
            "INVALID_INPUT",
            "enterprise_rag_bench_dev has 162 queries; require query_offset=0 and "
            "query_offset + max_queries <= 162 (or use @disjoint).",
        )
    if offset < 10 and (canonical in yds.TIER2_CORPORA or canonical in yds.DEFAULT_PARITY_DATASETS):
        raise yc.YawRuntimeError(
            "INVALID_INPUT",
            "query_offset < 10 overlaps held-out evaluation; pass --query-offset 10, "
            "set [optimization].query_offset >= 10 in yaw.toml, or use @disjoint:<train>:<val>.",
        )


def resolve_dataset_refs(
    ws: Path, names: Sequence[str], *, query_offset: int, max_queries: int
) -> list[DatasetSpecRef]:
    """Validate dataset names/slice specs and resolve prepared dataset bundles."""
    if not names:
        raise yc.YawRuntimeError("INVALID_INPUT", "At least one dataset must be specified for optimization.")
    try:
        parsed = [yds.parse_dataset_slice_spec(raw) for raw in names]
    except ValueError as exc:
        raise yc.YawRuntimeError("INVALID_INPUT", str(exc)) from exc
    promote = (
        len(parsed) == len(yds.DEFAULT_GEPA_DATASETS)
        and all(m is None for _, m, _, _ in parsed)
        and tuple(t.strip().lower() for t, _, _, _ in parsed) == yds.DEFAULT_GEPA_DATASETS
    )
    out: list[DatasetSpecRef] = []
    for target, mode, first, second in parsed:
        path = Path(target)
        try:
            if path.is_dir() or path.is_file():
                bundle: yds.DatasetBundle | None = yds.resolve_dataset_bundle(path)
                canonical = bundle.dataset
            else:
                bundle, canonical = None, yds.resolve_dataset_name(target)
        except (ValueError, FileNotFoundError) as exc:
            raise yc.YawRuntimeError("INVALID_INPUT", str(exc)) from exc
        if promote:
            eff_mode = "disjoint"
            eff_first, eff_second = (135, 27) if canonical == "enterprise_rag_bench_dev" else (5, 1)
        elif mode in ("disjoint", "slice"):
            eff_mode, eff_first, eff_second = mode, first, second
        else:
            eff_mode, eff_first, eff_second = None, query_offset, max_queries
        _guard_slice_spec(canonical, eff_mode, eff_first, eff_second)
        if bundle is None:
            ds_dir = ws / "outputs" / "datasets" / canonical
            if not (ds_dir / "manifest.json").is_file():
                msg = (
                    f"Prepared dataset bundle not found for {canonical!r}; "
                    f"run python -m scripts.download_datasets --dataset {canonical}."
                )
                raise yc.YawRuntimeError("INVALID_INPUT", msg)
            bundle = yds.load_dataset_bundle(ds_dir)
        out.append(DatasetSpecRef(canonical, bundle, eff_mode, eff_first, eff_second))
    return out


def load_slice(ref: DatasetSpecRef) -> tuple[list[str], list[str], list[list[str]] | None, list[list[str]], int]:
    """Load one resolved dataset slice and return `(doc_ids, questions, gold_docs, gold_answers, split_at)`."""
    if ref.mode == "disjoint":
        assert ref.first is not None and ref.second is not None
        try:
            tr_i, va_i = yds.select_disjoint_dev_indices(ref.bundle, train_count=ref.first, val_count=ref.second)
            sl = yds.build_bundle_benchmark_slice(ref.bundle, selected_indices=[*tr_i, *va_i])
        except ValueError as exc:
            raise yc.YawRuntimeError("INVALID_INPUT", str(exc)) from exc
        doc_ids, questions, gold_docs, gold_answers, split_at = *sl[:4], len(tr_i)
    else:
        eff_offset, eff_max = (0 if ref.first is None else ref.first), (1 if ref.second is None else ref.second)
        sl = yds.build_bundle_benchmark_slice(ref.bundle, max_queries=eff_max, query_offset=eff_offset)
        doc_ids, questions, gold_docs, gold_answers = sl[:4]
        tp = yds.dataset_spec(ref.canonical).get("train_partition_size")
        split_at = (
            int(tp)
            if (eff_offset == 0 and tp is not None and len(questions) > int(tp) > 0)
            else max(1, min(len(questions) - 1, round(len(questions) * 0.7)))
        )
    if len(questions) < 2:
        raise yc.YawRuntimeError("INVALID_INPUT", f"Dataset {ref.canonical!r} yielded < 2 questions.")
    return doc_ids, questions, gold_docs, gold_answers, split_at


def build_train_val_splits(
    loaded: Sequence[tuple[list[str], list[str], list[list[str]] | None, list[list[str]], int]],
) -> tuple[list[dspy.Example], list[dspy.Example]]:
    """Convert loaded dataset slices into `(trainset, valset)` lists of `dspy.Example`."""
    import dspy

    trainset: list[dspy.Example] = []
    valset: list[dspy.Example] = []
    for _, questions, gold_docs, gold_answers, split_at in loaded:
        exs = [
            dspy.Example(
                question=q,
                answer=(ga[0] if ga else ""),
                gold_answers=ga,
                gold_docs=(gold_docs[i] if gold_docs is not None and i < len(gold_docs) else None),
            ).with_inputs("question")
            for i, q in enumerate(questions)
            for ga in (gold_answers[i] if i < len(gold_answers) else [],)
        ]
        trainset.extend(exs[:split_at])
        valset.extend(exs[split_at:])
    return trainset, valset


def corpus_recall_5(payload: Mapping[str, Any], gold_docs: Sequence[str]) -> float:
    """Compute primary-corpus `Recall@5` excluding stale and `wiki:` passages."""
    texts = [
        str(item.get("text", ""))
        for item in (payload.get("results") or ())
        if not item.get("stale") and not str(item.get("source", {}).get("rel_posix_path", "")).startswith("wiki:")
    ][:5]
    return float(yds.score_retrieval_recalls([gold_docs], [texts], k_list=(5,))[0]["Recall@5"])


def precompute_corpus_gold_chunks(
    rt: yrt.YawRuntime, unique_golds: Sequence[str]
) -> tuple[dict[str, list[int]], dict[int, str]]:
    """Map unique gold document strings to indexed primary chunk IDs and document titles."""
    if not unique_golds:
        return {}, {}
    corpus_root = yc.require_path(rt.config.corpus_root, "corpus_root")
    wiki_root = rt.config.wiki_root
    raw_root = yrt.resolve_raw_root(rt.config)
    index = yrt.get_retrieval_index(rt)
    by_gold: dict[str, list[int]] = {g: [] for g in unique_golds}
    titles: dict[int, str] = {}
    cg = index.citation_graph
    for doc_i, rel_path in enumerate(index.distinct_paths):
        if rel_path.startswith(yc.WIKI_REL_PREFIX):
            continue
        src_path = yc.resolve_source_path(rel_path, corpus_root, wiki_root=wiki_root, raw_root=raw_root)
        if not src_path.is_file():
            continue
        doc_text = yc.normalize_lf(src_path.read_text(encoding="utf-8"))
        matched_golds = [g for g in unique_golds if yds.doc_matches_gold(doc_text, g)]
        if not matched_golds:
            continue
        positions = (
            cg.dc_indices[int(cg.dc_indptr[doc_i]) : int(cg.dc_indptr[doc_i + 1])]
            if cg is not None
            else (index.path_idx == doc_i).nonzero()[0]
        )
        cids = [int(index.chunk_ids[int(pos)]) for pos in positions]
        title = index.doc_titles.get(rel_path, "")
        for g in matched_golds:
            by_gold[g].extend(cids)
        if title:
            for cid in cids:
                titles[cid] = title
    return by_gold, titles


def r5_primary_texts(
    rt: yrt.YawRuntime,
    index: yret.RetrievalIndex,
    sr: yret.SearchResult | None,
    top5: Sequence[yc.HydratedPassage],
) -> list[str]:
    primary = [hp.text for hp in top5 if not hp.stale_on_disk and not yc.is_wiki_rel_path(hp.pointer.rel_posix_path)]
    if len(primary) >= 5 or sr is None or not sr.ranked:
        return primary[:5]
    seen_cids = {int(hp.pointer.chunk_id) for hp in top5}
    extra_pairs: list[tuple[int, float]] = []
    for cid, sc in sr.ranked:
        cid_i = int(cid)
        if cid_i in seen_cids:
            continue
        pos = index.pos_of(cid_i)
        if pos is None or yc.is_wiki_rel_path(index.rel_path_at(pos)):
            continue
        seen_cids.add(cid_i)
        extra_pairs.append((cid_i, float(sc)))
        if len(primary) + len(extra_pairs) >= 5:
            break
    if not extra_pairs or rt.config.corpus_root is None or rt.config.db_path is None:
        return primary[:5]
    conn = yrt.get_ro_conn(rt, Path(rt.config.db_path))
    wiki_root = Path(rt.config.wiki_root).resolve() if rt.config.wiki_root is not None else None
    raw_root = yrt.resolve_raw_root(rt.config)
    corpus_root = Path(rt.config.corpus_root).resolve()
    raw_extra = yret.hydrate_ranked_passages(
        index,
        extra_pairs,
        corpus_root,
        conn=conn,
        top_k=len(extra_pairs),
        include_island=True,
        wiki_root=wiki_root,
        raw_root=raw_root,
    )
    fresh_extra = ywiki.verify_wiki_passages_freshness(raw_extra, corpus_root, wiki_root, raw_root=raw_root)
    primary.extend(
        hp.text for hp in fresh_extra if not hp.stale_on_disk and not yc.is_wiki_rel_path(hp.pointer.rel_posix_path)
    )
    return primary[:5]


def scan_split_scout_candidates(
    rt: yrt.YawRuntime, examples: Sequence[dspy.Example]
) -> tuple[
    list[tuple[dspy.Example, list[yc.HydratedPassage], tuple[tuple[int, float], ...], bool]],
    float | None,
]:
    """Run Pass-1 synchronous recall across `examples` and select Scout candidates via production gating."""
    candidates: list[tuple[dspy.Example, list[yc.HydratedPassage], tuple[tuple[int, float], ...], bool]] = []
    r5_scores: list[float] = []
    for ex in examples:
        q_str = str(ex.question)
        index, sr, top5_tuple, _titles, _gen = yrt.recall_core_sync(rt, q_str, top_k=5, include_wiki=False)
        top5 = list(top5_tuple)
        gold_docs, gold_answers = getattr(ex, "gold_docs", None), getattr(ex, "gold_answers", ()) or ()
        if gold_docs:
            primary_texts = r5_primary_texts(rt, index, sr, top5)
            r5 = float(yds.score_retrieval_recalls([gold_docs], [primary_texts], k_list=(5,))[0]["Recall@5"])
            r5_scores.append(r5)
        should_abstain = is_refusal_gold(gold_docs, gold_answers)
        if not should_abstain and not gold_docs:
            continue
        if not ywiki.should_queue_scout(sr, top5, query=q_str, index=index):
            continue
        tail_cands = yrt.collect_scout_tail_candidates(top5, sr)
        candidates.append((ex, top5, tail_cands, should_abstain))
    return candidates, (sum(r5_scores) / len(r5_scores) if r5_scores else None)


def _build_scout_example(
    rt: yrt.YawRuntime,
    candidate: tuple[dspy.Example, list[yc.HydratedPassage], tuple[tuple[int, float], ...], bool],
    by_gold: Mapping[str, Sequence[int]],
    all_titles: Mapping[int, str],
    *,
    chunk_size: int,
) -> dspy.Example | None:
    import dspy

    ex, top5, tail_cands, should_abstain = candidate
    fresh, slugs, src_titles = yrt.prepare_scout_context(rt, top5, tail_cands)
    if not fresh:
        return None
    top5_ids = {hp.pointer.chunk_id for hp in top5}
    fresh_top = [hp for hp in fresh if hp.pointer.chunk_id in top5_ids]
    fresh_tail = [hp for hp in fresh if hp.pointer.chunk_id not in top5_ids]
    gold_docs = getattr(ex, "gold_docs", None)
    gold_answers = getattr(ex, "gold_answers", ()) or ()
    if should_abstain:
        full_gcids: list[int] = []
        gold_doc_chunk_groups: list[list[int]] = []
    else:
        gold_doc_chunk_groups = [
            list(dict.fromkeys(grp)) for g in dict.fromkeys(gold_docs or ()) if (grp := by_gold.get(g, ()))
        ]
        full_gcids = list(dict.fromkeys([cid for grp in gold_doc_chunk_groups for cid in grp]))
        if not full_gcids:
            return None
    ex_out = dspy.Example(
        query=str(ex.question),
        passages=ywiki.format_scout_passages(fresh_top, source_titles=src_titles, tail_passages=fresh_tail),
        existing_slugs=", ".join(slugs) if slugs else "none",
        source_titles=src_titles,
        fresh_ids=[hp.pointer.chunk_id for hp in fresh],
        pass1_top5_ids=[hp.pointer.chunk_id for hp in top5],
        gold_chunk_ids=full_gcids,
        full_gold_chunk_ids=full_gcids,
        gold_doc_chunk_groups=gold_doc_chunk_groups,
        gold_source_titles={cid: all_titles[cid] for cid in full_gcids if cid in all_titles},
        gold_docs=gold_docs,
        gold_answers=list(gold_answers),
        should_abstain=should_abstain,
        chunk_size=chunk_size,
    ).with_inputs("query", "passages", "existing_slugs")
    assert isinstance(ex_out, dspy.Example)
    return ex_out


def assemble_scout_examples(
    rt: yrt.YawRuntime,
    active_candidates: Sequence[tuple[dspy.Example, list[yc.HydratedPassage], tuple[tuple[int, float], ...], bool]],
    precomputed_golds: tuple[dict[str, list[int]], dict[int, str]],
    *,
    chunk_size: int,
) -> list[dspy.Example]:
    """Format scanned Scout candidates into `dspy.Example` inputs with precomputed gold chunk IDs."""
    by_gold, all_titles = precomputed_golds
    built = (_build_scout_example(rt, cand, by_gold, all_titles, chunk_size=chunk_size) for cand in active_candidates)
    return [ex_out for ex_out in built if ex_out is not None]


def collect_split_scout_examples(
    rt: yrt.YawRuntime,
    examples: Sequence[dspy.Example],
    *,
    chunk_size: int,
    precomputed_golds: tuple[dict[str, list[int]], dict[int, str]] | None = None,
) -> tuple[list[dspy.Example], float | None]:
    """Scan a split and assemble its Scout training/validation examples."""
    active, avg_r5 = scan_split_scout_candidates(rt, examples)
    if precomputed_golds is None:
        unique_golds: dict[str, None] = {}
        for ex, _, _, should_abstain in active:
            if not should_abstain:
                for g in getattr(ex, "gold_docs", None) or ():
                    unique_golds.setdefault(g, None)
        precomputed_golds = precompute_corpus_gold_chunks(rt, list(unique_golds))
    return assemble_scout_examples(rt, active, precomputed_golds, chunk_size=chunk_size), avg_r5
