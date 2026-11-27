"""Pure text normalization, gold document matching, and QA/retrieval evaluation metrics."""

from __future__ import annotations

import hashlib
import re
import string
import unicodedata
from collections import Counter
from collections.abc import Sequence

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_ARTICLE_RE = re.compile(r"\b(?:a|an|the)\b")
_OMITTED_LINES_RE = re.compile(r"\n?\[\.\.\.\s*lines\s+\d+-\d+\s+omitted\s*\.\.\.\]\n?")


def normalize_answer(text: str) -> str:
    """Apply canonical SQuAD NFD normalization (lowercase, drop punctuation and articles)."""
    cleaned = unicodedata.normalize("NFD", text).lower().translate(_PUNCT_TABLE)
    return " ".join(_ARTICLE_RE.sub(" ", cleaned).split())


def compute_qa_em_f1(pred_str: str, gold_answers: Sequence[str]) -> tuple[float, float]:
    """Compute best-reference normalized Exact Match and token F1 across `gold_answers`."""
    if not gold_answers:
        return 0.0, 0.0
    norm_pred = normalize_answer(pred_str)
    pred_toks = norm_pred.split()
    n_pred = len(pred_toks)
    pred_counts = Counter(pred_toks) if n_pred else None
    best_em = best_f1 = 0.0
    for gold in gold_answers:
        norm_gold = normalize_answer(gold)
        if norm_pred == norm_gold:
            return (1.0, 1.0) if n_pred else (1.0, 0.0)
        if pred_counts is None:
            continue
        gold_toks = norm_gold.split()
        if not gold_toks:
            continue
        gold_counts = Counter(gold_toks)
        num_same = sum(min(cnt, gold_counts[tok]) for tok, cnt in pred_counts.items() if tok in gold_counts)
        if num_same:
            f1 = (2.0 * num_same) / (n_pred + len(gold_toks))
            if f1 > best_f1:
                best_f1 = f1
    return best_em, best_f1


def _segments_match_gold(segments: list[str], ws_gold: str) -> bool:
    ws_segs = [ws for seg in segments if (ws := " ".join(seg.split()))]
    if ws_segs and sum(len(s) for s in ws_segs) >= 20 and all(s in ws_gold for s in ws_segs):
        return True
    if "\n" not in segments[0]:
        return False
    seg0_body = " ".join(segments[0].split("\n", 1)[1].split())
    body_segs = [seg0_body, *ws_segs[1:]] if seg0_body else ws_segs[1:]
    return bool(body_segs and sum(len(s) for s in body_segs) >= 20 and all(s in ws_gold for s in body_segs))


def _body_matches_gold(clean_ret: str, clean_gold: str, ws_ret: str, ws_gold: str) -> bool:
    if len(ws_ret) >= 20 and (ws_ret in ws_gold or ws_gold in ws_ret):
        return True
    if "\n" in clean_ret:
        body = " ".join(clean_ret.split("\n", 1)[1].split())
        if len(body) >= 20 and (body in ws_gold or ws_gold in body):
            return True
    if "\n" in clean_gold:
        gold_body = " ".join(clean_gold.split("\n", 1)[1].split())
        if len(gold_body) >= 20:
            return gold_body in ws_ret
    return False


def doc_matches_gold(retrieved_doc: str, gold_doc: str) -> bool:
    """Match retrieved passages to gold passages across crops, title prefixes, and omitted spans."""
    if retrieved_doc == gold_doc:
        return True
    raw_ret = retrieved_doc.split("\n[... AST section cropped", 1)[0].strip()
    clean_gold = gold_doc.strip()
    if not raw_ret or not clean_gold:
        return False
    segments = [seg.strip() for seg in _OMITTED_LINES_RE.split(raw_ret) if seg.strip()]
    clean_ret = "\n".join(segments) if segments else ""
    if not clean_ret:
        return False
    if (
        clean_ret == clean_gold
        or (clean_ret.startswith("chunk-") and clean_ret == "chunk-" + hashlib.md5(clean_gold.encode()).hexdigest())
        or (clean_gold.startswith("chunk-") and clean_gold == "chunk-" + hashlib.md5(clean_ret.encode()).hexdigest())
    ):
        return True
    for pfx in ("Wikipedia Title: ", "Title: ", "# "):
        clean_ret, clean_gold = clean_ret.removeprefix(pfx).strip(), clean_gold.removeprefix(pfx).strip()
        if segments:
            segments[0] = segments[0].removeprefix(pfx).strip()
    ws_ret, ws_gold = " ".join(clean_ret.split()), " ".join(clean_gold.split())
    if clean_ret == clean_gold or ws_ret == ws_gold:
        return True
    if len(segments) > 1 and _segments_match_gold(segments, ws_gold):
        return True
    return _body_matches_gold(clean_ret, clean_gold, ws_ret, ws_gold)


def _first_match_rank(ret_slice: Sequence[str], gold: str) -> int | None:
    for idx, retrieved in enumerate(ret_slice, 1):
        if doc_matches_gold(retrieved, gold):
            return idx
    return None


def _query_recall_row(
    golds: Sequence[str],
    retrieved: Sequence[str],
    k_keys: Sequence[tuple[int, str]],
    max_k: int,
) -> dict[str, float]:
    ug = list(dict.fromkeys(golds))
    if not ug:
        return {key: 0.0 for _, key in k_keys}
    ret_slice = retrieved[:max_k]
    ranks = [rank for g in ug if (rank := _first_match_rank(ret_slice, g)) is not None]
    n_ug = len(ug)
    return {key: sum(1 for r in ranks if r <= k) / n_ug for k, key in k_keys}


def score_retrieval_recalls(
    gold_docs: Sequence[Sequence[str]],
    retrieved_docs: Sequence[Sequence[str]],
    k_list: Sequence[int] = (1, 2, 5, 10, 20),
) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Compute proportional per-query and pooled `Recall@k` scores."""
    if len(gold_docs) != len(retrieved_docs):
        raise ValueError("gold_docs and retrieved_docs must have the same length.")
    sorted_k = sorted(set(k_list))
    if not sorted_k or any(k < 1 for k in sorted_k):
        raise ValueError("k_list must contain at least one positive integer.")
    per_ex: list[dict[str, float]] = []
    pooled: dict[str, float] = {f"Recall@{k}": 0.0 for k in sorted_k}
    max_k = sorted_k[-1]
    k_keys = [(k, f"Recall@{k}") for k in sorted_k]
    for golds, retrieved in zip(gold_docs, retrieved_docs, strict=True):
        ex = _query_recall_row(golds, retrieved, k_keys, max_k)
        for key, val in ex.items():
            pooled[key] += val
        per_ex.append(ex)
    return ({k: round(v / len(gold_docs), 4) for k, v in pooled.items()} if gold_docs else pooled), per_ex


def score_qa_em_f1(
    gold_answers: Sequence[Sequence[str]], predicted_answers: Sequence[str]
) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Compute pooled and per-example best-reference `ExactMatch` and `F1`."""
    if len(gold_answers) != len(predicted_answers):
        raise ValueError("gold_answers and predicted_answers must have the same length.")
    per_ex: list[dict[str, float]] = []
    tot_em = 0.0
    tot_f1 = 0.0
    for g, p in zip(gold_answers, predicted_answers, strict=True):
        em, f1 = compute_qa_em_f1(p, g)
        tot_em += em
        tot_f1 += f1
        per_ex.append({"ExactMatch": em, "F1": f1})
    n = len(gold_answers)
    return ({"ExactMatch": tot_em / n, "F1": tot_f1 / n} if n else {"ExactMatch": 0.0, "F1": 0.0}), per_ex
