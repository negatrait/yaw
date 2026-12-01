"""GEPA rich-feedback metric for bare ReAct QA compilation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import yaw.core as yc
import yaw.datasets as yds
import yaw.qa as yqa
from yaw.optimize.datasets import extract_gold_strings, extract_passage_blocks, is_refusal_gold

if TYPE_CHECKING:
    import dspy
    from dspy.teleprompt.gepa.gepa_utils import DSPyTrace, ScoreWithFeedback


def score_feedback(score: float, feedback: str) -> ScoreWithFeedback:
    """Wrap `(score, feedback)` in a `ScoreWithFeedback` container."""
    from dspy.teleprompt.gepa.gepa_utils import ScoreWithFeedback

    return ScoreWithFeedback(score=float(score), feedback=feedback)


def _split_observed_passages(obs_blocks: Sequence[str]) -> list[str]:
    passages: list[str] = []
    for blk in obs_blocks:
        if blocks := extract_passage_blocks(blk):
            passages.extend(body for _, body in blocks if body)
        elif stripped := blk.strip():
            passages.append(stripped)
    return passages


def qa_gepa_metric(
    gold: dspy.Example,
    pred: dspy.Prediction,
    trace: DSPyTrace | None = None,
    pred_name: str | None = None,
    pred_trace: DSPyTrace | None = None,
) -> ScoreWithFeedback:
    """5-argument GEPA metric enforcing hard abstention/grounding gates and parameter-free utility."""
    _ = (trace, pred_name, pred_trace)
    raw_ans = str(getattr(pred, "answer", "") or "").strip()
    gold_docs, gold_answers = extract_gold_strings(gold)
    obs_blocks, tool_calls, seen_chunks = yqa.collect_tool_history(pred)
    cites = yc.extract_inline_chunk_ids(raw_ans)
    clean_ans = yc.strip_inline_citations(raw_ans)
    abstained = yqa.is_abstain_reply(clean_ans)

    if is_refusal_gold(gold_docs, gold_answers):
        if abstained and not cites:
            return score_feedback(1.0, f"Correctly abstained with zero citations (tool_calls={tool_calls}).")
        if abstained:
            return score_feedback(0.0, "Abstention must not include [chunk_id=<int>] citations.")
        return score_feedback(0.0, f"Corpus lacks evidence; output exact '{yqa.ABSTAIN_REPLY}' with zero citations.")

    if abstained:
        return score_feedback(
            0.0, "Do not abstain on an answerable question; retrieve evidence and cite [chunk_id=<int>]."
        )

    em, f1 = yds.compute_qa_em_f1(clean_ans, gold_answers)
    cite_score = (sum(c in seen_chunks for c in cites) / len(cites)) if cites else 0.0
    if not cites or cite_score < 1.0:
        return score_feedback(
            0.0,
            f"F1={f1:.3f}, EM={em:.1f}, citation_grounding={cite_score:.2f}, tool_calls={tool_calls}. "
            "Cite passages observed in non-error tool outputs using exact [chunk_id=<int>] markers.",
        )

    obs_passages = _split_observed_passages(obs_blocks)
    ev_recall: float | None = None
    if gold_docs is not None and bool(gold_docs):
        unique_gold = list(dict.fromkeys(gold_docs))
        k_ev = max(len(obs_passages), 1)
        ev_recall = yds.score_retrieval_recalls([unique_gold], [obs_passages], k_list=(k_ev,))[0][f"Recall@{k_ev}"]
        turn_eff = min(1.0, len(unique_gold) / max(1, tool_calls))
        pass_eff = 1.0 / (1.0 + math.log(max(1.0, len(obs_passages) / max(1, len(unique_gold)))))
        score = min(1.0, max(0.0, (f1 * ev_recall * turn_eff * pass_eff) ** 0.25))
    else:
        turn_eff = 1.0 / (1.0 + math.log(max(1, tool_calls)))
        score = min(1.0, max(0.0, (f1 * turn_eff) ** 0.5))

    notes = [
        f"F1={f1:.3f}, EM={em:.1f}, citation_grounding={cite_score:.2f}, "
        f"passages={len(obs_passages)}, tool_calls={tool_calls}."
    ]
    if f1 < 0.8 and gold_answers:
        notes.append(f"Expected concise answer matching {gold_answers[0]!r}, got {raw_ans!r}.")
    if ev_recall is not None and ev_recall < 1.0:
        notes.append(
            f"Evidence coverage={ev_recall:.2f}; issue follow-up `search_passages` or `expand_neighbors` calls."
        )
    return score_feedback(score, " ".join(notes))
