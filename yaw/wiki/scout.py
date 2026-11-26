"""Bare DSPy wiki card scouting and synthesis triggered by low-confidence recall or stale wiki cards."""

from __future__ import annotations

import math
from collections.abc import Sequence

import dspy

from yaw.core import HydratedPassage, extract_inline_chunk_ids, normalize_ast_heading
from yaw.retrieval import SearchResult, build_recall_payload, format_recall_text

from .cards import validate_wiki_slug


class ScoutCardSignature(dspy.Signature):
    """Synthesize a concise, strictly grounded wiki note card from retrieved passages citing [chunk_id=<int>]
    spans, or output 'ABSTAIN' in body when retrieved passages lack sufficient grounded evidence."""

    query: str = dspy.InputField(desc="Query that triggered wiki card synthesis.")
    passages: str = dspy.InputField(desc="Disk-verified retrieved passages with [chunk_id=<int>] provenance spans.")
    existing_slugs: str = dspy.InputField(
        desc="Existing wiki card slugs (avoid clobbering fresh user cards) or 'none'."
    )
    slug: str = dspy.OutputField(desc="Clean relative kebab-case slug without .md suffix.")
    title: str = dspy.OutputField(desc="Concise H1 heading title for the synthesized wiki card.")
    kind: str = dspy.OutputField(desc="Card kind such as 'note', 'synthesis', or 'contradiction'.")
    body: str = dspy.OutputField(
        desc="Concise grounded Markdown body citing [chunk_id=<int>], or 'ABSTAIN' if evidence is insufficient."
    )


def is_fresh_passage(passage: HydratedPassage) -> bool:
    """Return True when a hydrated passage is fresh on disk and contains non-whitespace text."""
    return not passage.stale_on_disk and bool(passage.text.strip())


def should_queue_scout(search_result: SearchResult | None, passages: Sequence[HydratedPassage]) -> bool:
    """Return True when recall needs synthesis (weak log_bf, incomplete coverage, or stale wiki card)."""
    if search_result is None or not any(is_fresh_passage(hp) for hp in passages):
        return False
    if any(hp.stale_on_disk and hp.pointer.provenance == "wiki" for hp in passages):
        return True
    if not math.isfinite(search_result.log_bf) or search_result.log_bf <= 0.0:
        return True
    return search_result.coverage < 0.5 and bool(search_result.next_candidates)


def _validate_scout_prediction(
    pred: object,
    fresh_passages: Sequence[HydratedPassage],
) -> tuple[str, str, str, str, tuple[int, ...]] | None:
    raw_slug: object = getattr(pred, "slug", "")
    raw_title: object = getattr(pred, "title", "")
    raw_body: object = getattr(pred, "body", "")
    raw_kind: object = getattr(pred, "kind", "")

    if not isinstance(raw_body, str) or not (clean_body := raw_body.strip()):
        return None
    if clean_body.casefold() == "abstain":
        return None
    if not isinstance(raw_title, str) or not (clean_title := normalize_ast_heading(raw_title)):
        return None
    if not isinstance(raw_slug, str):
        return None
    try:
        clean_slug = validate_wiki_slug(raw_slug.lower().replace(" ", "-"))
    except ValueError:
        return None
    fresh_ids = [hp.pointer.chunk_id for hp in fresh_passages]
    fresh_id_set = set(fresh_ids)
    if inline_ids := extract_inline_chunk_ids(clean_body):
        if any(cid not in fresh_id_set for cid in inline_ids):
            return None
        cited_ids = tuple(inline_ids)
    else:
        cited_ids = tuple(fresh_ids)
    clean_kind = raw_kind.strip().lower() if isinstance(raw_kind, str) and raw_kind.strip() else "note"
    return clean_slug, clean_title, clean_body, clean_kind, cited_ids


def synthesize_scout_card(
    query: str,
    passages: Sequence[HydratedPassage],
    lm: dspy.LM,
    *,
    existing_slugs: Sequence[str] = (),
) -> tuple[str, str, str, str, tuple[int, ...]] | None:
    """Synthesize `(slug, title, body, kind, cited_chunk_ids)` via `dspy.Predict`, or return `None`."""
    clean_query = query.strip()
    fresh_passages = [hp for hp in passages if is_fresh_passage(hp)]
    if not clean_query or not fresh_passages:
        return None

    formatted = format_recall_text(build_recall_payload(fresh_passages))
    slugs_hint = ", ".join(existing_slugs) if existing_slugs else "none"
    predictor = dspy.Predict(ScoutCardSignature)
    with dspy.context(lm=lm):
        pred = predictor(query=clean_query, passages=formatted, existing_slugs=slugs_hint)
    return _validate_scout_prediction(pred, fresh_passages)
