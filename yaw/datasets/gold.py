"""Gold answer and supporting passage extractors across supported QA schemas."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from yaw.core import render_document_text
from yaw.datasets.bundles import dataset_spec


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


def rendered_row_text(row: Mapping[str, Any]) -> str:
    """Render title and text/content fields of a raw corpus row into canonical Markdown text."""
    title = str(row.get("title", "")).strip()
    raw_body = row["text"] if "text" in row else row.get("content", "")
    body = str(raw_body).strip()
    return render_document_text(title, body)


def corpus_lookup(corpus: Sequence[Mapping[str, Any]] | None) -> dict[str, str]:
    """Build a mapping from document ID to rendered corpus Markdown text."""
    return {
        cid: rendered_row_text(row)
        for row in (corpus or ())
        if (cid := str(row.get("idx") or row.get("id") or row.get("doc_id") or ""))
    }


def _passage_body(item: Mapping[str, Any], fallback_key: str) -> str:
    if "text" in item:
        return str(item["text"]).strip()
    if fallback_key:
        return str(item.get(fallback_key, "")).strip()
    return ""


def _extract_keyed_passages(sample: Mapping[str, Any], *, supporting_only: bool) -> list[str] | None:
    for key, fb_key, def_sup in (("contexts", "", False), ("paragraphs", "paragraph_text", True)):
        if key in sample:
            return [
                render_document_text(str(it.get("title", "")).strip(), _passage_body(it, fb_key))
                for it in sample[key]
                if not supporting_only or it.get("is_supporting", def_sup)
            ]
    return None


def extract_sample_passages(
    sample: Mapping[str, Any],
    *,
    separator: str = " ",
    supporting_only: bool = False,
    corpus_by_id: Mapping[str, str] | None = None,
) -> list[str]:
    """Extract rendered passages (supporting-only or full context) for one QA sample."""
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
    if (keyed := _extract_keyed_passages(sample, supporting_only=supporting_only)) is not None:
        return keyed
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
    id_map = dict(corpus_by_id) if corpus_by_id is not None and bool(corpus_by_id) else corpus_lookup(corpus)
    return [
        list(dict.fromkeys(extract_sample_passages(s, separator=separator, supporting_only=True, corpus_by_id=id_map)))
        for s in samples
    ]
