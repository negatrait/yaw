"""Bare DSPy SKOS-bridging wiki card scouting and LM declaration."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import dspy
import dspy.lm15 as lm15

from yaw.core import HydratedPassage, YawConfig, YawRuntimeError, extract_inline_chunk_ids, normalize_ast_heading
from yaw.retrieval import SearchResult, build_recall_payload, format_recall_text

from .cards import validate_wiki_slug

_VALID_SCOUT_KINDS: frozenset[str] = frozenset({"concept", "synthesis", "contradiction", "note"})
_ITEM_SPLIT_RE = re.compile(r"[,;\n]+")
_PLACEHOLDER_ITEMS: frozenset[str] = frozenset({"none", "n/a", "na", "null"})


def create_lm(cfg: YawConfig, *, temperature: float = 1.0) -> dspy.LM:
    """Declare the required native tool protocol for the configured compatible endpoint."""
    model = cfg.qa_model if "/" in cfg.qa_model else f"{cfg.provider}/{cfg.qa_model}"
    if model.startswith("openai/"):
        policy = lm15.AccessPolicy(
            provider="yaw-openai", base_url=cfg.base_url, supports=lm15.EndpointSupport(complete=True)
        )
        lm15.register_provider(
            lm15.ProviderDefinition.chat(policy, compat=lm15.OpenAIChatCompat(max_tokens_field="max_tokens")),
            supports=lm15.ModelSupport(function_calling=True),
            replace=True,
        )
        model = "yaw-openai/" + model.removeprefix("openai/")
    return dspy.LM(
        model,
        model_type="chat",
        engine="lm15",
        temperature=temperature,
        max_tokens=cfg.max_output_tokens,
        cache=False,
        num_retries=3,
        api_base=cfg.base_url,
        api_key=cfg.api_key or "yaw",
    )


class ScoutCardSignature(dspy.Signature):
    """Synthesize a concise SKOS-bridging wiki note citing [chunk_id=<int>], or output 'ABSTAIN' in body."""

    query: str = dspy.InputField(desc="Query that triggered wiki card synthesis.")
    passages: str = dspy.InputField(desc="Disk-verified retrieved passages with [chunk_id=<int>] provenance spans.")
    existing_slugs: str = dspy.InputField(desc="Existing wiki card slugs (avoid clobbering fresh cards) or 'none'.")
    slug: str = dspy.OutputField(desc="Clean relative kebab-case slug without .md suffix.")
    pref_label: str = dspy.OutputField(desc="Concise SKOS preferred H1 title (skos:prefLabel) for the wiki card.")
    alt_labels: str = dspy.OutputField(desc="Comma-separated SKOS aliases (skos:altLabel) bridging query, or 'none'.")
    related_titles: str = dspy.OutputField(desc="Comma-separated exact cited doc H1s (skos:related), or 'none'.")
    kind: str = dspy.OutputField(desc="Card kind: 'concept', 'synthesis', or 'contradiction'.")
    body: str = dspy.OutputField(desc="Concise Markdown body citing [chunk_id=<int>], or 'ABSTAIN' if insufficient.")


def load_validated_dspy_artifact(
    predictor: Any,
    artifact_path: Path | None,
    *,
    label: str,
    schema_ok: Callable[[dict[str, Any]], bool],
    schema_error: str,
) -> None:
    """Validate and load a compiled DSPy JSON artifact onto `predictor`, decoupling its LM."""
    if artifact_path is not None and artifact_path.is_file():
        try:
            payload = json.loads(artifact_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise YawRuntimeError("INVALID_INPUT", f"Invalid {label} JSON at {artifact_path}: {exc}") from exc
        if not isinstance(payload, dict) or not schema_ok(payload):
            raise YawRuntimeError("INVALID_INPUT", schema_error)
        predictor.load(str(artifact_path))
        predictor.set_lm(None)


def build_scout_predictor(*, artifact_path: Path | None = None) -> dspy.Predict:
    """Instantiate bare `dspy.Predict(ScoutCardSignature)` and optionally load a validated compiled JSON."""
    predictor = dspy.Predict(ScoutCardSignature)
    load_validated_dspy_artifact(
        predictor,
        artifact_path,
        label="compiled scout",
        schema_ok=lambda p: isinstance(p.get("signature"), dict) and "react" not in p,
        schema_error=f"Compiled scout at {artifact_path} lacks 'signature' schema.",
    )
    return predictor


def is_fresh_passage(passage: HydratedPassage) -> bool:
    """Return True when a hydrated passage is fresh on disk and contains non-whitespace text."""
    return not passage.stale_on_disk and bool(passage.text.strip())


def should_queue_scout(search_result: SearchResult | None, passages: Sequence[HydratedPassage]) -> bool:
    """Return True when recall needs synthesis (weak log_bf, incomplete coverage, or stale wiki card)."""
    if search_result is None or not any(is_fresh_passage(hp) for hp in passages):
        return False
    if any(hp.stale_on_disk and hp.pointer.provenance == "wiki" for hp in passages):
        return True
    return (not math.isfinite(search_result.log_bf) or search_result.log_bf <= 0.0) or (
        search_result.coverage < 0.5 and bool(search_result.next_candidates)
    )


def parse_csv_items(raw: object) -> tuple[str, ...]:
    """Split comma/semicolon/newline text into deduplicated normalized items, dropping placeholders."""
    if not isinstance(raw, str) or not (s := raw.strip()):
        return ()
    dedup: dict[str, str] = {}
    for part in _ITEM_SPLIT_RE.split(s):
        if item := part.strip():
            item = (item.lstrip("-*•").strip() if item[0] in "-*•" else item).strip("`\"'")
            if " " in item or "\t" in item:
                item = " ".join(item.split())
            if item and (cf := item.casefold()) not in _PLACEHOLDER_ITEMS:
                dedup.setdefault(cf, item)
    return tuple(dedup.values())


def _verified_related(
    raw_related: object, cited_ids: tuple[int, ...], source_titles: Mapping[int, str] | None, auto_attach: bool
) -> list[str]:
    if source_titles is None or len(source_titles) == 0:
        return []
    allowed: dict[str, str] = {}
    for cid in cited_ids:
        if t := normalize_ast_heading(source_titles.get(cid, "")):
            allowed.setdefault(t.casefold(), t)
    if not allowed:
        return []
    verified = list(
        {
            cf: allowed[cf]
            for item in parse_csv_items(raw_related)
            if (cf := normalize_ast_heading(item).casefold()) in allowed
        }.values()
    )
    return verified if (verified or not auto_attach) else list(allowed.values())


def evaluate_scout_prediction(
    pred: object,
    fresh_passages: Sequence[HydratedPassage],
    *,
    source_titles: Mapping[int, str] | None = None,
    auto_attach_related: bool = True,
    max_body_bytes: int | None = None,
) -> tuple[tuple[str, str, str, str, tuple[int, ...]] | None, str]:
    """Validate and render a Scout prediction into `(slug, title, body, kind, cited_ids)` + diagnostic reason."""
    raw_body = getattr(pred, "body", "")
    if not isinstance(raw_body, str) or not (clean_body := raw_body.strip()):
        return None, "Body must be non-empty grounded Markdown or 'ABSTAIN'."
    if clean_body.casefold() == "abstain":
        return None, "abstain"
    raw_pref = getattr(pred, "pref_label", "")
    if not isinstance(raw_pref, str) or not raw_pref.strip():
        raw_pref = getattr(pred, "title", "")
    if not isinstance(raw_pref, str) or not (clean_pref := normalize_ast_heading(raw_pref)):
        return None, "pref_label must be a non-empty concise H1 title."
    if not isinstance(raw_slug := getattr(pred, "slug", ""), str):
        return None, "slug must be a valid relative kebab-case string."
    try:
        clean_slug = validate_wiki_slug(raw_slug.lower().replace(" ", "-"))
    except ValueError as exc:
        return None, f"Invalid slug {raw_slug!r}: {exc}"
    fresh_ids = tuple([hp.pointer.chunk_id for hp in fresh_passages])
    if inline_ids := extract_inline_chunk_ids(clean_body):
        fresh_id_set = frozenset(fresh_ids)
        if not fresh_id_set.issuperset(inline_ids):
            return None, f"Body cites ungrounded [chunk_id]; allowed fresh IDs: {sorted(fresh_id_set)}."
        cited_ids, cited_body = tuple(inline_ids), clean_body
    else:
        cited_ids, cited_body = (
            fresh_ids,
            f"{clean_body} {' '.join([f'[chunk_id={cid}]' for cid in fresh_ids])}".strip(),
        )
    pref_cf = clean_pref.casefold()
    alt = [lbl for lbl in parse_csv_items(getattr(pred, "alt_labels", "")) if lbl.casefold() != pref_cf]
    rel = _verified_related(getattr(pred, "related_titles", ""), cited_ids, source_titles, auto_attach_related)
    rk: object = getattr(pred, "kind", "")
    clean_kind = "concept"
    if isinstance(rk, str):
        norm_kind = rk.strip().lower()
        if norm_kind in _VALID_SCOUT_KINDS:
            clean_kind = norm_kind
    alt_s, rel_s = ", ".join(alt) or "none", ", ".join(rel) or "none"
    rendered = f"{cited_body}\n\n**Aliases (`skos:altLabel`):** {alt_s}\n**Related (`skos:related`):** {rel_s}"
    if max_body_bytes is not None and (b := len(f"# {clean_pref}\n\n{rendered}\n".encode())) > max_body_bytes:
        return None, f"Rendered card is {b} UTF-8 bytes, exceeding chunk_size={max_body_bytes}; keep concise."
    return (clean_slug, clean_pref, rendered, clean_kind, cited_ids), "ok"


def synthesize_scout_card(
    query: str,
    passages: Sequence[HydratedPassage],
    lm: dspy.LM,
    *,
    existing_slugs: Sequence[str] = (),
    source_titles: Mapping[int, str] | None = None,
    predictor: dspy.Predict | None = None,
) -> tuple[str, str, str, str, tuple[int, ...]] | None:
    """Synthesize `(slug, pref_label, body, kind, cited_chunk_ids)` via `dspy.Predict`, or return `None`."""
    clean_query = query.strip()
    if not clean_query:
        return None
    fresh = [hp for hp in passages if is_fresh_passage(hp)]
    if not fresh:
        return None
    p_txt, s_hint = format_recall_text(build_recall_payload(fresh)), ", ".join(existing_slugs) or "none"
    with dspy.context(lm=lm):
        pred = (predictor or build_scout_predictor())(query=clean_query, passages=p_txt, existing_slugs=s_hint)
    return evaluate_scout_prediction(pred, fresh, source_titles=source_titles, auto_attach_related=True)[0]
