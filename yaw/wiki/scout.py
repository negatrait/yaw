"""Bare DSPy SKOS-bridging wiki card scouting and LM declaration."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import dspy
import dspy.lm15 as lm15

from yaw.core import (
    ChunkPointer,
    HydratedPassage,
    YawConfig,
    YawRuntimeError,
    extract_inline_chunk_ids,
    is_strict_int,
    normalize_ast_heading,
)
from yaw.retrieval import SearchResult, build_recall_payload, format_recall_text

from .cards import validate_wiki_slug

_VALID_SCOUT_KINDS: frozenset[str] = frozenset({"concept", "synthesis", "contradiction", "note"})
_ITEM_SPLIT_RE = re.compile(r"[,;\n]+")
_PLACEHOLDER_ITEMS: frozenset[str] = frozenset({"none", "n/a", "na", "null"})
_PASSAGE_HEAD_RE = re.compile(r"^\[chunk_id=(\d+)\]\s+\([^)\n]+\)\s+score=([-+]?\d+(?:\.\d+)?):$", re.MULTILINE)
_SLUG_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _sanitize_scout_slug(raw: str) -> str:
    norm = raw.strip().replace("\\", "/")
    if (
        not norm
        or norm.startswith("/")
        or norm.endswith("/")
        or ":" in norm
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in norm)
    ):
        return raw
    suffix = ""
    if norm.lower().endswith(".md") and not norm.lower().endswith(".tmp.md"):
        suffix = ".md"
        norm = norm[:-3]
    parts: list[str] = []
    for part in norm.split("/"):
        if not part or part in (".", "..") or part.startswith(".") or part.lower().endswith(".tmp"):
            return raw
        ascii_part = unicodedata.normalize("NFKD", part).encode("ascii", "ignore").decode("ascii").lower()
        kebab = _SLUG_NON_ALNUM_RE.sub("-", ascii_part).strip("-")
        if not kebab:
            return raw
        parts.append(kebab)
    return "/".join(parts) + suffix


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
    """Investigate incomplete retrieval via search/graph tools and synthesize a concise SKOS-bridging wiki note
    citing verified [chunk_id=<int>] spans, or output 'ABSTAIN' in body."""

    query: str = dspy.InputField(desc="Query that triggered wiki card synthesis.")
    passages: str = dspy.InputField(desc="Initial disk-verified passages with [chunk_id=<int>] provenance spans.")
    existing_slugs: str = dspy.InputField(desc="Existing wiki card slugs (avoid clobbering fresh cards) or 'none'.")
    slug: str = dspy.OutputField(desc="Clean relative kebab-case slug without .md suffix.")
    pref_label: str = dspy.OutputField(desc="Concise SKOS preferred H1 title (skos:prefLabel) for the wiki card.")
    alt_labels: str = dspy.OutputField(desc="Comma-separated SKOS aliases (skos:altLabel) bridging query, or 'none'.")
    related_titles: str = dspy.OutputField(
        desc=(
            "Comma-separated exact source H1 Title(s) copied from the 'Title:' lines "
            "of cited passages (skos:related), or 'none'."
        )
    )
    kind: str = dspy.OutputField(desc="Card kind: 'concept', 'synthesis', or 'contradiction'.")
    body: str = dspy.OutputField(
        desc=(
            "Concise Markdown body (~300-600 chars so full card stays <= 1000 UTF-8 bytes) citing "
            "verified [chunk_id=<int>] spans (use search_passages, expand_neighbors, lexical_grep, or read_chunk "
            "to dig up missed hops when initial passages are incomplete), or 'ABSTAIN' if corpus lacks evidence."
        )
    )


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


def build_scout_predictor(
    tools: Sequence[Any] = (),
    *,
    max_iters: int = 4,
    artifact_path: Path | None = None,
) -> dspy.ReAct:
    """Instantiate bare `dspy.ReAct(ScoutCardSignature)` and optionally load a validated compiled JSON."""
    if not is_strict_int(max_iters, min_value=1):
        raise YawRuntimeError("INVALID_INPUT", "max_iters must be >= 1.")
    predictor = dspy.ReAct(ScoutCardSignature, tools=list(tools), max_iters=max_iters)
    load_validated_dspy_artifact(
        predictor,
        artifact_path,
        label="compiled scout",
        schema_ok=lambda p: isinstance(p.get("react"), dict) and "generate_action" not in p,
        schema_error=(
            f"Compiled scout at {artifact_path} has incompatible predictor schema "
            "(expected 'react' without 'generate_action')."
        ),
    )
    if tools:
        predictor.react.update_config(tool_choice="required")
    return predictor


def _field(obj: Any, key: str, default: Any = None) -> Any:
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def extract_observed_chunk_ids(pred: Any) -> tuple[int, ...]:
    """Return deduplicated `[chunk_id=<int>]` identifiers observed in non-error ReAct tool results."""
    history_msgs = _field(_field(pred, "history"), "messages") or ()
    seen: dict[int, None] = {}
    for msg in history_msgs:
        if (tc := _field(msg, "tool_calls")) is None:
            continue
        calls = _field(tc, "tool_calls") or ()
        tcr = _field(tc, "tool_call_results")
        results = tcr if isinstance(tcr, list | tuple) else _field(tcr, "tool_call_results")
        if not results:
            continue
        by_id = {cid: _field(c, "name", "") for c in calls if (cid := _field(c, "id")) is not None}
        for i, res in enumerate(results):
            pos_name = _field(calls[i], "name", "") if i < len(calls) else ""
            name = _field(res, "name") or by_id.get(_field(res, "tool_call_id")) or pos_name
            val = _field(res, "value")
            if name == "submit" or _field(res, "is_error") or not isinstance(val, str):
                continue
            for m in _PASSAGE_HEAD_RE.finditer(val):
                if not val[m.end() :].lstrip().startswith("[STALE ON DISK]"):
                    seen[int(m.group(1))] = None
    return tuple(seen)


def is_fresh_passage(passage: HydratedPassage) -> bool:
    """Return True when a hydrated passage is fresh on disk and contains non-whitespace text."""
    return not passage.stale_on_disk and bool(passage.text.strip())


def format_scout_passages(passages: Sequence[HydratedPassage], source_titles: Mapping[int, str] | None = None) -> str:
    """Format hydrated passages for Scout synthesis, exposing exact H1 document titles when available."""
    if not passages or source_titles is None or not bool(source_titles):
        return format_recall_text(build_recall_payload(passages))
    blocks: list[str] = []
    for hp in passages:
        src = hp.pointer
        head = f"[chunk_id={src.chunk_id}] ({src.rel_posix_path}:{src.start_line}-{src.end_line}) score={hp.score:.3f}:"
        if hp.stale_on_disk:
            blocks.append(f"{head}\n[STALE ON DISK] {src.rel_posix_path}")
        elif title := normalize_ast_heading(source_titles.get(src.chunk_id, "")):
            blocks.append(f"{head}\nTitle: {title}\n{hp.text}")
        else:
            blocks.append(f"{head}\n{hp.text}")
    return "\n\n".join(blocks)


def should_queue_scout(search_result: SearchResult | None, passages: Sequence[HydratedPassage]) -> bool:
    """Return True when recall needs synthesis (weak certainty, competitive tail, or stale wiki card)."""
    if search_result is None or not any(is_fresh_passage(hp) for hp in passages):
        return False
    if any(hp.stale_on_disk and hp.pointer.provenance == "wiki" for hp in passages):
        return True
    if any(is_fresh_passage(hp) and hp.pointer.provenance == "wiki" for hp in passages):
        return False
    if not math.isfinite(search_result.log_bf) or search_result.log_bf <= math.log(2.0):
        return True
    if search_result.top1_cosine < 1.0 / math.sqrt(max(2.0, search_result.d_eff)):
        return True
    if search_result.coverage < 0.5 and search_result.next_candidates:
        fresh_scores = [max(0.0, hp.score) for hp in passages if is_fresh_passage(hp)]
        top_mean = sum(fresh_scores) / max(1, len(fresh_scores))
        max_next = max((sc for _, sc in search_result.next_candidates), default=0.0)
        return top_mean <= 0.0 or max_next >= 0.25 * top_mean
    return False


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
        clean_slug = validate_wiki_slug(_sanitize_scout_slug(raw_slug))
    except ValueError as exc:
        return None, f"Invalid slug {raw_slug!r}: {exc}"
    fresh_ids = tuple([hp.pointer.chunk_id for hp in fresh_passages])
    if inline_ids := extract_inline_chunk_ids(clean_body):
        fresh_id_set = frozenset(fresh_ids)
        if not fresh_id_set.issuperset(inline_ids):
            return None, f"Body cites ungrounded [chunk_id]; allowed fresh IDs: {sorted(fresh_id_set)}."
        cited_ids, cited_body = tuple(inline_ids), clean_body
    else:
        return None, (
            "Cite supporting source passages explicitly with exact [chunk_id=<int>] markers "
            "(not bare [id] or <chunk_id=...>)."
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
    tools: Sequence[Any] = (),
    max_iters: int = 4,
    existing_slugs: Sequence[str] = (),
    source_titles: Mapping[int, str] | None = None,
    resolve_chunk_fn: Callable[[Sequence[int]], tuple[Sequence[HydratedPassage], Mapping[int, str]]] | None = None,
    predictor: dspy.ReAct | None = None,
    max_body_bytes: int | None = None,
) -> tuple[str, str, str, str, tuple[int, ...]] | None:
    """Synthesize `(slug, pref_label, body, kind, cited_chunk_ids)` via `dspy.ReAct`, or return `None`."""
    clean_query = query.strip()
    if not clean_query:
        return None
    fresh = [hp for hp in passages if is_fresh_passage(hp)]
    if not fresh:
        return None
    p_txt = format_scout_passages(fresh, source_titles=source_titles)
    s_hint = ", ".join(existing_slugs) or "none"
    active_predictor = predictor if predictor is not None else build_scout_predictor(tools=tools, max_iters=max_iters)
    with dspy.context(lm=lm):
        pred = active_predictor(query=clean_query, passages=p_txt, existing_slugs=s_hint)
    if (reason := getattr(pred, "termination_reason", None)) is not None and reason not in ("submit", "forced_submit"):
        return None
    merged_fresh = list(fresh)
    merged_titles = dict(source_titles or {})
    known_ids = {hp.pointer.chunk_id for hp in merged_fresh}
    if extra_ids := [cid for cid in extract_observed_chunk_ids(pred) if cid not in known_ids]:
        if resolve_chunk_fn is not None:
            extra_passages, extra_titles = resolve_chunk_fn(extra_ids)
            for hp in extra_passages:
                if is_fresh_passage(hp) and hp.pointer.chunk_id not in known_ids:
                    merged_fresh.append(hp)
                    known_ids.add(hp.pointer.chunk_id)
            merged_titles.update(extra_titles)
        else:
            merged_fresh.extend(
                HydratedPassage(ChunkPointer(cid, f"tool_{cid}.md", "", 1, 1), f"observed {cid}", 1.0)
                for cid in extra_ids
            )
    return evaluate_scout_prediction(
        pred,
        merged_fresh,
        source_titles=merged_titles or None,
        auto_attach_related=True,
        max_body_bytes=max_body_bytes,
    )[0]
