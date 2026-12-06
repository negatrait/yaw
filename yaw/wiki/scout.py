"""Bare DSPy SKOS-bridging wiki card scouting and LM declaration."""

from __future__ import annotations

import importlib.resources
import json
import re
import unicodedata
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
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
from yaw.retrieval import (
    CitationGraph,
    RetrievalIndex,
    build_recall_payload,
    format_recall_text,
)
from yaw.wiki.cards import (
    build_wiki_card_sources,
    format_markdown_sources_section,
    rewrite_chunk_citations_to_source_refs,
    validate_wiki_slug,
)
from yaw.wiki.gating import is_fresh_passage, passes_scout_novelty_gate

SCOUT_MAX_ITERS = 10
SCOUT_MAX_BODY_BYTES = 900
_VALID_SCOUT_KINDS: frozenset[str] = frozenset({"concept", "synthesis", "contradiction", "note"})
_ITEM_SPLIT_RE = re.compile(r"[,;\n]+")
_PLACEHOLDER_ITEMS: frozenset[str] = frozenset({"none", "n/a", "na", "null"})
PASSAGE_HEAD_RE = re.compile(r"^\[chunk_id=(\d+)\]\s+\([^)\n]+\)\s+score=([-+]?\d+(?:\.\d+)?):$", re.MULTILINE)
_SLUG_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_FACTS_HDR_RE = re.compile(r"(?im)^##\s+Facts\s*(?:\n|$)")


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
    """Investigate incomplete retrieval via search/graph tools and synthesize a high-density structured
    SKOS-bridging wiki card citing verified [chunk_id=<int>] spans from ranks 1-5, ranks 6-20, or
    unconnected docs, or output 'ABSTAIN'."""

    query: str = dspy.InputField(desc="Query that triggered wiki card synthesis.")
    passages: str = dspy.InputField(
        desc=(
            "Compact disk-verified passage previews for Pass-1 ranks 1-5 and ranks 6-20 "
            "with [chunk_id=<int>] provenance spans."
        )
    )
    existing_slugs: str = dspy.InputField(desc="Existing wiki card slugs (avoid clobbering fresh cards) or 'none'.")
    slug: str = dspy.OutputField(desc="Clean relative kebab-case slug without .md suffix.")
    pref_label: str = dspy.OutputField(desc="Concise SKOS preferred H1 title (skos:prefLabel) for the wiki card.")
    scope: str = dspy.OutputField(
        desc=(
            "One-line contrastive disambiguator (<= 120 chars) naming the exact entities/relation/artifact bridged, "
            "or 'none'."
        )
    )
    alt_labels: str = dspy.OutputField(
        desc=(
            "Comma-separated non-redundant SKOS bridge aliases (skos:altLabel) not already in "
            "pref_label, scope, or body, or 'none'."
        )
    )
    kind: str = dspy.OutputField(desc="Card kind: 'concept', 'synthesis', or 'contradiction'.")
    body: str = dspy.OutputField(
        desc=(
            "3-6 telegraphic atomic SVO Markdown bullets ('- Subject predicate object [chunk_id=<int>].') ending "
            "with a period so the compiled card (# pref_label + scope + ## Facts + ## Aliases + ## Sources) "
            "fits <= 900 UTF-8 bytes; use ranks 6-20 or tools to bridge missed hops, or output 'ABSTAIN'."
        )
    )


def read_react_dspy_artifact(artifact_path: Path | None, *, label: str) -> dict[str, Any] | None:
    """Read and validate a compiled bare-`dspy.ReAct` JSON artifact payload from disk."""
    if artifact_path is None or not artifact_path.is_file():
        return None
    try:
        payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise YawRuntimeError("INVALID_INPUT", f"Invalid {label} JSON at {artifact_path}: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("react"), dict) or "generate_action" in payload:
        raise YawRuntimeError(
            "INVALID_INPUT",
            f"{label.capitalize()} at {artifact_path} has incompatible predictor schema "
            "(expected 'react' dict without 'generate_action').",
        )
    return payload


def load_compiled_scout(
    predictor: Any,
    artifact_path: Path | None = None,
    *,
    use_bundled: bool = True,
) -> str | None:
    """Load validated compiled Scout weights, preferring local `artifact_path` over bundled defaults."""
    if (payload := read_react_dspy_artifact(artifact_path, label="compiled scout")) is not None:
        predictor.load_state(payload)
        predictor.set_lm(None)
        return "local"
    if use_bundled:
        bundled = importlib.resources.files("yaw").joinpath("compiled_scout.json")
        if bundled.is_file():
            with importlib.resources.as_file(bundled) as bundled_path:
                if (payload := read_react_dspy_artifact(bundled_path, label="bundled compiled scout")) is not None:
                    predictor.load_state(payload)
                    predictor.set_lm(None)
                    return "bundled"
    return None


def build_scout_predictor(
    tools: Sequence[Any] = (),
    *,
    max_iters: int = SCOUT_MAX_ITERS,
    artifact_path: Path | None = None,
    use_bundled: bool = True,
) -> dspy.ReAct:
    """Instantiate bare `dspy.ReAct(ScoutCardSignature)` and load local or bundled compiled JSON."""
    if not is_strict_int(max_iters, min_value=1):
        raise YawRuntimeError("INVALID_INPUT", "max_iters must be >= 1.")
    predictor = dspy.ReAct(ScoutCardSignature, tools=list(tools), max_iters=max_iters)
    load_compiled_scout(predictor, artifact_path, use_bundled=use_bundled)
    if tools:
        predictor.react.update_config(tool_choice="required")
    return predictor


def read_obj_field(obj: Any, key: str, default: Any = None) -> Any:
    """Read `key` from a mapping or attribute object with `default` fallback."""
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def iter_tool_observations(history_msgs: Sequence[Any]) -> Iterator[str]:
    """Yield successful text results from live or serialized DSPy ToolCalls."""
    for msg in history_msgs:
        if (tc := read_obj_field(msg, "tool_calls")) is None:
            continue
        calls = read_obj_field(tc, "tool_calls") or ()
        tcr = read_obj_field(tc, "tool_call_results")
        results = tcr if isinstance(tcr, list | tuple) else read_obj_field(tcr, "tool_call_results")
        if not results:
            continue
        by_id = {cid: read_obj_field(c, "name", "") for c in calls if (cid := read_obj_field(c, "id")) is not None}
        for i, res in enumerate(results):
            pos_name = read_obj_field(calls[i], "name", "") if i < len(calls) else ""
            name = read_obj_field(res, "name") or by_id.get(read_obj_field(res, "tool_call_id")) or pos_name
            val = read_obj_field(res, "value")
            if name == "submit" or read_obj_field(res, "is_error") or not isinstance(val, str):
                continue
            yield val


def extract_observed_chunk_ids(pred: Any) -> tuple[int, ...]:
    """Return deduplicated `[chunk_id=<int>]` identifiers observed in non-error ReAct tool results."""
    history_msgs = read_obj_field(read_obj_field(pred, "history"), "messages") or ()
    seen: dict[int, None] = {}
    for val in iter_tool_observations(history_msgs):
        for m in PASSAGE_HEAD_RE.finditer(val):
            if not val[m.end() :].lstrip().startswith("[STALE ON DISK]"):
                seen[int(m.group(1))] = None
    return tuple(seen)


def _preview_text(text: str, max_chars: int | None) -> str:
    if max_chars is None or len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max_chars]
    return text[: max_chars - 3].rstrip() + "..."


def _format_passage_blocks(
    passages: Sequence[HydratedPassage],
    source_titles: Mapping[int, str] | None,
    *,
    preview_chars: int | None = None,
) -> list[str]:
    blocks: list[str] = []
    titles = source_titles or {}
    for hp in passages:
        src = hp.pointer
        head = f"[chunk_id={src.chunk_id}] ({src.rel_posix_path}:{src.start_line}-{src.end_line}) score={hp.score:.3f}:"
        if hp.stale_on_disk:
            blocks.append(f"{head}\n[STALE ON DISK] {src.rel_posix_path}")
            continue
        snippet = _preview_text(hp.text, preview_chars)
        if title := normalize_ast_heading(titles.get(src.chunk_id, "")):
            blocks.append(f"{head}\nTitle: {title}\n{snippet}")
        else:
            blocks.append(f"{head}\n{snippet}")
    return blocks


def format_scout_passages(
    passages: Sequence[HydratedPassage],
    source_titles: Mapping[int, str] | None = None,
    *,
    tail_passages: Sequence[HydratedPassage] = (),
    top_k: int = 5,
    tail_k: int = 15,
    top_preview_chars: int = 360,
    tail_preview_chars: int = 200,
) -> str:
    """Format hydrated passages for Scout synthesis, exposing compact rank 1-5 and rank 6-20 previews."""
    if not tail_passages and len(passages) <= top_k:
        if not passages or source_titles is None or not bool(source_titles):
            return format_recall_text(build_recall_payload(passages))
        return "\n\n".join(_format_passage_blocks(passages, source_titles))

    top_list = passages[:top_k]
    tail_list = (tail_passages if tail_passages else passages[top_k:])[:tail_k]
    sections: list[str] = []
    if top_list:
        top_blocks = "\n\n".join(_format_passage_blocks(top_list, source_titles, preview_chars=top_preview_chars))
        sections.append(f"Ranks 1-{top_k}:\n{top_blocks}")
    if tail_list:
        tail_blocks = "\n\n".join(_format_passage_blocks(tail_list, source_titles, preview_chars=tail_preview_chars))
        sections.append(f"Ranks {top_k + 1}-{top_k + tail_k}:\n{tail_blocks}")
    return "\n\n".join(sections)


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


def _clean_optional_scope(raw_scope: object, clean_pref: str) -> str:
    if not isinstance(raw_scope, str):
        return ""
    clean = " ".join(raw_scope.split()).lstrip("#").strip()
    if not clean or clean.casefold() in _PLACEHOLDER_ITEMS or clean.casefold() == clean_pref.casefold():
        return ""
    return clean


def filter_nonredundant_aliases(raw_alt_labels: object, haystack_cf: str) -> list[str]:
    """Return deduplicated `alt_labels` items not already present verbatim in `haystack_cf`."""
    out: list[str] = []
    for lbl in parse_csv_items(raw_alt_labels):
        cf = lbl.casefold()
        if re.search(rf"(?<!\w){re.escape(cf)}(?!\w)", haystack_cf) is None:
            out.append(lbl)
    return out


def compile_scout_preview_markdown(
    clean_pref: str,
    rendered_body: str,
    cited_ids: Sequence[int],
    passages: Sequence[HydratedPassage],
    *,
    source_titles: Mapping[int, str] | None = None,
    index: RetrievalIndex | None = None,
) -> str:
    """Compile `# pref_label + rendered_body` into post-frontmatter on-disk Markdown with `## Sources`."""
    fresh_by_id = {hp.pointer.chunk_id: hp for hp in passages}
    cited_passages = [hp for cid in cited_ids if (hp := fresh_by_id.get(cid)) is not None]
    sources, source_chunk_map, titles_by_rel = build_wiki_card_sources(
        cited_passages,
        doc_titles=(index.doc_titles if index is not None else None),
        source_titles=source_titles,
    )
    compiled = rewrite_chunk_citations_to_source_refs(rendered_body, source_chunk_map)
    if sec := format_markdown_sources_section(sources, titles_by_rel):
        compiled = f"{compiled}\n\n{sec}" if compiled else sec
    return f"# {clean_pref}\n\n{compiled}\n"


def _validate_scout_slug_and_citations(
    raw_slug: str,
    raw_scope: object,
    clean_pref: str,
    clean_body: str,
    all_fresh: Sequence[HydratedPassage],
) -> tuple[tuple[str, str, tuple[int, ...]] | None, str]:
    try:
        clean_slug = validate_wiki_slug(_sanitize_scout_slug(raw_slug))
    except ValueError as exc:
        return None, f"Invalid slug {raw_slug!r}: {exc}"
    inline_ids = extract_inline_chunk_ids(clean_body)
    if not inline_ids:
        return None, (
            "Cite supporting source passages explicitly with exact [chunk_id=<int>] markers "
            "(not bare [id] or <chunk_id=...>)."
        )
    clean_scope = _clean_optional_scope(raw_scope, clean_pref)
    all_cited = list(dict.fromkeys([*extract_inline_chunk_ids(clean_scope), *inline_ids]))
    fresh_id_set = frozenset(hp.pointer.chunk_id for hp in all_fresh)
    if not fresh_id_set.issuperset(all_cited):
        return None, f"Body cites ungrounded [chunk_id]; allowed fresh IDs: {sorted(fresh_id_set)}."
    return (clean_slug, clean_scope, tuple(all_cited)), "ok"


def _validate_scout_fields(
    pred: object,
    all_fresh: Sequence[HydratedPassage],
    *,
    pass1_top5_ids: Collection[int] | None,
    index: RetrievalIndex | None,
    citation_graph: CitationGraph | None,
) -> tuple[tuple[str, str, str, str, tuple[int, ...]] | None, str]:
    raw_body: object = getattr(pred, "body", "")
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
    slug_res, slug_reason = _validate_scout_slug_and_citations(
        raw_slug, getattr(pred, "scope", ""), clean_pref, clean_body, all_fresh
    )
    if slug_res is None:
        return None, slug_reason
    clean_slug, clean_scope, cited_ids = slug_res
    if pass1_top5_ids is not None and not passes_scout_novelty_gate(
        cited_ids,
        pass1_top5_ids,
        index=index,
        chunk_rel_paths={hp.pointer.chunk_id: hp.pointer.rel_posix_path for hp in all_fresh},
        citation_graph=citation_graph,
    ):
        return None, "abstain"
    return (clean_slug, clean_pref, clean_scope, clean_body, cited_ids), "ok"


def evaluate_scout_prediction(
    pred: object,
    fresh_passages: Sequence[HydratedPassage],
    *,
    source_titles: Mapping[int, str] | None = None,
    max_body_bytes: int | None = SCOUT_MAX_BODY_BYTES,
    tail_passages: Sequence[HydratedPassage] = (),
    pass1_top5_ids: Collection[int] | None = None,
    index: RetrievalIndex | None = None,
    citation_graph: CitationGraph | None = None,
) -> tuple[tuple[str, str, str, str, tuple[int, ...]] | None, str]:
    """Validate and render a Scout prediction into `(slug, title, body, kind, cited_ids)` + diagnostic reason."""
    all_fresh = [*fresh_passages, *tail_passages]
    validated, reason = _validate_scout_fields(
        pred,
        all_fresh,
        pass1_top5_ids=pass1_top5_ids,
        index=index,
        citation_graph=citation_graph,
    )
    if validated is None:
        return None, reason
    clean_slug, clean_pref, clean_scope, cited_body, cited_ids = validated
    alt = filter_nonredundant_aliases(
        getattr(pred, "alt_labels", ""), f"{clean_pref}\n{clean_scope}\n{cited_body}".casefold()
    )
    rk: object = getattr(pred, "kind", "")
    clean_kind = rk.strip().lower() if isinstance(rk, str) and rk.strip().lower() in _VALID_SCOUT_KINDS else "concept"
    sections: list[str] = [clean_scope] if clean_scope else []
    sections.append(cited_body if _FACTS_HDR_RE.match(cited_body) else f"## Facts\n{cited_body}")
    if alt:
        sections.append(f"## Aliases\n{', '.join(alt)}")
    rendered = "\n\n".join(sections)
    if max_body_bytes is not None:
        preview_md = compile_scout_preview_markdown(
            clean_pref, rendered, cited_ids, all_fresh, source_titles=source_titles, index=index
        )
        if (b := len(preview_md.encode())) > max_body_bytes:
            return None, f"Rendered card is {b} UTF-8 bytes, exceeding max_body_bytes={max_body_bytes}; keep concise."
    return (clean_slug, clean_pref, rendered, clean_kind, cited_ids), "ok"


def _resolve_extra_observed_passages(
    pred: Any,
    merged_fresh: list[HydratedPassage],
    merged_titles: dict[int, str],
    resolve_chunk_fn: Callable[[Sequence[int]], tuple[Sequence[HydratedPassage], Mapping[int, str]]] | None,
) -> None:
    known_ids = {hp.pointer.chunk_id for hp in merged_fresh}
    extra_ids = [cid for cid in extract_observed_chunk_ids(pred) if cid not in known_ids]
    if not extra_ids:
        return
    if resolve_chunk_fn is None:
        merged_fresh.extend(
            HydratedPassage(ChunkPointer(cid, f"tool_{cid}.md", "", 1, 1), f"observed {cid}", 1.0) for cid in extra_ids
        )
        return
    extra_passages, extra_titles = resolve_chunk_fn(extra_ids)
    for hp in extra_passages:
        if is_fresh_passage(hp) and hp.pointer.chunk_id not in known_ids:
            merged_fresh.append(hp)
            known_ids.add(hp.pointer.chunk_id)
    merged_titles.update(extra_titles)


def synthesize_scout_card(
    query: str,
    passages: Sequence[HydratedPassage],
    lm: dspy.LM,
    *,
    tools: Sequence[Any] = (),
    max_iters: int = SCOUT_MAX_ITERS,
    existing_slugs: Sequence[str] = (),
    source_titles: Mapping[int, str] | None = None,
    resolve_chunk_fn: Callable[[Sequence[int]], tuple[Sequence[HydratedPassage], Mapping[int, str]]] | None = None,
    predictor: dspy.ReAct | None = None,
    max_body_bytes: int | None = SCOUT_MAX_BODY_BYTES,
    tail_passages: Sequence[HydratedPassage] = (),
    pass1_top5_ids: Collection[int] | None = None,
    index: RetrievalIndex | None = None,
) -> tuple[str, str, str, str, tuple[int, ...]] | None:
    """Synthesize `(slug, pref_label, body, kind, cited_chunk_ids)` via `dspy.ReAct`, or return `None`."""
    clean_query = query.strip()
    fresh = [hp for hp in passages if is_fresh_passage(hp)]
    fresh_tail = [hp for hp in tail_passages if is_fresh_passage(hp)]
    if not clean_query or (not fresh and not fresh_tail):
        return None
    p_txt = format_scout_passages(fresh, source_titles=source_titles, tail_passages=fresh_tail)
    s_hint = ", ".join(existing_slugs) or "none"
    active_predictor = predictor if predictor is not None else build_scout_predictor(tools=tools, max_iters=max_iters)
    with dspy.context(lm=lm):
        pred = active_predictor(query=clean_query, passages=p_txt, existing_slugs=s_hint)
    if (reason := getattr(pred, "termination_reason", None)) is not None and reason not in ("submit", "forced_submit"):
        return None
    merged_fresh = [*fresh, *fresh_tail]
    merged_titles = dict(source_titles or {})
    _resolve_extra_observed_passages(pred, merged_fresh, merged_titles, resolve_chunk_fn)
    return evaluate_scout_prediction(
        pred,
        merged_fresh,
        source_titles=merged_titles or None,
        max_body_bytes=max_body_bytes,
        pass1_top5_ids=pass1_top5_ids,
        index=index,
    )[0]
