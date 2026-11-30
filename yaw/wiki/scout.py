"""Bare DSPy SKOS-bridging wiki card scouting and LM declaration."""

from __future__ import annotations

import importlib.resources
import json
import math
import re
import unicodedata
from collections.abc import Callable, Collection, Mapping, Sequence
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
    is_raw_rel_path,
    is_strict_int,
    is_wiki_rel_path,
    normalize_ast_heading,
)
from yaw.retrieval import (
    CACHE_LOCK,
    CitationGraph,
    RetrievalIndex,
    SearchResult,
    build_recall_payload,
    format_recall_text,
    u61_vocab_key,
)

from .cards import validate_wiki_slug

SCOUT_MAX_ITERS = 10
_VALID_SCOUT_KINDS: frozenset[str] = frozenset({"concept", "synthesis", "contradiction", "note"})
_ITEM_SPLIT_RE = re.compile(r"[,;\n]+")
_PLACEHOLDER_ITEMS: frozenset[str] = frozenset({"none", "n/a", "na", "null"})
_PASSAGE_HEAD_RE = re.compile(r"^\[chunk_id=(\d+)\]\s+\([^)\n]+\)\s+score=([-+]?\d+(?:\.\d+)?):$", re.MULTILINE)
_SLUG_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_FACET_TOK_RE = re.compile(r"[^\W_]+")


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
    citing verified [chunk_id=<int>] spans from ranks 1-5, ranks 6-20, or unconnected docs, or output 'ABSTAIN'."""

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
            "verified [chunk_id=<int>] spans (use ranks 6-20 or search_passages, expand_neighbors, lexical_grep, "
            "or read_chunk to bridge missed hops), or 'ABSTAIN' if Pass-1 top-5 suffices or corpus lacks evidence."
        )
    )


def _is_valid_scout_payload(payload: dict[str, Any]) -> bool:
    return isinstance(payload.get("react"), dict) and "generate_action" not in payload


def read_validated_dspy_artifact(
    artifact_path: Path | None,
    *,
    label: str,
    schema_ok: Callable[[dict[str, Any]], bool],
    schema_error: str,
) -> dict[str, Any] | None:
    """Read and validate a compiled DSPy JSON artifact payload from disk."""
    if artifact_path is None or not artifact_path.is_file():
        return None
    try:
        payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise YawRuntimeError("INVALID_INPUT", f"Invalid {label} JSON at {artifact_path}: {exc}") from exc
    if not isinstance(payload, dict) or not schema_ok(payload):
        raise YawRuntimeError("INVALID_INPUT", schema_error)
    return payload


def load_validated_dspy_artifact(
    predictor: Any,
    artifact_path: Path | None,
    *,
    label: str,
    schema_ok: Callable[[dict[str, Any]], bool],
    schema_error: str,
) -> None:
    """Validate and load a compiled DSPy JSON artifact onto `predictor`, decoupling its LM."""
    payload = read_validated_dspy_artifact(artifact_path, label=label, schema_ok=schema_ok, schema_error=schema_error)
    if payload is not None:
        predictor.load_state(payload)
        predictor.set_lm(None)


def load_compiled_scout(
    predictor: Any,
    artifact_path: Path | None = None,
    *,
    use_bundled: bool = True,
) -> str | None:
    """Load validated compiled Scout weights, preferring local `artifact_path` over bundled defaults."""
    if artifact_path is not None and artifact_path.is_file():
        load_validated_dspy_artifact(
            predictor,
            artifact_path,
            label="compiled scout",
            schema_ok=_is_valid_scout_payload,
            schema_error=(
                f"Compiled scout at {artifact_path} has incompatible predictor schema "
                "(expected 'react' without 'generate_action')."
            ),
        )
        return "local"
    if use_bundled:
        bundled = importlib.resources.files("yaw").joinpath("compiled_scout.json")
        if bundled.is_file():
            with importlib.resources.as_file(bundled) as bundled_path:
                load_validated_dspy_artifact(
                    predictor,
                    bundled_path,
                    label="bundled compiled scout",
                    schema_ok=_is_valid_scout_payload,
                    schema_error=(
                        "Bundled compiled scout has incompatible predictor schema "
                        "(expected 'react' without 'generate_action')."
                    ),
                )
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


def _is_primary_corpus_rel(rel_path: str) -> bool:
    return bool(rel_path) and not is_wiki_rel_path(rel_path) and not is_raw_rel_path(rel_path)


def _doc_citation_neighbors(cg: CitationGraph, doc_idx: int) -> set[int]:
    if doc_idx < 0 or doc_idx + 1 >= int(cg.dc_indptr.size):
        return set()
    out: set[int] = set()
    c_start, c_end = int(cg.dc_indptr[doc_idx]), int(cg.dc_indptr[doc_idx + 1])
    for pos_val in cg.dc_indices[c_start:c_end]:
        u = int(pos_val)
        if u >= 0 and u + 1 < int(cg.fi.size):
            f_start, f_end = int(cg.fi[u]), int(cg.fi[u + 1])
            for target_doc in cg.fx[f_start:f_end]:
                out.add(int(target_doc))
    return out


def _docs_have_unconnected_pair(cg: CitationGraph, doc_indices: Sequence[int]) -> bool:
    neighbors = {d: _doc_citation_neighbors(cg, d) for d in doc_indices}
    for idx, d_a in enumerate(doc_indices):
        for d_b in doc_indices[idx + 1 :]:
            if d_b not in neighbors[d_a] and d_a not in neighbors[d_b]:
                return True
    return False


def passes_scout_novelty_gate(
    cited_ids: Sequence[int],
    pass1_top5_ids: Collection[int],
    *,
    index: RetrievalIndex | None = None,
    chunk_rel_paths: Mapping[int, str] | None = None,
    citation_graph: CitationGraph | None = None,
) -> bool:
    """Return True iff cited chunks include >=1 primary chunk outside Pass-1 top-5 or bridge >=2 unconnected docs."""
    if not cited_ids:
        return False
    top5_set = frozenset(int(cid) for cid in pass1_top5_ids)
    cg = citation_graph if citation_graph is not None else (index.citation_graph if index is not None else None)
    primary_doc_keys: dict[int | str, None] = {}
    primary_doc_indices: list[int] = []
    seen_doc_idx: set[int] = set()

    for raw_cid in dict.fromkeys(int(cid) for cid in cited_ids):
        doc_idx: int | None = None
        rel_path: str | None = None
        if index is not None and (pos := index.pos_of(raw_cid)) is not None:
            doc_idx = int(index.path_idx[pos])
            rel_path = index.rel_path_at(pos)
        elif chunk_rel_paths is not None:
            rel_path = chunk_rel_paths.get(raw_cid)
        if rel_path is None or not _is_primary_corpus_rel(rel_path):
            continue
        if raw_cid not in top5_set:
            return True
        key: int | str = doc_idx if doc_idx is not None else rel_path
        primary_doc_keys.setdefault(key, None)
        if doc_idx is not None and doc_idx not in seen_doc_idx:
            seen_doc_idx.add(doc_idx)
            primary_doc_indices.append(doc_idx)

    if len(primary_doc_keys) < 2:
        return False
    if cg is None or len(primary_doc_indices) < 2:
        return True
    return _docs_have_unconnected_pair(cg, primary_doc_indices)


def _extract_facet_tokens(text: str) -> tuple[str, ...]:
    toks: dict[str, None] = {}
    for tok in _FACET_TOK_RE.findall(u61_vocab_key(text.casefold())):
        if len(tok) >= 2 or not tok.isascii():
            toks.setdefault(tok, None)
    return tuple(toks)


def _has_query_facet_deficit(
    query: str,
    index: RetrievalIndex,
    passages: Sequence[HydratedPassage],
) -> bool:
    q_tokens = _extract_facet_tokens(query)
    if not q_tokens or index.size <= 0:
        return False
    covered = set(_extract_facet_tokens(" ".join(hp.text for hp in passages[:5] if is_fresh_passage(hp))))
    with CACHE_LOCK:
        dfs = {tok: int(index.vocab_doc_cache.get(tok, 0)) for tok in q_tokens}
    n_docs = float(max(1, index.size))
    total_bits = 0.0
    missing_bits = 0.0
    for tok, df in dfs.items():
        if df <= 0 or df >= index.size:
            continue
        w_bits = math.log2((n_docs + 1.0) / (float(df) + 0.5))
        total_bits += w_bits
        if tok not in covered:
            missing_bits += w_bits
    return total_bits > 0.0 and (missing_bits >= 0.25 * total_bits or missing_bits >= 1.0)


def _has_tail_dispersion_miss(search_result: SearchResult, passages: Sequence[HydratedPassage]) -> bool:
    top20 = [(cid, max(0.0, float(sc))) for cid, sc in search_result.ranked[:20] if sc > 0.0]
    k_top = min(5, len(passages))
    if top20:
        tot_mass = sum(sc for _, sc in top20)
        if tot_mass > 1e-12:
            ent = -sum((p := sc / tot_mass) * math.log(p) for _, sc in top20 if sc / tot_mass > 1e-15)
            k_eff_20 = math.exp(ent)
            tail_share = sum(sc for _, sc in top20[k_top:]) / tot_mass
            if len(top20) > k_top and (k_eff_20 > max(2.0, float(k_top)) or tail_share >= 1.0 / math.e):
                return True
    if search_result.coverage < 0.5 and search_result.next_candidates:
        fresh_scores = [max(0.0, hp.score) for hp in passages if is_fresh_passage(hp)]
        top_mean = sum(fresh_scores) / max(1, len(fresh_scores))
        max_next = max((sc for _, sc in search_result.next_candidates), default=0.0)
        return top_mean <= 0.0 or max_next >= 0.25 * top_mean
    return False


def should_queue_scout(
    search_result: SearchResult | None,
    passages: Sequence[HydratedPassage],
    *,
    query: str = "",
    index: RetrievalIndex | None = None,
) -> bool:
    """Return True when recall has stale wiki cards, weak certainty, facet IDF deficit, or tail dispersion."""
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
    if query and index is not None and _has_query_facet_deficit(query, index, passages):
        return True
    return _has_tail_dispersion_miss(search_result, passages)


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
    tail_passages: Sequence[HydratedPassage] = (),
    pass1_top5_ids: Collection[int] | None = None,
    index: RetrievalIndex | None = None,
    citation_graph: CitationGraph | None = None,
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
    all_fresh = [*fresh_passages, *tail_passages]
    fresh_ids = tuple(hp.pointer.chunk_id for hp in all_fresh)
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
    if pass1_top5_ids is not None and not passes_scout_novelty_gate(
        cited_ids,
        pass1_top5_ids,
        index=index,
        chunk_rel_paths={hp.pointer.chunk_id: hp.pointer.rel_posix_path for hp in all_fresh},
        citation_graph=citation_graph,
    ):
        return None, "abstain"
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
    max_iters: int = SCOUT_MAX_ITERS,
    existing_slugs: Sequence[str] = (),
    source_titles: Mapping[int, str] | None = None,
    resolve_chunk_fn: Callable[[Sequence[int]], tuple[Sequence[HydratedPassage], Mapping[int, str]]] | None = None,
    predictor: dspy.ReAct | None = None,
    max_body_bytes: int | None = None,
    tail_passages: Sequence[HydratedPassage] = (),
    pass1_top5_ids: Collection[int] | None = None,
    index: RetrievalIndex | None = None,
) -> tuple[str, str, str, str, tuple[int, ...]] | None:
    """Synthesize `(slug, pref_label, body, kind, cited_chunk_ids)` via `dspy.ReAct`, or return `None`."""
    clean_query = query.strip()
    if not clean_query:
        return None
    fresh = [hp for hp in passages if is_fresh_passage(hp)]
    fresh_tail = [hp for hp in tail_passages if is_fresh_passage(hp)]
    if not fresh and not fresh_tail:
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
        pass1_top5_ids=pass1_top5_ids,
        index=index,
    )[0]
