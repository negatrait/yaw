"""Canonical sparse recall slip serialization, sanitization, and terse ASCII rendering."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, TypeGuard

from yaw.core import HydratedPassage
from yaw.retrieval.types import RetrievalIndex, SearchResult

NO_MATCHES_TEXT = "No matching passages found."
_CONTROL_WS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\s]+")


def sanitize_slip_label(raw: str) -> str:
    """Strip double quotes, collapse C0/C1 control chars and whitespace, and cap label at 64 chars."""
    cleaned = _CONTROL_WS_RE.sub(" ", str(raw).replace('"', ""))
    return cleaned.strip()[:64].rstrip()


def _is_finite_number(val: Any) -> TypeGuard[int | float]:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _serialize_result_item(rank: int, hp: HydratedPassage) -> dict[str, Any]:
    ptr = hp.pointer
    digest = hashlib.sha256(hp.text.encode("utf-8")).hexdigest()
    source: dict[str, Any] = {
        "rel_posix_path": ptr.rel_posix_path,
        "start_line": int(hp.resolved_start_line),
        "end_line": int(hp.resolved_end_line),
    }
    if ptr.title:
        source["title"] = ptr.title
    item: dict[str, Any] = {
        "rank": rank,
        "chunk_id": int(ptr.chunk_id),
        "score": float(hp.score),
        "text": hp.text,
        "content_hash": f"sha256:{digest}",
        "source": source,
    }
    if hp.stale_on_disk:
        item["stale"] = True
    return item


def _resolve_next_label(cid: int, index: RetrievalIndex | None, next_titles: Mapping[int, str] | None = None) -> str:
    if index is not None and (pos := index.pos_of(cid)) is not None:
        rel_path = index.rel_path_at(pos)
        chunk_title = next_titles.get(cid, "") if next_titles is not None else ""
        for candidate in (chunk_title, index.doc_titles.get(rel_path, ""), rel_path):
            if candidate and (cleaned := sanitize_slip_label(candidate)):
                return cleaned
    return str(cid)


def _serialize_links(raw_links: Sequence[tuple[str, int, int, str]]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for kind, src, dst, term in raw_links:
        if kind == "cite":
            serialized.append({"kind": "cite", "src": int(src), "dst": int(dst)})
        elif kind == "pmi":
            clean_t = sanitize_slip_label(term)
            if clean_t:
                serialized.append({"kind": "pmi", "src": int(src), "dst": int(dst), "term": clean_t})
        else:
            raise ValueError(f"Unsupported recall link kind: {kind!r}")
    return serialized


def build_recall_payload(
    passages: Sequence[HydratedPassage],
    *,
    index: RetrievalIndex | None = None,
    search_result: SearchResult | None = None,
    log_bf: float | None = None,
    coverage: float | None = None,
    alpha_rem_sq: float | None = None,
    lex_cov_frac: float | None = None,
    next_candidates: Sequence[tuple[int, float]] | None = None,
    next_titles: Mapping[int, str] | None = None,
    links: Sequence[tuple[str, int, int, str]] | None = None,
    card_queued: bool = False,
) -> dict[str, Any]:
    """Assemble the canonical sparse-by-truth recall payload with strictly in-RAM/SQLite-prefetched next labels."""
    results = [_serialize_result_item(rank, hp) for rank, hp in enumerate(passages, start=1)]
    payload: dict[str, Any] = {"results": results}

    if search_result is not None:
        if log_bf is None:
            log_bf = search_result.log_bf
        if coverage is None:
            coverage = search_result.coverage
        if alpha_rem_sq is None:
            alpha_rem_sq = search_result.alpha_rem_sq
        if lex_cov_frac is None:
            lex_cov_frac = search_result.lex_cov_frac
        if next_candidates is None:
            next_candidates = search_result.next_candidates
        if links is None:
            links = search_result.links

    if _is_finite_number(log_bf):
        payload["log_bf"] = float(log_bf)
    if results and _is_finite_number(coverage):
        payload["coverage"] = float(coverage)
    if results and _is_finite_number(alpha_rem_sq):
        payload["alpha_rem_sq"] = float(alpha_rem_sq)
    if results and _is_finite_number(lex_cov_frac):
        payload["lex_cov_frac"] = float(lex_cov_frac)
    if next_candidates is not None and bool(next_candidates):
        payload["next"] = [
            {
                "chunk_id": int(cid),
                "score": float(sc),
                "label": _resolve_next_label(int(cid), index, next_titles),
            }
            for cid, sc in next_candidates
        ]
    if links is not None and bool(links) and (serialized_links := _serialize_links(links)):
        payload["links"] = serialized_links
    if card_queued:
        payload["card_queued"] = True
    return payload


def _format_link_part(kind: object, src: int, dst: int, term: object = "") -> str | None:
    if kind == "cite":
        return f"{int(src)}->{int(dst)}"
    if kind == "pmi":
        if clean_t := sanitize_slip_label(str(term or "")):
            return f'{int(src)}~pmi("{clean_t}")~{int(dst)}'
        return None
    raise ValueError(f"Unsupported recall link kind: {kind!r}")


def _format_links_line(raw_links: Sequence[Mapping[str, Any] | tuple[str, int, int, str]]) -> str | None:
    parts: list[str] = []
    for link in raw_links:
        if isinstance(link, Mapping):
            kind, src, dst, term = link.get("kind"), int(link["src"]), int(link["dst"]), link.get("term", "")
        else:
            kind, src, dst, term = link
        if (part := _format_link_part(kind, int(src), int(dst), term)) is not None:
            parts.append(part)
    return f"links: {', '.join(parts)}" if parts else None


def _format_passage_block(
    chunk_id: int,
    rel: str,
    start_line: int,
    end_line: int,
    score: float,
    raw_text: str,
    *,
    stale: bool,
    title: str,
    include_title: bool,
) -> str:
    body = f"[STALE ON DISK] {rel}" if stale else raw_text
    if include_title and not stale and (clean_title := title.strip()) and not body.startswith(f"Title: {clean_title}"):
        body = f"Title: {clean_title}\n{body}"
    return f"[chunk_id={int(chunk_id)}] ({rel}:{int(start_line)}-{int(end_line)}) score={float(score):.3f}:\n{body}"


def _format_certainty_line(
    log_bf: Any,
    coverage: Any,
    alpha_rem_sq: Any = None,
    lex_cov_frac: Any = None,
) -> str | None:
    if not (_is_finite_number(log_bf) and _is_finite_number(coverage)):
        return None
    parts = [f"certainty: log_bf={float(log_bf):.3f}", f"coverage={float(coverage):.3f}"]
    if _is_finite_number(alpha_rem_sq):
        parts.append(f"alpha_rem_sq={float(alpha_rem_sq):.3f}")
    if _is_finite_number(lex_cov_frac):
        parts.append(f"lex_cov_frac={float(lex_cov_frac):.3f}")
    return " ".join(parts)


def format_passages_text(
    passages: Sequence[HydratedPassage],
    *,
    index: RetrievalIndex | None = None,
    search_result: SearchResult | None = None,
    next_titles: Mapping[int, str] | None = None,
    card_queued: bool = False,
    include_title: bool = False,
) -> str:
    """Render hydrated passages and optional SearchResult metadata directly as terse ASCII."""
    if not passages:
        return NO_MATCHES_TEXT

    lines: list[str] = []
    if (
        search_result is not None
        and (
            cert_line := _format_certainty_line(
                search_result.log_bf,
                search_result.coverage,
                search_result.alpha_rem_sq,
                search_result.lex_cov_frac,
            )
        )
        is not None
    ):
        lines.append(cert_line)

    blocks = [
        _format_passage_block(
            hp.pointer.chunk_id,
            hp.pointer.rel_posix_path,
            hp.resolved_start_line,
            hp.resolved_end_line,
            hp.score,
            hp.text,
            stale=hp.stale_on_disk,
            title=hp.pointer.title,
            include_title=include_title,
        )
        for hp in passages
    ]
    lines.append("\n\n".join(blocks))

    if search_result is not None and search_result.next_candidates:
        next_parts = [
            f'{int(cid)} "{_resolve_next_label(int(cid), index, next_titles)}" ({float(sc):.3f})'
            for cid, sc in search_result.next_candidates
        ]
        lines.append(f"next: {', '.join(next_parts)}")

    if (
        search_result is not None
        and search_result.links
        and (links_line := _format_links_line(search_result.links)) is not None
    ):
        lines.append(links_line)

    if card_queued:
        lines.append("scout: queued")

    return "\n".join(lines)


def format_recall_text(payload: Mapping[str, Any], *, include_title: bool = False) -> str:
    """Render a sparse recall payload as terse ASCII matching _PASSAGE_HEAD_RE."""
    results = payload.get("results") or ()
    if not results:
        return NO_MATCHES_TEXT

    lines: list[str] = []
    if (
        cert_line := _format_certainty_line(
            payload.get("log_bf"),
            payload.get("coverage"),
            payload.get("alpha_rem_sq"),
            payload.get("lex_cov_frac"),
        )
    ) is not None:
        lines.append(cert_line)

    blocks = [
        _format_passage_block(
            int(item["chunk_id"]),
            str(src["rel_posix_path"]),
            int(src["start_line"]),
            int(src["end_line"]),
            float(item["score"]),
            str(item.get("text", "")),
            stale=bool(item.get("stale")),
            title=str(src.get("title") or ""),
            include_title=include_title,
        )
        for item in results
        for src in (item["source"],)
    ]
    lines.append("\n\n".join(blocks))

    if raw_next := payload.get("next"):
        next_parts = [
            f'{int(n["chunk_id"])} "{sanitize_slip_label(str(n.get("label", "")))}" ({float(n["score"]):.3f})'
            for n in raw_next
        ]
        lines.append(f"next: {', '.join(next_parts)}")

    raw_links = payload.get("links")
    if raw_links and (links_line := _format_links_line(raw_links)) is not None:
        lines.append(links_line)

    if payload.get("card_queued"):
        lines.append("scout: queued")

    return "\n".join(lines)


def dump_recall_json(payload: Any, *, indent: int | None = None) -> str:
    """Serialize payload strictly per RFC 8259, failing fast on non-finite floats."""
    return json.dumps(payload, indent=indent, allow_nan=False)
