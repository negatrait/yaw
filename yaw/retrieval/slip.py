"""Canonical sparse recall slip serialization, sanitization, and terse ASCII rendering."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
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
    chunk_title = next_titles.get(cid, "") if next_titles is not None else ""
    if index is not None and (pos := index.pos_of(cid)) is not None:
        rel_path = index.rel_path_at(pos)
        for candidate in (chunk_title, index.doc_titles.get(rel_path, ""), rel_path):
            if candidate and (cleaned := sanitize_slip_label(candidate)):
                return cleaned
    elif chunk_title and (cleaned := sanitize_slip_label(chunk_title)):
        return cleaned
    return str(cid)


def _serialize_links(
    raw_links: Sequence[tuple[str, int, int, str]],
    *,
    index: RetrievalIndex | None = None,
    next_titles: Mapping[int, str] | None = None,
) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for kind, src, dst, term in raw_links:
        src_i, dst_i = int(src), int(dst)
        entry: dict[str, Any]
        if kind == "cite":
            entry = {"kind": "cite", "src": src_i, "dst": dst_i}
        elif kind == "pmi":
            clean_t = sanitize_slip_label(term)
            if not clean_t:
                continue
            entry = {"kind": "pmi", "src": src_i, "dst": dst_i, "term": clean_t}
        else:
            raise ValueError(f"Unsupported recall link kind: {kind!r}")
        src_lbl = _resolve_next_label(src_i, index, next_titles)
        dst_lbl = _resolve_next_label(dst_i, index, next_titles)
        if src_lbl != str(src_i):
            entry["src_label"] = src_lbl
        if dst_lbl != str(dst_i):
            entry["dst_label"] = dst_lbl
        serialized.append(entry)
    return serialized


def _build_query_gaps(
    uncovered_terms: Sequence[str] | None,
    absent_terms: Sequence[str] | None,
) -> dict[str, list[str]]:
    gaps: dict[str, list[str]] = {}
    if uncovered_terms is not None:
        clean_uncov = [c for t in uncovered_terms if (c := sanitize_slip_label(str(t)))]
        if clean_uncov:
            gaps["in_corpus_not_shown"] = clean_uncov
    if absent_terms is not None:
        clean_abs = [c for t in absent_terms if (c := sanitize_slip_label(str(t)))]
        if clean_abs:
            gaps["not_in_corpus"] = clean_abs
    return gaps


def _build_next_entries(
    next_candidates: Sequence[tuple[int, float]] | None,
    index: RetrievalIndex | None,
    next_titles: Mapping[int, str] | None,
    *,
    exclude_cids: Collection[int] = (),
) -> list[dict[str, Any]]:
    if next_candidates is None or not bool(next_candidates):
        return []
    return [
        {"chunk_id": int(cid), "score": float(sc), "label": _resolve_next_label(int(cid), index, next_titles)}
        for cid, sc in next_candidates
        if int(cid) not in exclude_cids
    ]


def _resolve_recall_fields(
    search_result: SearchResult | None,
    log_bf: float | None,
    coverage: float | None,
    next_candidates: Sequence[tuple[int, float]] | None,
    links: Sequence[tuple[str, int, int, str]] | None,
    uncovered_terms: Sequence[str] | None,
    absent_terms: Sequence[str] | None,
) -> tuple[
    float | None,
    float | None,
    Sequence[tuple[int, float]] | None,
    Sequence[tuple[str, int, int, str]] | None,
    Sequence[str] | None,
    Sequence[str] | None,
]:
    if search_result is None:
        return log_bf, coverage, next_candidates, links, uncovered_terms, absent_terms
    return (
        search_result.log_bf if log_bf is None else log_bf,
        search_result.coverage if coverage is None else coverage,
        search_result.next_candidates if next_candidates is None else next_candidates,
        search_result.links if links is None else links,
        search_result.uncovered_terms if uncovered_terms is None else uncovered_terms,
        search_result.absent_terms if absent_terms is None else absent_terms,
    )


def build_recall_payload(
    passages: Sequence[HydratedPassage],
    *,
    index: RetrievalIndex | None = None,
    search_result: SearchResult | None = None,
    log_bf: float | None = None,
    coverage: float | None = None,
    next_candidates: Sequence[tuple[int, float]] | None = None,
    next_titles: Mapping[int, str] | None = None,
    links: Sequence[tuple[str, int, int, str]] | None = None,
    uncovered_terms: Sequence[str] | None = None,
    absent_terms: Sequence[str] | None = None,
    card_queued: bool = False,
) -> dict[str, Any]:
    """Assemble the canonical sparse-by-truth recall payload with strictly in-RAM/SQLite-prefetched next labels."""
    results = [_serialize_result_item(rank, hp) for rank, hp in enumerate(passages, start=1)]
    shown_cids = {int(item["chunk_id"]) for item in results}
    payload: dict[str, Any] = {"results": results}

    eff_log_bf, eff_cov, eff_next, eff_links, eff_uncov, eff_abs = _resolve_recall_fields(
        search_result, log_bf, coverage, next_candidates, links, uncovered_terms, absent_terms
    )

    if _is_finite_number(eff_log_bf):
        payload["log_bf"] = float(eff_log_bf)
    if results and _is_finite_number(eff_cov):
        payload["coverage"] = float(eff_cov)
    if results and (gaps := _build_query_gaps(eff_uncov, eff_abs)):
        payload["query_gaps"] = gaps
    if next_entries := _build_next_entries(eff_next, index, next_titles, exclude_cids=shown_cids):
        payload["next"] = next_entries
    if (
        eff_links is not None
        and bool(eff_links)
        and (serialized_links := _serialize_links(eff_links, index=index, next_titles=next_titles))
    ):
        payload["links"] = serialized_links
    if card_queued:
        payload["card_queued"] = True
    return payload


def _shown_ranks_from_ids(cids: Iterable[int]) -> dict[int, int]:
    shown_ranks: dict[int, int] = {}
    for rank, cid in enumerate(cids, start=1):
        shown_ranks.setdefault(int(cid), rank)
    return shown_ranks


def _format_link_endpoint(cid: int, label: str, shown_ranks: Mapping[int, int] | None) -> str:
    clean = sanitize_slip_label(label)
    tok = f"#{shown_ranks[cid]}" if shown_ranks is not None and cid in shown_ranks else str(cid)
    return f'{tok} "{clean}"' if clean and clean != str(cid) else tok


def _format_link_part(
    kind: object,
    src: int,
    dst: int,
    term: object = "",
    *,
    src_label: str = "",
    dst_label: str = "",
    shown_ranks: Mapping[int, int] | None = None,
) -> str | None:
    src_i, dst_i = int(src), int(dst)
    src_part = _format_link_endpoint(src_i, src_label, shown_ranks)
    dst_part = _format_link_endpoint(dst_i, dst_label, shown_ranks)
    if kind == "cite":
        return f"{src_part} -> {dst_part}"
    if kind == "pmi":
        if clean_t := sanitize_slip_label(str(term or "")):
            return f'{src_part} ~pmi("{clean_t}")~ {dst_part}'
        return None
    raise ValueError(f"Unsupported recall link kind: {kind!r}")


def _format_next_line(
    raw_next: Sequence[Mapping[str, Any] | tuple[int, float]] | None,
    *,
    index: RetrievalIndex | None = None,
    next_titles: Mapping[int, str] | None = None,
    shown_ranks: Mapping[int, int] | None = None,
) -> str | None:
    if raw_next is None or not bool(raw_next):
        return None
    parts: list[str] = []
    for item in raw_next:
        if isinstance(item, Mapping):
            cid = int(item["chunk_id"])
            sc = float(item["score"])
            label = sanitize_slip_label(str(item.get("label") or ""))
        else:
            cid_raw, sc_raw = item
            cid, sc = int(cid_raw), float(sc_raw)
            label = _resolve_next_label(cid, index, next_titles)
        if shown_ranks is not None and cid in shown_ranks:
            continue
        parts.append(f'{cid} "{label}" ({sc:.3f})')
    return f"next: {', '.join(parts)}" if parts else None


def _format_links_line(
    raw_links: Sequence[Mapping[str, Any] | tuple[str, int, int, str]],
    *,
    index: RetrievalIndex | None = None,
    next_titles: Mapping[int, str] | None = None,
    shown_ranks: Mapping[int, int] | None = None,
) -> str | None:
    parts: list[str] = []
    for link in raw_links:
        if isinstance(link, Mapping):
            kind, src_i, dst_i, term = link.get("kind"), int(link["src"]), int(link["dst"]), link.get("term", "")
            raw_src, raw_dst = link.get("src_label"), link.get("dst_label")
            src_lbl = str(raw_src) if raw_src else _resolve_next_label(src_i, index, next_titles)
            dst_lbl = str(raw_dst) if raw_dst else _resolve_next_label(dst_i, index, next_titles)
        else:
            kind, src, dst, term = link
            src_i, dst_i = int(src), int(dst)
            src_lbl = _resolve_next_label(src_i, index, next_titles)
            dst_lbl = _resolve_next_label(dst_i, index, next_titles)
        part = _format_link_part(
            kind, src_i, dst_i, term, src_label=src_lbl, dst_label=dst_lbl, shown_ranks=shown_ranks
        )
        if part is not None:
            parts.append(part)
    return f"links: {', '.join(parts)}" if parts else None


def _format_query_gaps_line(query_gaps: Mapping[str, Any] | None) -> str | None:
    if not isinstance(query_gaps, Mapping):
        return None
    sections: list[str] = []
    for key, heading in (("in_corpus_not_shown", "in corpus (not shown)"), ("not_in_corpus", "not in corpus")):
        raw_terms = query_gaps.get(key)
        if isinstance(raw_terms, Sequence) and not isinstance(raw_terms, (str, bytes)):
            clean = [c for t in raw_terms if (c := sanitize_slip_label(str(t)))]
            if clean:
                sections.append(f"{heading}: {', '.join(clean)}")
    return f"gaps: {' | '.join(sections)}" if sections else None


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


def _format_certainty_line(log_bf: Any, coverage: Any) -> str | None:
    if not (_is_finite_number(log_bf) and _is_finite_number(coverage)):
        return None
    return f"certainty: log_bf={float(log_bf):.3f} coverage={float(coverage):.3f}"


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
    if search_result is not None:
        if (cert_line := _format_certainty_line(search_result.log_bf, search_result.coverage)) is not None:
            lines.append(cert_line)
        gaps = _build_query_gaps(search_result.uncovered_terms, search_result.absent_terms)
        if (gaps_line := _format_query_gaps_line(gaps)) is not None:
            lines.append(gaps_line)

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
    shown_ranks = _shown_ranks_from_ids(hp.pointer.chunk_id for hp in passages)

    if (
        search_result is not None
        and (
            next_line := _format_next_line(
                search_result.next_candidates, index=index, next_titles=next_titles, shown_ranks=shown_ranks
            )
        )
        is not None
    ):
        lines.append(next_line)

    if (
        search_result is not None
        and search_result.links
        and (
            links_line := _format_links_line(
                search_result.links, index=index, next_titles=next_titles, shown_ranks=shown_ranks
            )
        )
        is not None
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
    if (cert_line := _format_certainty_line(payload.get("log_bf"), payload.get("coverage"))) is not None:
        lines.append(cert_line)
    if (gaps_line := _format_query_gaps_line(payload.get("query_gaps"))) is not None:
        lines.append(gaps_line)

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
    shown_ranks = _shown_ranks_from_ids(int(item["chunk_id"]) for item in results)

    if (next_line := _format_next_line(payload.get("next"), shown_ranks=shown_ranks)) is not None:
        lines.append(next_line)

    raw_links = payload.get("links")
    if raw_links and (links_line := _format_links_line(raw_links, shown_ranks=shown_ranks)) is not None:
        lines.append(links_line)

    if payload.get("card_queued"):
        lines.append("scout: queued")

    return "\n".join(lines)


def dump_recall_json(payload: Any, *, indent: int | None = None) -> str:
    """Serialize payload strictly per RFC 8259, failing fast on non-finite floats."""
    return json.dumps(payload, indent=indent, allow_nan=False)
