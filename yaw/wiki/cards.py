"""Markdown librarian wiki card parsing, rendering, slug validation, and atomic persistence."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from yaw.core import (
    CITATION_BLOCK_RE,
    CTRL_CHAR_RE,
    YawRuntimeError,
    advance_markdown_fence,
    extract_inline_chunk_ids,
    is_raw_rel_path,
    is_strict_int,
    is_wiki_rel_path,
    normalize_ast_heading,
    normalize_lf,
    read_utf8_lf,
    redact_secrets,
    resolve_corpus_path,
    resolve_h1_at,
    split_lf_lines,
    write_text_atomic,
)

_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_YAML_DUMPER = getattr(yaml, "CSafeDumper", yaml.SafeDumper)
_CARD_YAML_ERRORS = (ValueError, yaml.YAMLError)
VALID_RELATION_TYPES: frozenset[str] = frozenset({"implements", "supersedes", "contradicts"})
_SOURCES_HEADING_RE = re.compile(r"(?im)^##\s+Sources\s*$")


@dataclass(frozen=True, slots=True)
class WikiCardSource:
    """Verified corpus or wiki source span cited by a wiki card."""

    rel_path: str
    start_line: int
    end_line: int
    source_hash: str


@dataclass(frozen=True, slots=True)
class WikiCardRelation:
    """Typed cross-document relation locked to a primary-corpus physical `source_hash` receipt."""

    relation: str
    rel_path: str
    start_line: int
    end_line: int
    source_hash: str


@dataclass(frozen=True, slots=True)
class WikiCard:
    """Parsed Markdown wiki card with YAML frontmatter metadata and H1 title."""

    slug: str
    rel_path: str
    title: str
    body: str
    sources: tuple[WikiCardSource, ...]
    stale: bool = False
    kind: str = "note"
    updated_at: str = ""
    relations: tuple[WikiCardRelation, ...] = ()


def validate_wiki_slug(slug: str) -> str:
    """Validate and normalize a relative wiki card slug without the `.md` suffix."""
    if not isinstance(slug, str) or not slug.strip():
        raise ValueError("Wiki card slug must be a non-empty string.")
    if CTRL_CHAR_RE.search(slug):
        raise ValueError(f"Control characters not allowed in wiki slug: {slug!r}")
    norm = slug.strip().replace("\\", "/")
    if norm.startswith("/") or norm.endswith("/") or ":" in norm:
        raise ValueError(f"Invalid wiki card slug path: {slug!r}")
    lower = norm.lower()
    if lower.endswith(".tmp"):
        raise ValueError(f"Temporary suffix '.tmp' not allowed in wiki slug: {slug!r}")
    if lower.endswith(".md"):
        norm = norm[:-3]
    if not norm or norm.endswith("/"):
        raise ValueError(f"Wiki card slug must not be empty: {slug!r}")
    for part in norm.split("/"):
        if not part or part in (".", "..") or part[0] == "." or part.endswith(".tmp"):
            raise ValueError(f"Forbidden path segment in wiki slug: {slug!r}")
    return norm


def _strip_matching_leading_h1(body: str, clean_title: str) -> str:
    norm_body = normalize_lf(body).strip()
    if not norm_body:
        return ""
    lines = split_lf_lines(norm_body)
    if (resolved := resolve_h1_at(lines, 0)) is not None and resolved[0] == clean_title:
        return "\n".join(lines[resolved[1] :]).strip()
    return norm_body


def rewrite_chunk_citations_to_source_refs(body: str, chunk_id_to_source_idx: Mapping[int, int]) -> str:
    """Rewrite `[chunk_id=...]` brackets into space-separated CommonMark reference links `[1] [2]`."""
    if not body or not chunk_id_to_source_idx or "[chunk_id=" not in body:
        return body

    def _repl(match: re.Match[str]) -> str:
        cids = extract_inline_chunk_ids(match.group(0))
        if not cids or not all(cid in chunk_id_to_source_idx for cid in cids):
            return match.group(0)
        refs = sorted({chunk_id_to_source_idx[cid] for cid in cids})
        return " ".join(f"[{idx}]" for idx in refs)

    return CITATION_BLOCK_RE.sub(_repl, body)


def format_markdown_sources_section(
    sources: Sequence[WikiCardSource],
    source_titles: Mapping[str, str] | None = None,
) -> str:
    """Render CommonMark `## Sources` reference definitions (`[i]: rel_path#Lstart-Lend \"Title\"`)."""
    if not sources:
        return ""
    titles = source_titles or {}
    lines = ["## Sources"]
    for idx, src in enumerate(sources, start=1):
        base = f"[{idx}]: {src.rel_path}#L{int(src.start_line)}-L{int(src.end_line)}"
        if title := normalize_ast_heading(str(titles.get(src.rel_path, ""))):
            lines.append(f'{base} "{title.replace(chr(34), chr(92) + chr(34))}"')
        else:
            lines.append(base)
    return "\n".join(lines)


def build_wiki_card_sources(
    passages: Sequence[Any],
    *,
    doc_titles: Mapping[str, str] | None = None,
    source_titles: Mapping[int, str] | None = None,
) -> tuple[tuple[WikiCardSource, ...], dict[int, int], dict[str, str]]:
    """Deduplicate verified passage spans into `(sources, chunk_id_to_idx, titles_by_rel)`."""
    out: list[WikiCardSource] = []
    src_idx_by_key: dict[WikiCardSource, int] = {}
    source_chunk_map: dict[int, int] = {}
    titles_by_rel: dict[str, str] = {}
    d_titles = doc_titles or {}
    s_titles = source_titles or {}
    for hp in passages:
        p = hp.pointer
        rel = p.rel_posix_path
        src = WikiCardSource(rel_path=rel, start_line=p.start_line, end_line=p.end_line, source_hash=p.source_hash)
        if (src_idx := src_idx_by_key.get(src)) is None:
            src_idx = len(out) + 1
            src_idx_by_key[src] = src_idx
            out.append(src)
        source_chunk_map[p.chunk_id] = src_idx
        title = s_titles.get(p.chunk_id, "") or d_titles.get(rel, "") or p.title
        if title and rel not in titles_by_rel:
            titles_by_rel[rel] = title
    return tuple(out), source_chunk_map, titles_by_rel


def _dump_flow_yaml_items(items: Sequence[Mapping[str, Any]]) -> str:
    rendered_items: list[str] = []
    for item in items:
        dumped = yaml.dump(
            dict(item),
            Dumper=_YAML_DUMPER,
            default_flow_style=True,
            width=4096,
            sort_keys=False,
            allow_unicode=True,
        )
        assert isinstance(dumped, str)
        rendered_items.append("- " + dumped.strip())
    return "\n".join(rendered_items)


def _compile_card_body(
    body: str,
    clean_title: str,
    norm_sources: Sequence[WikiCardSource],
    source_chunk_map: Mapping[int, int] | None,
    source_titles: Mapping[str, str] | None,
) -> str:
    compiled = _strip_matching_leading_h1(body, clean_title)
    if source_chunk_map is not None and bool(source_chunk_map):
        compiled = rewrite_chunk_citations_to_source_refs(compiled, source_chunk_map)
    if norm_sources and _SOURCES_HEADING_RE.search(compiled) is None:
        sec = format_markdown_sources_section(norm_sources, source_titles)
        compiled = f"{compiled}\n\n{sec}" if compiled else sec
    return compiled


def render_wiki_card(
    title: str,
    body: str,
    *,
    sources: Sequence[WikiCardSource] = (),
    stale: bool = False,
    kind: str = "note",
    updated_at: str | None = None,
    relations: Sequence[WikiCardRelation] = (),
    source_chunk_map: Mapping[int, int] | None = None,
    source_titles: Mapping[str, str] | None = None,
) -> str:
    """Render a wiki card with compact flow-YAML provenance, H1 heading, and CommonMark `## Sources`."""
    if not isinstance(title, str) or not (clean_title := normalize_ast_heading(title)):
        raise ValueError("Wiki card title must be a non-empty string.")
    if not isinstance(body, str):
        raise TypeError("Wiki card body must be a string.")
    if not isinstance(kind, str) or not (clean_kind := kind.strip()):
        raise ValueError("Wiki card kind must be a non-empty string.")
    norm_sources = tuple(dict.fromkeys(validate_sources(sources, context="Wiki card")))
    norm_relations = tuple(dict.fromkeys(validate_relations(relations, context="Wiki card")))
    ts = (
        updated_at.strip()
        if updated_at is not None
        else datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    )
    scalar_meta: dict[str, Any] = {
        "kind": clean_kind,
        "stale": bool(stale),
        "updated_at": ts,
    }
    fm_lines = [yaml.dump(scalar_meta, Dumper=_YAML_DUMPER, sort_keys=False, allow_unicode=True).rstrip("\n")]
    if not norm_sources:
        fm_lines.append("sources: []")
    else:
        fm_lines.append("sources:")
        fm_lines.append(
            _dump_flow_yaml_items(
                [
                    {
                        "rel_path": s.rel_path,
                        "start_line": int(s.start_line),
                        "end_line": int(s.end_line),
                        "source_hash": s.source_hash,
                    }
                    for s in norm_sources
                ]
            )
        )
    if norm_relations:
        fm_lines.append("relations:")
        fm_lines.append(
            _dump_flow_yaml_items(
                [
                    {
                        "relation": r.relation,
                        "rel_path": r.rel_path,
                        "start_line": int(r.start_line),
                        "end_line": int(r.end_line),
                        "source_hash": r.source_hash,
                    }
                    for r in norm_relations
                ]
            )
        )
    frontmatter = "\n".join(fm_lines)
    body_rest = _compile_card_body(body, clean_title, norm_sources, source_chunk_map, source_titles)
    md_section = f"# {clean_title}\n\n{body_rest}\n" if body_rest else f"# {clean_title}\n"
    return f"---\n{frontmatter}\n---\n\n{md_section}"


def _split_card_frontmatter(text: str, rel_path: str) -> tuple[dict[str, Any], str]:
    if not text.startswith("---\n"):
        return {}, text
    end_idx = text.find("\n---\n", 4)
    if end_idx != -1:
        raw_yaml = text[4:end_idx]
        md_body = text[end_idx + 5 :]
    elif text.rstrip("\n").endswith("\n---"):
        end_eof = text.rfind("\n---")
        raw_yaml = text[4:end_eof]
        md_body = ""
    else:
        raise ValueError(f"Wiki card {rel_path!r} is missing closing YAML frontmatter '---'.")
    loaded: object = yaml.load(raw_yaml, Loader=_YAML_LOADER)
    if loaded is None:
        return {}, md_body
    if not isinstance(loaded, dict):
        raise ValueError(f"Wiki card {rel_path!r} YAML frontmatter must be a mapping.")
    if "title" in loaded:
        raise ValueError(f"Wiki card {rel_path!r} must store title as Markdown H1, not in YAML frontmatter.")
    return {str(k): v for k, v in loaded.items()}, md_body


def _validate_source_fields(src_rel: object, sl: object, el: object, sh: object, *, context: str) -> WikiCardSource:
    if not isinstance(src_rel, str) or not src_rel.strip():
        raise ValueError(f"{context} source missing valid 'rel_path'.")
    if not is_strict_int(sl, min_value=1):
        raise ValueError(f"{context} source has invalid 'start_line': {sl!r}")
    if not is_strict_int(el, min_value=sl):
        raise ValueError(f"{context} source has invalid 'end_line': {el!r}")
    if not isinstance(sh, str):
        raise ValueError(f"{context} source has invalid 'source_hash': {sh!r}")
    return WikiCardSource(rel_path=src_rel, start_line=sl, end_line=el, source_hash=sh)


def validate_sources(sources: Sequence[WikiCardSource], *, context: str = "Wiki card") -> tuple[WikiCardSource, ...]:
    """Validate a sequence of `WikiCardSource` spans."""
    return tuple(
        _validate_source_fields(s.rel_path, s.start_line, s.end_line, s.source_hash, context=context) for s in sources
    )


def _validate_relation_fields(
    rel_type: object, src_rel: object, sl: object, el: object, sh: object, *, context: str
) -> WikiCardRelation:
    if not isinstance(rel_type, str) or (clean_type := rel_type.strip()) not in VALID_RELATION_TYPES:
        raise ValueError(
            f"{context} relation has invalid 'relation': {rel_type!r}; expected one of {sorted(VALID_RELATION_TYPES)}."
        )
    if not isinstance(src_rel, str) or not (clean_path := src_rel.strip().replace("\\", "/")):
        raise ValueError(f"{context} relation missing valid 'rel_path'.")
    if CTRL_CHAR_RE.search(src_rel):
        raise ValueError(f"{context} relation has control characters in 'rel_path': {src_rel!r}")
    if is_wiki_rel_path(clean_path) or clean_path.lower().startswith("wiki:"):
        raise ValueError(f"{context} relation must target a primary corpus file, not a wiki: card ({src_rel!r}).")
    if is_raw_rel_path(clean_path) or clean_path.lower().startswith("raw:"):
        raise ValueError(f"{context} relation must target a primary corpus file, not a raw: note ({src_rel!r}).")
    if clean_path.startswith("/") or (len(clean_path) >= 2 and clean_path[1] == ":") or ".." in clean_path.split("/"):
        raise ValueError(f"{context} relation 'rel_path' must be a relative primary corpus path: {src_rel!r}")
    if not is_strict_int(sl, min_value=1):
        raise ValueError(f"{context} relation has invalid 'start_line': {sl!r}")
    if not is_strict_int(el, min_value=sl):
        raise ValueError(f"{context} relation has invalid 'end_line': {el!r}")
    if not isinstance(sh, str) or not (clean_sh := sh.strip()):
        raise ValueError(f"{context} relation requires non-empty 'source_hash' receipt: {sh!r}")
    return WikiCardRelation(relation=clean_type, rel_path=clean_path, start_line=sl, end_line=el, source_hash=clean_sh)


def validate_relations(
    relations: Sequence[WikiCardRelation], *, context: str = "Wiki card"
) -> tuple[WikiCardRelation, ...]:
    """Validate typed cross-document relations, enforcing primary-corpus-only physical `source_hash` receipts."""
    return tuple(
        _validate_relation_fields(r.relation, r.rel_path, r.start_line, r.end_line, r.source_hash, context=context)
        for r in relations
    )


def _parse_card_sources(raw_sources: object, rel_path: str) -> tuple[WikiCardSource, ...]:
    if raw_sources is None:
        return ()
    if not isinstance(raw_sources, list):
        raise ValueError(f"Wiki card {rel_path!r} frontmatter 'sources' must be a list.")
    ctx = f"Wiki card {rel_path!r}"
    parsed: list[WikiCardSource] = []
    for item in raw_sources:
        if not isinstance(item, dict):
            raise ValueError(f"{ctx} source entry must be a mapping.")
        parsed.append(
            _validate_source_fields(
                item.get("rel_path"), item.get("start_line"), item.get("end_line"), item.get("source_hash"), context=ctx
            )
        )
    return tuple(parsed)


def _parse_card_relations(raw_relations: object, rel_path: str) -> tuple[WikiCardRelation, ...]:
    if raw_relations is None:
        return ()
    if not isinstance(raw_relations, list):
        raise ValueError(f"Wiki card {rel_path!r} frontmatter 'relations' must be a list.")
    ctx = f"Wiki card {rel_path!r}"
    parsed: list[WikiCardRelation] = []
    for item in raw_relations:
        if not isinstance(item, dict):
            raise ValueError(f"{ctx} relation entry must be a mapping.")
        parsed.append(
            _validate_relation_fields(
                item.get("relation"),
                item.get("rel_path"),
                item.get("start_line"),
                item.get("end_line"),
                item.get("source_hash"),
                context=ctx,
            )
        )
    return tuple(parsed)


def _extract_card_h1(md_body: str, rel_path: str) -> tuple[str, str]:
    lines = split_lf_lines(md_body)
    fence = ("", 0)
    for idx, line in enumerate(lines):
        fence, is_delim = advance_markdown_fence(line, fence)
        if is_delim or fence[0]:
            continue
        if (resolved := resolve_h1_at(lines, idx)) is not None:
            title, drop_end = resolved
            body = "\n".join(lines[drop_end:] if idx == 0 else [*lines[:idx], *lines[drop_end:]]).strip()
            return title, body
    raise ValueError(f"Wiki card {rel_path!r} is missing an H1 heading outside fenced code blocks.")


def parse_wiki_card(
    card_path: Path, wiki_root: Path, *, rel_path: str | None = None, slug: str | None = None
) -> WikiCard:
    """Read and validate a wiki card Markdown file under `wiki_root`."""
    if rel_path is None:
        target = card_path.resolve()
        rel = target.relative_to(wiki_root.resolve()).as_posix()
    else:
        target, rel = card_path, rel_path
    clean_slug = validate_wiki_slug(rel) if slug is None else slug
    text = read_utf8_lf(target, label="wiki card")

    meta, md_body = _split_card_frontmatter(text, rel)
    raw_stale = meta.get("stale", False)
    if not isinstance(raw_stale, bool):
        raise ValueError(f"Wiki card {rel!r} frontmatter 'stale' must be a boolean.")
    raw_kind = meta.get("kind", "note")
    if not isinstance(raw_kind, str) or not raw_kind.strip():
        raise ValueError(f"Wiki card {rel!r} frontmatter 'kind' must be a non-empty string.")
    raw_updated = meta.get("updated_at", "")
    if not isinstance(raw_updated, str):
        raise ValueError(f"Wiki card {rel!r} frontmatter 'updated_at' must be a string.")
    sources = _parse_card_sources(meta.get("sources"), rel)
    relations = _parse_card_relations(meta.get("relations"), rel)
    title, body = _extract_card_h1(md_body, rel)
    return WikiCard(clean_slug, rel, title, body, sources, raw_stale, raw_kind.strip(), raw_updated, relations)


def write_wiki_card(
    wiki_root: Path | str,
    slug: str,
    title: str,
    body: str,
    *,
    sources: Sequence[WikiCardSource] = (),
    stale: bool = False,
    kind: str = "note",
    updated_at: str | None = None,
    relations: Sequence[WikiCardRelation] = (),
    source_chunk_map: Mapping[int, int] | None = None,
    source_titles: Mapping[str, str] | None = None,
) -> tuple[Path, bool]:
    """Write a wiki card atomically unless an identical semantic card already exists on disk."""
    clean_slug = validate_wiki_slug(slug)
    clean_title = normalize_ast_heading(title)
    if not clean_title:
        raise ValueError("Wiki card title must be a non-empty string.")
    clean_kind = kind.strip()
    if not clean_kind:
        raise ValueError("Wiki card kind must be a non-empty string.")
    norm_sources = tuple(dict.fromkeys(validate_sources(sources, context="Wiki card")))
    norm_relations = tuple(dict.fromkeys(validate_relations(relations, context="Wiki card")))
    root = (wiki_root if isinstance(wiki_root, Path) else Path(wiki_root)).resolve()
    rel_path = f"{clean_slug}.md"
    target = resolve_corpus_path(root, rel_path, resolved_root=True)
    norm_body = _compile_card_body(body, clean_title, norm_sources, source_chunk_map, source_titles)
    bool_stale = bool(stale)

    if target.is_file():
        try:
            existing = parse_wiki_card(target, root, rel_path=rel_path, slug=clean_slug)
        except _CARD_YAML_ERRORS:
            existing = None
        if (
            existing is not None
            and (
                existing.title,
                existing.body,
                existing.sources,
                existing.stale,
                existing.kind,
                existing.relations,
            )
            == (clean_title, norm_body, norm_sources, bool_stale, clean_kind, norm_relations)
            and (updated_at is None or existing.updated_at == updated_at.strip())
        ):
            return target, False

    rendered = render_wiki_card(
        clean_title,
        norm_body,
        sources=norm_sources,
        stale=bool_stale,
        kind=clean_kind,
        updated_at=updated_at,
        relations=norm_relations,
        source_chunk_map=None,
        source_titles=source_titles,
    )
    write_text_atomic(target, rendered, newline="\n")
    return target, True


def _ensure_session_gitignore(root: Path, clean_kind: str, clean_slug: str) -> None:
    if clean_kind == "session" or clean_slug.startswith("sessions/"):
        sess_gitignore = root / "sessions" / ".gitignore"
        existing_gi = sess_gitignore.read_text(encoding="utf-8") if sess_gitignore.is_file() else None
        if existing_gi != "*\n":
            write_text_atomic(sess_gitignore, "*\n", newline="\n")


def write_raw_note(
    raw_root: Path | str,
    slug: str,
    title: str,
    body: str,
    *,
    kind: str = "note",
) -> tuple[Path, bool]:
    """Write a minimal-frontmatter raw note atomically under `raw_root` with secret redaction."""
    clean_slug = validate_wiki_slug(slug)
    if not isinstance(title, str) or not (clean_title := normalize_ast_heading(redact_secrets(title))):
        raise ValueError("Raw note title must be a non-empty string.")
    if not isinstance(body, str):
        raise TypeError("Raw note body must be a string.")
    clean_kind = kind.strip()
    if not clean_kind:
        raise ValueError("Raw note kind must be a non-empty string.")
    norm_body = _strip_matching_leading_h1(redact_secrets(body), clean_title)
    if not norm_body:
        raise ValueError("Raw note body must not be empty.")
    root = (raw_root if isinstance(raw_root, Path) else Path(raw_root)).resolve()
    rel_path = f"{clean_slug}.md"
    target = resolve_corpus_path(root, rel_path, resolved_root=True)
    _ensure_session_gitignore(root, clean_kind, clean_slug)
    if target.is_file():
        try:
            meta, md_body = _split_card_frontmatter(read_utf8_lf(target, label="raw note"), rel_path)
            existing_kind = meta.get("kind", "note")
            existing_title, existing_body = _extract_card_h1(md_body, rel_path)
            if isinstance(existing_kind, str) and (existing_kind.strip(), existing_title, existing_body) == (
                clean_kind,
                clean_title,
                norm_body,
            ):
                return target, False
        except _CARD_YAML_ERRORS:
            pass
    ts = datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    frontmatter = yaml.dump(
        {"kind": clean_kind, "ingested_at": ts},
        Dumper=_YAML_DUMPER,
        sort_keys=False,
        allow_unicode=True,
    ).rstrip("\n")
    rendered = f"---\n{frontmatter}\n---\n\n# {clean_title}\n\n{norm_body}\n"
    write_text_atomic(target, rendered, newline="\n")
    return target, True


def is_ignored_wiki_rel(rel_parts: Sequence[str]) -> bool:
    """Return True when a relative wiki path contains hidden `.*`, `.tmp`, or `.tmp.md` segments."""
    return any(part.startswith(".") or part.endswith((".tmp", ".tmp.md")) for part in rel_parts)


def iter_wiki_card_paths(wiki_root: Path | str, *, resolved: bool = False) -> list[Path]:
    """Return sorted active `.md` card paths under `wiki_root`, ignoring hidden and temp files."""
    root = wiki_root if (resolved and isinstance(wiki_root, Path)) else Path(wiki_root).resolve()
    if not root.exists():
        return []
    if not root.is_dir():
        raise YawRuntimeError("CONSISTENCY_ERROR", f"wiki_root is not a directory: {root}")
    return [path for path in sorted(root.rglob("*.md")) if not is_ignored_wiki_rel(path.relative_to(root).parts)]


def list_wiki_cards(wiki_root: Path | str) -> list[dict[str, Any]]:
    """List parsed metadata for all active `.md` wiki cards under `wiki_root`."""
    root = (wiki_root if isinstance(wiki_root, Path) else Path(wiki_root)).resolve()
    cards: list[dict[str, Any]] = []
    for path in iter_wiki_card_paths(root, resolved=True):
        try:
            card = parse_wiki_card(path, root, rel_path=path.relative_to(root).as_posix())
        except (ValueError, UnicodeDecodeError, yaml.YAMLError) as exc:
            raise YawRuntimeError("CONSISTENCY_ERROR", f"Invalid wiki card {path}: {exc}") from exc
        entry: dict[str, Any] = {
            "slug": card.slug,
            "rel_path": card.rel_path,
            "title": card.title,
            "kind": card.kind,
            "stale": card.stale,
            "updated_at": card.updated_at,
            "sources": [asdict(src) for src in card.sources],
        }
        if card.relations:
            entry["relations"] = [asdict(rel) for rel in card.relations]
        cards.append(entry)
    return cards


def read_wiki_card(wiki_root: Path | str, slug: str) -> str:
    """Read raw LF-normalized Markdown content for an existing wiki card slug."""
    clean_slug = validate_wiki_slug(slug)
    root = (wiki_root if isinstance(wiki_root, Path) else Path(wiki_root)).resolve()
    target = resolve_corpus_path(root, f"{clean_slug}.md", resolved_root=True)
    if not target.is_file():
        raise YawRuntimeError("INVALID_INPUT", f"Wiki card not found: {clean_slug!r}")
    return read_utf8_lf(target, label="wiki card")
