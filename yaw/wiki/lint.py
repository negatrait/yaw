"""Strictly read-only physical fingerprint and frontmatter linter for `wiki_root`."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

import yaml

from yaw.core import (
    HydratedPassage,
    YawConfig,
    YawRuntimeError,
    normalize_ast_heading,
    require_corpus_dir,
    resolve_corpus_path,
    strip_wiki_rel_path,
)
from yaw.retrieval import verify_source_fingerprint
from yaw.wiki.cards import (
    WikiCard,
    WikiCardRelation,
    WikiCardSource,
    iter_wiki_card_paths,
    parse_wiki_card,
    validate_relations,
    validate_sources,
    validate_wiki_slug,
)

_STALE_CARD_ERRORS = (YawRuntimeError, ValueError, yaml.YAMLError)
type _FileCache = dict[str, tuple[Path, str, list[str]] | None]
type _PathCache = dict[tuple[Path, str], Path]


@dataclass(frozen=True, slots=True)
class LintIssue:
    """Single wiki lint finding (error or non-fatal warning)."""

    severity: Literal["error", "warning"]
    code: str
    card_rel_path: str
    detail: str


@dataclass(frozen=True, slots=True)
class LintReport:
    """Aggregate read-only wiki lint report."""

    wiki_root: str | None
    cards_checked: int
    stale_cards: tuple[str, ...]
    issues: tuple[LintIssue, ...]
    ok: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _verify_provenance_item(
    label: str,
    rel_path: str,
    start_line: int,
    end_line: int,
    expected_hash: str,
    corpus_root: Path,
    *,
    wiki_root: Path | None,
    raw_root: Path | None,
    file_cache: _FileCache,
    path_cache: _PathCache,
) -> str | None:
    try:
        matched, actual = verify_source_fingerprint(
            corpus_root,
            rel_path,
            start_line,
            end_line,
            expected_hash,
            wiki_root=wiki_root,
            raw_root=raw_root,
            file_cache=file_cache,
            path_cache=path_cache,
        )
    except (ValueError, YawRuntimeError) as exc:
        return str(exc)
    if not matched:
        return (
            f"{label} {rel_path}:{start_line}-{end_line} failed fingerprint verification "
            f"(expected={expected_hash}, actual={actual or 'missing'})."
        )
    return None


def find_stale_card_sources(
    card: WikiCard,
    corpus_root: Path,
    wiki_root: Path | None = None,
    *,
    raw_root: Path | None = None,
    file_cache: _FileCache | None = None,
    path_cache: _PathCache | None = None,
) -> list[tuple[WikiCardSource | WikiCardRelation, str]]:
    """Verify every provenance source and typed relation receipt in `card` against disk."""
    cache: _FileCache = {} if file_cache is None else file_cache
    p_cache: _PathCache = {} if path_cache is None else path_cache
    stale: list[tuple[WikiCardSource | WikiCardRelation, str]] = [
        (src, detail)
        for src in card.sources
        if (
            detail := _verify_provenance_item(
                "Source",
                src.rel_path,
                src.start_line,
                src.end_line,
                src.source_hash,
                corpus_root,
                wiki_root=wiki_root,
                raw_root=raw_root,
                file_cache=cache,
                path_cache=p_cache,
            )
        )
        is not None
    ]
    for rel in card.relations:
        try:
            validate_relations((rel,), context=f"Wiki card {card.rel_path!r}")
        except ValueError as exc:
            stale.append((rel, str(exc)))
            continue
        if (
            detail := _verify_provenance_item(
                f"Relation ({rel.relation})",
                rel.rel_path,
                rel.start_line,
                rel.end_line,
                rel.source_hash,
                corpus_root,
                wiki_root=None,
                raw_root=None,
                file_cache=cache,
                path_cache=p_cache,
            )
        ) is not None:
            stale.append((rel, detail))
    return stale


def validate_wiki_card(
    card: WikiCard,
    corpus_root: Path | None = None,
    wiki_root: Path | None = None,
    *,
    raw_root: Path | None = None,
    file_cache: _FileCache | None = None,
    path_cache: _PathCache | None = None,
) -> WikiCard:
    """Validate card metadata, typed primary-corpus relations, and optional physical `source_hash` receipts."""
    validate_wiki_slug(card.slug)
    if not isinstance(card.title, str) or not normalize_ast_heading(card.title):
        raise ValueError(f"Wiki card {card.rel_path!r} title must be a non-empty string.")
    if not isinstance(card.kind, str) or not card.kind.strip():
        raise ValueError(f"Wiki card {card.rel_path!r} kind must be a non-empty string.")
    ctx = f"Wiki card {card.rel_path!r}"
    validate_sources(card.sources, context=ctx)
    validate_relations(card.relations, context=ctx)
    if corpus_root is not None:
        if card.stale:
            raise YawRuntimeError("CONSISTENCY_ERROR", f"Wiki card {card.rel_path!r} is marked stale.")
        if stale := find_stale_card_sources(
            card, corpus_root, wiki_root, raw_root=raw_root, file_cache=file_cache, path_cache=path_cache
        ):
            raise YawRuntimeError("CONSISTENCY_ERROR", stale[0][1])
    return card


def is_wiki_card_stale_on_disk(
    card_rel_path: str,
    corpus_root: Path,
    wiki_root: Path,
    *,
    resolved: bool = False,
    raw_root: Path | None = None,
    file_cache: _FileCache | None = None,
    path_cache: _PathCache | None = None,
) -> bool:
    """Return True when a wiki card is missing, corrupt, marked stale, or has drifted source/relation receipts."""
    wiki_dir = wiki_root if resolved else wiki_root.resolve()
    corpus_dir = corpus_root if resolved else corpus_root.resolve()
    raw_dir = None if raw_root is None else (raw_root if resolved else raw_root.resolve())
    try:
        card_path = resolve_corpus_path(wiki_dir, card_rel_path, resolved_root=True)
        if not card_path.is_file():
            return True
        card = parse_wiki_card(card_path, wiki_dir, rel_path=card_rel_path)
    except _STALE_CARD_ERRORS:
        return True
    return card.stale or bool(
        find_stale_card_sources(
            card, corpus_dir, wiki_dir, raw_root=raw_dir, file_cache=file_cache, path_cache=path_cache
        )
    )


def verify_wiki_passages_freshness(
    passages: Sequence[HydratedPassage],
    corpus_root: Path,
    wiki_root: Path | None,
    *,
    raw_root: Path | None = None,
) -> tuple[HydratedPassage, ...]:
    """Lazily verify cited `source_hash` receipts for `wiki:` passages and mark drifted cards stale."""
    if (
        wiki_root is None
        or not passages
        or not any(not hp.stale_on_disk and hp.pointer.provenance == "wiki" for hp in passages)
    ):
        return tuple(passages)
    wiki_dir = wiki_root.resolve()
    corpus_dir = corpus_root.resolve()
    raw_dir = raw_root.resolve() if raw_root is not None else None
    cache: dict[str, bool] = {}
    file_cache: _FileCache = {}
    path_cache: _PathCache = {}
    out: list[HydratedPassage] = []
    for hp in passages:
        if not hp.stale_on_disk and hp.pointer.provenance == "wiki":
            rel = strip_wiki_rel_path(hp.pointer.rel_posix_path)
            if rel not in cache:
                cache[rel] = is_wiki_card_stale_on_disk(
                    rel,
                    corpus_dir,
                    wiki_dir,
                    resolved=True,
                    raw_root=raw_dir,
                    file_cache=file_cache,
                    path_cache=path_cache,
                )
            if cache[rel]:
                out.append(replace(hp, text="", stale_on_disk=True))
                continue
        out.append(hp)
    return tuple(out)


def _lint_single_card(
    card_path: Path,
    wiki_root: Path,
    corpus_root: Path,
    issues: list[LintIssue],
    *,
    raw_root: Path | None = None,
    file_cache: _FileCache | None = None,
    path_cache: _PathCache | None = None,
) -> bool:
    card_rel = card_path.relative_to(wiki_root).as_posix()
    try:
        card = parse_wiki_card(card_path, wiki_root, rel_path=card_rel)
    except (ValueError, yaml.YAMLError) as exc:
        issues.append(LintIssue("error", "INVALID_CARD", card_rel, str(exc)))
        return False

    if (corpus_root / card_rel).is_file():
        issues.append(
            LintIssue(
                "warning",
                "REL_PATH_COLLISION",
                card_rel,
                f"Wiki card {card_rel!r} collides with corpus file at the same relative path.",
            )
        )

    is_stale = False
    if card.stale:
        issues.append(LintIssue("error", "CARD_MARKED_STALE", card_rel, "Card frontmatter sets stale: true."))
        is_stale = True

    if stale_sources := find_stale_card_sources(
        card, corpus_root, wiki_root, raw_root=raw_root, file_cache=file_cache, path_cache=path_cache
    ):
        for _, detail in stale_sources:
            issues.append(LintIssue("error", "STALE_SOURCE", card_rel, detail))
        is_stale = True

    return is_stale


def lint_wiki(cfg: YawConfig) -> LintReport:
    """Verify wiki cards against physical disk fingerprints without mutating any files or SQLite state."""
    if cfg.wiki_root is None:
        return LintReport(wiki_root=None, cards_checked=0, stale_cards=(), issues=(), ok=True)

    wiki_root = Path(cfg.wiki_root).resolve()
    card_paths = iter_wiki_card_paths(wiki_root, resolved=True)
    if not card_paths:
        return LintReport(wiki_root=str(wiki_root), cards_checked=0, stale_cards=(), issues=(), ok=True)

    assert cfg.corpus_root is not None
    corpus_root = require_corpus_dir(cfg.corpus_root)
    raw_root = Path(cfg.raw_root).resolve() if cfg.raw_root is not None else None
    issues: list[LintIssue] = []
    file_cache: _FileCache = {}
    path_cache: _PathCache = {}
    stale_cards = [
        p.relative_to(wiki_root).as_posix()
        for p in card_paths
        if _lint_single_card(
            p, wiki_root, corpus_root, issues, raw_root=raw_root, file_cache=file_cache, path_cache=path_cache
        )
    ]
    ok = not any(issue.severity == "error" for issue in issues)
    return LintReport(str(wiki_root), len(card_paths), tuple(stale_cards), tuple(issues), ok)
