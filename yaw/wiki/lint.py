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
    require_corpus_dir,
    resolve_corpus_path,
    strip_wiki_rel_path,
)
from yaw.retrieval import verify_source_fingerprint

from .cards import WikiCard, WikiCardSource, iter_wiki_card_paths, parse_wiki_card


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


def find_stale_card_sources(
    card: WikiCard,
    corpus_root: Path,
    wiki_root: Path,
    *,
    raw_root: Path | None = None,
) -> list[tuple[WikiCardSource, str]]:
    """Verify every provenance source in `card` against disk and return `(source, detail)` drifts."""
    stale: list[tuple[WikiCardSource, str]] = []
    for src in card.sources:
        try:
            matched, actual = verify_source_fingerprint(
                corpus_root,
                src.rel_path,
                src.start_line,
                src.end_line,
                src.source_hash,
                wiki_root=wiki_root,
                raw_root=raw_root,
            )
        except (ValueError, YawRuntimeError) as exc:
            stale.append((src, str(exc)))
            continue
        if not matched:
            detail = (
                f"Source {src.rel_path}:{src.start_line}-{src.end_line} failed fingerprint verification "
                f"(expected={src.source_hash}, actual={actual or 'missing'})."
            )
            stale.append((src, detail))
    return stale


def is_wiki_card_stale_on_disk(
    card_rel_path: str,
    corpus_root: Path,
    wiki_root: Path,
    *,
    resolved: bool = False,
    raw_root: Path | None = None,
) -> bool:
    """Return True when a wiki card is missing, corrupt, marked stale, or has drifted source fingerprints."""
    wiki_dir = wiki_root if resolved else wiki_root.resolve()
    corpus_dir = corpus_root if resolved else corpus_root.resolve()
    raw_dir = None if raw_root is None else (raw_root if resolved else raw_root.resolve())
    try:
        card_path = resolve_corpus_path(wiki_dir, card_rel_path, resolved_root=True)
        if not card_path.is_file():
            return True
        card = parse_wiki_card(card_path, wiki_dir, rel_path=card_rel_path)
    except YawRuntimeError, ValueError, yaml.YAMLError:
        return True
    return card.stale or bool(find_stale_card_sources(card, corpus_dir, wiki_dir, raw_root=raw_dir))


def verify_wiki_passages_freshness(
    passages: Sequence[HydratedPassage],
    corpus_root: Path,
    wiki_root: Path | None,
    *,
    raw_root: Path | None = None,
) -> tuple[HydratedPassage, ...]:
    """Lazily verify cited `source_hash` receipts for `wiki:` passages and mark drifted cards stale."""
    if wiki_root is None or not passages:
        return tuple(passages)
    wiki_dir = wiki_root.resolve()
    corpus_dir = corpus_root.resolve()
    raw_dir = raw_root.resolve() if raw_root is not None else None
    cache: dict[str, bool] = {}
    out: list[HydratedPassage] = []
    for hp in passages:
        if not hp.stale_on_disk and hp.pointer.provenance == "wiki":
            rel = strip_wiki_rel_path(hp.pointer.rel_posix_path)
            if rel not in cache:
                cache[rel] = is_wiki_card_stale_on_disk(rel, corpus_dir, wiki_dir, resolved=True, raw_root=raw_dir)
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

    if stale_sources := find_stale_card_sources(card, corpus_root, wiki_root, raw_root=raw_root):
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
    stale_cards = [
        p.relative_to(wiki_root).as_posix()
        for p in card_paths
        if _lint_single_card(p, wiki_root, corpus_root, issues, raw_root=raw_root)
    ]
    ok = not any(issue.severity == "error" for issue in issues)
    return LintReport(str(wiki_root), len(card_paths), tuple(stale_cards), tuple(issues), ok)
