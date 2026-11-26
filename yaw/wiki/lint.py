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
            )
        except ValueError as exc:
            stale.append((src, str(exc)))
            continue
        if not matched:
            detail = (
                f"Source {src.rel_path}:{src.start_line}-{src.end_line} failed fingerprint verification "
                f"(expected={src.source_hash}, actual={actual or 'missing'})."
            )
            stale.append((src, detail))
    return stale


def is_wiki_card_stale_on_disk(card_rel_path: str, corpus_root: Path, wiki_root: Path) -> bool:
    """Return True when a wiki card is missing, corrupt, marked stale, or has drifted source fingerprints."""
    try:
        card_path = resolve_corpus_path(wiki_root, card_rel_path)
        if not card_path.is_file():
            return True
        card = parse_wiki_card(card_path, wiki_root)
    except YawRuntimeError, ValueError, yaml.YAMLError:
        return True
    if card.stale:
        return True
    return bool(find_stale_card_sources(card, corpus_root, wiki_root))


def verify_wiki_passages_freshness(
    passages: Sequence[HydratedPassage],
    corpus_root: Path,
    wiki_root: Path | None,
) -> tuple[HydratedPassage, ...]:
    """Lazily verify cited `source_hash` receipts for `wiki:` passages and mark drifted cards stale."""
    if wiki_root is None or not passages:
        return tuple(passages)
    cache: dict[str, bool] = {}
    out: list[HydratedPassage] = []
    for hp in passages:
        if not hp.stale_on_disk and hp.pointer.provenance == "wiki":
            rel = strip_wiki_rel_path(hp.pointer.rel_posix_path)
            if rel not in cache:
                cache[rel] = is_wiki_card_stale_on_disk(rel, corpus_root, wiki_root)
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
) -> bool:
    card_rel = card_path.relative_to(wiki_root).as_posix()
    try:
        card = parse_wiki_card(card_path, wiki_root)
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

    if stale_sources := find_stale_card_sources(card, corpus_root, wiki_root):
        for _, detail in stale_sources:
            issues.append(LintIssue("error", "STALE_SOURCE", card_rel, detail))
        is_stale = True

    return is_stale


def lint_wiki(cfg: YawConfig) -> LintReport:
    """Verify wiki cards against physical disk fingerprints without mutating any files or SQLite state."""
    if cfg.wiki_root is None:
        return LintReport(wiki_root=None, cards_checked=0, stale_cards=(), issues=(), ok=True)

    wiki_root = Path(cfg.wiki_root).resolve()
    card_paths = iter_wiki_card_paths(wiki_root)
    if not card_paths:
        return LintReport(wiki_root=str(wiki_root), cards_checked=0, stale_cards=(), issues=(), ok=True)

    assert cfg.corpus_root is not None
    corpus_root = require_corpus_dir(cfg.corpus_root)
    issues: list[LintIssue] = []
    stale_cards = [
        card_path.relative_to(wiki_root).as_posix()
        for card_path in card_paths
        if _lint_single_card(card_path, wiki_root, corpus_root, issues)
    ]

    ok = not any(issue.severity == "error" for issue in issues)
    return LintReport(
        wiki_root=str(wiki_root),
        cards_checked=len(card_paths),
        stale_cards=tuple(stale_cards),
        issues=tuple(issues),
        ok=ok,
    )
