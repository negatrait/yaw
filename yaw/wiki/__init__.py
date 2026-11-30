"""Librarian wiki card management, physical fingerprint linting, and contradiction scouting."""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .cards import (
        WikiCard,
        WikiCardSource,
        is_ignored_wiki_rel,
        iter_wiki_card_paths,
        list_wiki_cards,
        parse_wiki_card,
        read_wiki_card,
        render_wiki_card,
        validate_wiki_slug,
        write_raw_note,
        write_wiki_card,
    )
    from .lint import (
        LintIssue,
        LintReport,
        find_stale_card_sources,
        is_wiki_card_stale_on_disk,
        lint_wiki,
        verify_wiki_passages_freshness,
    )
    from .scout import (
        ScoutCardSignature,
        build_scout_predictor,
        create_lm,
        evaluate_scout_prediction,
        format_scout_passages,
        is_fresh_passage,
        load_validated_dspy_artifact,
        parse_csv_items,
        should_queue_scout,
        synthesize_scout_card,
    )

_PUBLIC_API: dict[str, str] = {
    "LintIssue": ".lint",
    "LintReport": ".lint",
    "ScoutCardSignature": ".scout",
    "WikiCard": ".cards",
    "WikiCardSource": ".cards",
    "build_scout_predictor": ".scout",
    "create_lm": ".scout",
    "evaluate_scout_prediction": ".scout",
    "find_stale_card_sources": ".lint",
    "format_scout_passages": ".scout",
    "is_fresh_passage": ".scout",
    "is_ignored_wiki_rel": ".cards",
    "is_wiki_card_stale_on_disk": ".lint",
    "iter_wiki_card_paths": ".cards",
    "lint_wiki": ".lint",
    "list_wiki_cards": ".cards",
    "load_validated_dspy_artifact": ".scout",
    "parse_csv_items": ".scout",
    "parse_wiki_card": ".cards",
    "read_wiki_card": ".cards",
    "render_wiki_card": ".cards",
    "should_queue_scout": ".scout",
    "synthesize_scout_card": ".scout",
    "validate_wiki_slug": ".cards",
    "verify_wiki_passages_freshness": ".lint",
    "write_raw_note": ".cards",
    "write_wiki_card": ".cards",
}

__all__ = [
    "LintIssue",
    "LintReport",
    "ScoutCardSignature",
    "WikiCard",
    "WikiCardSource",
    "build_scout_predictor",
    "create_lm",
    "evaluate_scout_prediction",
    "find_stale_card_sources",
    "format_scout_passages",
    "is_fresh_passage",
    "is_ignored_wiki_rel",
    "is_wiki_card_stale_on_disk",
    "iter_wiki_card_paths",
    "lint_wiki",
    "list_wiki_cards",
    "load_validated_dspy_artifact",
    "parse_csv_items",
    "parse_wiki_card",
    "read_wiki_card",
    "render_wiki_card",
    "should_queue_scout",
    "synthesize_scout_card",
    "validate_wiki_slug",
    "verify_wiki_passages_freshness",
    "write_raw_note",
    "write_wiki_card",
]


def __getattr__(name: str) -> Any:
    if (mod_name := _PUBLIC_API.get(name)) is not None:
        val = getattr(importlib.import_module(mod_name, __name__), name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*globals(), *__all__])
