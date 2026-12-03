"""Librarian wiki card management, physical fingerprint linting, and contradiction scouting."""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from yaw.wiki.cards import (
        VALID_RELATION_TYPES,
        WikiCard,
        WikiCardRelation,
        WikiCardSource,
        build_wiki_card_sources,
        format_markdown_sources_section,
        is_ignored_wiki_rel,
        iter_wiki_card_paths,
        list_wiki_cards,
        parse_wiki_card,
        read_wiki_card,
        render_wiki_card,
        rewrite_chunk_citations_to_source_refs,
        validate_relations,
        validate_sources,
        validate_wiki_slug,
        write_raw_note,
        write_wiki_card,
    )
    from yaw.wiki.gating import (
        is_fresh_passage,
        passes_scout_novelty_gate,
        should_queue_scout,
    )
    from yaw.wiki.lint import (
        LintIssue,
        LintReport,
        find_stale_card_sources,
        is_wiki_card_stale_on_disk,
        lint_wiki,
        validate_wiki_card,
        verify_wiki_passages_freshness,
    )
    from yaw.wiki.scout import (
        SCOUT_MAX_BODY_BYTES,
        SCOUT_MAX_ITERS,
        ScoutCardSignature,
        build_scout_predictor,
        compile_scout_preview_markdown,
        create_lm,
        evaluate_scout_prediction,
        extract_observed_chunk_ids,
        filter_nonredundant_aliases,
        format_scout_passages,
        iter_tool_observations,
        load_compiled_scout,
        parse_csv_items,
        read_react_dspy_artifact,
        synthesize_scout_card,
    )

_PUBLIC_API: dict[str, str] = {
    "LintIssue": ".lint",
    "LintReport": ".lint",
    "SCOUT_MAX_BODY_BYTES": ".scout",
    "SCOUT_MAX_ITERS": ".scout",
    "ScoutCardSignature": ".scout",
    "VALID_RELATION_TYPES": ".cards",
    "WikiCard": ".cards",
    "WikiCardRelation": ".cards",
    "WikiCardSource": ".cards",
    "build_scout_predictor": ".scout",
    "build_wiki_card_sources": ".cards",
    "compile_scout_preview_markdown": ".scout",
    "create_lm": ".scout",
    "evaluate_scout_prediction": ".scout",
    "extract_observed_chunk_ids": ".scout",
    "filter_nonredundant_aliases": ".scout",
    "find_stale_card_sources": ".lint",
    "format_markdown_sources_section": ".cards",
    "format_scout_passages": ".scout",
    "is_fresh_passage": ".gating",
    "is_ignored_wiki_rel": ".cards",
    "is_wiki_card_stale_on_disk": ".lint",
    "iter_tool_observations": ".scout",
    "iter_wiki_card_paths": ".cards",
    "lint_wiki": ".lint",
    "list_wiki_cards": ".cards",
    "load_compiled_scout": ".scout",
    "parse_csv_items": ".scout",
    "parse_wiki_card": ".cards",
    "passes_scout_novelty_gate": ".gating",
    "read_react_dspy_artifact": ".scout",
    "read_wiki_card": ".cards",
    "render_wiki_card": ".cards",
    "rewrite_chunk_citations_to_source_refs": ".cards",
    "should_queue_scout": ".gating",
    "synthesize_scout_card": ".scout",
    "validate_relations": ".cards",
    "validate_sources": ".cards",
    "validate_wiki_card": ".lint",
    "validate_wiki_slug": ".cards",
    "verify_wiki_passages_freshness": ".lint",
    "write_raw_note": ".cards",
    "write_wiki_card": ".cards",
}

__all__ = [
    "LintIssue",
    "LintReport",
    "SCOUT_MAX_BODY_BYTES",
    "SCOUT_MAX_ITERS",
    "ScoutCardSignature",
    "VALID_RELATION_TYPES",
    "WikiCard",
    "WikiCardRelation",
    "WikiCardSource",
    "build_scout_predictor",
    "build_wiki_card_sources",
    "compile_scout_preview_markdown",
    "create_lm",
    "evaluate_scout_prediction",
    "extract_observed_chunk_ids",
    "filter_nonredundant_aliases",
    "find_stale_card_sources",
    "format_markdown_sources_section",
    "format_scout_passages",
    "is_fresh_passage",
    "is_ignored_wiki_rel",
    "is_wiki_card_stale_on_disk",
    "iter_tool_observations",
    "iter_wiki_card_paths",
    "lint_wiki",
    "list_wiki_cards",
    "load_compiled_scout",
    "parse_csv_items",
    "parse_wiki_card",
    "passes_scout_novelty_gate",
    "read_react_dspy_artifact",
    "read_wiki_card",
    "render_wiki_card",
    "rewrite_chunk_citations_to_source_refs",
    "should_queue_scout",
    "synthesize_scout_card",
    "validate_relations",
    "validate_sources",
    "validate_wiki_card",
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
