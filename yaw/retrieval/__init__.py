"""1-bit SoA RaBitQ + tangent-steered cyclic citation diffusion retrieval and zero-copy disk hydration."""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .db import (
        compute_db_fingerprints_and_mean,
        normalize_fts_unicode61,
        open_readonly_db,
        snapshot_tx,
    )
    from .graph import compute_index_artifacts
    from .hydration import (
        dedup_ranked_positions,
        fetch_chunk_pointers,
        fetch_chunk_titles,
        hydrate_chunk_ids,
        hydrate_passage,
        hydrate_ranked_passages,
        resolve_hydrated_line_span,
        verify_source_fingerprint,
    )
    from .index import build_retrieval_index
    from .lexical import lexical_search
    from .rabitq import compute_rabitq_streaming, normalize_embedding_batch
    from .search import (
        expand_citation_neighbors,
        finalize_search_rescore,
        prepare_search_rescore,
        search_index,
        split_chunk_sentences,
    )
    from .slip import (
        NO_MATCHES_TEXT,
        build_recall_payload,
        dump_recall_json,
        format_recall_text,
        sanitize_slip_label,
    )
    from .types import (
        ChunkColumns,
        CitationGraph,
        DiffusionOperators,
        IndexArtifacts,
        RetrievalIndex,
        SearchResult,
        SentenceRescorePlan,
        empty_retrieval_index,
        recall_pool_k,
    )

_PUBLIC_API: dict[str, str] = {
    "NO_MATCHES_TEXT": ".slip",
    "ChunkColumns": ".types",
    "CitationGraph": ".types",
    "DiffusionOperators": ".types",
    "IndexArtifacts": ".types",
    "RetrievalIndex": ".types",
    "SearchResult": ".types",
    "SentenceRescorePlan": ".types",
    "build_recall_payload": ".slip",
    "build_retrieval_index": ".index",
    "compute_db_fingerprints_and_mean": ".db",
    "compute_index_artifacts": ".graph",
    "compute_rabitq_streaming": ".rabitq",
    "dedup_ranked_positions": ".hydration",
    "dump_recall_json": ".slip",
    "empty_retrieval_index": ".types",
    "expand_citation_neighbors": ".search",
    "fetch_chunk_pointers": ".hydration",
    "fetch_chunk_titles": ".hydration",
    "finalize_search_rescore": ".search",
    "format_recall_text": ".slip",
    "hydrate_chunk_ids": ".hydration",
    "hydrate_passage": ".hydration",
    "hydrate_ranked_passages": ".hydration",
    "lexical_search": ".lexical",
    "normalize_embedding_batch": ".rabitq",
    "normalize_fts_unicode61": ".db",
    "open_readonly_db": ".db",
    "prepare_search_rescore": ".search",
    "recall_pool_k": ".types",
    "resolve_hydrated_line_span": ".hydration",
    "sanitize_slip_label": ".slip",
    "search_index": ".search",
    "snapshot_tx": ".db",
    "split_chunk_sentences": ".search",
    "verify_source_fingerprint": ".hydration",
}

__all__ = [
    "NO_MATCHES_TEXT",
    "ChunkColumns",
    "CitationGraph",
    "DiffusionOperators",
    "IndexArtifacts",
    "RetrievalIndex",
    "SearchResult",
    "SentenceRescorePlan",
    "build_recall_payload",
    "build_retrieval_index",
    "compute_db_fingerprints_and_mean",
    "compute_index_artifacts",
    "compute_rabitq_streaming",
    "dedup_ranked_positions",
    "dump_recall_json",
    "empty_retrieval_index",
    "expand_citation_neighbors",
    "fetch_chunk_pointers",
    "fetch_chunk_titles",
    "finalize_search_rescore",
    "format_recall_text",
    "hydrate_chunk_ids",
    "hydrate_passage",
    "hydrate_ranked_passages",
    "lexical_search",
    "normalize_embedding_batch",
    "normalize_fts_unicode61",
    "open_readonly_db",
    "prepare_search_rescore",
    "recall_pool_k",
    "resolve_hydrated_line_span",
    "sanitize_slip_label",
    "search_index",
    "snapshot_tx",
    "split_chunk_sentences",
    "verify_source_fingerprint",
]


def __getattr__(name: str) -> Any:
    if name in _PUBLIC_API:
        mod_name = _PUBLIC_API[name]
        mod = importlib.import_module(mod_name, __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(list(globals().keys()) + __all__)
