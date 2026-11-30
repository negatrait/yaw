"""1-bit SoA RaBitQ + tangent-steered cyclic citation diffusion retrieval and zero-copy disk hydration."""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .db import (
        compute_db_fingerprints_and_mean,
        inspect_sqlite_health,
        normalize_fts_unicode61,
        open_readonly_db,
        snapshot_tx,
    )
    from .diffusion import compute_all_query_cosines, fetch_point_vectors, prepare_query_vector
    from .graph import build_title_index, compute_index_artifacts, extract_title_keys, match_title_keys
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
    from .lexical import fetch_vocab_docs, lexical_search, u61_vocab_key
    from .rabitq import compute_rabitq_streaming, eval_pos_beta_nats_lut, normalize_embedding_batch, transform_vectors
    from .rescore import split_chunk_sentences
    from .search import (
        CounterfactualPass1,
        eval_counterfactual_rerank,
        expand_citation_neighbors,
        finalize_search_rescore,
        prepare_counterfactual_pass1,
        prepare_search_rescore,
        search_index,
    )
    from .slip import (
        NO_MATCHES_TEXT,
        build_recall_payload,
        dump_recall_json,
        format_passages_text,
        format_recall_text,
        sanitize_slip_label,
    )
    from .types import (
        CACHE_LOCK,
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
    "CACHE_LOCK": ".types",
    "NO_MATCHES_TEXT": ".slip",
    "ChunkColumns": ".types",
    "CitationGraph": ".types",
    "CounterfactualPass1": ".search",
    "DiffusionOperators": ".types",
    "IndexArtifacts": ".types",
    "RetrievalIndex": ".types",
    "SearchResult": ".types",
    "SentenceRescorePlan": ".types",
    "build_recall_payload": ".slip",
    "build_retrieval_index": ".index",
    "build_title_index": ".graph",
    "compute_all_query_cosines": ".diffusion",
    "compute_db_fingerprints_and_mean": ".db",
    "compute_index_artifacts": ".graph",
    "compute_rabitq_streaming": ".rabitq",
    "dedup_ranked_positions": ".hydration",
    "dump_recall_json": ".slip",
    "empty_retrieval_index": ".types",
    "eval_counterfactual_rerank": ".search",
    "eval_pos_beta_nats_lut": ".rabitq",
    "expand_citation_neighbors": ".search",
    "extract_title_keys": ".graph",
    "fetch_chunk_pointers": ".hydration",
    "fetch_chunk_titles": ".hydration",
    "fetch_point_vectors": ".diffusion",
    "fetch_vocab_docs": ".lexical",
    "finalize_search_rescore": ".search",
    "format_passages_text": ".slip",
    "format_recall_text": ".slip",
    "hydrate_chunk_ids": ".hydration",
    "hydrate_passage": ".hydration",
    "hydrate_ranked_passages": ".hydration",
    "inspect_sqlite_health": ".db",
    "lexical_search": ".lexical",
    "match_title_keys": ".graph",
    "normalize_embedding_batch": ".rabitq",
    "normalize_fts_unicode61": ".db",
    "open_readonly_db": ".db",
    "prepare_counterfactual_pass1": ".search",
    "prepare_query_vector": ".diffusion",
    "prepare_search_rescore": ".search",
    "recall_pool_k": ".types",
    "resolve_hydrated_line_span": ".hydration",
    "sanitize_slip_label": ".slip",
    "search_index": ".search",
    "snapshot_tx": ".db",
    "split_chunk_sentences": ".rescore",
    "transform_vectors": ".rabitq",
    "u61_vocab_key": ".lexical",
    "verify_source_fingerprint": ".hydration",
}

__all__ = [
    "CACHE_LOCK",
    "ChunkColumns",
    "CitationGraph",
    "CounterfactualPass1",
    "DiffusionOperators",
    "IndexArtifacts",
    "NO_MATCHES_TEXT",
    "RetrievalIndex",
    "SearchResult",
    "SentenceRescorePlan",
    "build_recall_payload",
    "build_retrieval_index",
    "build_title_index",
    "compute_all_query_cosines",
    "compute_db_fingerprints_and_mean",
    "compute_index_artifacts",
    "compute_rabitq_streaming",
    "dedup_ranked_positions",
    "dump_recall_json",
    "empty_retrieval_index",
    "eval_counterfactual_rerank",
    "eval_pos_beta_nats_lut",
    "expand_citation_neighbors",
    "extract_title_keys",
    "fetch_chunk_pointers",
    "fetch_chunk_titles",
    "fetch_point_vectors",
    "fetch_vocab_docs",
    "finalize_search_rescore",
    "format_passages_text",
    "format_recall_text",
    "hydrate_chunk_ids",
    "hydrate_passage",
    "hydrate_ranked_passages",
    "inspect_sqlite_health",
    "lexical_search",
    "match_title_keys",
    "normalize_embedding_batch",
    "normalize_fts_unicode61",
    "open_readonly_db",
    "prepare_counterfactual_pass1",
    "prepare_query_vector",
    "prepare_search_rescore",
    "recall_pool_k",
    "resolve_hydrated_line_span",
    "sanitize_slip_label",
    "search_index",
    "snapshot_tx",
    "split_chunk_sentences",
    "transform_vectors",
    "u61_vocab_key",
    "verify_source_fingerprint",
]


def __getattr__(name: str) -> Any:
    if (mod_name := _PUBLIC_API.get(name)) is not None:
        val = getattr(importlib.import_module(mod_name, __name__), name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*globals(), *__all__])
