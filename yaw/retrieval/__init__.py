"""4-bit IVF, Beta-tail diffusion, Boolean-lattice retrieval, and zero-copy disk hydration."""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from yaw.retrieval.blob import compute_index_artifacts
    from yaw.retrieval.db import (
        compute_db_fingerprints_and_mean,
        inspect_sqlite_health,
        norm_entity_text,
        normalize_fts_unicode61,
        open_readonly_db,
        snapshot_tx,
    )
    from yaw.retrieval.diffusion import (
        compute_exact_cosines,
        compute_stage1_cosines,
        fetch_point_vectors,
        prepare_query_vector,
    )
    from yaw.retrieval.fts_query import fetch_vocab_docs, fts_quote, u61_vocab_key
    from yaw.retrieval.geometry import (
        compute_geometry_streaming,
        hilbert_proj_nats,
        normalize_embedding_batch,
        transform_vectors,
    )
    from yaw.retrieval.hydration import (
        FileCache,
        hydrate_chunk_ids,
        hydrate_passage,
        hydrate_ranked_passages,
        is_markdown_path,
        is_source_drift_error,
        verify_source_fingerprint,
        warm_file_cache,
    )
    from yaw.retrieval.index import build_retrieval_index
    from yaw.retrieval.ivf import (
        build_coarse_ivf_index_from_conn,
        build_coarse_ivf_index_from_vectors,
        clear_ivf_cache_for_conn,
        ivf_query_cosines,
        ivf_query_cosines_batch,
        load_or_build_coarse_ivf,
        sync_ivf_cache_from_conn,
    )
    from yaw.retrieval.lexical import lexical_search
    from yaw.retrieval.neighbors import (
        CounterfactualPass1,
        PmiCitationBlindspot,
        eval_counterfactual_rerank,
        expand_citation_neighbors,
        find_pmi_citation_blindspots,
        prepare_counterfactual_pass1,
    )
    from yaw.retrieval.pointers import (
        dedup_ranked_positions,
        fetch_chunk_pointers,
        fetch_chunk_titles,
        resolve_hydrated_line_span,
    )
    from yaw.retrieval.search import Stage1LexPrep, prepare_stage1_lex, search_index
    from yaw.retrieval.slip import (
        NO_MATCHES_TEXT,
        build_recall_payload,
        dump_recall_json,
        format_passages_text,
        format_recall_text,
        sanitize_slip_label,
    )
    from yaw.retrieval.titles import (
        build_title_index,
        extract_title_keys,
        match_title_keys,
        parse_yaml_frontmatter,
    )
    from yaw.retrieval.types import (
        CACHE_LOCK,
        IVF_MIN_CHUNKS,
        ChunkColumns,
        CitationGraph,
        CoarseIvfIndex,
        CodeEdgeFn,
        DiffusionOperators,
        IndexArtifacts,
        RetrievalIndex,
        SearchResult,
        empty_retrieval_index,
        recall_pool_k,
        resolve_nonwiki_mask,
    )

_PUBLIC_API: dict[str, str] = {
    "CACHE_LOCK": ".types",
    "ChunkColumns": ".types",
    "CitationGraph": ".types",
    "CoarseIvfIndex": ".types",
    "CodeEdgeFn": ".types",
    "CounterfactualPass1": ".neighbors",
    "DiffusionOperators": ".types",
    "FileCache": ".hydration",
    "IVF_MIN_CHUNKS": ".types",
    "IndexArtifacts": ".types",
    "NO_MATCHES_TEXT": ".slip",
    "PmiCitationBlindspot": ".neighbors",
    "RetrievalIndex": ".types",
    "SearchResult": ".types",
    "Stage1LexPrep": ".search",
    "build_coarse_ivf_index_from_conn": ".ivf",
    "build_coarse_ivf_index_from_vectors": ".ivf",
    "build_recall_payload": ".slip",
    "build_retrieval_index": ".index",
    "build_title_index": ".titles",
    "clear_ivf_cache_for_conn": ".ivf",
    "compute_db_fingerprints_and_mean": ".db",
    "compute_exact_cosines": ".diffusion",
    "compute_geometry_streaming": ".geometry",
    "compute_index_artifacts": ".blob",
    "compute_stage1_cosines": ".diffusion",
    "dedup_ranked_positions": ".pointers",
    "dump_recall_json": ".slip",
    "empty_retrieval_index": ".types",
    "eval_counterfactual_rerank": ".neighbors",
    "expand_citation_neighbors": ".neighbors",
    "extract_title_keys": ".titles",
    "fetch_chunk_pointers": ".pointers",
    "fetch_chunk_titles": ".pointers",
    "fetch_point_vectors": ".diffusion",
    "fetch_vocab_docs": ".fts_query",
    "find_pmi_citation_blindspots": ".neighbors",
    "format_passages_text": ".slip",
    "format_recall_text": ".slip",
    "fts_quote": ".fts_query",
    "hilbert_proj_nats": ".geometry",
    "hydrate_chunk_ids": ".hydration",
    "hydrate_passage": ".hydration",
    "hydrate_ranked_passages": ".hydration",
    "inspect_sqlite_health": ".db",
    "is_markdown_path": ".hydration",
    "is_source_drift_error": ".hydration",
    "ivf_query_cosines": ".ivf",
    "ivf_query_cosines_batch": ".ivf",
    "lexical_search": ".lexical",
    "load_or_build_coarse_ivf": ".ivf",
    "match_title_keys": ".titles",
    "norm_entity_text": ".db",
    "normalize_embedding_batch": ".geometry",
    "normalize_fts_unicode61": ".db",
    "open_readonly_db": ".db",
    "parse_yaml_frontmatter": ".titles",
    "prepare_counterfactual_pass1": ".neighbors",
    "prepare_query_vector": ".diffusion",
    "prepare_stage1_lex": ".search",
    "recall_pool_k": ".types",
    "resolve_hydrated_line_span": ".pointers",
    "resolve_nonwiki_mask": ".types",
    "sanitize_slip_label": ".slip",
    "search_index": ".search",
    "snapshot_tx": ".db",
    "sync_ivf_cache_from_conn": ".ivf",
    "transform_vectors": ".geometry",
    "u61_vocab_key": ".fts_query",
    "verify_source_fingerprint": ".hydration",
    "warm_file_cache": ".hydration",
}

__all__ = [
    "CACHE_LOCK",
    "ChunkColumns",
    "CitationGraph",
    "CoarseIvfIndex",
    "CodeEdgeFn",
    "CounterfactualPass1",
    "DiffusionOperators",
    "FileCache",
    "IVF_MIN_CHUNKS",
    "IndexArtifacts",
    "NO_MATCHES_TEXT",
    "PmiCitationBlindspot",
    "RetrievalIndex",
    "SearchResult",
    "Stage1LexPrep",
    "build_coarse_ivf_index_from_conn",
    "build_coarse_ivf_index_from_vectors",
    "build_recall_payload",
    "build_retrieval_index",
    "build_title_index",
    "clear_ivf_cache_for_conn",
    "compute_db_fingerprints_and_mean",
    "compute_exact_cosines",
    "compute_geometry_streaming",
    "compute_index_artifacts",
    "compute_stage1_cosines",
    "dedup_ranked_positions",
    "dump_recall_json",
    "empty_retrieval_index",
    "eval_counterfactual_rerank",
    "expand_citation_neighbors",
    "extract_title_keys",
    "fetch_chunk_pointers",
    "fetch_chunk_titles",
    "fetch_point_vectors",
    "fetch_vocab_docs",
    "find_pmi_citation_blindspots",
    "format_passages_text",
    "format_recall_text",
    "fts_quote",
    "hilbert_proj_nats",
    "hydrate_chunk_ids",
    "hydrate_passage",
    "hydrate_ranked_passages",
    "inspect_sqlite_health",
    "is_markdown_path",
    "is_source_drift_error",
    "ivf_query_cosines",
    "ivf_query_cosines_batch",
    "lexical_search",
    "load_or_build_coarse_ivf",
    "match_title_keys",
    "norm_entity_text",
    "normalize_embedding_batch",
    "normalize_fts_unicode61",
    "open_readonly_db",
    "parse_yaml_frontmatter",
    "prepare_counterfactual_pass1",
    "prepare_query_vector",
    "prepare_stage1_lex",
    "recall_pool_k",
    "resolve_hydrated_line_span",
    "resolve_nonwiki_mask",
    "sanitize_slip_label",
    "search_index",
    "snapshot_tx",
    "sync_ivf_cache_from_conn",
    "transform_vectors",
    "u61_vocab_key",
    "verify_source_fingerprint",
    "warm_file_cache",
]


def __getattr__(name: str) -> Any:
    if (mod_name := _PUBLIC_API.get(name)) is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(mod_name, __name__)
    val = getattr(mod, name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(__all__)
