"""Datasets package: v2 Markdown bundles, benchmark slicing, and pure evaluation metrics."""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from yaw.datasets.bundles import (
        BASELINES,
        DATASET_REGISTRY,
        DATASET_SOURCE_FIELDS,
        DATASETS,
        DEFAULT_PARITY_DATASETS,
        HF_BASE_URL,
        PINNED_COMMIT,
        QA_ONLY_DATASETS,
        TIER2_CORPORA,
        UPSTREAM_DATASET_BASE_URL,
        DatasetBundle,
        DatasetDocument,
        allow_upstream_github_fallback,
        dataset_spec,
        document_filename,
        document_identity,
        document_shard_path,
        document_text,
        load_dataset_bundle,
        load_dataset_files,
        normalize_category_key,
        prepare_dataset_bundle,
        prepare_sharded_dataset_bundle,
        render_document_markdown,
        resolve_dataset_bundle,
        resolve_dataset_name,
        validate_dataset_bundle,
    )
    from yaw.datasets.erb import partition_enterprise_rag_bench
    from yaw.datasets.gold import extract_gold_answers, get_gold_answers, get_gold_docs
    from yaw.datasets.metrics import (
        compute_qa_em_f1,
        doc_matches_gold,
        normalize_answer,
        score_qa_em_f1,
        score_retrieval_recalls,
    )
    from yaw.datasets.slicing import (
        DEFAULT_GEPA_DATASETS,
        HELD_OUT_DATASETS,
        build_benchmark_slice,
        build_bundle_benchmark_slice,
        parse_dataset_slice_spec,
        resolve_slice_corpus_scope,
        select_disjoint_dev_indices,
    )

_PUBLIC_API: dict[str, str] = {
    "BASELINES": ".bundles",
    "DATASETS": ".bundles",
    "DATASET_REGISTRY": ".bundles",
    "DATASET_SOURCE_FIELDS": ".bundles",
    "DEFAULT_GEPA_DATASETS": ".slicing",
    "DEFAULT_PARITY_DATASETS": ".bundles",
    "DatasetBundle": ".bundles",
    "DatasetDocument": ".bundles",
    "HELD_OUT_DATASETS": ".slicing",
    "HF_BASE_URL": ".bundles",
    "PINNED_COMMIT": ".bundles",
    "QA_ONLY_DATASETS": ".bundles",
    "TIER2_CORPORA": ".bundles",
    "UPSTREAM_DATASET_BASE_URL": ".bundles",
    "allow_upstream_github_fallback": ".bundles",
    "build_benchmark_slice": ".slicing",
    "build_bundle_benchmark_slice": ".slicing",
    "compute_qa_em_f1": ".metrics",
    "dataset_spec": ".bundles",
    "doc_matches_gold": ".metrics",
    "document_filename": ".bundles",
    "document_identity": ".bundles",
    "document_shard_path": ".bundles",
    "document_text": ".bundles",
    "extract_gold_answers": ".gold",
    "get_gold_answers": ".gold",
    "get_gold_docs": ".gold",
    "load_dataset_bundle": ".bundles",
    "load_dataset_files": ".bundles",
    "normalize_answer": ".metrics",
    "normalize_category_key": ".bundles",
    "parse_dataset_slice_spec": ".slicing",
    "partition_enterprise_rag_bench": ".erb",
    "prepare_dataset_bundle": ".bundles",
    "prepare_sharded_dataset_bundle": ".bundles",
    "render_document_markdown": ".bundles",
    "resolve_dataset_bundle": ".bundles",
    "resolve_dataset_name": ".bundles",
    "resolve_slice_corpus_scope": ".slicing",
    "score_qa_em_f1": ".metrics",
    "score_retrieval_recalls": ".metrics",
    "select_disjoint_dev_indices": ".slicing",
    "validate_dataset_bundle": ".bundles",
}

__all__ = [
    "BASELINES",
    "DATASETS",
    "DATASET_REGISTRY",
    "DATASET_SOURCE_FIELDS",
    "DEFAULT_GEPA_DATASETS",
    "DEFAULT_PARITY_DATASETS",
    "DatasetBundle",
    "DatasetDocument",
    "HELD_OUT_DATASETS",
    "HF_BASE_URL",
    "PINNED_COMMIT",
    "QA_ONLY_DATASETS",
    "TIER2_CORPORA",
    "UPSTREAM_DATASET_BASE_URL",
    "allow_upstream_github_fallback",
    "build_benchmark_slice",
    "build_bundle_benchmark_slice",
    "compute_qa_em_f1",
    "dataset_spec",
    "doc_matches_gold",
    "document_filename",
    "document_identity",
    "document_shard_path",
    "document_text",
    "extract_gold_answers",
    "get_gold_answers",
    "get_gold_docs",
    "load_dataset_bundle",
    "load_dataset_files",
    "normalize_answer",
    "normalize_category_key",
    "parse_dataset_slice_spec",
    "partition_enterprise_rag_bench",
    "prepare_dataset_bundle",
    "prepare_sharded_dataset_bundle",
    "render_document_markdown",
    "resolve_dataset_bundle",
    "resolve_dataset_name",
    "resolve_slice_corpus_scope",
    "score_qa_em_f1",
    "score_retrieval_recalls",
    "select_disjoint_dev_indices",
    "validate_dataset_bundle",
]


def __getattr__(name: str) -> Any:
    if (mod_name := _PUBLIC_API.get(name)) is not None:
        val = getattr(importlib.import_module(mod_name, __name__), name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*globals(), *__all__])
