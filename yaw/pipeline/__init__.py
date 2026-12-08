"""Declarative live CocoIndex v1 pipeline indexing float16 chunks, FTS5, embedding_meta, and 4-bit .ivf sidecars."""

import importlib
import os
from typing import TYPE_CHECKING, Any

os.environ.setdefault("COCOINDEX_DISABLE_USAGE_TRACKING", "1")

if TYPE_CHECKING:
    from yaw.pipeline.embedder import EMBEDDER, OpenAIBatchEmbedder, PipelineEmbedder
    from yaw.pipeline.flow import CORPUS_ROOT, SQLITE_DB, WIKI_ROOT, build_wiki_path_matcher, chunk_file_content
    from yaw.pipeline.session import (
        WORKER_ERROR_TYPES,
        PipelineSession,
        aupdate_pipeline_once,
        close_pipeline,
        drop_pipeline,
        start_pipeline,
        update_pipeline_once,
    )
    from yaw.pipeline.targets import (
        CHUNK_INDEX_MODE,
        CHUNK_INDEX_TABLES,
        SINK_TRACKER,
        ChunkIndexEntry,
        ChunkRow,
        SinkMutationTracker,
        SourceChunk,
        list_user_tables,
        open_managed_db,
        reconcile_index_tables,
    )
    from yaw.pipeline.watch import open_pipeline_lifespan

_PUBLIC_API: dict[str, str] = {
    "CHUNK_INDEX_MODE": ".targets",
    "CHUNK_INDEX_TABLES": ".targets",
    "CORPUS_ROOT": ".flow",
    "ChunkIndexEntry": ".targets",
    "ChunkRow": ".targets",
    "EMBEDDER": ".embedder",
    "OpenAIBatchEmbedder": ".embedder",
    "PipelineEmbedder": ".embedder",
    "PipelineSession": ".session",
    "SINK_TRACKER": ".targets",
    "SQLITE_DB": ".flow",
    "SinkMutationTracker": ".targets",
    "SourceChunk": ".targets",
    "WIKI_ROOT": ".flow",
    "WORKER_ERROR_TYPES": ".session",
    "aupdate_pipeline_once": ".session",
    "build_wiki_path_matcher": ".flow",
    "chunk_file_content": ".flow",
    "close_pipeline": ".session",
    "drop_pipeline": ".session",
    "list_user_tables": ".targets",
    "open_managed_db": ".targets",
    "open_pipeline_lifespan": ".watch",
    "reconcile_index_tables": ".targets",
    "start_pipeline": ".session",
    "update_pipeline_once": ".session",
}

__all__ = [
    "CHUNK_INDEX_MODE",
    "CHUNK_INDEX_TABLES",
    "CORPUS_ROOT",
    "ChunkIndexEntry",
    "ChunkRow",
    "EMBEDDER",
    "OpenAIBatchEmbedder",
    "PipelineEmbedder",
    "PipelineSession",
    "SINK_TRACKER",
    "SQLITE_DB",
    "SinkMutationTracker",
    "SourceChunk",
    "WIKI_ROOT",
    "WORKER_ERROR_TYPES",
    "aupdate_pipeline_once",
    "build_wiki_path_matcher",
    "chunk_file_content",
    "close_pipeline",
    "drop_pipeline",
    "list_user_tables",
    "open_managed_db",
    "open_pipeline_lifespan",
    "reconcile_index_tables",
    "start_pipeline",
    "update_pipeline_once",
]


def __getattr__(name: str) -> Any:
    if (mod_name := _PUBLIC_API.get(name)) is not None:
        val = getattr(importlib.import_module(mod_name, __name__), name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
