"""Async YawRuntime lifecycle, Lazy Librarian scouting, and query entrypoints."""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from yaw.retrieval import (
        SearchResult as SearchResult,
    )
    from yaw.retrieval import (
        build_recall_payload as build_recall_payload,
    )
    from yaw.retrieval import (
        dump_recall_json as dump_recall_json,
    )
    from yaw.retrieval import (
        format_recall_text as format_recall_text,
    )
    from yaw.runtime.harvest import collect_scout_tail_candidates
    from yaw.runtime.lifecycle import runtime_lifespan, wait_ready_async
    from yaw.runtime.queries import (
        aexpand_neighbors_payload,
        alexical_grep_payload,
        aread_chunk_payload,
    )
    from yaw.runtime.recall_ops import arecall_payload, recall_core_sync, recall_payload_sync
    from yaw.runtime.scout import prepare_scout_context, reload_scout_predictor, wait_for_scout_idle
    from yaw.runtime.state import (
        MAX_RECALL_TOP_K,
        RUNTIME_TOOL_ARG_DESCS,
        ScoutQueueItem,
        YawRuntime,
        acquire_daemon_control,
        call_on_loop,
        control_token_path,
        get_retrieval_index,
        get_ro_conn,
        is_async_embedder,
        reload_retrieval_index,
        resolve_program_path,
        resolve_raw_root,
        resolve_scout_path,
        sync_embed_concurrency_limit,
    )
    from yaw.runtime.status import (
        admit_qa_run,
        get_status,
        inspect_sqlite_health,
        read_db_chunk_count,
        snapshot_status,
    )
    from yaw.runtime.tools import (
        build_dspy_tools,
        make_isolated_readonly_tools,
        make_runtime_tools,
        scoped_tool_session,
    )
    from yaw.runtime.wiki_heal import aconsolidate_graph_blindspots, aheal_stale_wiki
    from yaw.runtime.wiki_ops import (
        list_wiki_entries,
        read_wiki_entry,
        write_raw_and_sync,
        write_wiki_and_sync,
    )

_PUBLIC_API: dict[str, str] = {
    "MAX_RECALL_TOP_K": ".state",
    "RUNTIME_TOOL_ARG_DESCS": ".state",
    "ScoutQueueItem": ".state",
    "YawRuntime": ".state",
    "acquire_daemon_control": ".state",
    "aconsolidate_graph_blindspots": ".wiki_heal",
    "admit_qa_run": ".status",
    "aexpand_neighbors_payload": ".queries",
    "aheal_stale_wiki": ".wiki_heal",
    "alexical_grep_payload": ".queries",
    "aread_chunk_payload": ".queries",
    "arecall_payload": ".recall_ops",
    "build_dspy_tools": ".tools",
    "call_on_loop": ".state",
    "collect_scout_tail_candidates": ".harvest",
    "control_token_path": ".state",
    "get_retrieval_index": ".state",
    "get_ro_conn": ".state",
    "get_status": ".status",
    "inspect_sqlite_health": ".status",
    "is_async_embedder": ".state",
    "list_wiki_entries": ".wiki_ops",
    "make_isolated_readonly_tools": ".tools",
    "make_runtime_tools": ".tools",
    "prepare_scout_context": ".scout",
    "read_db_chunk_count": ".status",
    "read_wiki_entry": ".wiki_ops",
    "recall_core_sync": ".recall_ops",
    "recall_payload_sync": ".recall_ops",
    "reload_retrieval_index": ".state",
    "reload_scout_predictor": ".scout",
    "resolve_program_path": ".state",
    "resolve_raw_root": ".state",
    "resolve_scout_path": ".state",
    "runtime_lifespan": ".lifecycle",
    "scoped_tool_session": ".tools",
    "snapshot_status": ".status",
    "sync_embed_concurrency_limit": ".state",
    "wait_for_scout_idle": ".scout",
    "wait_ready_async": ".lifecycle",
    "write_raw_and_sync": ".wiki_ops",
    "write_wiki_and_sync": ".wiki_ops",
}

_RETRIEVAL_FORWARDED = frozenset({"SearchResult", "build_recall_payload", "dump_recall_json", "format_recall_text"})

__all__ = [
    "MAX_RECALL_TOP_K",
    "RUNTIME_TOOL_ARG_DESCS",
    "ScoutQueueItem",
    "SearchResult",
    "YawRuntime",
    "acquire_daemon_control",
    "aconsolidate_graph_blindspots",
    "admit_qa_run",
    "aexpand_neighbors_payload",
    "aheal_stale_wiki",
    "alexical_grep_payload",
    "aread_chunk_payload",
    "arecall_payload",
    "build_dspy_tools",
    "build_recall_payload",
    "call_on_loop",
    "collect_scout_tail_candidates",
    "control_token_path",
    "dump_recall_json",
    "format_recall_text",
    "get_retrieval_index",
    "get_ro_conn",
    "get_status",
    "inspect_sqlite_health",
    "is_async_embedder",
    "list_wiki_entries",
    "make_isolated_readonly_tools",
    "make_runtime_tools",
    "prepare_scout_context",
    "read_db_chunk_count",
    "read_wiki_entry",
    "recall_core_sync",
    "recall_payload_sync",
    "reload_retrieval_index",
    "reload_scout_predictor",
    "resolve_program_path",
    "resolve_raw_root",
    "resolve_scout_path",
    "runtime_lifespan",
    "scoped_tool_session",
    "snapshot_status",
    "sync_embed_concurrency_limit",
    "wait_for_scout_idle",
    "wait_ready_async",
    "write_raw_and_sync",
    "write_wiki_and_sync",
]


def __getattr__(name: str) -> Any:
    if (mod_name := _PUBLIC_API.get(name)) is not None:
        val = getattr(importlib.import_module(mod_name, __name__), name)
        globals()[name] = val
        return val
    if name in _RETRIEVAL_FORWARDED:
        import yaw.retrieval as yr

        val = getattr(yr, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*globals(), *__all__])
