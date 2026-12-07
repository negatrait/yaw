"""Self-contained stdlib SessionStart/PreInvocation/Stop hook talking strictly over Streamable HTTP MCP."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import http.client
import json
import math
import os
import re
import sqlite3
import sys
import tempfile
import time
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeGuard

from hook_mcp import (
    mcp_call,
    parse_jsonrpc_body,
    redact_text,
    resolve_auth_token,
    resolve_mcp_url,
)
from hook_transcript import (
    extract_midturn_pivot_query,
    extract_read_rel_paths,
    read_recent_transcript_entries,
)

_DEFAULT_MCP_CONFIG_PATH = Path(__file__).resolve().parent.parent / "mcp_config.json"

_MAX_QUERY_CHARS = 500
_MAX_MIDTURN_QUERY_CHARS = 300
_PREINVOCATION_TOP_K = 4
_MIDTURN_TOP_K = 3
_MAX_PREINVOCATION_CHARS = 6000
_MAX_PREINVOCATION_CHUNK_CHARS = 1600
_MAX_MIDTURN_CHUNK_CHARS = 1200
_PREINVOCATION_MAX_NEXT = 3
_PREINVOCATION_MAX_LINKS = 8
_MIN_PREINVOCATION_LOG_BF = math.log(2.0)
_MIN_MIDTURN_LOG_BF = math.log(4.0)
_SELF_ECHO_PREFIX_CHARS = 80
_PREINVOCATION_TRANSCRIPT_BYTES = 65536
_STOP_TRANSCRIPT_BYTES = 262144
_MAX_SESSION_REQUEST_CHARS = 300
_MAX_SESSION_OUTCOME_CHARS = 2000
_MIN_SESSION_OUTCOME_CHARS = 80
_CONTROL_WS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\s]+")
_USER_REQUEST_TAG_RE = re.compile(r"<USER_REQUEST>(.*?)</USER_REQUEST>", re.DOTALL)
_META_WRAPPER_TAG_RE = re.compile(
    r"<(?:CONTEXT_SUMMARY|ADDITIONAL_METADATA)>.*?</(?:CONTEXT_SUMMARY|ADDITIONAL_METADATA)>",
    re.DOTALL,
)
_MULTI_NL_RE = re.compile(r"\n{3,}")
_SQLITE_BUSY_MS = 500
_RETENTION_SECONDS = 7 * 86400
_RING_BUFFER_MAX = 128
_SESSION_START_EVENTS = frozenset({"SessionStart", "sessionStart"})
_PRE_INVOCATION_EVENTS = frozenset({"PreInvocation", "UserPromptSubmit", "beforeSubmitPrompt"})
_STOP_EVENTS = frozenset({"Stop", "stop"})
_FAIL_ALLOW_EVENTS = frozenset({"Stop", "stop", "PreToolUse"})
_DB_ERRORS = (OSError, sqlite3.Error)
_FAIL_OPEN_ERRORS = (OSError, ValueError, UnicodeError, EOFError, sqlite3.Error, http.client.HTTPException)

# Test-patchable aliases preserving standalone hook test seams.
_redact_text = redact_text
_resolve_auth_token = resolve_auth_token
_resolve_mcp_url = resolve_mcp_url
_parse_jsonrpc_body = parse_jsonrpc_body
_mcp_call = mcp_call


def _pick_str(payload: dict[str, Any], *keys: str) -> str:
    for key in keys:
        val = payload.get(key)
        if isinstance(val, str) and (cleaned := str(val).strip()):
            return cleaned
    return ""


def _pick_raw_str(payload: dict[str, Any], *keys: str) -> str:
    for key in keys:
        val = payload.get(key)
        if val is not None and not isinstance(val, bool):
            text = str(val)
            if text.strip():
                return text
    return ""


def _invoke_mcp(
    method: str,
    params: dict[str, Any],
    *,
    default_mcp_config_path: Path | None = None,
    config_path: Path | None = None,
    timeout: float = 2.0,
) -> dict[str, Any] | None:
    url = _resolve_mcp_url(default_mcp_config_path, config_path=config_path)
    if config_path is not None:
        return _mcp_call(url, method, params, timeout=timeout, config_path=config_path)
    return _mcp_call(url, method, params, timeout=timeout)


def _handle_session_start(
    *, default_mcp_config_path: Path | None = None, config_path: Path | None = None
) -> dict[str, Any]:
    res = _invoke_mcp(
        "resources/read",
        {"uri": "yaw://status"},
        default_mcp_config_path=default_mcp_config_path,
        config_path=config_path,
        timeout=2.0,
    )
    if res is None:
        return {}
    contents = res.get("contents")
    if not isinstance(contents, list) or not contents or not isinstance(contents[0], dict):
        return {}
    raw_text = contents[0].get("text")
    if not isinstance(raw_text, str):
        return {}
    with contextlib.suppress(json.JSONDecodeError):
        status = json.loads(raw_text)
        if isinstance(status, dict) and status.get("lifecycle") == "ready":
            num_chunks = int(status.get("num_chunks") or 0)
            wiki_cards = int(status.get("wiki_cards") or 0)
            raw_docs = int(status.get("raw_docs") or 0)
            msg = (
                f"YAW Librarian daemon is ready ({num_chunks} chunks indexed, "
                f"{wiki_cards} wiki cards, {raw_docs} raw docs). "
                "Prefer MCP recall/expand_neighbors/read_chunk/write for grounded corpus lookup."
            )
            return {"injectSteps": [{"systemMessage": {"systemMessage": msg}}]}
    return {}


def _hook_db_path() -> Path:
    if plugin_data := os.environ.get("PLUGIN_DATA", "").strip():
        return Path(plugin_data) / "hook_state.db"
    return Path(tempfile.gettempdir()) / "yaw_hook_state.db"


def _open_hook_db(*, create: bool = False) -> sqlite3.Connection | None:
    db_path = _hook_db_path()
    if not create and not db_path.is_file():
        return None
    conn: sqlite3.Connection | None = None
    try:
        if create:
            db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path), timeout=_SQLITE_BUSY_MS / 1000.0)
        conn.execute(f"PRAGMA busy_timeout={_SQLITE_BUSY_MS};")
    except _DB_ERRORS:
        if conn is not None:
            with contextlib.suppress(sqlite3.Error):
                conn.close()
        return None
    return conn


def _seen_chunk_ids(conv_id: str, *, conn: sqlite3.Connection | None = None) -> set[int]:
    if not conv_id:
        return set()
    owns_conn = conn is None
    active_conn = _open_hook_db(create=False) if conn is None else conn
    if active_conn is None:
        return set()
    try:
        rows = active_conn.execute(
            "SELECT chunk_id FROM seen_injections WHERE conv_id = ? AND seen_at >= ?",
            (conv_id, time.time() - _RETENTION_SECONDS),
        ).fetchall()
        return {int(row[0]) for row in rows}
    except sqlite3.Error:
        return set()
    finally:
        if owns_conn:
            with contextlib.suppress(sqlite3.Error):
                active_conn.close()


def _seen_spans(conv_id: str, *, conn: sqlite3.Connection | None = None) -> set[tuple[str, int, int]]:
    if not conv_id or conn is None:
        return set()
    try:
        rows = conn.execute(
            "SELECT rel_path, start_line, end_line FROM seen_spans WHERE conv_id = ? AND seen_at >= ?",
            (conv_id, time.time() - _RETENTION_SECONDS),
        ).fetchall()
        return {(str(r[0]), int(r[1]), int(r[2])) for r in rows}
    except sqlite3.Error:
        return set()


def _seen_queries(conv_id: str, *, conn: sqlite3.Connection | None = None) -> set[str]:
    if not conv_id or conn is None:
        return set()
    try:
        rows = conn.execute(
            "SELECT query_hash FROM seen_queries WHERE conv_id = ? AND seen_at >= ?",
            (conv_id, time.time() - _RETENTION_SECONDS),
        ).fetchall()
        return {str(r[0]) for r in rows}
    except sqlite3.Error:
        return set()


def _seen_responses(conv_id: str, *, conn: sqlite3.Connection | None = None) -> set[str]:
    if not conv_id:
        return set()
    owns_conn = conn is None
    active_conn = _open_hook_db(create=False) if conn is None else conn
    if active_conn is None:
        return set()
    try:
        rows = active_conn.execute(
            "SELECT response_hash FROM seen_responses WHERE conv_id = ? AND seen_at >= ?",
            (conv_id, time.time() - _RETENTION_SECONDS),
        ).fetchall()
        return {str(r[0]) for r in rows}
    except sqlite3.Error:
        return set()
    finally:
        if owns_conn:
            with contextlib.suppress(sqlite3.Error):
                active_conn.close()


def _ensure_hook_tables_and_prune(conn: sqlite3.Connection, cutoff: float) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS seen_injections("
        "conv_id TEXT NOT NULL, chunk_id INTEGER NOT NULL, seen_at REAL NOT NULL, "
        "PRIMARY KEY (conv_id, chunk_id))"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS seen_spans("
        "conv_id TEXT NOT NULL, rel_path TEXT NOT NULL, start_line INTEGER NOT NULL, "
        "end_line INTEGER NOT NULL, seen_at REAL NOT NULL, "
        "PRIMARY KEY (conv_id, rel_path, start_line, end_line))"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS seen_queries("
        "conv_id TEXT NOT NULL, query_hash TEXT NOT NULL, seen_at REAL NOT NULL, "
        "PRIMARY KEY (conv_id, query_hash))"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS seen_responses("
        "conv_id TEXT NOT NULL, response_hash TEXT NOT NULL, seen_at REAL NOT NULL, "
        "PRIMARY KEY (conv_id, response_hash))"
    )
    conn.execute("DELETE FROM seen_injections WHERE seen_at < ?", (cutoff,))
    conn.execute("DELETE FROM seen_spans WHERE seen_at < ?", (cutoff,))
    conn.execute("DELETE FROM seen_queries WHERE seen_at < ?", (cutoff,))
    conn.execute("DELETE FROM seen_responses WHERE seen_at < ?", (cutoff,))


def _prune_hash_ring_buffers(
    conn: sqlite3.Connection,
    conv_id: str,
    *,
    trim_queries: bool,
    trim_responses: bool,
) -> None:
    if trim_queries:
        conn.execute(
            "DELETE FROM seen_queries WHERE conv_id = ? AND rowid NOT IN ("
            "SELECT rowid FROM seen_queries WHERE conv_id = ? ORDER BY seen_at DESC, rowid DESC LIMIT ?)",
            (conv_id, conv_id, _RING_BUFFER_MAX),
        )
    if trim_responses:
        conn.execute(
            "DELETE FROM seen_responses WHERE conv_id = ? AND rowid NOT IN ("
            "SELECT rowid FROM seen_responses WHERE conv_id = ? ORDER BY seen_at DESC, rowid DESC LIMIT ?)",
            (conv_id, conv_id, _RING_BUFFER_MAX),
        )


def _insert_seen_rows(
    conn: sqlite3.Connection,
    conv_id: str,
    chunk_ids: list[int],
    spans: Sequence[tuple[str, int, int]],
    query_hashes: Sequence[str],
    now: float,
    response_hashes: Sequence[str] = (),
) -> None:
    if chunk_ids:
        conn.executemany(
            "INSERT OR REPLACE INTO seen_injections(conv_id, chunk_id, seen_at) VALUES (?, ?, ?)",
            [(conv_id, cid, now) for cid in chunk_ids],
        )
    if spans:
        conn.executemany(
            "INSERT OR REPLACE INTO seen_spans(conv_id, rel_path, start_line, end_line, seen_at) "
            "VALUES (?, ?, ?, ?, ?)",
            [(conv_id, rel, sl, el, now) for rel, sl, el in spans],
        )
    clean_queries = [q_hash for q_hash in query_hashes if q_hash]
    if clean_queries:
        conn.executemany(
            "INSERT OR REPLACE INTO seen_queries(conv_id, query_hash, seen_at) VALUES (?, ?, ?)",
            [(conv_id, q_hash, now) for q_hash in clean_queries],
        )
    clean_responses = [r_hash for r_hash in response_hashes if r_hash]
    if clean_responses:
        conn.executemany(
            "INSERT OR REPLACE INTO seen_responses(conv_id, response_hash, seen_at) VALUES (?, ?, ?)",
            [(conv_id, r_hash, now) for r_hash in clean_responses],
        )
    if clean_queries or clean_responses:
        _prune_hash_ring_buffers(
            conn,
            conv_id,
            trim_queries=bool(clean_queries),
            trim_responses=bool(clean_responses),
        )


def _record_seen_chunks(
    conv_id: str,
    chunk_ids: list[int],
    *,
    spans: Sequence[tuple[str, int, int]] = (),
    query_hashes: Sequence[str] = (),
    response_hashes: Sequence[str] = (),
    conn: sqlite3.Connection | None = None,
) -> None:
    if not conv_id or (not chunk_ids and not spans and not query_hashes and not response_hashes):
        return
    owns_conn = conn is None
    active_conn = _open_hook_db(create=True) if conn is None else conn
    if active_conn is None:
        return
    now = time.time()
    try:
        active_conn.execute("PRAGMA journal_mode=WAL;")
        with active_conn:
            _ensure_hook_tables_and_prune(active_conn, now - _RETENTION_SECONDS)
            _insert_seen_rows(active_conn, conv_id, chunk_ids, spans, query_hashes, now, response_hashes)
    except sqlite3.Error:
        return
    finally:
        if owns_conn:
            with contextlib.suppress(sqlite3.Error):
                active_conn.close()


def _extract_invocation_num(payload: dict[str, Any]) -> int | None:
    raw_inv = payload.get("invocationNum")
    if raw_inv is None:
        raw_inv = payload.get("invocation_num")
    if raw_inv is None:
        return 0
    if isinstance(raw_inv, bool) or not isinstance(raw_inv, int) or raw_inv < 0:
        return None
    return raw_inv


def _extract_invocation_query(payload: dict[str, Any]) -> str:
    if _extract_invocation_num(payload) is None:
        return ""
    raw_query = _pick_raw_str(payload, "lastUserInput", "prompt").replace("@[Quote]", " ")
    clean_query = " ".join(_redact_text(raw_query).split())
    return clean_query[:_MAX_QUERY_CHARS] if len(clean_query) >= 8 else ""


def _hash_normalized_text(text: str) -> str:
    normalized = " ".join(text.split()).casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest() if normalized else ""


def _hash_query(query: str) -> str:
    return _hash_normalized_text(query)


def _workspace_roots_from_payload(payload: dict[str, Any]) -> tuple[Path, ...]:
    roots: list[Path] = []
    if cwd := _pick_str(payload, "cwd", "workspacePath", "workspace_root", "project_dir"):
        roots.append(Path(cwd))
    raw_roots = payload.get("workspaceRoots") or payload.get("workspace_roots")
    if isinstance(raw_roots, Sequence) and not isinstance(raw_roots, (str, bytes)):
        roots.extend(Path(item.strip()) for item in raw_roots if isinstance(item, str) and item.strip())
    return tuple(roots) if roots else (Path.cwd(),)


def _norm_rel_path(raw_path: str) -> str:
    norm = raw_path.strip().replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm.casefold()


def _item_span(item: dict[str, Any]) -> tuple[str, int, int] | None:
    raw_src = item.get("source")
    src: dict[str, Any] = raw_src if isinstance(raw_src, dict) else {}
    rel = str(src.get("rel_posix_path") or "")
    sl = int(src.get("start_line") or 0)
    el = int(src.get("end_line") or 0)
    return (rel, sl, el) if (rel and sl > 0 and el >= sl) else None


def _item_rel_path(item: Mapping[str, Any]) -> str:
    raw_src = item.get("source")
    if not isinstance(raw_src, Mapping):
        return ""
    raw_rel = raw_src.get("rel_posix_path")
    return _norm_rel_path(raw_rel) if isinstance(raw_rel, str) and raw_rel.strip() else ""


def _opened_result_chunk_ids(raw_results: Sequence[Any], opened_set: set[str]) -> set[int]:
    if not opened_set:
        return set()
    cids: set[int] = set()
    for item in raw_results:
        if not isinstance(item, Mapping):
            continue
        raw_cid = item.get("chunk_id")
        if (
            isinstance(raw_cid, int)
            and not isinstance(raw_cid, bool)
            and raw_cid > 0
            and (rel := _item_rel_path(item))
            and rel in opened_set
        ):
            cids.add(raw_cid)
    return cids


def _overlaps_seen_span(span: tuple[str, int, int] | None, seen_spans: set[tuple[str, int, int]]) -> bool:
    if span is None or not seen_spans:
        return False
    rel, sl, el = span
    return any(s_rel == rel and s_sl <= el and sl <= s_el for s_rel, s_sl, s_el in seen_spans)


def _is_self_echo_session_note(rel: str, text: str, query_prefix: str) -> bool:
    if not rel.startswith("raw:sessions/") or len(query_prefix) < 8:
        return False
    return query_prefix in " ".join(text.split()).casefold()


def _is_suppressed_result_item(
    item: dict[str, Any],
    seen: set[int],
    span_set: set[tuple[str, int, int]],
    opened_set: set[str],
    query_prefix: str,
) -> bool:
    if item.get("stale") or not (text := str(item.get("text") or "").strip()):
        return True
    raw_cid = item.get("chunk_id")
    cid = int(raw_cid) if isinstance(raw_cid, int) and not isinstance(raw_cid, bool) else 0
    if cid > 0 and cid in seen:
        return True
    if opened_set and (rel := _item_rel_path(item)) and rel in opened_set:
        return True
    span = _item_span(item)
    if _overlaps_seen_span(span, span_set):
        return True
    return span is not None and _is_self_echo_session_note(span[0], text, query_prefix)


def _filter_fresh_results(
    raw_results: list[Any],
    seen: set[int],
    *,
    seen_spans: set[tuple[str, int, int]] | None = None,
    seen_responses: set[str] | None = None,
    opened_paths: Collection[str] = (),
    query: str = "",
) -> list[dict[str, Any]]:
    span_set = seen_spans or set()
    seen_resp = set(seen_responses) if seen_responses is not None else set()
    opened_set = {_norm_rel_path(p) for p in opened_paths if p}
    query_prefix = " ".join(query.split()).casefold()[:_SELF_ECHO_PREFIX_CHARS]
    fresh: list[dict[str, Any]] = []
    for item in raw_results:
        if not isinstance(item, dict) or _is_suppressed_result_item(item, seen, span_set, opened_set, query_prefix):
            continue
        r_hash = _hash_normalized_text(str(item.get("text") or ""))
        if not r_hash or r_hash in seen_resp:
            continue
        seen_resp.add(r_hash)
        fresh.append(item)
    return fresh


def _finite_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return None


def _sanitize_hook_label(raw: Any) -> str:
    cleaned = _CONTROL_WS_RE.sub(" ", str(raw or "").replace('"', ""))
    return _redact_text(cleaned.strip()[:64].rstrip())


def _matches_opened_label(label: str, opened_set: set[str]) -> bool:
    return bool(opened_set) and bool(label) and _norm_rel_path(label) in opened_set


def _format_hook_gaps_line(structured_content: Mapping[str, Any] | None) -> str | None:
    if not isinstance(structured_content, Mapping):
        return None
    query_gaps = structured_content.get("query_gaps")
    if not isinstance(query_gaps, Mapping):
        return None
    sections: list[str] = []
    for key, heading in (("in_corpus_not_shown", "in corpus (not shown)"), ("not_in_corpus", "not in corpus")):
        raw_terms = query_gaps.get(key)
        if isinstance(raw_terms, Sequence) and not isinstance(raw_terms, (str, bytes)):
            clean = [c for t in raw_terms if (c := _sanitize_hook_label(t))]
            if clean:
                sections.append(f"{heading}: {', '.join(clean)}")
    return _redact_text(f"gaps: {' | '.join(sections)}") if sections else None


def _format_hook_next_line(
    raw_next: Any,
    suppressed_ids: set[int],
    *,
    opened_paths: set[str] | None = None,
) -> str | None:
    if not isinstance(raw_next, Sequence) or isinstance(raw_next, (str, bytes)):
        return None
    opened_set = opened_paths or set()
    parts: list[str] = []
    for item in raw_next:
        if not isinstance(item, Mapping):
            continue
        raw_cid = item.get("chunk_id")
        if not isinstance(raw_cid, int) or isinstance(raw_cid, bool) or raw_cid <= 0 or raw_cid in suppressed_ids:
            continue
        lbl = _sanitize_hook_label(item.get("label") or "")
        if _matches_opened_label(lbl, opened_set):
            continue
        parts.append(f'{raw_cid} "{lbl}"' if lbl and lbl != str(raw_cid) else str(raw_cid))
        if len(parts) >= _PREINVOCATION_MAX_NEXT:
            break
    return f"Related unfetched chunks (use read_chunk/expand_neighbors): {', '.join(parts)}" if parts else None


def _format_hook_endpoint(cid: int, label: str, shown_ranks: Mapping[int, int] | None) -> str:
    clean = _sanitize_hook_label(label)
    tok = f"#{shown_ranks[cid]}" if shown_ranks is not None and cid in shown_ranks else str(cid)
    return f'{tok} "{clean}"' if clean and clean != str(cid) else tok


def _is_strict_int(val: Any) -> TypeGuard[int]:
    return isinstance(val, int) and not isinstance(val, bool)


def _format_single_hook_link(
    item: Mapping[str, Any],
    *,
    shown_ranks: Mapping[int, int] | None = None,
    opened_cids: set[int] | None = None,
    opened_paths: set[str] | None = None,
) -> str | None:
    kind, src, dst = item.get("kind"), item.get("src"), item.get("dst")
    if not (_is_strict_int(src) and _is_strict_int(dst)):
        return None
    if opened_cids is not None and (src in opened_cids or dst in opened_cids):
        return None
    src_lbl = _sanitize_hook_label(item.get("src_label") or "")
    dst_lbl = _sanitize_hook_label(item.get("dst_label") or "")
    opened_set = opened_paths or set()
    if _matches_opened_label(src_lbl, opened_set) or _matches_opened_label(dst_lbl, opened_set):
        return None
    src_part = _format_hook_endpoint(src, src_lbl, shown_ranks)
    dst_part = _format_hook_endpoint(dst, dst_lbl, shown_ranks)
    if kind == "cite":
        return f"{src_part} -> {dst_part}"
    if kind == "pmi" and (term := _sanitize_hook_label(item.get("term") or "")):
        return f'{src_part} ~pmi("{term}")~ {dst_part}'
    return None


def _format_hook_links_line(
    raw_links: Any,
    *,
    shown_ranks: Mapping[int, int] | None = None,
    opened_cids: set[int] | None = None,
    opened_paths: set[str] | None = None,
) -> str | None:
    if not isinstance(raw_links, Sequence) or isinstance(raw_links, (str, bytes)):
        return None
    parts: list[str] = []
    for item in raw_links:
        if not isinstance(item, Mapping):
            continue
        if (
            part := _format_single_hook_link(
                item, shown_ranks=shown_ranks, opened_cids=opened_cids, opened_paths=opened_paths
            )
        ) is not None:
            parts.append(part)
            if len(parts) >= _PREINVOCATION_MAX_LINKS:
                break
    return f"Graph links (citations & shared rare terms): {', '.join(parts)}" if parts else None


def _format_graph_footer(
    structured_content: Mapping[str, Any] | None,
    suppressed_next_ids: set[int],
    *,
    shown_ranks: Mapping[int, int] | None = None,
    opened_cids: set[int] | None = None,
    opened_paths: set[str] | None = None,
) -> str:
    if not isinstance(structured_content, Mapping):
        return ""
    lines: list[str] = []
    if (
        next_line := _format_hook_next_line(
            structured_content.get("next"), suppressed_next_ids, opened_paths=opened_paths
        )
    ) is not None:
        lines.append(next_line)
    if (
        links_line := _format_hook_links_line(
            structured_content.get("links"),
            shown_ranks=shown_ranks,
            opened_cids=opened_cids,
            opened_paths=opened_paths,
        )
    ) is not None:
        lines.append(links_line)
    return _redact_text("\n".join(lines)) if lines else ""


def _format_chunk_block(item: dict[str, Any], rank: int = 1) -> tuple[str, int, tuple[str, int, int] | None]:
    raw_src = item.get("source")
    src: dict[str, Any] = raw_src if isinstance(raw_src, dict) else {}
    rel = _redact_text(str(src.get("rel_posix_path") or ""))
    sl = int(src.get("start_line") or 0)
    el = int(src.get("end_line") or 0)
    raw_cid = item.get("chunk_id")
    cid = int(raw_cid) if isinstance(raw_cid, int) and not isinstance(raw_cid, bool) else 0
    body = _redact_text(str(item.get("text") or "").strip())
    block = f"[#{rank} id={cid}] {rel}:{sl}-{el}\n{body}"
    return block, cid, _item_span(item)


def _pack_pre_invocation_chunks(
    msg: str,
    fresh: list[dict[str, Any]],
    max_body_chars: int,
) -> tuple[str, list[int], list[tuple[str, int, int]], dict[int, int], list[str]]:
    injected_ids: list[int] = []
    injected_spans: list[tuple[str, int, int]] = []
    shown_ranks: dict[int, int] = {}
    injected_response_hashes: list[str] = []
    for idx, item in enumerate(fresh):
        rank = idx + 1
        block, cid, span = _format_chunk_block(item, rank=rank)
        candidate = f"{msg}\n\n{block}"
        if idx > 0 and len(candidate) > max_body_chars:
            break
        if idx == 0 and len(candidate) > max_body_chars:
            candidate = candidate[: max_body_chars - 3].rstrip() + "..."
        msg = candidate
        if cid > 0:
            injected_ids.append(cid)
            shown_ranks[cid] = rank
        if span is not None:
            injected_spans.append(span)
        if r_hash := _hash_normalized_text(str(item.get("text") or "")):
            injected_response_hashes.append(r_hash)
    return msg, injected_ids, injected_spans, shown_ranks, injected_response_hashes


def _format_pre_invocation_payload(
    fresh: list[dict[str, Any]],
    *,
    structured_content: Mapping[str, Any] | None = None,
    seen_ids: set[int] | None = None,
    opened_cids: set[int] | None = None,
    opened_paths: Collection[str] = (),
) -> tuple[str, list[int], list[tuple[str, int, int]], list[str]]:
    opened_set = {_norm_rel_path(p) for p in opened_paths if p}
    suppressed_base = (seen_ids or set()) | (opened_cids or set())
    prefix_blocks = ["YAW relevant corpus context (verify disk paths/lines before citing):"]
    if (gaps_line := _format_hook_gaps_line(structured_content)) is not None:
        prefix_blocks.append(gaps_line)
    prefix = _redact_text("\n\n".join(prefix_blocks))
    max_footer = _format_graph_footer(
        structured_content, suppressed_base, opened_cids=opened_cids, opened_paths=opened_set
    )
    footer_reserve = len(max_footer) + 2 if max_footer else 0
    max_body_chars = max(len(prefix) + 64, _MAX_PREINVOCATION_CHARS - footer_reserve)
    msg, injected_ids, injected_spans, shown_ranks, injected_response_hashes = _pack_pre_invocation_chunks(
        prefix, fresh, max_body_chars
    )
    suppressed_all = suppressed_base | set(injected_ids)
    if footer := _format_graph_footer(
        structured_content,
        suppressed_all,
        shown_ranks=shown_ranks,
        opened_cids=opened_cids,
        opened_paths=opened_set,
    ):
        if len(msg) + 2 + len(footer) <= _MAX_PREINVOCATION_CHARS:
            msg = f"{msg}\n\n{footer}"
        elif (avail := _MAX_PREINVOCATION_CHARS - len(msg) - 2) > 32:
            msg = f"{msg}\n\n{footer[: avail - 3].rstrip()}..."
    return msg, injected_ids, injected_spans, injected_response_hashes


def _fetch_recall_structured_content(
    query: str,
    *,
    top_k: int = _PREINVOCATION_TOP_K,
    max_chars: int = _MAX_PREINVOCATION_CHUNK_CHARS,
    min_log_bf: float = _MIN_PREINVOCATION_LOG_BF,
    default_mcp_config_path: Path | None,
    config_path: Path | None,
) -> tuple[tuple[dict[str, Any], list[Any]] | None, bool]:
    res = _invoke_mcp(
        "tools/call",
        {
            "name": "recall",
            "arguments": {
                "query": query,
                "fast": True,
                "max_chars": max_chars,
            },
        },
        default_mcp_config_path=default_mcp_config_path,
        config_path=config_path,
        timeout=5.0,
    )
    if res is None or res.get("isError"):
        return None, False
    sc = res.get("structuredContent")
    if not isinstance(sc, dict):
        return None, False
    log_bf = _finite_float(sc.get("log_bf"))
    raw_results = sc.get("results")
    if log_bf is None or log_bf < min_log_bf or not isinstance(raw_results, list):
        return None, True
    raw_results = raw_results[:top_k]
    return (sc, raw_results), True


def _select_pre_invocation_mode(
    *,
    conv_id: str,
    inv_num: int,
    user_query: str,
    q_hash: str,
    seen_q_hashes: set[str],
    tail_entries: Sequence[Mapping[str, Any]],
    opened_paths: set[str],
) -> tuple[str, str, int, int, float] | None:
    if user_query and (not conv_id or q_hash not in seen_q_hashes):
        return (
            user_query,
            q_hash,
            _PREINVOCATION_TOP_K,
            _MAX_PREINVOCATION_CHUNK_CHARS,
            _MIN_PREINVOCATION_LOG_BF,
        )
    if inv_num > 0 and tail_entries:
        pivot_query = extract_midturn_pivot_query(
            tail_entries,
            last_user_input=user_query,
            opened_paths=opened_paths,
            max_chars=_MAX_MIDTURN_QUERY_CHARS,
        )
        p_hash = _hash_query(pivot_query)
        if pivot_query and (not conv_id or p_hash not in seen_q_hashes):
            return (
                pivot_query,
                p_hash,
                _MIDTURN_TOP_K,
                _MAX_MIDTURN_CHUNK_CHARS,
                _MIN_MIDTURN_LOG_BF,
            )
    return None


def _persist_hook_state(
    conv_id: str,
    db_conn: sqlite3.Connection | None,
    chunk_ids: list[int],
    spans: list[tuple[str, int, int]],
    active_hash: str,
    response_hashes: Sequence[str] = (),
) -> sqlite3.Connection | None:
    if not conv_id or (not chunk_ids and not spans and not active_hash and not response_hashes):
        return db_conn
    target_conn = db_conn if db_conn is not None else _open_hook_db(create=True)
    if target_conn is not None:
        _record_seen_chunks(
            conv_id,
            chunk_ids,
            spans=spans,
            query_hashes=[active_hash] if active_hash else (),
            response_hashes=response_hashes,
            conn=target_conn,
        )
    return target_conn


def _evaluate_and_inject_mode(
    *,
    conv_id: str,
    db_conn: sqlite3.Connection | None,
    seen: set[int],
    seen_spans: set[tuple[str, int, int]],
    seen_responses: set[str] | None = None,
    opened_paths: set[str],
    mode_spec: tuple[str, str, int, int, float],
    default_mcp_config_path: Path | None,
    config_path: Path | None,
) -> tuple[dict[str, Any], sqlite3.Connection | None]:
    active_query, active_hash, top_k, max_chars, min_log_bf = mode_spec
    fetched, evaluated = _fetch_recall_structured_content(
        active_query,
        top_k=top_k,
        max_chars=max_chars,
        min_log_bf=min_log_bf,
        default_mcp_config_path=default_mcp_config_path,
        config_path=config_path,
    )
    if not evaluated:
        return {}, db_conn
    if fetched is None:
        return {}, _persist_hook_state(conv_id, db_conn, [], [], active_hash)
    sc, raw_results = fetched
    opened_cids = _opened_result_chunk_ids(raw_results, opened_paths)
    fresh = _filter_fresh_results(
        raw_results,
        seen,
        seen_spans=seen_spans,
        seen_responses=seen_responses,
        opened_paths=opened_paths,
        query=active_query,
    )
    if not fresh:
        return {}, _persist_hook_state(conv_id, db_conn, [], [], active_hash)
    msg, injected_ids, injected_spans, injected_response_hashes = _format_pre_invocation_payload(
        fresh,
        structured_content=sc,
        seen_ids=seen,
        opened_cids=opened_cids,
        opened_paths=opened_paths,
    )
    next_conn = _persist_hook_state(
        conv_id, db_conn, injected_ids, injected_spans, active_hash, injected_response_hashes
    )
    return {"injectSteps": [{"systemMessage": {"systemMessage": msg}}]}, next_conn


def _read_transcript_context(payload: dict[str, Any]) -> tuple[list[dict[str, Any]], set[str]]:
    raw_transcript = _pick_str(payload, "transcriptPath", "transcript_path")
    if not raw_transcript:
        return [], set()
    tail_entries = read_recent_transcript_entries(Path(raw_transcript), max_bytes=_PREINVOCATION_TRANSCRIPT_BYTES)
    if not tail_entries:
        return [], set()
    return tail_entries, extract_read_rel_paths(tail_entries, workspace_roots=_workspace_roots_from_payload(payload))


def _load_hook_state(
    conv_id: str,
    db_conn: sqlite3.Connection | None,
) -> tuple[set[int], set[tuple[str, int, int]], set[str], set[str]]:
    if db_conn is None:
        return set(), set(), set(), set()
    return (
        _seen_chunk_ids(conv_id, conn=db_conn),
        _seen_spans(conv_id, conn=db_conn),
        _seen_queries(conv_id, conn=db_conn),
        _seen_responses(conv_id, conn=db_conn),
    )


def _handle_pre_invocation(
    payload: dict[str, Any],
    *,
    default_mcp_config_path: Path | None = None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    inv_num = _extract_invocation_num(payload)
    if inv_num is None:
        return {}
    user_query = _extract_invocation_query(payload)
    conv_id = _pick_str(payload, "conversationId", "conversation_id", "session_id")
    tail_entries, opened_paths = _read_transcript_context(payload)
    db_conn = _open_hook_db(create=False) if conv_id else None
    try:
        seen, seen_spans, seen_q_hashes, seen_r_hashes = _load_hook_state(conv_id, db_conn)
        mode_spec = _select_pre_invocation_mode(
            conv_id=conv_id,
            inv_num=inv_num,
            user_query=user_query,
            q_hash=_hash_query(user_query),
            seen_q_hashes=seen_q_hashes,
            tail_entries=tail_entries,
            opened_paths=opened_paths,
        )
        if mode_spec is None:
            return {}
        result, db_conn = _evaluate_and_inject_mode(
            conv_id=conv_id,
            db_conn=db_conn,
            seen=seen,
            seen_spans=seen_spans,
            seen_responses=seen_r_hashes,
            opened_paths=opened_paths,
            mode_spec=mode_spec,
            default_mcp_config_path=default_mcp_config_path,
            config_path=config_path,
        )
        return result
    finally:
        if db_conn is not None:
            with contextlib.suppress(sqlite3.Error):
                db_conn.close()


def _safe_session_slug(conversation_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "-", conversation_id.strip()).strip("-")
    return (cleaned or "session")[:64]


def _extract_entry_text(raw_content: Any) -> str:
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts = [
            str(item.get("text") or "")
            for item in raw_content
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str)
        ]
        return "\n".join(p for p in parts if p.strip())
    return ""


def _clean_user_request(raw: str) -> str:
    text = raw
    if (match := _USER_REQUEST_TAG_RE.search(text)) is not None:
        text = match.group(1)
    text = _META_WRAPPER_TAG_RE.sub(" ", text).replace("@[Quote]", " ")
    normalized = " ".join(_redact_text(text).split())
    if len(normalized) > _MAX_SESSION_REQUEST_CHARS:
        return normalized[: _MAX_SESSION_REQUEST_CHARS - 3].rstrip() + "..."
    return normalized


def _clean_assistant_outcome(raw: str) -> str:
    redacted = _redact_text(raw).replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in redacted.splitlines()]
    cleaned = _MULTI_NL_RE.sub("\n\n", "\n".join(lines)).strip()
    if len(" ".join(cleaned.split())) < _MIN_SESSION_OUTCOME_CHARS:
        return ""
    if len(cleaned) > _MAX_SESSION_OUTCOME_CHARS:
        return cleaned[: _MAX_SESSION_OUTCOME_CHARS - 3].rstrip() + "..."
    return cleaned


def _extract_completed_turn(transcript_path: Path | None, payload: dict[str, Any]) -> tuple[str, str] | None:
    pending_user = ""
    last_pair: tuple[str, str] | None = None
    for entry in read_recent_transcript_entries(transcript_path, max_bytes=_STOP_TRANSCRIPT_BYTES):
        etype = entry.get("type")
        erole = entry.get("role")
        if (etype == "USER_INPUT" or erole == "user") and (txt := _extract_entry_text(entry.get("content")).strip()):
            pending_user = txt
        elif (etype == "PLANNER_RESPONSE" or erole == "assistant") and (
            txt := _extract_entry_text(entry.get("content")).strip()
        ):
            last_pair = (pending_user, txt)

    if last_pair is not None:
        raw_req, raw_out = last_pair
        if not raw_req:
            raw_req = _pick_raw_str(payload, "lastUserInput", "prompt")
    else:
        raw_out = _pick_raw_str(payload, "lastAssistantMessage", "assistantResponse", "last_assistant_message")
        raw_req = _pick_raw_str(payload, "lastUserInput", "prompt")

    outcome_text = _clean_assistant_outcome(raw_out)
    if not outcome_text:
        return None
    request_text = _clean_user_request(raw_req)
    if not request_text:
        return None
    return request_text, outcome_text


def _write_stop_session_note(
    *,
    raw_conv_id: str,
    request_text: str,
    outcome_text: str,
    default_mcp_config_path: Path | None,
    config_path: Path | None,
) -> None:
    stop_hash = _hash_normalized_text(f"{request_text}\n{outcome_text}")
    can_dedup = bool(raw_conv_id and stop_hash)
    db_conn = _open_hook_db(create=False) if can_dedup else None
    try:
        if can_dedup and db_conn is not None and stop_hash in _seen_responses(raw_conv_id, conn=db_conn):
            return
        conv_id = raw_conv_id or "session"
        slug = _safe_session_slug(conv_id)
        topic = request_text[:60].rstrip()
        title = f"Session: {topic}"
        body = f"## Request\n\n{request_text}\n\n## Outcome\n\n{outcome_text}"
        digest = hashlib.sha256(f"{request_text}\n{outcome_text}".encode()).hexdigest()[:8]
        res = _invoke_mcp(
            "tools/call",
            {
                "name": "write",
                "arguments": {
                    "slug": f"sessions/{slug[:48]}-{digest}",
                    "title": title,
                    "body": body,
                    "target": "raw",
                    "kind": "session",
                    "wait_for_sync": False,
                },
            },
            default_mcp_config_path=default_mcp_config_path,
            config_path=config_path,
            timeout=5.0,
        )
        if can_dedup and res is not None and not res.get("isError"):
            db_conn = _persist_hook_state(raw_conv_id, db_conn, [], [], "", response_hashes=[stop_hash])
    finally:
        if db_conn is not None:
            with contextlib.suppress(sqlite3.Error):
                db_conn.close()


def _handle_stop(
    payload: dict[str, Any],
    *,
    default_mcp_config_path: Path | None = None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    if bool(payload.get("continuationActive") or payload.get("continuation_active")):
        return {"decision": "allow"}
    reason = _pick_str(payload, "terminationReason", "termination_reason")
    if reason and reason != "NO_TOOL_CALL":
        return {"decision": "allow"}
    if bool(
        payload.get("parentConversationId")
        or payload.get("parent_conversation_id")
        or payload.get("isSubagent")
        or payload.get("is_subagent")
    ):
        return {"decision": "allow"}

    raw_transcript = _pick_str(payload, "transcriptPath", "transcript_path")
    transcript_path = Path(raw_transcript) if raw_transcript else None
    has_transcript = transcript_path is not None and transcript_path.is_file()
    turn = _extract_completed_turn(transcript_path if has_transcript else None, payload)
    if turn is None:
        return {"decision": "allow"}
    request_text, outcome_text = turn
    raw_conv_id = _pick_str(payload, "conversationId", "conversation_id", "session_id")
    _write_stop_session_note(
        raw_conv_id=raw_conv_id,
        request_text=request_text,
        outcome_text=outcome_text,
        default_mcp_config_path=default_mcp_config_path,
        config_path=config_path,
    )
    return {"decision": "allow"}


def handle_hook_event(
    payload: dict[str, Any],
    *,
    default_mcp_config_path: Path | None = _DEFAULT_MCP_CONFIG_PATH,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Dispatch one hook event payload to its SessionStart, PreInvocation, or Stop handler."""
    raw_event = payload.get("hookEventName") or payload.get("hook_event_name")
    event = raw_event.strip() if isinstance(raw_event, str) else ""
    if event in _SESSION_START_EVENTS:
        return _handle_session_start(default_mcp_config_path=default_mcp_config_path, config_path=config_path)
    if event in _PRE_INVOCATION_EVENTS:
        return _handle_pre_invocation(payload, default_mcp_config_path=default_mcp_config_path, config_path=config_path)
    if event in _STOP_EVENTS:
        return _handle_stop(payload, default_mcp_config_path=default_mcp_config_path, config_path=config_path)
    return {}


def _resolve_cli_config_path(argv: Sequence[str] | None, config_path: Path | None) -> Path | None:
    if config_path is not None or argv is None:
        return config_path
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--config", default=None)
    parsed, _ = parser.parse_known_args(list(argv))
    return Path(parsed.config) if parsed.config else None


def main(
    default_mcp_config_path: Path | None = _DEFAULT_MCP_CONFIG_PATH,
    *,
    config_path: Path | None = None,
    argv: Sequence[str] | None = None,
) -> int:
    """Read camelCase or snake_case JSON hook payload from stdin and write fail-open JSON response to stdout."""
    resolved_config = _resolve_cli_config_path(argv, config_path)
    event_name: str | None = None
    try:
        raw = (
            sys.stdin.buffer.read().decode("utf-8", errors="replace").strip()
            if hasattr(sys.stdin, "buffer")
            else sys.stdin.read().strip()
        )
        payload = json.loads(raw) if raw else {}
        if isinstance(payload, dict):
            raw_event = payload.get("hookEventName") or payload.get("hook_event_name")
            if isinstance(raw_event, str):
                event_name = str(raw_event).strip()
            result = handle_hook_event(
                payload, default_mcp_config_path=default_mcp_config_path, config_path=resolved_config
            )
        else:
            result = {}
    except _FAIL_OPEN_ERRORS:
        result = {"decision": "allow"} if event_name in _FAIL_ALLOW_EVENTS else {}
    with contextlib.suppress(OSError, ValueError):
        sys.stdout.write(json.dumps(result) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(argv=sys.argv[1:]))
