"""Container-safe SessionStart/PreInvocation/Stop hook talking strictly over Streamable HTTP MCP."""

from __future__ import annotations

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
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from yaw.runtime.hook_mcp import (
    mcp_call,
    parse_jsonrpc_body,
    redact_text,
    resolve_auth_token,
    resolve_mcp_url,
)

_MAX_QUERY_CHARS = 500
_PREINVOCATION_TOP_K = 4
_MAX_PREINVOCATION_CHARS = 6000
_MAX_PREINVOCATION_CHUNK_CHARS = 1600
_PREINVOCATION_MAX_NEXT = 3
_PREINVOCATION_MAX_LINKS = 8
_MIN_PREINVOCATION_LOG_BF = math.log(2.0)
_SELF_ECHO_PREFIX_CHARS = 80
_TRANSCRIPT_TAIL_BYTES = 262144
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


def _record_seen_chunks(
    conv_id: str,
    chunk_ids: list[int],
    *,
    spans: Sequence[tuple[str, int, int]] = (),
    conn: sqlite3.Connection | None = None,
) -> None:
    if not conv_id or (not chunk_ids and not spans):
        return
    owns_conn = conn is None
    active_conn = _open_hook_db(create=True) if conn is None else conn
    if active_conn is None:
        return
    now = time.time()
    cutoff = now - _RETENTION_SECONDS
    try:
        active_conn.execute("PRAGMA journal_mode=WAL;")
        with active_conn:
            active_conn.execute(
                "CREATE TABLE IF NOT EXISTS seen_injections("
                "conv_id TEXT NOT NULL, chunk_id INTEGER NOT NULL, seen_at REAL NOT NULL, "
                "PRIMARY KEY (conv_id, chunk_id))"
            )
            active_conn.execute(
                "CREATE TABLE IF NOT EXISTS seen_spans("
                "conv_id TEXT NOT NULL, rel_path TEXT NOT NULL, start_line INTEGER NOT NULL, "
                "end_line INTEGER NOT NULL, seen_at REAL NOT NULL, "
                "PRIMARY KEY (conv_id, rel_path, start_line, end_line))"
            )
            active_conn.execute("DELETE FROM seen_injections WHERE seen_at < ?", (cutoff,))
            active_conn.execute("DELETE FROM seen_spans WHERE seen_at < ?", (cutoff,))
            if chunk_ids:
                active_conn.executemany(
                    "INSERT OR REPLACE INTO seen_injections(conv_id, chunk_id, seen_at) VALUES (?, ?, ?)",
                    [(conv_id, cid, now) for cid in chunk_ids],
                )
            if spans:
                active_conn.executemany(
                    "INSERT OR REPLACE INTO seen_spans(conv_id, rel_path, start_line, end_line, seen_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    [(conv_id, rel, sl, el, now) for rel, sl, el in spans],
                )
    except sqlite3.Error:
        return
    finally:
        if owns_conn:
            with contextlib.suppress(sqlite3.Error):
                active_conn.close()


def _iter_tail_jsonl_entries(transcript_path: Path | None) -> list[dict[str, Any]]:
    if transcript_path is None or not transcript_path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    with contextlib.suppress(OSError), transcript_path.open("rb") as fh:
        fh.seek(0, os.SEEK_END)
        size = fh.tell()
        offset = max(0, size - _TRANSCRIPT_TAIL_BYTES)
        fh.seek(offset, os.SEEK_SET)
        raw = fh.read()
        if offset > 0:
            _, sep, raw = raw.partition(b"\n")
            if not sep:
                return []
        for raw_line in raw.decode("utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            with contextlib.suppress(json.JSONDecodeError):
                entry = json.loads(line)
                if isinstance(entry, dict):
                    entries.append(entry)
    return entries


def _extract_invocation_query(payload: dict[str, Any]) -> str:
    raw_inv = payload.get("invocationNum")
    if raw_inv is None:
        raw_inv = payload.get("invocation_num", 0)
    if raw_inv is not None and (isinstance(raw_inv, bool) or not isinstance(raw_inv, int) or raw_inv != 0):
        return ""
    raw_query = _pick_raw_str(payload, "lastUserInput", "prompt").replace("@[Quote]", " ")
    clean_query = " ".join(_redact_text(raw_query).split())
    return clean_query[:_MAX_QUERY_CHARS] if len(clean_query) >= 8 else ""


def _item_span(item: dict[str, Any]) -> tuple[str, int, int] | None:
    raw_src = item.get("source")
    src: dict[str, Any] = raw_src if isinstance(raw_src, dict) else {}
    rel = str(src.get("rel_posix_path") or "")
    sl = int(src.get("start_line") or 0)
    el = int(src.get("end_line") or 0)
    return (rel, sl, el) if (rel and sl > 0 and el >= sl) else None


def _overlaps_seen_span(span: tuple[str, int, int] | None, seen_spans: set[tuple[str, int, int]]) -> bool:
    if span is None or not seen_spans:
        return False
    rel, sl, el = span
    return any(s_rel == rel and s_sl <= el and sl <= s_el for s_rel, s_sl, s_el in seen_spans)


def _is_self_echo_session_note(rel: str, text: str, query_prefix: str) -> bool:
    if not rel.startswith("raw:sessions/") or len(query_prefix) < 8:
        return False
    return query_prefix in " ".join(text.split()).casefold()


def _filter_fresh_results(
    raw_results: list[Any],
    seen: set[int],
    *,
    seen_spans: set[tuple[str, int, int]] | None = None,
    query: str = "",
) -> list[dict[str, Any]]:
    fresh: list[dict[str, Any]] = []
    span_set = seen_spans or set()
    query_prefix = " ".join(query.split()).casefold()[:_SELF_ECHO_PREFIX_CHARS]
    for item in raw_results:
        if not isinstance(item, dict) or item.get("stale") or not (text := str(item.get("text") or "").strip()):
            continue
        raw_cid = item.get("chunk_id")
        cid = int(raw_cid) if isinstance(raw_cid, int) and not isinstance(raw_cid, bool) else 0
        if cid > 0 and cid in seen:
            continue
        span = _item_span(item)
        if _overlaps_seen_span(span, span_set):
            continue
        if span is not None and _is_self_echo_session_note(span[0], text, query_prefix):
            continue
        fresh.append(item)
    return fresh


def _finite_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return None


def _sanitize_hook_label(raw: Any) -> str:
    cleaned = _CONTROL_WS_RE.sub(" ", str(raw or "").replace('"', ""))
    return _redact_text(cleaned.strip()[:64].rstrip())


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


def _format_hook_next_line(raw_next: Any, injected_ids: set[int]) -> str | None:
    if not isinstance(raw_next, Sequence) or isinstance(raw_next, (str, bytes)):
        return None
    parts: list[str] = []
    for item in raw_next:
        if not isinstance(item, Mapping):
            continue
        raw_cid = item.get("chunk_id")
        if not isinstance(raw_cid, int) or isinstance(raw_cid, bool) or raw_cid <= 0 or raw_cid in injected_ids:
            continue
        lbl = _sanitize_hook_label(item.get("label") or "")
        parts.append(f'{raw_cid} "{lbl}"' if lbl and lbl != str(raw_cid) else str(raw_cid))
        if len(parts) >= _PREINVOCATION_MAX_NEXT:
            break
    return f"Related unfetched chunks (use read_chunk/expand_neighbors): {', '.join(parts)}" if parts else None


def _format_single_hook_link(item: Mapping[str, Any]) -> str | None:
    kind = item.get("kind")
    src, dst = item.get("src"), item.get("dst")
    if not (isinstance(src, int) and not isinstance(src, bool) and isinstance(dst, int) and not isinstance(dst, bool)):
        return None
    src_lbl = _sanitize_hook_label(item.get("src_label") or "")
    dst_lbl = _sanitize_hook_label(item.get("dst_label") or "")
    src_part = f'{src} "{src_lbl}"' if src_lbl and src_lbl != str(src) else str(src)
    dst_part = f'{dst} "{dst_lbl}"' if dst_lbl and dst_lbl != str(dst) else str(dst)
    if kind == "cite":
        return f"{src_part} -> {dst_part}"
    if kind == "pmi":
        term = _sanitize_hook_label(item.get("term") or "")
        return f'{src_part} ~pmi("{term}")~ {dst_part}' if term else None
    return None


def _format_hook_links_line(raw_links: Any) -> str | None:
    if not isinstance(raw_links, Sequence) or isinstance(raw_links, (str, bytes)):
        return None
    parts: list[str] = []
    for item in raw_links:
        if not isinstance(item, Mapping):
            continue
        if (part := _format_single_hook_link(item)) is not None:
            parts.append(part)
            if len(parts) >= _PREINVOCATION_MAX_LINKS:
                break
    return f"Graph links (citations & shared rare terms): {', '.join(parts)}" if parts else None


def _format_graph_footer(structured_content: Mapping[str, Any] | None, injected_ids: set[int]) -> str:
    if not isinstance(structured_content, Mapping):
        return ""
    lines: list[str] = []
    if (next_line := _format_hook_next_line(structured_content.get("next"), injected_ids)) is not None:
        lines.append(next_line)
    if (links_line := _format_hook_links_line(structured_content.get("links"))) is not None:
        lines.append(links_line)
    return _redact_text("\n".join(lines)) if lines else ""


def _format_chunk_block(item: dict[str, Any]) -> tuple[str, int, tuple[str, int, int] | None]:
    raw_src = item.get("source")
    src: dict[str, Any] = raw_src if isinstance(raw_src, dict) else {}
    rel = _redact_text(str(src.get("rel_posix_path") or ""))
    sl = int(src.get("start_line") or 0)
    el = int(src.get("end_line") or 0)
    raw_cid = item.get("chunk_id")
    cid = int(raw_cid) if isinstance(raw_cid, int) and not isinstance(raw_cid, bool) else 0
    score = float(item.get("score") or 0.0)
    body = _redact_text(str(item.get("text") or "").strip())
    block = f"[chunk_id={cid}] ({rel}:{sl}-{el}) score={score:.3f}:\n{body}"
    return block, cid, _item_span(item)


def _pack_pre_invocation_chunks(
    msg: str,
    fresh: list[dict[str, Any]],
    max_body_chars: int,
) -> tuple[str, list[int], list[tuple[str, int, int]]]:
    injected_ids: list[int] = []
    injected_spans: list[tuple[str, int, int]] = []
    for idx, item in enumerate(fresh):
        block, cid, span = _format_chunk_block(item)
        candidate = f"{msg}\n\n{block}"
        if idx > 0 and len(candidate) > max_body_chars:
            break
        if idx == 0 and len(candidate) > max_body_chars:
            candidate = candidate[: max_body_chars - 3].rstrip() + "..."
        msg = candidate
        if cid > 0:
            injected_ids.append(cid)
        if span is not None:
            injected_spans.append(span)
    return msg, injected_ids, injected_spans


def _format_pre_invocation_payload(
    fresh: list[dict[str, Any]], *, structured_content: Mapping[str, Any] | None = None
) -> tuple[str, list[int], list[tuple[str, int, int]]]:
    prefix_blocks = ["YAW relevant corpus context (verify disk paths/lines before citing):"]
    if (gaps_line := _format_hook_gaps_line(structured_content)) is not None:
        prefix_blocks.append(gaps_line)
    prefix = _redact_text("\n\n".join(prefix_blocks))
    max_footer = _format_graph_footer(structured_content, set())
    footer_reserve = len(max_footer) + 2 if max_footer else 0
    max_body_chars = max(len(prefix) + 64, _MAX_PREINVOCATION_CHARS - footer_reserve)
    msg, injected_ids, injected_spans = _pack_pre_invocation_chunks(prefix, fresh, max_body_chars)
    if footer := _format_graph_footer(structured_content, set(injected_ids)):
        if len(msg) + 2 + len(footer) <= _MAX_PREINVOCATION_CHARS:
            msg = f"{msg}\n\n{footer}"
        elif (avail := _MAX_PREINVOCATION_CHARS - len(msg) - 2) > 32:
            msg = f"{msg}\n\n{footer[: avail - 3].rstrip()}..."
    return msg, injected_ids, injected_spans


def _fetch_recall_structured_content(
    query: str,
    *,
    default_mcp_config_path: Path | None,
    config_path: Path | None,
) -> tuple[dict[str, Any], list[Any]] | None:
    res = _invoke_mcp(
        "tools/call",
        {
            "name": "recall",
            "arguments": {
                "query": query,
                "top_k": _PREINVOCATION_TOP_K,
                "fast": True,
                "max_chars": _MAX_PREINVOCATION_CHUNK_CHARS,
            },
        },
        default_mcp_config_path=default_mcp_config_path,
        config_path=config_path,
        timeout=5.0,
    )
    if res is None or res.get("isError"):
        return None
    sc = res.get("structuredContent")
    if not isinstance(sc, dict):
        return None
    log_bf = _finite_float(sc.get("log_bf"))
    if log_bf is None or log_bf < _MIN_PREINVOCATION_LOG_BF:
        return None
    raw_results = sc.get("results")
    if not isinstance(raw_results, list):
        return None
    return sc, raw_results


def _handle_pre_invocation(
    payload: dict[str, Any],
    *,
    default_mcp_config_path: Path | None = None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    query = _extract_invocation_query(payload)
    if not query:
        return {}
    fetched = _fetch_recall_structured_content(
        query,
        default_mcp_config_path=default_mcp_config_path,
        config_path=config_path,
    )
    if fetched is None:
        return {}
    sc, raw_results = fetched
    conv_id = _pick_str(payload, "conversationId", "conversation_id", "session_id")
    db_conn = _open_hook_db(create=False) if conv_id else None
    try:
        seen = _seen_chunk_ids(conv_id, conn=db_conn) if db_conn is not None else set()
        seen_spans = _seen_spans(conv_id, conn=db_conn) if db_conn is not None else set()
        fresh = _filter_fresh_results(raw_results, seen, seen_spans=seen_spans, query=query)
        if not fresh:
            return {}
        msg, injected_ids, injected_spans = _format_pre_invocation_payload(fresh, structured_content=sc)
        if (injected_ids or injected_spans) and conv_id:
            if db_conn is None:
                db_conn = _open_hook_db(create=True)
            if db_conn is not None:
                _record_seen_chunks(conv_id, injected_ids, spans=injected_spans, conn=db_conn)
        return {"injectSteps": [{"systemMessage": {"systemMessage": msg}}]}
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
    for entry in _iter_tail_jsonl_entries(transcript_path):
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
    conv_id = _pick_str(payload, "conversationId", "conversation_id", "session_id") or "session"
    slug = _safe_session_slug(conv_id)
    topic = request_text[:60].rstrip()
    title = f"Session: {topic}"
    body = f"## Request\n\n{request_text}\n\n## Outcome\n\n{outcome_text}"
    digest = hashlib.sha256(f"{request_text}\n{outcome_text}".encode()).hexdigest()[:8]
    _invoke_mcp(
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
    return {"decision": "allow"}


def handle_hook_event(
    payload: dict[str, Any],
    *,
    default_mcp_config_path: Path | None = None,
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


def main(default_mcp_config_path: Path | None = None, *, config_path: Path | None = None) -> int:
    """Read camelCase or snake_case JSON hook payload from stdin and write fail-open JSON response to stdout."""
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
                payload, default_mcp_config_path=default_mcp_config_path, config_path=config_path
            )
        else:
            result = {}
    except _FAIL_OPEN_ERRORS:
        result = {"decision": "allow"} if event_name in _FAIL_ALLOW_EVENTS else {}
    with contextlib.suppress(OSError, ValueError):
        sys.stdout.write(json.dumps(result) + "\n")
        sys.stdout.flush()
    return 0


def run_session_hook(default_mcp_config_path: Path | None = None, *, config_path: Path | None = None) -> int:
    """Execute the Streamable HTTP session hook entrypoint for stdin/stdout JSON payloads."""
    return main(default_mcp_config_path=default_mcp_config_path, config_path=config_path)


if __name__ == "__main__":
    raise SystemExit(main())
