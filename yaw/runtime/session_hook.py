"""Container-safe SessionStart/PreInvocation/Stop hook talking strictly over Streamable HTTP MCP."""

from __future__ import annotations

import contextlib
import http.client
import json
import math
import os
import re
import sqlite3
import sys
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from yaw.runtime.hook_mcp import (
    mcp_call,
    parse_jsonrpc_body,
    redact_text,
    resolve_auth_token,
    resolve_mcp_url,
)

_MAX_GOAL_CHARS = 500
_MAX_QUERY_CHARS = 500
_MAX_PREINVOCATION_CHARS = 2400
_SATURATED_ALPHA_REM_SQ_MAX = 0.15
_SATURATED_LEX_COV_FRAC_MIN = 0.85
_TRANSCRIPT_TAIL_BYTES = 65536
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


def _is_positive_finite(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and float(val) > 0.0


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


def _record_seen_chunks(
    conv_id: str,
    chunk_ids: list[int],
    *,
    conn: sqlite3.Connection | None = None,
) -> None:
    if not conv_id or not chunk_ids:
        return
    owns_conn = conn is None
    active_conn = _open_hook_db(create=True) if conn is None else conn
    if active_conn is None:
        return
    now = time.time()
    try:
        active_conn.execute("PRAGMA journal_mode=WAL;")
        with active_conn:
            active_conn.execute(
                "CREATE TABLE IF NOT EXISTS seen_injections("
                "conv_id TEXT NOT NULL, chunk_id INTEGER NOT NULL, seen_at REAL NOT NULL, "
                "PRIMARY KEY (conv_id, chunk_id))"
            )
            active_conn.execute("DELETE FROM seen_injections WHERE seen_at < ?", (now - _RETENTION_SECONDS,))
            active_conn.executemany(
                "INSERT OR REPLACE INTO seen_injections(conv_id, chunk_id, seen_at) VALUES (?, ?, ?)",
                [(conv_id, cid, now) for cid in chunk_ids],
            )
    except sqlite3.Error:
        return
    finally:
        if owns_conn:
            with contextlib.suppress(sqlite3.Error):
                active_conn.close()


def _format_tool_call_intent(call: Any) -> str:
    if not isinstance(call, dict):
        return ""
    fn = call.get("function")
    src = fn if isinstance(fn, dict) else call
    name = str(src.get("name") or call.get("name") or "").strip()
    args = src.get("arguments") or call.get("input") or call.get("args") or ""
    if isinstance(args, dict):
        args_text = " ".join(str(v) for v in args.values() if isinstance(v, (str, int, float)))
    else:
        args_text = str(args) if isinstance(args, str) else ""
    return f"{name} {args_text}".strip()


def _extract_block_intent(block: Any) -> str:
    if isinstance(block, str):
        return str(block).strip()
    if not isinstance(block, dict):
        return ""
    for key in ("thinking", "reasoning", "thought", "text"):
        val = block.get(key)
        if isinstance(val, str) and val.strip():
            return str(val).strip()
    if block.get("type") in {"tool_use", "tool_call"}:
        return _format_tool_call_intent(block)
    return ""


def _extract_entry_intent(entry: dict[str, Any]) -> str:
    if isinstance(nested := entry.get("message"), dict) and (inner := _extract_entry_intent(nested)):
        return inner
    parts: list[str] = []
    for key in ("thinking", "reasoning", "thought"):
        val = entry.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
    for tc_key in ("tool_calls", "toolCalls"):
        tcs = entry.get(tc_key)
        if isinstance(tcs, list):
            parts.extend(s for tc in tcs if (s := _format_tool_call_intent(tc)))
    role = entry.get("role")
    entry_type = entry.get("type")
    if role == "assistant" or entry_type in {"assistant", "thinking", "reasoning", "tool_call"}:
        content = entry.get("content")
        if isinstance(content, str) and content.strip():
            parts.append(content.strip())
        elif isinstance(content, list):
            parts.extend(s for b in content if (s := _extract_block_intent(b)))
        elif isinstance(text := entry.get("text"), str) and text.strip():
            parts.append(text.strip())
    return " ".join(parts).strip()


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
    if raw_inv is not None and (isinstance(raw_inv, bool) or not isinstance(raw_inv, int) or raw_inv < 0):
        return ""
    inv_num = 0 if raw_inv is None else raw_inv
    fallback = _pick_raw_str(payload, "lastUserInput", "prompt")
    raw_query = fallback
    if inv_num > 0:
        raw_transcript = _pick_str(payload, "transcriptPath", "transcript_path")
        t_path = Path(raw_transcript) if raw_transcript else None
        latest_intent = ""
        for entry in _iter_tail_jsonl_entries(t_path):
            if snippet := _extract_entry_intent(entry):
                latest_intent = snippet
        if len(latest_intent.strip()) >= 8:
            raw_query = latest_intent
    clean_query = " ".join(_redact_text(raw_query).split())
    return clean_query[:_MAX_QUERY_CHARS] if len(clean_query) >= 8 else ""


def _filter_fresh_results(raw_results: list[Any], seen: set[int]) -> list[dict[str, Any]]:
    fresh: list[dict[str, Any]] = []
    for item in raw_results:
        if not isinstance(item, dict) or item.get("stale") or not str(item.get("text") or "").strip():
            continue
        raw_cid = item.get("chunk_id")
        cid = int(raw_cid) if isinstance(raw_cid, int) and not isinstance(raw_cid, bool) else 0
        if cid > 0 and cid in seen:
            continue
        fresh.append(item)
    return fresh


def _finite_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return None


def _format_pursuit_saturation_line(structured_content: Mapping[str, Any] | None) -> str | None:
    if structured_content is None:
        return None
    alpha_rem_sq = _finite_float(structured_content.get("alpha_rem_sq"))
    lex_cov_frac = _finite_float(structured_content.get("lex_cov_frac"))
    if alpha_rem_sq is None and lex_cov_frac is None:
        return None
    parts: list[str] = []
    if alpha_rem_sq is not None:
        parts.append(f"alpha_rem_sq={alpha_rem_sq:.3f}")
    if lex_cov_frac is not None:
        parts.append(f"lex_cov_frac={lex_cov_frac:.3f}")
    alpha_sat = alpha_rem_sq is not None and alpha_rem_sq <= _SATURATED_ALPHA_REM_SQ_MAX
    lex_sat = lex_cov_frac is None or lex_cov_frac >= _SATURATED_LEX_COV_FRAC_MIN
    status = (
        "saturated - sufficient evidence retrieved; avoid redundant recall/expand calls"
        if alpha_sat and lex_sat
        else "unsaturated - residual energy or lexical anchors remain open"
    )
    return f"Pursuit telemetry: {', '.join(parts)} ({status})."


def _format_pre_invocation_message(
    fresh: list[dict[str, Any]], *, structured_content: Mapping[str, Any] | None = None
) -> tuple[str, list[int]]:
    blocks = ["YAW relevant corpus context (verify disk paths/lines before citing):"]
    if (sat_line := _format_pursuit_saturation_line(structured_content)) is not None:
        blocks.append(sat_line)
    injected_ids: list[int] = []
    for item in fresh:
        raw_src = item.get("source")
        src: dict[str, Any] = raw_src if isinstance(raw_src, dict) else {}
        rel = str(src.get("rel_posix_path") or "")
        sl = int(src.get("start_line") or 0)
        el = int(src.get("end_line") or 0)
        cid = int(item.get("chunk_id") or 0)
        if cid > 0:
            injected_ids.append(cid)
        score = float(item.get("score") or 0.0)
        body = _redact_text(str(item.get("text") or "").strip())
        blocks.append(f"[chunk_id={cid}] ({rel}:{sl}-{el}) score={score:.3f}:\n{body}")
    msg = _redact_text("\n\n".join(blocks))
    if len(msg) > _MAX_PREINVOCATION_CHARS:
        msg = msg[: _MAX_PREINVOCATION_CHARS - 3].rstrip() + "..."
    return msg, injected_ids


def _handle_pre_invocation(
    payload: dict[str, Any],
    *,
    default_mcp_config_path: Path | None = None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    query = _extract_invocation_query(payload)
    if not query:
        return {}
    res = _invoke_mcp(
        "tools/call",
        {"name": "recall", "arguments": {"query": query, "top_k": 2, "fast": True}},
        default_mcp_config_path=default_mcp_config_path,
        config_path=config_path,
        timeout=2.0,
    )
    if res is None or res.get("isError"):
        return {}
    sc = res.get("structuredContent")
    if not isinstance(sc, dict):
        return {}
    raw_results = sc.get("results")
    if not isinstance(raw_results, list):
        return {}
    conv_id = _pick_str(payload, "conversationId", "conversation_id", "session_id")
    db_conn = _open_hook_db(create=False) if conv_id else None
    try:
        seen = _seen_chunk_ids(conv_id, conn=db_conn) if db_conn is not None else set()
        fresh = _filter_fresh_results(raw_results, seen)
        if not fresh:
            return {}
        if not (_is_positive_finite(sc.get("log_bf")) or _is_positive_finite(fresh[0].get("score"))):
            return {}
        msg, injected_ids = _format_pre_invocation_message(fresh, structured_content=sc)
        if injected_ids and conv_id:
            if db_conn is None:
                db_conn = _open_hook_db(create=True)
            if db_conn is not None:
                _record_seen_chunks(conv_id, injected_ids, conn=db_conn)
        return {"injectSteps": [{"systemMessage": {"systemMessage": msg}}]}
    finally:
        if db_conn is not None:
            with contextlib.suppress(sqlite3.Error):
                db_conn.close()


def _safe_session_slug(conversation_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "-", conversation_id.strip()).strip("-")
    return (cleaned or "session")[:64]


def _extract_goal_summary(transcript_path: Path | None, fallback_input: str) -> str:
    last_user_text = ""
    for entry in _iter_tail_jsonl_entries(transcript_path):
        if entry.get("role") == "user":
            content = entry.get("content")
            if isinstance(content, str) and content.strip():
                last_user_text = content.strip()
    chosen = last_user_text or fallback_input.strip() or "Completed workspace session."
    normalized = " ".join(_redact_text(chosen).split())
    if len(normalized) > _MAX_GOAL_CHARS:
        return normalized[: _MAX_GOAL_CHARS - 3].rstrip() + "..."
    return normalized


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

    raw_transcript = _pick_str(payload, "transcriptPath", "transcript_path")
    transcript_path = Path(raw_transcript) if raw_transcript else None
    has_transcript = transcript_path is not None and transcript_path.is_file()
    fallback_input = _pick_raw_str(payload, "lastUserInput", "prompt")
    if not has_transcript and not fallback_input.strip():
        return {"decision": "allow"}

    conv_id = _pick_str(payload, "conversationId", "conversation_id", "session_id") or "session"
    short_id = conv_id[:12] if conv_id else "unknown"
    slug = _safe_session_slug(conv_id)
    summary = _extract_goal_summary(transcript_path if has_transcript else None, fallback_input)
    safe_reason = _redact_text(reason or "NO_TOOL_CALL")
    body = f"- **Termination:** `{safe_reason}`\n- **Summary:** {summary}"
    _invoke_mcp(
        "tools/call",
        {
            "name": "write",
            "arguments": {
                "slug": f"sessions/{slug}",
                "title": f"Session Note: {short_id}",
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
        raw = sys.stdin.read().strip()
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
