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
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

_DEFAULT_HOST = "127.0.0.1"
_DEFAULT_PORT = 13306
_MCP_PROTOCOL_VERSION = "2025-03-26"
_MAX_GOAL_CHARS = 500
_MAX_QUERY_CHARS = 500
_MAX_PREINVOCATION_CHARS = 2400
_SQLITE_BUSY_MS = 500
_RETENTION_SECONDS = 7 * 86400
_FAIL_OPEN_ERRORS = (
    OSError,
    ValueError,
    TypeError,
    LookupError,
    ArithmeticError,
    UnicodeError,
    RuntimeError,
    AttributeError,
    EOFError,
    ImportError,
    sqlite3.Error,
    http.client.HTTPException,
    urllib.error.URLError,
)
_SECRET_ASSIGN_RE = re.compile(
    r"(?i)([\"']?(?:\b|_)(?:api[_-]?key|auth[_-]?token|bearer|token|secret|password)\b[\"']?\s*[:=]\s*|Bearer\s+)"
    r"(?:\"[^\"\n]*\"|'[^'\n]*'|[^\s\"',;{}\[\]]+)"
)
_BEARER_KEY_RE = re.compile(r"\b(sk-[A-Za-z0-9._-]{8,}|gh[pousr]_[A-Za-z0-9_]{8,})\b")


def _redact_text(text: str) -> str:
    masked = _SECRET_ASSIGN_RE.sub(r"\1[REDACTED]", text)
    return _BEARER_KEY_RE.sub("[REDACTED]", masked)


def _resolve_mcp_url(mcp_config_path: Path | None = None) -> str:
    if env_url := os.environ.get("YAW_MCP_URL", "").strip():
        return env_url
    cfg_path = (
        mcp_config_path if mcp_config_path is not None else Path(__file__).resolve().parent.parent / "mcp_config.json"
    )
    with contextlib.suppress(OSError, UnicodeDecodeError, json.JSONDecodeError):
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if isinstance(cfg, dict):
            servers = cfg.get("mcpServers")
            yaw_entry = servers.get("yaw") if isinstance(servers, dict) else None
            raw_url = yaw_entry.get("url") if isinstance(yaw_entry, dict) else None
            if isinstance(raw_url, str) and (cleaned_url := str(raw_url).strip()):
                return cleaned_url
    host = os.environ.get("YAW_HTTP_HOST", _DEFAULT_HOST) or _DEFAULT_HOST
    raw_port = os.environ.get("YAW_HTTP_PORT", str(_DEFAULT_PORT)) or str(_DEFAULT_PORT)
    try:
        port = int(raw_port)
    except ValueError:
        port = _DEFAULT_PORT
    clean_host = host.strip().strip("[]")
    netloc = f"[{clean_host}]:{port}" if ":" in clean_host else f"{clean_host}:{port}"
    return f"http://{netloc}/mcp"


def _parse_jsonrpc_body(raw: bytes, content_type: str, expected_id: int) -> dict[str, Any] | None:
    text = raw.decode("utf-8").strip()
    if not text:
        return None
    if "text/event-stream" not in content_type.lower():
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    matched: dict[str, Any] | None = None
    data_lines: list[str] = []
    for line in [*text.splitlines(), ""]:
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
            continue
        if line.strip() or not data_lines:
            continue
        block = "\n".join(data_lines).strip()
        data_lines.clear()
        if not block or block == "[DONE]":
            continue
        with contextlib.suppress(json.JSONDecodeError):
            msg = json.loads(block)
            if isinstance(msg, dict):
                if msg.get("id") == expected_id:
                    return msg
                matched = msg
    return matched


def _mcp_post(
    mcp_url: str,
    payload: dict[str, Any],
    *,
    session_id: str | None = None,
    timeout: float = 2.0,
) -> tuple[int, str | None, dict[str, Any] | None]:
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    if session_id is not None and session_id != "":
        headers["Mcp-Session-Id"] = session_id
    req = urllib.request.Request(mcp_url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = int(getattr(resp, "status", 0))
        sid = resp.headers.get("Mcp-Session-Id") or session_id
        ctype = str(resp.headers.get("Content-Type") or "")
        raw = resp.read()
    expected_id = payload.get("id")
    msg = _parse_jsonrpc_body(raw, ctype, int(expected_id)) if isinstance(expected_id, int) else None
    return status, sid, msg


def _mcp_delete_session(mcp_url: str, session_id: str, *, timeout: float = 1.0) -> None:
    req = urllib.request.Request(mcp_url, headers={"Mcp-Session-Id": session_id}, method="DELETE")
    with (
        contextlib.suppress(OSError, urllib.error.URLError, http.client.HTTPException, TimeoutError),
        urllib.request.urlopen(req, timeout=timeout),
    ):
        pass


def _mcp_call(
    mcp_url: str,
    method: str,
    params: dict[str, Any],
    *,
    timeout: float = 2.0,
) -> dict[str, Any] | None:
    session_id: str | None = None
    try:
        init_payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": _MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "yaw-hook", "version": "1.0.0"},
            },
        }
        status, session_id, init_msg = _mcp_post(mcp_url, init_payload, timeout=timeout)
        if status < 200 or status >= 300 or init_msg is None or "error" in init_msg:
            return None
        _mcp_post(
            mcp_url,
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            session_id=session_id,
            timeout=timeout,
        )
        call_status, session_id, call_msg = _mcp_post(
            mcp_url,
            {"jsonrpc": "2.0", "id": 2, "method": method, "params": params},
            session_id=session_id,
            timeout=timeout,
        )
        if call_status < 200 or call_status >= 300 or call_msg is None or "error" in call_msg:
            return None
        result = call_msg.get("result")
        return result if isinstance(result, dict) else None
    except (
        OSError,
        urllib.error.URLError,
        http.client.HTTPException,
        json.JSONDecodeError,
        UnicodeDecodeError,
        ValueError,
        TimeoutError,
    ):
        return None
    finally:
        if session_id is not None and session_id != "":
            _mcp_delete_session(mcp_url, session_id)


def _handle_session_start() -> dict[str, Any]:
    res = _mcp_call(_resolve_mcp_url(), "resources/read", {"uri": "yaw://status"}, timeout=2.0)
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


def _open_hook_db() -> sqlite3.Connection | None:
    db_path = _hook_db_path()
    conn: sqlite3.Connection | None = None
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path), timeout=_SQLITE_BUSY_MS / 1000.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(f"PRAGMA busy_timeout={_SQLITE_BUSY_MS};")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS seen_injections("
            "conv_id TEXT NOT NULL, chunk_id INTEGER NOT NULL, seen_at REAL NOT NULL, "
            "PRIMARY KEY (conv_id, chunk_id))"
        )
        conn.execute("DELETE FROM seen_injections WHERE seen_at < ?", (time.time() - _RETENTION_SECONDS,))
        conn.commit()
    except OSError, sqlite3.Error:
        if conn is not None:
            with contextlib.suppress(sqlite3.Error):
                conn.close()
        return None
    return conn


def _seen_chunk_ids(conv_id: str) -> set[int]:
    if not conv_id:
        return set()
    conn = _open_hook_db()
    if conn is None:
        return set()
    try:
        rows = conn.execute("SELECT chunk_id FROM seen_injections WHERE conv_id = ?", (conv_id,)).fetchall()
        return {int(row[0]) for row in rows}
    except sqlite3.Error:
        return set()
    finally:
        with contextlib.suppress(sqlite3.Error):
            conn.close()


def _record_seen_chunks(conv_id: str, chunk_ids: list[int]) -> None:
    if not conv_id or not chunk_ids:
        return
    conn = _open_hook_db()
    if conn is None:
        return
    now = time.time()
    try:
        with conn:
            conn.executemany(
                "INSERT OR REPLACE INTO seen_injections(conv_id, chunk_id, seen_at) VALUES (?, ?, ?)",
                [(conv_id, cid, now) for cid in chunk_ids],
            )
    except sqlite3.Error:
        return
    finally:
        with contextlib.suppress(sqlite3.Error):
            conn.close()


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


def _extract_invocation_query(payload: dict[str, Any]) -> str:
    raw_inv = payload.get("invocationNum", 0)
    if raw_inv is not None and (isinstance(raw_inv, bool) or not isinstance(raw_inv, int) or raw_inv < 0):
        return ""
    inv_num = 0 if raw_inv is None else raw_inv
    fallback = str(payload.get("lastUserInput") or "")
    raw_query = fallback
    if inv_num > 0:
        raw_transcript = payload.get("transcriptPath")
        t_path = Path(raw_transcript) if isinstance(raw_transcript, str) and raw_transcript.strip() else None
        latest_intent = ""
        if t_path is not None and t_path.is_file():
            with contextlib.suppress(OSError), t_path.open("r", encoding="utf-8", errors="replace") as fh:
                for raw_line in fh:
                    line = raw_line.strip()
                    if not line:
                        continue
                    with contextlib.suppress(json.JSONDecodeError):
                        entry = json.loads(line)
                        if isinstance(entry, dict) and (snippet := _extract_entry_intent(entry)):
                            latest_intent = snippet
        if len(latest_intent.strip()) >= 8:
            raw_query = latest_intent
    clean_query = " ".join(_redact_text(raw_query).split())
    return clean_query[:_MAX_QUERY_CHARS] if len(clean_query) >= 8 else ""


def _handle_pre_invocation(payload: dict[str, Any]) -> dict[str, Any]:
    query = _extract_invocation_query(payload)
    if not query:
        return {}
    res = _mcp_call(
        _resolve_mcp_url(),
        "tools/call",
        {"name": "recall", "arguments": {"query": query, "top_k": 2}},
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
    conv_id = str(payload.get("conversationId") or "").strip()
    seen = _seen_chunk_ids(conv_id)
    fresh: list[dict[str, Any]] = []
    for item in raw_results:
        if not isinstance(item, dict) or item.get("stale") or not str(item.get("text") or "").strip():
            continue
        raw_cid = item.get("chunk_id")
        cid = int(raw_cid) if isinstance(raw_cid, int) and not isinstance(raw_cid, bool) else 0
        if cid > 0 and cid in seen:
            continue
        fresh.append(item)
    if not fresh:
        return {}
    if not (_is_positive_finite(sc.get("log_bf")) or _is_positive_finite(fresh[0].get("score"))):
        return {}
    blocks = ["YAW relevant corpus context (verify disk paths/lines before citing):"]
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
    _record_seen_chunks(conv_id, injected_ids)
    return {"injectSteps": [{"systemMessage": {"systemMessage": msg}}]}


def _safe_session_slug(conversation_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "-", conversation_id.strip()).strip("-")
    return (cleaned or "session")[:64]


def _extract_goal_summary(transcript_path: Path | None, fallback_input: str) -> str:
    last_user_text = ""
    if transcript_path is not None:
        with contextlib.suppress(OSError), transcript_path.open("r", encoding="utf-8", errors="replace") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                with contextlib.suppress(json.JSONDecodeError):
                    entry = json.loads(line)
                    if isinstance(entry, dict) and entry.get("role") == "user":
                        content = entry.get("content")
                        if isinstance(content, str) and content.strip():
                            last_user_text = content.strip()
    chosen = last_user_text or fallback_input.strip() or "Completed workspace session."
    normalized = " ".join(_redact_text(chosen).split())
    if len(normalized) > _MAX_GOAL_CHARS:
        return normalized[: _MAX_GOAL_CHARS - 3].rstrip() + "..."
    return normalized


def _handle_stop(payload: dict[str, Any]) -> dict[str, Any]:
    if bool(payload.get("continuationActive")):
        return {"decision": "allow"}
    reason = str(payload.get("terminationReason") or "")
    if reason and reason != "NO_TOOL_CALL":
        return {"decision": "allow"}

    raw_transcript = payload.get("transcriptPath")
    transcript_path = Path(raw_transcript) if isinstance(raw_transcript, str) and raw_transcript.strip() else None
    has_transcript = transcript_path is not None and transcript_path.is_file()
    fallback_input = str(payload.get("lastUserInput") or "")
    if not has_transcript and not fallback_input.strip():
        return {"decision": "allow"}

    conv_id = str(payload.get("conversationId") or "session")
    short_id = conv_id[:12] if conv_id else "unknown"
    slug = _safe_session_slug(conv_id)
    summary = _extract_goal_summary(transcript_path if has_transcript else None, fallback_input)
    safe_reason = _redact_text(reason or "NO_TOOL_CALL")
    body = f"- **Termination:** `{safe_reason}`\n- **Summary:** {summary}"
    _mcp_call(
        _resolve_mcp_url(),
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
        timeout=5.0,
    )
    return {"decision": "allow"}


def handle_hook_event(payload: dict[str, Any]) -> dict[str, Any]:
    """Dispatch one hook event payload to its SessionStart, PreInvocation, or Stop handler."""
    event = payload.get("hookEventName")
    if event == "SessionStart":
        return _handle_session_start()
    if event == "PreInvocation":
        return _handle_pre_invocation(payload)
    if event == "Stop":
        return _handle_stop(payload)
    return {}


def main() -> int:
    """Read camelCase JSON hook payload from stdin and write fail-open JSON response to stdout."""
    event_name: str | None = None
    try:
        raw = sys.stdin.read().strip()
        payload = json.loads(raw) if raw else {}
        if isinstance(payload, dict):
            raw_event = payload.get("hookEventName")
            if isinstance(raw_event, str):
                event_name = raw_event
            result = handle_hook_event(payload)
        else:
            result = {}
    except _FAIL_OPEN_ERRORS:
        result = {"decision": "allow"} if event_name in {"Stop", "PreToolUse"} else {}
    with contextlib.suppress(OSError, ValueError):
        sys.stdout.write(json.dumps(result) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
