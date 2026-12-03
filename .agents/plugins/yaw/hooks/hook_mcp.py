"""Stdlib-only Streamable HTTP MCP JSON-RPC client and TOML/Host header helpers for hooks."""

from __future__ import annotations

import contextlib
import http.client
import ipaddress
import json
import os
import re
import tomllib
import urllib.parse
from pathlib import Path
from typing import Any

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 13306
MCP_PROTOCOL_VERSION = "2025-03-26"

_SECRET_ASSIGN_RE = re.compile(
    r"(?i)([\"']?(?:\b|_)(?:api[_-]?key|auth[_-]?token|bearer|token|secret|password)\b[\"']?\s*[:=]\s*|Bearer\s+)"
    r"(?:\"[^\"\n]*\"|'[^'\n]*'|[^\s\"',;{}\[\]]+)"
)
_BEARER_KEY_RE = re.compile(r"\b(sk-[A-Za-z0-9._-]{8,}|gh[pousr]_[A-Za-z0-9_]{8,})\b")


def redact_text(text: str) -> str:
    """Redact common API keys, bearer tokens, and secret assignments from hook strings."""
    masked = _SECRET_ASSIGN_RE.sub(r"\1[REDACTED]", text)
    return _BEARER_KEY_RE.sub("[REDACTED]", masked)


def read_runtime_toml(config_path: Path | None) -> dict[str, Any]:
    """Read the `[runtime]` table from `config_path` (or `./yaw.toml`), failing open to `{}`."""
    target = config_path if config_path is not None else (Path.cwd() / "yaw.toml")
    if not target.is_file():
        return {}
    with contextlib.suppress(OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        data = tomllib.loads(target.read_text(encoding="utf-8"))
        rt_sec = data.get("runtime")
        return rt_sec if isinstance(rt_sec, dict) else {}
    return {}


def normalize_http_path(raw_path: str) -> str:
    """Normalize an HTTP endpoint path to start with `/` (defaulting to `/mcp`)."""
    cleaned = raw_path.strip()
    if not cleaned:
        return "/mcp"
    return cleaned if cleaned.startswith("/") else f"/{cleaned}"


def normalize_connect_host(raw_host: str) -> str:
    """Map wildcard bind addresses (`0.0.0.0`, `::`) to loopback connect targets."""
    cleaned = raw_host.strip().strip("[]")
    if cleaned == "0.0.0.0":
        return "127.0.0.1"
    if cleaned in ("::", "::0"):
        return "::1"
    return cleaned or DEFAULT_HOST


def is_loopback_or_wildcard(raw_host: str) -> bool:
    """Return True when `raw_host` is a loopback or unspecified bind address."""
    cleaned = raw_host.strip().strip("[]")
    if cleaned.lower() in ("127.0.0.1", "localhost", "::1", "0.0.0.0", "::"):
        return True
    try:
        addr = ipaddress.ip_address(cleaned)
        return addr.is_loopback or addr.is_unspecified
    except ValueError:
        return False


def format_host_header(host: str, port: int) -> str:
    """Format a Host header preserving explicit ports and bracketing bare IPv6 literals."""
    if host.startswith("["):
        if "]:" in host:
            return host
        return f"{host}:{port}" if host.endswith("]") else host
    if ":" in host:
        return host if host.count(":") == 1 else f"[{host}]:{port}"
    return f"{host}:{port}"


def resolve_auth_token(config_path: Path | None = None) -> str:
    """Resolve optional Bearer auth token from `YAW_AUTH_TOKEN` or `[runtime].auth_token`."""
    if env_tok := os.environ.get("YAW_AUTH_TOKEN", "").strip():
        return env_tok
    raw_tok = read_runtime_toml(config_path).get("auth_token")
    return str(raw_tok).strip() if isinstance(raw_tok, str) else ""


def _resolve_allowed_hosts(config_path: Path | None = None) -> list[str]:
    if raw_env := os.environ.get("YAW_ALLOWED_HOSTS", "").strip():
        if raw_env.startswith("["):
            with contextlib.suppress(json.JSONDecodeError):
                parsed = json.loads(raw_env)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if isinstance(x, str) and x.strip()]
        return [part.strip() for part in raw_env.split(",") if part.strip()]
    raw_cfg = read_runtime_toml(config_path).get("allowed_hosts")
    if isinstance(raw_cfg, list):
        return [str(x).strip() for x in raw_cfg if isinstance(x, str) and x.strip()]
    return []


def resolve_host_header(mcp_url: str, config_path: Path | None = None) -> str | None:
    """Return `allowed_hosts[0]` Host header override when targeting a non-loopback non-wildcard host."""
    parsed = urllib.parse.urlsplit(mcp_url)
    hostname = parsed.hostname or ""
    if not hostname or is_loopback_or_wildcard(hostname):
        return None
    allowed = _resolve_allowed_hosts(config_path)
    if not allowed:
        return None
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return format_host_header(allowed[0], port)


def has_runtime_endpoint_config(rt_cfg: dict[str, Any]) -> bool:
    """Return True when `[runtime]` sets any HTTP endpoint field."""
    for key in ("http_host", "http_path"):
        val = rt_cfg.get(key)
        if isinstance(val, str) and val.strip():
            return True
    port = rt_cfg.get("http_port")
    return isinstance(port, int) and not isinstance(port, bool)


def _read_mcp_config_url(mcp_config_path: Path | None) -> str | None:
    if mcp_config_path is None:
        return None
    with contextlib.suppress(OSError, UnicodeDecodeError, json.JSONDecodeError):
        cfg = json.loads(mcp_config_path.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict):
            return None
        servers = cfg.get("mcpServers")
        yaw_entry = servers.get("yaw") if isinstance(servers, dict) else None
        raw_url = yaw_entry.get("url") if isinstance(yaw_entry, dict) else None
        if isinstance(raw_url, str) and (cleaned_url := str(raw_url).strip()):
            return cleaned_url
    return None


def _resolve_endpoint_str(env_key: str, cfg_val: object, default: str) -> str:
    if env_val := os.environ.get(env_key, "").strip():
        return env_val
    return cfg_val.strip() if isinstance(cfg_val, str) and cfg_val.strip() else default


def _resolve_endpoint_port(cfg_port: object) -> int:
    default_port = cfg_port if isinstance(cfg_port, int) and not isinstance(cfg_port, bool) else DEFAULT_PORT
    raw_port = os.environ.get("YAW_HTTP_PORT", "").strip()
    if not raw_port:
        return default_port
    try:
        return int(raw_port)
    except ValueError:
        return default_port


def resolve_mcp_url(mcp_config_path: Path | None = None, *, config_path: Path | None = None) -> str:
    """Resolve the daemon Streamable HTTP MCP URL from env, `yaw.toml`, or `mcp_config.json`."""
    if env_url := os.environ.get("YAW_MCP_URL", "").strip():
        return env_url
    rt_cfg = read_runtime_toml(config_path)
    has_env_endpoint = any(os.environ.get(k, "").strip() for k in ("YAW_HTTP_HOST", "YAW_HTTP_PORT", "YAW_HTTP_PATH"))
    if (
        config_path is None
        and not has_env_endpoint
        and not has_runtime_endpoint_config(rt_cfg)
        and (file_url := _read_mcp_config_url(mcp_config_path)) is not None
    ):
        return file_url
    host = _resolve_endpoint_str("YAW_HTTP_HOST", rt_cfg.get("http_host"), DEFAULT_HOST)
    port = _resolve_endpoint_port(rt_cfg.get("http_port"))
    raw_path = _resolve_endpoint_str("YAW_HTTP_PATH", rt_cfg.get("http_path"), "/mcp")
    clean_host = normalize_connect_host(host)
    http_path = normalize_http_path(raw_path)
    netloc = f"[{clean_host}]:{port}" if ":" in clean_host else f"{clean_host}:{port}"
    return f"http://{netloc}{http_path}"


def parse_jsonrpc_body(raw: bytes, content_type: str, expected_id: int) -> dict[str, Any] | None:
    """Parse an `application/json` or `text/event-stream` JSON-RPC response body."""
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


def _open_mcp_connection(mcp_url: str, *, timeout: float) -> tuple[http.client.HTTPConnection, str] | None:
    parsed = urllib.parse.urlsplit(mcp_url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname is None or not parsed.hostname:
        return None
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn: http.client.HTTPConnection = (
        http.client.HTTPSConnection(parsed.hostname, port, timeout=timeout)
        if parsed.scheme == "https"
        else http.client.HTTPConnection(parsed.hostname, port, timeout=timeout)
    )
    target = parsed.path or "/"
    if parsed.query:
        target = f"{target}?{parsed.query}"
    return conn, target


def _mcp_post(
    conn: http.client.HTTPConnection,
    target: str,
    payload: dict[str, Any],
    *,
    session_id: str | None = None,
    auth_token: str = "",
    host_header: str | None = None,
) -> tuple[int, str | None, dict[str, Any] | None]:
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "Connection": "keep-alive",
    }
    if host_header is not None:
        headers["Host"] = host_header
    if session_id is not None and session_id != "":
        headers["Mcp-Session-Id"] = session_id
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
    conn.request("POST", target, body=json.dumps(payload).encode("utf-8"), headers=headers)
    resp = conn.getresponse()
    raw = resp.read()
    sid = resp.getheader("Mcp-Session-Id") or session_id
    ctype = resp.getheader("Content-Type") or ""
    expected_id = payload.get("id")
    msg = parse_jsonrpc_body(raw, ctype, int(expected_id)) if isinstance(expected_id, int) else None
    return int(resp.status), sid, msg


def _mcp_delete_session(
    conn: http.client.HTTPConnection,
    target: str,
    session_id: str,
    *,
    auth_token: str = "",
    host_header: str | None = None,
) -> None:
    headers = {"Mcp-Session-Id": session_id, "Connection": "close"}
    if host_header is not None:
        headers["Host"] = host_header
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
    with contextlib.suppress(OSError, http.client.HTTPException, TimeoutError):
        if conn.sock is not None:
            conn.sock.settimeout(1.0)
        conn.request("DELETE", target, headers=headers)
        conn.getresponse().read()


def mcp_call(
    mcp_url: str,
    method: str,
    params: dict[str, Any],
    *,
    timeout: float = 2.0,
    config_path: Path | None = None,
) -> dict[str, Any] | None:
    """Execute one Streamable HTTP MCP handshake + request, returning `result` or `None`."""
    opened = _open_mcp_connection(mcp_url, timeout=timeout)
    if opened is None:
        return None
    conn, target = opened
    auth_token = resolve_auth_token(config_path)
    host_header = resolve_host_header(mcp_url, config_path)
    session_id: str | None = None
    try:
        init_payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "yaw-hook", "version": "1.0.0"},
            },
        }
        status, session_id, init_msg = _mcp_post(
            conn, target, init_payload, auth_token=auth_token, host_header=host_header
        )
        if status < 200 or status >= 300 or init_msg is None or "error" in init_msg:
            return None
        notif_status, session_id, _ = _mcp_post(
            conn,
            target,
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            session_id=session_id,
            auth_token=auth_token,
            host_header=host_header,
        )
        if notif_status < 200 or notif_status >= 300:
            return None
        call_status, session_id, call_msg = _mcp_post(
            conn,
            target,
            {"jsonrpc": "2.0", "id": 2, "method": method, "params": params},
            session_id=session_id,
            auth_token=auth_token,
            host_header=host_header,
        )
        if call_status < 200 or call_status >= 300 or call_msg is None or "error" in call_msg:
            return None
        result = call_msg.get("result")
        return result if isinstance(result, dict) else None
    except (
        OSError,
        http.client.HTTPException,
        json.JSONDecodeError,
        UnicodeDecodeError,
        ValueError,
        TimeoutError,
    ):
        return None
    finally:
        if session_id is not None and session_id != "":
            _mcp_delete_session(conn, target, session_id, auth_token=auth_token, host_header=host_header)
        with contextlib.suppress(OSError, http.client.HTTPException):
            conn.close()
