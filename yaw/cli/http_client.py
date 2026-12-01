"""Stdlib HTTP client, host-header formatting, and URL probe helpers for YAW CLI."""

from __future__ import annotations

import contextlib
import http.client
import ipaddress
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from yaw.core import YawConfig, YawRuntimeError, strip_host_brackets


def require_non_empty_str(val: str, name: str) -> str:
    """Validate a non-empty stripped string or raise `INVALID_INPUT`."""
    if not isinstance(val, str) or not (clean := val.strip()):
        raise YawRuntimeError("INVALID_INPUT", f"{name} must be a non-empty string.")
    return clean


def is_loopback_or_wildcard(raw_host: str) -> bool:
    """Return True when `raw_host` is loopback or an unspecified bind wildcard."""
    if raw_host.lower() in ("127.0.0.1", "localhost", "::1", "0.0.0.0", "::"):
        return True
    try:
        addr = ipaddress.ip_address(raw_host)
        return addr.is_loopback or addr.is_unspecified
    except ValueError:
        return False


def format_host_header(host: str, port: int) -> str:
    """Format an HTTP Host header value preserving any explicit port."""
    if host.startswith("["):
        if "]:" in host:
            return host
        return f"{host}:{port}" if host.endswith("]") else host
    if ":" in host:
        return host if host.count(":") == 1 else f"[{host}]:{port}"
    return f"{host}:{port}"


def connect_host_and_header(cfg: YawConfig) -> tuple[str, str]:
    """Return `(connect_host, host_header)` for connecting to the YAW daemon."""
    raw_host = strip_host_brackets(cfg.http_host.strip())
    connect_host = "127.0.0.1" if raw_host == "0.0.0.0" else ("::1" if raw_host == "::" else raw_host)
    if not is_loopback_or_wildcard(raw_host) and cfg.allowed_hosts:
        host_hdr = format_host_header(cfg.allowed_hosts[0].strip(), cfg.http_port)
    else:
        host_hdr = format_host_header(connect_host, cfg.http_port)
    return connect_host, host_hdr


def http_json(
    cfg: YawConfig,
    method: str,
    path: str,
    *,
    timeout: float,
    headers: dict[str, str] | None = None,
    body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Perform a synchronous JSON HTTP request against the configured daemon."""
    host, host_hdr = connect_host_and_header(cfg)
    req_headers = {"Host": host_hdr, "Connection": "close", **(headers or {})}
    if (
        path.split("?", 1)[0] == "/status"
        and not any(k.lower() == "authorization" for k in req_headers)
        and (token := (cfg.auth_token.strip() or os.environ.get("YAW_AUTH_TOKEN", "").strip()))
    ):
        req_headers["Authorization"] = f"Bearer {token}"
    raw_body = json.dumps(body).encode("utf-8") if body is not None else None
    if raw_body is not None:
        req_headers["Content-Type"] = "application/json"
    conn = http.client.HTTPConnection(host, cfg.http_port, timeout=timeout)
    try:
        conn.request(method, path, body=raw_body, headers=req_headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        data = json.loads(raw) if raw.strip() else {}
        return int(resp.status), data if isinstance(data, dict) else {}
    finally:
        conn.close()


def is_loopback_netloc(url: str) -> bool:
    """Return True if the URL hostname targets loopback."""
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def probe_http_json_url(
    url: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 2.0,
) -> tuple[int, dict[str, Any] | None, str]:
    """Probe an HTTP JSON endpoint returning `(status_code, json_dict_or_none, err_text)`."""
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if is_loopback_netloc(url)
        else urllib.request.build_opener()
    )
    req_headers = {"Accept": "application/json", **(headers or {})}
    raw_body = json.dumps(body).encode("utf-8") if body is not None else None
    if raw_body is not None:
        req_headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=raw_body, headers=req_headers, method=method)
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw) if raw.strip() else {}
            return int(resp.status), parsed if isinstance(parsed, dict) else None, ""
    except urllib.error.HTTPError as exc:
        err_text = exc.read().decode("utf-8", errors="replace")
        exc.close()
        return int(exc.code), None, err_text
    except (OSError, urllib.error.URLError, json.JSONDecodeError, ValueError) as exc:
        return 0, None, str(exc)


def parse_mcp_sse_or_json(raw: str, content_type: str) -> dict[str, Any] | None:
    """Extract the JSON-RPC response dict from either JSON or SSE MCP payloads."""
    text = raw.strip()
    if not text:
        return None
    if "text/event-stream" not in content_type:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    for line in text.splitlines():
        if line.startswith("data:"):
            block = line[5:].strip()
            if block and block != "[DONE]":
                with contextlib.suppress(json.JSONDecodeError):
                    parsed = json.loads(block)
                    if isinstance(parsed, dict) and ("result" in parsed or "error" in parsed):
                        return parsed
    return None
