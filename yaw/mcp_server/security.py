"""Host/Origin 403 validation, bind security checks, and pre-dispatch ASGI Bearer middleware."""

from __future__ import annotations

import hmac
import ipaddress
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from yaw.core import YawConfig, YawRuntimeError, strip_host_brackets


def is_loopback_host(host: str) -> bool:
    """Return True if `host` is a canonical loopback address or `localhost`."""
    if not host or host != host.strip():
        return False
    stripped = strip_host_brackets(host)
    if stripped.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(stripped).is_loopback
    except ValueError:
        return False


def _split_bracketed_authority(inner: str) -> tuple[str, str | None, bool] | None:
    host_part, sep, rest = inner.partition("]")
    if not sep or ":" not in host_part:
        return None
    if rest and not rest.startswith(":"):
        return None
    return host_part, (rest[1:] if rest else None), True


def _split_authority_host_port(raw: str) -> tuple[str, str | None, bool] | None:
    if not raw or not raw.isascii() or any(ch.isspace() or ch in "@/?#\\," for ch in raw):
        return None
    if raw.startswith("["):
        split = _split_bracketed_authority(raw[1:])
        return None if split is None or "*" in split[0] else split
    if ":" not in raw:
        return None if "*" in raw else (raw, None, False)
    host_part, _, port_s = raw.rpartition(":")
    if ":" in host_part or not host_part or "*" in host_part:
        return None
    return host_part, port_s, False


def _parse_authority_port(port_s: str | None) -> tuple[bool, int | None]:
    if port_s is None:
        return True, None
    if not port_s.isdigit():
        return False, None
    port = int(port_s)
    return (True, port) if 1 <= port <= 65535 else (False, None)


def _parse_authority(raw: str) -> tuple[str, int | None, bool] | None:
    split = _split_authority_host_port(raw)
    if split is None:
        return None
    host_part, port_s, is_bracketed = split
    port_ok, port = _parse_authority_port(port_s)
    if not port_ok:
        return None
    try:
        addr = ipaddress.ip_address(host_part)
    except ValueError:
        return None if is_bracketed else (host_part.lower(), port, False)
    if (addr.version == 6) != is_bracketed:
        return None
    norm_host = f"[{addr.compressed}]" if addr.version == 6 else addr.compressed
    return norm_host, port, addr.is_loopback


def _is_valid_loopback_authority(raw: str) -> bool:
    parsed = _parse_authority(raw)
    if parsed is None:
        return False
    host_part, _, is_loopback_ip = parsed
    return host_part == "localhost" or is_loopback_ip


def _is_allowed_host_authority(raw: str, allowed_hosts: tuple[str, ...]) -> bool:
    parsed = _parse_authority(raw)
    if parsed is None:
        return False
    req_host, req_port, _ = parsed
    for entry in allowed_hosts:
        allowed = _parse_authority(entry)
        if allowed is None:
            continue
        allowed_host, allowed_port, _ = allowed
        if req_host == allowed_host and (allowed_port is None or req_port == allowed_port):
            return True
    return False


def _validate_allowed_hosts(raw_hosts: Sequence[str]) -> tuple[str, ...]:
    cleaned: list[str] = []
    for item in raw_hosts:
        if not isinstance(item, str) or not (entry := item.strip()) or _parse_authority(entry) is None:
            raise YawRuntimeError("INVALID_INPUT", f"Invalid allowed_hosts entry: {item!r}.")
        cleaned.append(entry)
    return tuple(cleaned)


def validate_bind_parts(
    host: str, raw_auth_token: str, raw_allowed_hosts: Sequence[str]
) -> tuple[bool, str, tuple[str, ...]]:
    """Validate HTTP bind host, auth token, and allowed_hosts, returning `(non_loopback, token, hosts)`."""
    if not host or host != host.strip():
        raise YawRuntimeError("INVALID_INPUT", f"Non-loopback http_host {host!r} is forbidden.")
    auth_token = raw_auth_token.strip() or os.environ.get("YAW_AUTH_TOKEN", "").strip()
    allowed_hosts = _validate_allowed_hosts(raw_allowed_hosts)
    if is_loopback_host(host):
        return False, auth_token, allowed_hosts
    if not auth_token or not allowed_hosts:
        raise YawRuntimeError(
            "INVALID_INPUT",
            f"Non-loopback http_host {host!r} is forbidden without both "
            "auth_token (or YAW_AUTH_TOKEN) and allowed_hosts.",
        )
    return True, auth_token, allowed_hosts


def validate_server_bind(cfg: YawConfig) -> tuple[bool, str, tuple[str, ...]]:
    """Validate `cfg` HTTP bind configuration via `validate_bind_parts`."""
    return validate_bind_parts(cfg.http_host, cfg.auth_token, cfg.allowed_hosts)


def _is_valid_origin(origin_val: str | None, *, non_loopback: bool, allowed_hosts: tuple[str, ...]) -> bool:
    if origin_val is None:
        return True
    lower = origin_val.lower()
    if lower.startswith("http://"):
        auth = origin_val[7:]
    elif lower.startswith("https://"):
        auth = origin_val[8:]
    else:
        return False
    if _is_valid_loopback_authority(auth):
        return True
    return non_loopback and _is_allowed_host_authority(auth, allowed_hosts)


@dataclass(slots=True)
class GuardState:
    """Mutable live transport guard state shared between lifespan updates and ASGI middleware."""

    non_loopback: bool = False
    auth_token: str = ""
    allowed_hosts: tuple[str, ...] = ()


def _extract_guard_headers(scope: dict[str, Any]) -> tuple[str | None, str | None, str | None, bool]:
    host_val: str | None = None
    origin_val: str | None = None
    auth_val: str | None = None
    dup_auth = False
    for raw_name, raw_val in scope.get("headers", ()):
        name = bytes(raw_name).lower()
        val_str = bytes(raw_val).decode("latin1")
        if name == b"host":
            if host_val is not None:
                return "", origin_val, auth_val, dup_auth
            host_val = val_str
        elif name == b"origin":
            if origin_val is not None:
                return host_val, "", auth_val, dup_auth
            origin_val = val_str
        elif name == b"authorization":
            if auth_val is not None:
                dup_auth = True
            else:
                auth_val = val_str
    return host_val, origin_val, auth_val, dup_auth


def _is_bearer_authorized(auth_val: str | None, dup_auth: bool, expected_token: str) -> bool:
    if dup_auth or auth_val is None:
        return False
    scheme, sep, token = auth_val.partition(" ")
    return sep == " " and scheme.lower() == "bearer" and bool(token) and hmac.compare_digest(token, expected_token)


async def _send_json_error(
    send: Any, status: int, body: bytes, *, extra_headers: Sequence[tuple[bytes, bytes]] = ()
) -> None:
    headers = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode("ascii")),
        *extra_headers,
    ]
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


class HttpSecurityMiddleware:
    """Pre-dispatch ASGI middleware enforcing Host/Origin 403 and Bearer 401 on /mcp and non-loopback /status."""

    def __init__(self, app: Any, *, guard_state: GuardState, mcp_path: str) -> None:
        self.app = app
        self.guard_state = guard_state
        self.mcp_path = mcp_path.rstrip("/") or "/"

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") == "http":
            host_val, origin_val, auth_val, dup_auth = _extract_guard_headers(scope)
            non_loopback = self.guard_state.non_loopback
            allowed_hosts = self.guard_state.allowed_hosts
            host_ok = bool(host_val) and (
                _is_valid_loopback_authority(host_val)
                or (non_loopback and _is_allowed_host_authority(host_val, allowed_hosts))
            )
            origin_ok = _is_valid_origin(origin_val, non_loopback=non_loopback, allowed_hosts=allowed_hosts)
            if not host_ok or not origin_ok:
                await _send_json_error(send, 403, b'{"error":"Forbidden"}')
                return
            auth_token = self.guard_state.auth_token
            req_path = str(scope.get("path") or "")
            is_probe = req_path in ("/healthz", "/readyz")
            is_internal = req_path.startswith("/_internal/")
            is_status = req_path == "/status"
            is_mcp = not (is_probe or is_internal or is_status) and (
                self.mcp_path == "/" or req_path == self.mcp_path or req_path.startswith(f"{self.mcp_path}/")
            )
            requires_bearer = is_mcp or (non_loopback and is_status)
            if auth_token and requires_bearer and not _is_bearer_authorized(auth_val, dup_auth, auth_token):
                await _send_json_error(
                    send,
                    401,
                    b'{"error":"Unauthorized"}',
                    extra_headers=[(b"www-authenticate", b"Bearer")],
                )
                return
        await self.app(scope, receive, send)
