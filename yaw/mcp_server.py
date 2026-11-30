"""Thin FastMCP Streamable HTTP adapter with loopback Host/Origin 403 guard and 4+4 Librarian surface."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import ipaddress
import json
import math
import os
import re
import socket
import sys
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, Literal

import yaw.runtime as yrt
from yaw.core import (
    RAW_REL_PREFIX,
    WIKI_REL_PREFIX,
    DaemonStatus,
    YawConfig,
    YawRuntimeError,
    is_strict_int,
    redact_secrets,
    strip_host_brackets,
)

if TYPE_CHECKING:
    from fastmcp import Context, FastMCP
    from fastmcp.tools import ToolResult
    from starlette.requests import Request
    from starlette.responses import JSONResponse

    from yaw.runtime import YawRuntime

_CHUNK_ID_RE = re.compile(r"[1-9]\d*")
_MAX_RECALL_TOP_K = 20
_RUNTIME_ERROR_STATUS: dict[str, int] = {
    "INVALID_INPUT": 400,
    "EMPTY_INDEX": 400,
    "NOT_READY": 503,
    "SHUTTING_DOWN": 503,
    "INDEX_NOT_READY": 503,
    "BUSY": 409,
    "CONSISTENCY_ERROR": 409,
    "MODEL_ERROR": 409,
}
_MCP_INSTRUCTIONS = (
    "YAW Lazy Librarian MCP server (zero-LLM hybrid retrieval + disk-verified Markdown wiki). "
    "recall(query, top_k=5, fast=False) returns disk-verified slips with log_bf certainty, coverage, "
    "next candidates, cite/pmi links, stale drift flags on drifted wiki cards, and card_queued ('scout: queued' "
    "in text) when background synthesis starts (fast=True skips Keff HTTP rescoring for sub-30ms recall). "
    "Follow next/links with expand_neighbors(chunk_id, top_k=6) or read_chunk(chunk_id), and persist durable "
    "syntheses or raw notes via write(slug, title, body, target='wiki', source_chunk_ids=None, relations=None, "
    "kind='note', wait_for_sync=True). "
    "Resources: yaw://status, yaw://wiki, yaw://wiki/{slug*}, yaw://chunk/{chunk_id}. "
    "Multi-hop QA (qa) and read-only provenance linting (lint) are CLI-only (`yaw qa`, `yaw lint`)."
)


def _is_loopback_host(host: str) -> bool:
    if not host or host != host.strip():
        return False
    stripped = strip_host_brackets(host)
    if stripped.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(stripped).is_loopback
    except ValueError:
        return False


def _parse_authority(raw: str) -> tuple[str, int | None, bool] | None:
    if not raw or not raw.isascii() or any(ch.isspace() or ch in "@/?#\\," for ch in raw):
        return None
    port_s: str | None = None
    is_bracketed = raw.startswith("[")
    if is_bracketed:
        host_part, sep, rest = raw[1:].partition("]")
        if not sep or ":" not in host_part or (rest and not rest.startswith(":")):
            return None
        if rest:
            port_s = rest[1:]
    elif ":" in raw:
        host_part, _, port_s = raw.rpartition(":")
        if ":" in host_part or not host_part:
            return None
    else:
        host_part = raw
    if "*" in host_part:
        return None
    if port_s is not None and (not port_s.isdigit() or not 1 <= int(port_s) <= 65535):
        return None
    port = int(port_s) if port_s is not None else None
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


def _validate_bind_parts(
    host: str, raw_auth_token: str, raw_allowed_hosts: Sequence[str]
) -> tuple[bool, str, tuple[str, ...]]:
    if not host or host != host.strip():
        raise YawRuntimeError("INVALID_INPUT", f"Non-loopback http_host {host!r} is forbidden.")
    auth_token = raw_auth_token.strip() or os.environ.get("YAW_AUTH_TOKEN", "").strip()
    allowed_hosts = _validate_allowed_hosts(raw_allowed_hosts)
    if _is_loopback_host(host):
        return False, auth_token, allowed_hosts
    if not auth_token or not allowed_hosts:
        raise YawRuntimeError(
            "INVALID_INPUT",
            f"Non-loopback http_host {host!r} is forbidden without both "
            "auth_token (or YAW_AUTH_TOKEN) and allowed_hosts.",
        )
    return True, auth_token, allowed_hosts


def _validate_server_bind(cfg: YawConfig) -> tuple[bool, str, tuple[str, ...]]:
    return _validate_bind_parts(cfg.http_host, cfg.auth_token, cfg.allowed_hosts)


def _json_resp(data: Any, *, status_code: int = 200, headers: dict[str, str] | None = None) -> JSONResponse:
    from starlette.responses import JSONResponse

    return JSONResponse(data, status_code=status_code, headers=headers)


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
class _GuardState:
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


class _HttpSecurityMiddleware:
    """Pre-dispatch ASGI middleware enforcing Host/Origin validation and optional /mcp Bearer auth."""

    def __init__(self, app: Any, *, guard_state: _GuardState, mcp_path: str) -> None:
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
            is_operational = req_path in ("/healthz", "/readyz", "/status") or req_path.startswith("/_internal/")
            is_mcp = not is_operational and (
                self.mcp_path == "/" or req_path == self.mcp_path or req_path.startswith(f"{self.mcp_path}/")
            )
            if auth_token and is_mcp and not _is_bearer_authorized(auth_val, dup_auth, auth_token):
                await _send_json_error(
                    send,
                    401,
                    b'{"error":"Unauthorized"}',
                    extra_headers=[(b"www-authenticate", b"Bearer")],
                )
                return
        await self.app(scope, receive, send)


def _resolve_active_rt(ctx: Context | None, holder: dict[str, YawRuntime | None]) -> YawRuntime | None:
    ctx_rt = ctx.lifespan_context.get("rt") if ctx is not None else None
    return ctx_rt if isinstance(ctx_rt, yrt.YawRuntime) else holder["rt"]


_OPT_STATUS_KEYS = (
    "state",
    "pid",
    "stage",
    "best_scout_val_score",
    "best_val_score",
    "trainset_pass1_r5",
    "trainset_pass2_r5",
    "error",
)
_MAX_OPT_STATUS_BYTES = 65536


def _read_optimization_status(active: YawRuntime) -> dict[str, Any] | None:
    if (opt_path := active.config.for_optimization().status_path) is None:
        return None
    try:
        with opt_path.open("rb") as fh:
            raw = fh.read(_MAX_OPT_STATUS_BYTES + 1)
        if len(raw) > _MAX_OPT_STATUS_BYTES:
            return None
        data = json.loads(raw.decode("utf-8"))
    except FileNotFoundError:
        return None
    if not isinstance(data, dict):
        return None
    opt: dict[str, Any] = {}
    for key in _OPT_STATUS_KEYS:
        if (val := data.get(key)) is not None:
            opt[key] = (
                redact_secrets(str(val), active.config.api_key, active.config.auth_token) if key == "error" else val
            )
    return opt or None


def _status_payload(active: YawRuntime | None) -> dict[str, Any]:
    if active is None:
        return DaemonStatus(lifecycle="starting", provider_ready=False, sync_state="syncing", pid=os.getpid()).to_dict()
    payload = yrt.snapshot_status(active).to_dict()
    idx = yrt.get_retrieval_index(active)
    payload["wiki_cards"] = sum(1 for p in idx.distinct_paths if p.startswith(WIKI_REL_PREFIX))
    payload["raw_docs"] = sum(1 for p in idx.distinct_paths if p.startswith(RAW_REL_PREFIX))
    if (opt := _read_optimization_status(active)) is not None:
        payload["optimization"] = opt
    return payload


async def _run_rt_op[T, E: Exception](
    ctx: Context | None,
    holder: dict[str, YawRuntime | None],
    exc_cls: type[E],
    op: Callable[..., Awaitable[T]],
    *args: Any,
    **kwargs: Any,
) -> T:
    if (active := _resolve_active_rt(ctx, holder)) is None:
        raise exc_cls("[NOT_READY] Daemon runtime is still starting.")
    try:
        return await op(active, *args, **kwargs)
    except YawRuntimeError as exc:
        raise exc_cls(redact_secrets(str(exc), active.config.api_key, active.config.auth_token)) from exc


def _render_tool_result(payload: dict[str, Any]) -> ToolResult:
    from fastmcp.tools import ToolResult

    return ToolResult(content=yrt.format_recall_text(payload), structured_content=payload)


def _parse_wait_param(request: Request) -> float | None:
    if "wait" not in request.query_params:
        return 0.0
    try:
        val = float(request.query_params["wait"])
    except ValueError:
        return None
    return val if math.isfinite(val) and val >= 0.0 else None


def _verify_control_token(request: Request, control_token: str | None) -> JSONResponse | None:
    hdrs = request.headers.getlist("x-yaw-control-token")
    if control_token is None or len(hdrs) != 1 or not hmac.compare_digest(hdrs[0], control_token):
        return _json_resp({"error": "Forbidden"}, status_code=403)
    return None


async def _dispatch_internal_json(
    request: Request,
    holder: dict[str, YawRuntime | None],
    control_token: str | None,
    handler: Callable[[YawRuntime, dict[str, Any]], Awaitable[dict[str, Any]]],
) -> JSONResponse:
    if (denied := _verify_control_token(request, control_token)) is not None:
        raw_cl = request.headers.get("content-length", "0").strip()
        if raw_cl.isdigit() and 0 < int(raw_cl) <= 65536:
            await request.body()
        return denied
    try:
        body = json.loads(await request.body())
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return _json_resp(
            {"code": "INVALID_INPUT", "error": f"[INVALID_INPUT] Invalid JSON body: {exc}"}, status_code=400
        )
    if not isinstance(body, dict):
        return _json_resp(
            {"code": "INVALID_INPUT", "error": "[INVALID_INPUT] Request body must be a JSON object."}, status_code=400
        )
    if (active := holder["rt"]) is None:
        return _json_resp(
            {"code": "NOT_READY", "error": "[NOT_READY] Daemon runtime is still starting."}, status_code=503
        )
    try:
        return _json_resp(await handler(active, body))
    except YawRuntimeError as exc:
        return _json_resp(
            {"code": exc.code, "error": redact_secrets(str(exc), active.config.api_key, active.config.auth_token)},
            status_code=_RUNTIME_ERROR_STATUS.get(exc.code, 500),
        )


async def _handle_internal_recall(active: YawRuntime, body: dict[str, Any]) -> dict[str, Any]:
    raw_query, raw_top_k, raw_fast = body.get("query"), body.get("top_k", 5), body.get("fast", False)
    if not isinstance(raw_query, str):
        raise YawRuntimeError("INVALID_INPUT", "query must be a string.")
    if not is_strict_int(raw_top_k, min_value=1, max_value=_MAX_RECALL_TOP_K):
        raise YawRuntimeError("INVALID_INPUT", f"top_k must be an integer in 1..{_MAX_RECALL_TOP_K}.")
    if not isinstance(raw_fast, bool):
        raise YawRuntimeError("INVALID_INPUT", "fast must be a boolean.")
    return await yrt.arecall_payload(active, raw_query, top_k=raw_top_k, fast=raw_fast)


async def _handle_internal_heal(active: YawRuntime, body: dict[str, Any]) -> dict[str, Any]:
    raw_max_cards = body.get("max_cards", 10)
    if not is_strict_int(raw_max_cards, min_value=1):
        raise YawRuntimeError("INVALID_INPUT", "max_cards must be a positive integer.")
    return await yrt.aheal_stale_wiki(active, max_cards=raw_max_cards)


async def _handle_internal_qa(active: YawRuntime, body: dict[str, Any]) -> dict[str, Any]:
    from yaw.qa import aask_runtime

    raw_question = body.get("question")
    if not isinstance(raw_question, str):
        raise YawRuntimeError("INVALID_INPUT", "question must be a string.")
    res = await aask_runtime(active, raw_question)
    return {
        "question": res.question,
        "answer": res.answer,
        "turns": int(res.turns),
        "citations": yrt.build_recall_payload(res.passages)["results"],
    }


def _register_http_routes(
    mcp: FastMCP,
    holder: dict[str, YawRuntime | None],
    ready_evt: asyncio.Event,
    control_token: str | None,
    stop_cb: Callable[[], None] | None,
) -> None:
    @mcp.custom_route("/healthz", methods=["GET"])
    async def healthz(_request: Request) -> JSONResponse:
        return _json_resp({"status": "ok"})

    @mcp.custom_route("/readyz", methods=["GET"])
    async def readyz(request: Request) -> JSONResponse:
        if (wait_val := _parse_wait_param(request)) is None:
            return _json_resp({"error": "Invalid wait query parameter."}, status_code=400)
        active = holder["rt"]
        if wait_val > 0.0 and (active is None or yrt.snapshot_status(active).lifecycle == "starting"):
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(ready_evt.wait(), timeout=wait_val)
            active = holder["rt"]
        if active is None:
            return _json_resp({"status": "starting"}, status_code=503)
        st = yrt.snapshot_status(active)
        status_str = "stopping" if st.lifecycle == "ready" and not st.provider_ready else st.lifecycle
        return _json_resp({"status": status_str}, status_code=200 if status_str == "ready" else 503)

    @mcp.custom_route("/status", methods=["GET"])
    async def status_route(_request: Request) -> JSONResponse:
        return _json_resp(_status_payload(holder["rt"]))

    @mcp.custom_route("/_internal/stop", methods=["POST"])
    async def internal_stop(request: Request) -> JSONResponse:
        if (denied := _verify_control_token(request, control_token)) is not None:
            return denied
        if stop_cb is not None:
            stop_cb()
        ready_evt.set()
        return _json_resp({"status": "stopping"}, headers={"Connection": "close"})

    @mcp.custom_route("/_internal/recall", methods=["POST"])
    async def internal_recall(request: Request) -> JSONResponse:
        return await _dispatch_internal_json(request, holder, control_token, _handle_internal_recall)

    @mcp.custom_route("/_internal/qa", methods=["POST"])
    async def internal_qa(request: Request) -> JSONResponse:
        return await _dispatch_internal_json(request, holder, control_token, _handle_internal_qa)

    @mcp.custom_route("/_internal/heal", methods=["POST"])
    async def internal_heal(request: Request) -> JSONResponse:
        return await _dispatch_internal_json(request, holder, control_token, _handle_internal_heal)


_RO_ANN = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}
_RW_ANN = {**_RO_ANN, "readOnlyHint": False}


def _ctx_session_key(ctx: Context | None) -> str:
    if ctx is None:
        return "default"
    try:
        sid = getattr(ctx, "session_id", None)
    except RuntimeError:
        return "default"
    if isinstance(sid, str):
        cleaned = str(sid).strip()
        if cleaned:
            return cleaned
    return "default"


def _register_mcp_tools(mcp: FastMCP, holder: dict[str, YawRuntime | None]) -> None:
    from fastmcp.exceptions import ToolError
    from pydantic import Field

    @mcp.tool(annotations=_RO_ANN)
    async def recall(
        query: Annotated[str, Field(min_length=1, description="Non-empty search query.")],
        top_k: Annotated[
            int, Field(ge=1, le=_MAX_RECALL_TOP_K, description=f"Max passages to return (1..{_MAX_RECALL_TOP_K}).")
        ] = 5,
        fast: Annotated[
            bool, Field(description="Skip sentence-level Keff HTTP rescoring for sub-30ms fast recall.")
        ] = False,
        ctx: Context | None = None,
    ) -> ToolResult:
        """Retrieve ranked disk-hydrated corpus and wiki passages using zero-LLM RetrievalIndex."""
        return _render_tool_result(
            await _run_rt_op(
                ctx,
                holder,
                ToolError,
                yrt.arecall_payload,
                query,
                top_k=top_k,
                fast=fast,
                session_key=_ctx_session_key(ctx),
            )
        )

    @mcp.tool(annotations=_RO_ANN)
    async def expand_neighbors(
        chunk_id: Annotated[int, Field(ge=1, description="Positive chunk ID from recall, next, or links.")],
        top_k: Annotated[
            int,
            Field(ge=1, le=_MAX_RECALL_TOP_K, description=f"Max neighbor passages to return (1..{_MAX_RECALL_TOP_K})."),
        ] = 6,
        ctx: Context | None = None,
    ) -> ToolResult:
        """Expand citation, lexical, semantic, and AST-island neighbors around a verified chunk_id."""
        return _render_tool_result(
            await _run_rt_op(
                ctx,
                holder,
                ToolError,
                yrt.aexpand_neighbors_payload,
                chunk_id,
                top_k=top_k,
                session_key=_ctx_session_key(ctx),
            )
        )

    @mcp.tool(annotations=_RO_ANN)
    async def read_chunk(
        chunk_id: Annotated[int, Field(ge=1, description="Positive chunk ID to hydrate verbatim from disk.")],
        ctx: Context | None = None,
    ) -> ToolResult:
        """Read the exact verified disk span for a single chunk_id."""
        return _render_tool_result(
            await _run_rt_op(
                ctx,
                holder,
                ToolError,
                yrt.aread_chunk_payload,
                chunk_id,
                session_key=_ctx_session_key(ctx),
            )
        )

    @mcp.tool(annotations=_RW_ANN)
    async def write(
        slug: Annotated[str, Field(min_length=1, description="Relative slug (e.g. 'topic/note', without '.md').")],
        title: Annotated[str, Field(min_length=1, description="Note H1 title.")],
        body: Annotated[str, Field(min_length=1, description="Markdown body; cite evidence with [chunk_id=<int>].")],
        target: Annotated[
            Literal["wiki", "raw"],
            Field(description="Target store: 'wiki' (provenance card) or 'raw' (unstructured note)."),
        ] = "wiki",
        source_chunk_ids: Annotated[
            list[Annotated[int, Field(ge=1)]] | None,
            Field(description="Verified source chunk_ids for YAML provenance ('wiki' target only)."),
        ] = None,
        relations: Annotated[
            list[dict[str, Any]] | None,
            Field(
                description=(
                    "Typed primary-corpus relations for YAML provenance ('wiki' target only): "
                    "list of {'relation': 'implements'|'supersedes'|'contradicts', 'chunk_id': <int>}."
                )
            ),
        ] = None,
        kind: Annotated[
            str, Field(min_length=1, description="Note kind (e.g. 'note', 'concept', 'synthesis', 'session').")
        ] = "note",
        wait_for_sync: Annotated[bool, Field(description="Await live index sync before returning.")] = True,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Write a Markdown note under wiki_root or raw_root and reactively index it."""
        if target == "raw":
            if source_chunk_ids is not None and len(source_chunk_ids) > 0:
                raise ToolError("[INVALID_INPUT] source_chunk_ids are only supported when target='wiki'.")
            if relations is not None and len(relations) > 0:
                raise ToolError("[INVALID_INPUT] relations are only supported when target='wiki'.")
            return await _run_rt_op(
                ctx,
                holder,
                ToolError,
                yrt.write_raw_and_sync,
                slug=slug,
                title=title,
                body=body,
                kind=kind,
                wait_for_sync=wait_for_sync,
            )
        return await _run_rt_op(
            ctx,
            holder,
            ToolError,
            yrt.write_wiki_and_sync,
            slug=slug,
            title=title,
            body=body,
            source_chunk_ids=tuple(source_chunk_ids or ()),
            relations=tuple(relations or ()),
            kind=kind,
            wait_for_sync=wait_for_sync,
        )


def _register_mcp_resources(mcp: FastMCP, holder: dict[str, YawRuntime | None]) -> None:
    from fastmcp.exceptions import ResourceError

    @mcp.resource("yaw://status", mime_type="application/json")
    async def status_resource(ctx: Context | None = None) -> str:
        """Return a non-blocking redacted snapshot of daemon lifecycle, chunk/wiki counts, and optimization."""
        return json.dumps(_status_payload(_resolve_active_rt(ctx, holder)))

    @mcp.resource("yaw://wiki", mime_type="application/json")
    async def wiki_index_resource(ctx: Context | None = None) -> str:
        """List metadata for all active Markdown wiki cards under wiki_root."""
        return json.dumps(
            await _run_rt_op(ctx, holder, ResourceError, lambda rt: asyncio.to_thread(yrt.list_wiki_entries, rt))
        )

    @mcp.resource("yaw://wiki/{slug*}", mime_type="text/markdown")
    async def wiki_entry_resource(slug: str, ctx: Context | None = None) -> str:
        """Read a single validated Markdown wiki card confined strictly inside wiki_root."""
        return await _run_rt_op(ctx, holder, ResourceError, lambda rt: asyncio.to_thread(yrt.read_wiki_entry, rt, slug))

    @mcp.resource("yaw://chunk/{chunk_id}", mime_type="application/json")
    async def chunk_resource(chunk_id: str, ctx: Context | None = None) -> str:
        """Read the exact verified disk span slip payload for chunk_id."""
        raw_cid = chunk_id.strip()
        if not _CHUNK_ID_RE.fullmatch(raw_cid):
            raise ResourceError(f"[INVALID_INPUT] Invalid chunk_id={chunk_id!r}.")
        return str(
            yrt.dump_recall_json(await _run_rt_op(ctx, holder, ResourceError, yrt.aread_chunk_payload, int(raw_cid)))
        )


def create_mcp_app(
    rt: YawRuntime | None = None,
    *,
    cfg: YawConfig | None = None,
    runtime_lifespan_factory: Callable[[asyncio.Event], AbstractAsyncContextManager[YawRuntime]] | None = None,
    http_path: str | None = None,
    http_host: str | None = None,
    auth_token: str | None = None,
    allowed_hosts: Sequence[str] | None = None,
    ready_evt: asyncio.Event | None = None,
    control_token: str | None = None,
    stop_cb: Callable[[], None] | None = None,
) -> tuple[FastMCP, Any]:
    """Create the FastMCP server and pre-dispatch-guarded Starlette Streamable HTTP ASGI app."""
    if (rt is not None) + (cfg is not None) + (runtime_lifespan_factory is not None) != 1:
        raise YawRuntimeError("INVALID_INPUT", "Provide exactly one of rt, cfg, or runtime_lifespan_factory.")
    src_cfg = rt.config if rt is not None else cfg
    if http_path is not None:
        mount_path = http_path
    elif src_cfg is not None:
        mount_path = src_cfg.http_path
    else:
        mount_path = "/mcp"
    if not isinstance(mount_path, str) or not mount_path.startswith("/"):
        raise YawRuntimeError("INVALID_INPUT", f"http_path must start with '/', got {mount_path!r}.")

    guard_state = _GuardState()
    if src_cfg is not None:
        non_loopback, eff_token, eff_hosts = _validate_server_bind(src_cfg)
        guard_state.non_loopback, guard_state.auth_token, guard_state.allowed_hosts = (
            non_loopback,
            eff_token,
            eff_hosts,
        )
    elif http_host is not None or auth_token is not None or allowed_hosts is not None:
        non_loopback, eff_token, eff_hosts = _validate_bind_parts(
            "127.0.0.1" if http_host is None else http_host,
            auth_token or "",
            allowed_hosts or (),
        )
        guard_state.non_loopback, guard_state.auth_token, guard_state.allowed_hosts = (
            non_loopback,
            eff_token,
            eff_hosts,
        )

    from fastmcp import Context, FastMCP
    from fastmcp.tools import ToolResult
    from pydantic import Field
    from starlette.middleware import Middleware as StarletteMiddleware
    from starlette.requests import Request
    from starlette.responses import JSONResponse

    globals().update(
        {"Context": Context, "Field": Field, "ToolResult": ToolResult, "Request": Request, "JSONResponse": JSONResponse}
    )
    holder: dict[str, YawRuntime | None] = {"rt": rt}
    if ready_evt is not None:
        evt = ready_evt
    elif rt is not None and rt.ready_evt is not None:
        evt = rt.ready_evt
    else:
        evt = asyncio.Event()

    @asynccontextmanager
    async def _lifespan(_server: FastMCP) -> AsyncGenerator[dict[str, YawRuntime | None]]:
        if rt is not None:
            holder["rt"] = rt
            if rt.lifecycle != "starting":
                evt.set()
            yield {"rt": rt}
            return
        if runtime_lifespan_factory is not None:
            cm = runtime_lifespan_factory(evt)
        else:
            assert cfg is not None
            cm = yrt.runtime_lifespan(cfg, live=True, wait_for_ready=False, ready_evt=evt)
        try:
            async with cm as active_rt:
                nlb, tok, hosts = _validate_server_bind(active_rt.config)
                guard_state.non_loopback, guard_state.auth_token, guard_state.allowed_hosts = nlb, tok, hosts
                holder["rt"] = active_rt
                try:
                    yield {"rt": active_rt}
                finally:
                    holder["rt"] = None
        except BaseException:
            evt.set()
            raise

    mcp = FastMCP("yaw", instructions=_MCP_INSTRUCTIONS, strict_input_validation=True, lifespan=_lifespan)
    _register_http_routes(mcp, holder, evt, control_token, stop_cb)
    _register_mcp_tools(mcp, holder)
    _register_mcp_resources(mcp, holder)
    app = mcp.http_app(
        path=mount_path,
        middleware=[StarletteMiddleware(_HttpSecurityMiddleware, guard_state=guard_state, mcp_path=mount_path)],
    )
    return mcp, app


def serve_http(cfg: YawConfig, *, notify_stdout: bool = False) -> None:
    """Bind Streamable HTTP transport and run unified YawRuntime until stopped."""
    _validate_server_bind(cfg)
    if not is_strict_int(cfg.http_port, min_value=1, max_value=65535):
        raise YawRuntimeError("INVALID_INPUT", f"http_port must be in 1..65535, got {cfg.http_port!r}.")
    if not isinstance(cfg.http_path, str) or not cfg.http_path.startswith("/"):
        raise YawRuntimeError("INVALID_INPUT", f"http_path must start with '/', got {cfg.http_path!r}.")

    import uvicorn

    host = strip_host_brackets(cfg.http_host)
    with yrt.acquire_daemon_control(cfg) as (file_lock, control_token):
        evt = asyncio.Event()
        sock = socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET, socket.SOCK_STREAM)
        try:
            if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((host, cfg.http_port))
            sock.listen(128)
            sock.setblocking(False)
        except OSError as exc:
            sock.close()
            raise YawRuntimeError(
                "BUSY", f"Port {host}:{cfg.http_port} is already in use or unavailable: {exc}"
            ) from exc
        try:
            server_box: list[uvicorn.Server] = []

            def _stop_cb() -> None:
                if server_box:
                    server_box[0].should_exit = True

            _, app = create_mcp_app(
                runtime_lifespan_factory=lambda ready_e: yrt.runtime_lifespan(
                    cfg, live=True, wait_for_ready=False, file_lock=file_lock, ready_evt=ready_e
                ),
                http_path=cfg.http_path,
                http_host=cfg.http_host,
                auth_token=cfg.auth_token,
                allowed_hosts=cfg.allowed_hosts,
                ready_evt=evt,
                control_token=control_token,
                stop_cb=_stop_cb,
            )
            server = uvicorn.Server(
                uvicorn.Config(
                    app, host=host, port=cfg.http_port, timeout_graceful_shutdown=2, log_level="warning", lifespan="on"
                )
            )
            server_box.append(server)
            if notify_stdout:
                sys.stdout.write("YAW_LISTENING\n")
                sys.stdout.flush()
                devnull_fd = os.open(os.devnull, os.O_WRONLY)
                try:
                    os.dup2(devnull_fd, 1)
                finally:
                    os.close(devnull_fd)
            server.run(sockets=[sock])
        finally:
            sock.close()
