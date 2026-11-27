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
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Annotated, Any

import uvicorn
from fastmcp import Context, FastMCP
from fastmcp.exceptions import ResourceError, ToolError
from fastmcp.tools import ToolResult
from pydantic import Field
from starlette.middleware import Middleware as StarletteMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from yaw.core import DaemonStatus, YawConfig, YawRuntimeError, is_strict_int, redact_secrets, strip_host_brackets
from yaw.qa import aask_runtime
from yaw.runtime import (
    MAX_RECALL_TOP_K,
    YawRuntime,
    acquire_daemon_control,
    build_recall_payload,
    dump_recall_json,
    format_recall_text,
    list_wiki_entries,
    read_wiki_entry,
    runtime_lifespan,
    snapshot_status,
    write_wiki_and_sync,
)
from yaw.runtime import aexpand_neighbors_payload as runtime_aexpand_neighbors_payload
from yaw.runtime import aread_chunk_payload as runtime_aread_chunk_payload
from yaw.runtime import arecall_payload as runtime_arecall_payload

_CHUNK_ID_RE = re.compile(r"[1-9]\d*")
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
    "recall(query, top_k=5) returns disk-verified slips with log_bf certainty, coverage, next candidates, "
    "cite/pmi links, stale drift flags on drifted wiki cards, and card_queued when background synthesis starts. "
    "Follow next/links with expand_neighbors(chunk_id, top_k=6) or read_chunk(chunk_id), and persist durable "
    "syntheses via write_wiki(slug, title, body, source_chunk_ids=None, kind='note', wait_for_sync=True). "
    "Resources: yaw://status, yaw://wiki, yaw://wiki/{slug*}, yaw://chunk/{chunk_id}. "
    "Multi-hop QA (qa) and read-only provenance linting (lint) are CLI-only (`yaw qa`, `yaw lint`)."
)


def _starting_status_dict() -> dict[str, Any]:
    return DaemonStatus(lifecycle="starting", provider_ready=False, sync_state="syncing", pid=os.getpid()).to_dict()


def _validate_loopback_bind(host: str) -> None:
    if not isinstance(host, str) or not host or host != host.strip():
        raise YawRuntimeError("INVALID_INPUT", f"Non-loopback http_host {host!r} is forbidden.")
    stripped = strip_host_brackets(host)
    if stripped.lower() == "localhost":
        return
    try:
        if ipaddress.ip_address(stripped).is_loopback:
            return
    except ValueError:
        pass
    raise YawRuntimeError("INVALID_INPUT", f"Non-loopback http_host {host!r} is forbidden.")


def _valid_port(port_text: str) -> bool:
    return port_text.isascii() and port_text.isdigit() and 1 <= int(port_text) <= 65535


def _is_valid_loopback_authority(raw: str) -> bool:
    if not raw or not raw.isascii() or any(ch.isspace() or ch in "@/?#\\," for ch in raw):
        return False
    if raw.startswith("["):
        end = raw.find("]")
        if end < 0:
            return False
        host_part, rest = raw[1:end], raw[end + 1 :]
        if rest and (not rest.startswith(":") or not _valid_port(rest[1:])):
            return False
        try:
            return ipaddress.IPv6Address(host_part).is_loopback
        except ValueError:
            return False
    if raw.count(":") > 1:
        return False
    host_part = raw
    if ":" in raw:
        host_part, port_s = raw.split(":", 1)
        if not _valid_port(port_s):
            return False
    if host_part.lower() == "localhost":
        return True
    try:
        return ipaddress.IPv4Address(host_part).is_loopback
    except ValueError:
        return False


def _is_valid_loopback_origin(raw: str) -> bool:
    if not raw or raw.lower() == "null":
        return False
    low = raw.lower()
    if low.startswith("http://"):
        return _is_valid_loopback_authority(raw[7:])
    return _is_valid_loopback_authority(raw[8:]) if low.startswith("https://") else False


class _LoopbackGuardMiddleware:
    """Pre-dispatch ASGI middleware enforcing single loopback Host and optional loopback Origin."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") == "http":
            hosts: list[str] = []
            origins: list[str] = []
            for raw_name, raw_val in scope.get("headers", ()):
                name = raw_name.decode("latin1").lower()
                if name == "host":
                    hosts.append(raw_val.decode("latin1"))
                elif name == "origin":
                    origins.append(raw_val.decode("latin1"))
            host_ok = len(hosts) == 1 and _is_valid_loopback_authority(hosts[0])
            origin_ok = not origins or (len(origins) == 1 and _is_valid_loopback_origin(origins[0]))
            if not (host_ok and origin_ok):
                await JSONResponse({"error": "Forbidden"}, status_code=403)(scope, receive, send)
                return
        await self.app(scope, receive, send)


def _resolve_active_rt(ctx: Context | None, holder: dict[str, YawRuntime | None]) -> YawRuntime | None:
    ctx_rt = ctx.lifespan_context.get("rt") if ctx is not None else None
    return ctx_rt if isinstance(ctx_rt, YawRuntime) else holder["rt"]


async def _run_rt_op[T, E: Exception](
    ctx: Context | None,
    holder: dict[str, YawRuntime | None],
    exc_cls: type[E],
    op: Callable[[YawRuntime], Awaitable[T]],
) -> T:
    if (active := _resolve_active_rt(ctx, holder)) is None:
        raise exc_cls("[NOT_READY] Daemon runtime is still starting.")
    try:
        return await op(active)
    except YawRuntimeError as exc:
        raise exc_cls(redact_secrets(str(exc), active.config.api_key)) from exc


def _render_tool_result(payload: dict[str, Any]) -> ToolResult:
    dump_recall_json(payload)
    return ToolResult(content=format_recall_text(payload), structured_content=payload)


def _parse_wait_param(request: Request) -> float | None:
    if "wait" not in request.query_params:
        return 0.0
    try:
        val = float(request.query_params["wait"])
    except ValueError:
        return None
    return val if math.isfinite(val) and val >= 0.0 else None


def _build_mcp_lifespan(
    rt: YawRuntime | None,
    cfg: YawConfig | None,
    runtime_lifespan_factory: Callable[[asyncio.Event], AbstractAsyncContextManager[YawRuntime]] | None,
    holder: dict[str, YawRuntime | None],
    evt: asyncio.Event,
) -> Callable[[FastMCP], AbstractAsyncContextManager[dict[str, YawRuntime | None]]]:
    if rt is not None:

        @asynccontextmanager
        async def _static_lifespan(_server: FastMCP) -> AsyncGenerator[dict[str, YawRuntime | None]]:
            holder["rt"] = rt
            if rt.lifecycle != "starting":
                evt.set()
            yield {"rt": rt}

        return _static_lifespan

    @asynccontextmanager
    async def _managed_lifespan(_server: FastMCP) -> AsyncGenerator[dict[str, YawRuntime | None]]:
        if runtime_lifespan_factory is not None:
            cm = runtime_lifespan_factory(evt)
        else:
            assert cfg is not None
            cm = runtime_lifespan(cfg, live=True, wait_for_ready=False, ready_evt=evt)
        try:
            async with cm as active_rt:
                _validate_loopback_bind(active_rt.config.http_host)
                holder["rt"] = active_rt
                try:
                    yield {"rt": active_rt}
                finally:
                    holder["rt"] = None
        except BaseException:
            evt.set()
            raise

    return _managed_lifespan


def _verify_control_token(request: Request, control_token: str | None) -> JSONResponse | None:
    hdrs = request.headers.getlist("x-yaw-control-token")
    if control_token is None or len(hdrs) != 1 or not hmac.compare_digest(hdrs[0], control_token):
        return JSONResponse({"error": "Forbidden"}, status_code=403)
    return None


def _map_runtime_error(exc: YawRuntimeError, api_key: str) -> JSONResponse:
    status = _RUNTIME_ERROR_STATUS.get(exc.code, 500)
    return JSONResponse({"code": exc.code, "error": redact_secrets(str(exc), api_key)}, status_code=status)


async def _parse_json_object(request: Request) -> dict[str, Any] | JSONResponse:
    try:
        payload = json.loads(await request.body())
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return JSONResponse(
            {"code": "INVALID_INPUT", "error": f"[INVALID_INPUT] Invalid JSON body: {exc}"}, status_code=400
        )
    if not isinstance(payload, dict):
        return JSONResponse(
            {"code": "INVALID_INPUT", "error": "[INVALID_INPUT] Request body must be a JSON object."}, status_code=400
        )
    return payload


async def _dispatch_internal_json(
    request: Request,
    holder: dict[str, YawRuntime | None],
    control_token: str | None,
    handler: Callable[[YawRuntime, dict[str, Any]], Awaitable[dict[str, Any]]],
) -> JSONResponse:
    if (denied := _verify_control_token(request, control_token)) is not None:
        return denied
    body = await _parse_json_object(request)
    if isinstance(body, JSONResponse):
        return body
    if (active := holder["rt"]) is None:
        return JSONResponse(
            {"code": "NOT_READY", "error": "[NOT_READY] Daemon runtime is still starting."}, status_code=503
        )
    try:
        return JSONResponse(await handler(active, body), status_code=200)
    except YawRuntimeError as exc:
        return _map_runtime_error(exc, active.config.api_key)


async def _handle_internal_recall(active: YawRuntime, body: dict[str, Any]) -> dict[str, Any]:
    raw_query, raw_top_k = body.get("query"), body.get("top_k", 5)
    if not isinstance(raw_query, str):
        raise YawRuntimeError("INVALID_INPUT", "query must be a string.")
    if not is_strict_int(raw_top_k, min_value=1, max_value=MAX_RECALL_TOP_K):
        raise YawRuntimeError("INVALID_INPUT", f"top_k must be an integer in 1..{MAX_RECALL_TOP_K}.")
    return await runtime_arecall_payload(active, raw_query, top_k=raw_top_k)


async def _handle_internal_qa(active: YawRuntime, body: dict[str, Any]) -> dict[str, Any]:
    raw_question = body.get("question")
    if not isinstance(raw_question, str):
        raise YawRuntimeError("INVALID_INPUT", "question must be a string.")
    res = await aask_runtime(active, raw_question)
    return {
        "question": res.question,
        "answer": res.answer,
        "turns": int(res.turns),
        "citations": build_recall_payload(res.passages)["results"],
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
        return JSONResponse({"status": "ok"}, status_code=200)

    @mcp.custom_route("/readyz", methods=["GET"])
    async def readyz(request: Request) -> JSONResponse:
        if (wait_val := _parse_wait_param(request)) is None:
            return JSONResponse({"error": "Invalid wait query parameter."}, status_code=400)
        active = holder["rt"]
        if (active is None or snapshot_status(active).lifecycle == "starting") and wait_val > 0.0:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(ready_evt.wait(), timeout=wait_val)
            active = holder["rt"]
        if active is None:
            return JSONResponse({"status": "starting"}, status_code=503)
        st = snapshot_status(active)
        if st.lifecycle == "ready" and not st.provider_ready:
            return JSONResponse({"status": "stopping"}, status_code=503)
        return JSONResponse({"status": st.lifecycle}, status_code=200 if st.lifecycle == "ready" else 503)

    @mcp.custom_route("/status", methods=["GET"])
    async def status_route(_request: Request) -> JSONResponse:
        active = holder["rt"]
        return JSONResponse(
            _starting_status_dict() if active is None else snapshot_status(active).to_dict(), status_code=200
        )

    @mcp.custom_route("/_internal/stop", methods=["POST"])
    async def internal_stop(request: Request) -> JSONResponse:
        if (denied := _verify_control_token(request, control_token)) is not None:
            return denied
        if stop_cb is not None:
            stop_cb()
        ready_evt.set()
        return JSONResponse({"status": "stopping"}, status_code=200, headers={"Connection": "close"})

    @mcp.custom_route("/_internal/recall", methods=["POST"])
    async def internal_recall(request: Request) -> JSONResponse:
        return await _dispatch_internal_json(request, holder, control_token, _handle_internal_recall)

    @mcp.custom_route("/_internal/qa", methods=["POST"])
    async def internal_qa(request: Request) -> JSONResponse:
        return await _dispatch_internal_json(request, holder, control_token, _handle_internal_qa)


def _tool_annotations(read_only: bool) -> dict[str, bool]:
    return {"readOnlyHint": read_only, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}


def _register_mcp_tools(mcp: FastMCP, holder: dict[str, YawRuntime | None]) -> None:
    @mcp.tool(annotations=_tool_annotations(True))
    async def recall(
        query: Annotated[str, Field(min_length=1)],
        top_k: Annotated[int, Field(ge=1, le=MAX_RECALL_TOP_K)] = 5,
        ctx: Context | None = None,
    ) -> ToolResult:
        """Retrieve ranked disk-hydrated corpus and wiki passages using zero-LLM RetrievalIndex."""
        return _render_tool_result(
            await _run_rt_op(ctx, holder, ToolError, lambda rt: runtime_arecall_payload(rt, query, top_k=top_k))
        )

    @mcp.tool(annotations=_tool_annotations(True))
    async def expand_neighbors(
        chunk_id: Annotated[int, Field(ge=1)],
        top_k: Annotated[int, Field(ge=1, le=MAX_RECALL_TOP_K)] = 6,
        ctx: Context | None = None,
    ) -> ToolResult:
        """Expand citation, lexical, semantic, and AST-island neighbors around a verified chunk_id."""
        return _render_tool_result(
            await _run_rt_op(
                ctx, holder, ToolError, lambda rt: runtime_aexpand_neighbors_payload(rt, chunk_id, top_k=top_k)
            )
        )

    @mcp.tool(annotations=_tool_annotations(True))
    async def read_chunk(
        chunk_id: Annotated[int, Field(ge=1)],
        ctx: Context | None = None,
    ) -> ToolResult:
        """Read the exact verified disk span for a single chunk_id."""
        return _render_tool_result(
            await _run_rt_op(ctx, holder, ToolError, lambda rt: runtime_aread_chunk_payload(rt, chunk_id))
        )

    @mcp.tool(annotations=_tool_annotations(False))
    async def write_wiki(
        slug: Annotated[str, Field(min_length=1)],
        title: Annotated[str, Field(min_length=1)],
        body: Annotated[str, Field(min_length=1)],
        source_chunk_ids: list[Annotated[int, Field(ge=1)]] | None = None,
        kind: str = "note",
        wait_for_sync: bool = True,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Write a grounded Markdown wiki card under wiki_root and reactively index it."""
        return await _run_rt_op(
            ctx,
            holder,
            ToolError,
            lambda rt: write_wiki_and_sync(
                rt,
                slug=slug,
                title=title,
                body=body,
                source_chunk_ids=tuple(source_chunk_ids or ()),
                kind=kind,
                wait_for_sync=wait_for_sync,
            ),
        )


def _register_mcp_resources(mcp: FastMCP, holder: dict[str, YawRuntime | None]) -> None:
    @mcp.resource("yaw://status", mime_type="application/json")
    async def status_resource(ctx: Context | None = None) -> str:
        """Return a non-blocking redacted snapshot of daemon lifecycle and chunk counts."""
        active = _resolve_active_rt(ctx, holder)
        return json.dumps(_starting_status_dict() if active is None else snapshot_status(active).to_dict())

    @mcp.resource("yaw://wiki", mime_type="application/json")
    async def wiki_index_resource(ctx: Context | None = None) -> str:
        """List metadata for all active Markdown wiki cards under wiki_root."""
        return json.dumps(
            await _run_rt_op(ctx, holder, ResourceError, lambda rt: asyncio.to_thread(list_wiki_entries, rt))
        )

    @mcp.resource("yaw://wiki/{slug*}", mime_type="text/markdown")
    async def wiki_entry_resource(slug: str, ctx: Context | None = None) -> str:
        """Read a single validated Markdown wiki card confined strictly inside wiki_root."""
        return await _run_rt_op(ctx, holder, ResourceError, lambda rt: asyncio.to_thread(read_wiki_entry, rt, slug))

    @mcp.resource("yaw://chunk/{chunk_id}", mime_type="application/json")
    async def chunk_resource(chunk_id: str, ctx: Context | None = None) -> str:
        """Read the exact verified disk span slip payload for chunk_id."""
        raw_cid = chunk_id.strip()
        if not _CHUNK_ID_RE.fullmatch(raw_cid):
            raise ResourceError(f"[INVALID_INPUT] Invalid chunk_id={chunk_id!r}.")
        return dump_recall_json(
            await _run_rt_op(ctx, holder, ResourceError, lambda rt: runtime_aread_chunk_payload(rt, int(raw_cid)))
        )


def _resolve_mount_path(rt: YawRuntime | None, cfg: YawConfig | None, http_path: str | None) -> str:
    mount_path = (
        http_path
        if http_path is not None
        else (rt.config.http_path if rt is not None else (cfg.http_path if cfg is not None else "/mcp"))
    )
    if not isinstance(mount_path, str) or not mount_path.startswith("/"):
        raise YawRuntimeError("INVALID_INPUT", f"http_path must start with '/', got {mount_path!r}.")
    return mount_path


def create_mcp_app(
    rt: YawRuntime | None = None,
    *,
    cfg: YawConfig | None = None,
    runtime_lifespan_factory: Callable[[asyncio.Event], AbstractAsyncContextManager[YawRuntime]] | None = None,
    http_path: str | None = None,
    ready_evt: asyncio.Event | None = None,
    control_token: str | None = None,
    stop_cb: Callable[[], None] | None = None,
) -> tuple[FastMCP, Any]:
    """Create the FastMCP server and pre-dispatch-guarded Starlette Streamable HTTP ASGI app."""
    if sum(arg is not None for arg in (rt, cfg, runtime_lifespan_factory)) != 1:
        raise YawRuntimeError("INVALID_INPUT", "Provide exactly one of rt, cfg, or runtime_lifespan_factory.")
    mount_path = _resolve_mount_path(rt, cfg, http_path)
    if rt is not None:
        _validate_loopback_bind(rt.config.http_host)
    if cfg is not None:
        _validate_loopback_bind(cfg.http_host)

    holder: dict[str, YawRuntime | None] = {"rt": rt}
    evt = ready_evt or (rt.ready_evt if rt is not None and rt.ready_evt is not None else asyncio.Event())
    lifespan = _build_mcp_lifespan(rt, cfg, runtime_lifespan_factory, holder, evt)
    mcp = FastMCP("yaw", instructions=_MCP_INSTRUCTIONS, strict_input_validation=True, lifespan=lifespan)
    _register_http_routes(mcp, holder, evt, control_token, stop_cb)
    _register_mcp_tools(mcp, holder)
    _register_mcp_resources(mcp, holder)
    app = mcp.http_app(path=mount_path, middleware=[StarletteMiddleware(_LoopbackGuardMiddleware)])
    return mcp, app


def _bind_loopback_socket(host: str, port: int) -> socket.socket:
    sock = socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET, socket.SOCK_STREAM)
    try:
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
        sock.listen(128)
        sock.setblocking(False)
        return sock
    except OSError as exc:
        sock.close()
        raise YawRuntimeError("BUSY", f"Port {host}:{port} is already in use or unavailable: {exc}") from exc


def _emit_listening_sentinel_and_silence_stdout() -> None:
    sys.stdout.write("YAW_LISTENING\n")
    sys.stdout.flush()
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull_fd, 1)
    finally:
        os.close(devnull_fd)


def serve_http(cfg: YawConfig, *, notify_stdout: bool = False) -> None:
    """Bind loopback Streamable HTTP transport and run unified YawRuntime until stopped."""
    _validate_loopback_bind(cfg.http_host)
    if not is_strict_int(cfg.http_port, min_value=1, max_value=65535):
        raise YawRuntimeError("INVALID_INPUT", f"http_port must be in 1..65535, got {cfg.http_port!r}.")
    if not isinstance(cfg.http_path, str) or not cfg.http_path.startswith("/"):
        raise YawRuntimeError("INVALID_INPUT", f"http_path must start with '/', got {cfg.http_path!r}.")

    host = strip_host_brackets(cfg.http_host)
    with acquire_daemon_control(cfg) as (file_lock, control_token):
        evt = asyncio.Event()
        sock = _bind_loopback_socket(host, cfg.http_port)
        try:
            server_box: list[uvicorn.Server] = []

            def _stop_cb() -> None:
                if server_box:
                    server_box[0].should_exit = True

            _, app = create_mcp_app(
                runtime_lifespan_factory=lambda ready_e: runtime_lifespan(
                    cfg, live=True, wait_for_ready=False, file_lock=file_lock, ready_evt=ready_e
                ),
                http_path=cfg.http_path,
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
                _emit_listening_sentinel_and_silence_stdout()
            server.run(sockets=[sock])
        finally:
            sock.close()
