"""FastMCP 4+4 tool/resource surface, ASGI app factory, and Streamable HTTP daemon entrypoint."""

from __future__ import annotations

import asyncio
import json
import os
import re
import socket
import sys
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import TYPE_CHECKING, Annotated, Any, Literal

from fastmcp import Context, FastMCP
from fastmcp.exceptions import ResourceError, ToolError
from fastmcp.tools import ToolResult
from pydantic import Field
from starlette.middleware import Middleware as StarletteMiddleware

import yaw.runtime as yrt
from yaw.core import YawConfig, YawRuntimeError, is_strict_int, strip_host_brackets
from yaw.mcp_server.routes import (
    YawErrorMiddleware,
    register_http_routes,
    require_active_rt,
    resolve_active_rt,
    status_payload,
)
from yaw.mcp_server.security import GuardState, HttpSecurityMiddleware, validate_bind_parts, validate_server_bind
from yaw.runtime import MAX_RECALL_TOP_K

if TYPE_CHECKING:
    from yaw.runtime import YawRuntime

_CHUNK_ID_RE = re.compile(r"[1-9]\d*")
_RO_ANN = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}
_RW_ANN = {**_RO_ANN, "readOnlyHint": False}
_MCP_INSTRUCTIONS = (
    "YAW Lazy Librarian MCP server (zero-LLM hybrid retrieval + disk-verified Markdown wiki). "
    "recall(query, top_k=None, fast=False, max_chars=None) returns disk-verified slips for the explanatory graph "
    "with log_bf certainty, coverage, "
    "next candidates, cite/pmi links, stale drift flags on drifted wiki cards, and card_queued ('scout: queued' "
    "in text) when background synthesis starts (fast=True suppresses background Scout wiki queueing for this recall "
    "request; max_chars caps each hydrated passage). "
    "Follow next/links with expand_neighbors(chunk_id, top_k=6) or read_chunk(chunk_id), and persist durable "
    "syntheses or raw notes via write(slug, title, body, target='wiki', source_chunk_ids=None, relations=None, "
    "kind='note', wait_for_sync=True). "
    "Resources: yaw://status, yaw://wiki, yaw://wiki/{slug*}, yaw://chunk/{chunk_id}. "
    "Multi-hop QA (qa) and read-only provenance linting (lint) are CLI-only (`yaw qa`, `yaw lint`)."
)


def _render_tool_result(payload: dict[str, Any]) -> ToolResult:
    return ToolResult(content=yrt.format_recall_text(payload), structured_content=payload)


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
    @mcp.tool(annotations=_RO_ANN)
    async def recall(
        query: Annotated[str, Field(min_length=1, description="Non-empty search query.")],
        top_k: Annotated[
            int | None,
            Field(
                ge=1,
                le=MAX_RECALL_TOP_K,
                description=(
                    f"Optional explicit passage budget (1..{MAX_RECALL_TOP_K}, "
                    "backfilling ranked tail after consensus); omit for adaptive arbitrary-n explanatory graph."
                ),
            ),
        ] = None,
        fast: Annotated[
            bool, Field(description="Suppress background Scout wiki queueing for this recall request.")
        ] = False,
        max_chars: Annotated[
            int | None, Field(ge=1, description="Optional per-passage character cap preserving matched chunk lines.")
        ] = None,
        ctx: Context | None = None,
    ) -> ToolResult:
        """Retrieve ranked disk-hydrated corpus and wiki passages using zero-LLM RetrievalIndex."""
        active = require_active_rt(ctx, holder, ToolError)
        return _render_tool_result(
            await yrt.arecall_payload(
                active, query, top_k=top_k, max_chars=max_chars, fast=fast, session_key=_ctx_session_key(ctx)
            )
        )

    @mcp.tool(annotations=_RO_ANN)
    async def expand_neighbors(
        chunk_id: Annotated[int, Field(ge=1, description="Positive chunk ID from recall, next, or links.")],
        top_k: Annotated[
            int,
            Field(ge=1, le=MAX_RECALL_TOP_K, description=f"Max neighbor passages to return (1..{MAX_RECALL_TOP_K})."),
        ] = 6,
        ctx: Context | None = None,
    ) -> ToolResult:
        """Expand citation, lexical, semantic, and AST-island neighbors around a verified chunk_id."""
        active = require_active_rt(ctx, holder, ToolError)
        return _render_tool_result(
            await yrt.aexpand_neighbors_payload(active, chunk_id, top_k=top_k, session_key=_ctx_session_key(ctx))
        )

    @mcp.tool(annotations=_RO_ANN)
    async def read_chunk(
        chunk_id: Annotated[int, Field(ge=1, description="Positive chunk ID to hydrate verbatim from disk.")],
        ctx: Context | None = None,
    ) -> ToolResult:
        """Read the exact verified disk span for a single chunk_id."""
        active = require_active_rt(ctx, holder, ToolError)
        return _render_tool_result(await yrt.aread_chunk_payload(active, chunk_id, session_key=_ctx_session_key(ctx)))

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
            active = require_active_rt(ctx, holder, ToolError)
            return await yrt.write_raw_and_sync(
                active,
                slug=slug,
                title=title,
                body=body,
                kind=kind,
                wait_for_sync=wait_for_sync,
            )
        active = require_active_rt(ctx, holder, ToolError)
        return await yrt.write_wiki_and_sync(
            active,
            slug=slug,
            title=title,
            body=body,
            source_chunk_ids=tuple(source_chunk_ids or ()),
            relations=tuple(relations or ()),
            kind=kind,
            wait_for_sync=wait_for_sync,
        )


def _register_mcp_resources(mcp: FastMCP, holder: dict[str, YawRuntime | None]) -> None:
    @mcp.resource("yaw://status", mime_type="application/json")
    async def status_resource(ctx: Context | None = None) -> str:
        """Return a non-blocking redacted snapshot of daemon lifecycle, chunk/wiki counts, and optimization."""
        return json.dumps(status_payload(resolve_active_rt(ctx, holder)))

    @mcp.resource("yaw://wiki", mime_type="application/json")
    async def wiki_index_resource(ctx: Context | None = None) -> str:
        """List metadata for all active Markdown wiki cards under wiki_root."""
        active = require_active_rt(ctx, holder, ResourceError)
        return json.dumps(await asyncio.to_thread(yrt.list_wiki_entries, active))

    @mcp.resource("yaw://wiki/{slug*}", mime_type="text/markdown")
    async def wiki_entry_resource(slug: str, ctx: Context | None = None) -> str:
        """Read a single validated Markdown wiki card confined strictly inside wiki_root."""
        active = require_active_rt(ctx, holder, ResourceError)
        return await asyncio.to_thread(yrt.read_wiki_entry, active, slug)

    @mcp.resource("yaw://chunk/{chunk_id}", mime_type="application/json")
    async def chunk_resource(chunk_id: str, ctx: Context | None = None) -> str:
        """Read the exact verified disk span slip payload for chunk_id."""
        raw_cid = chunk_id.strip()
        if not _CHUNK_ID_RE.fullmatch(raw_cid):
            raise ResourceError(f"[INVALID_INPUT] Invalid chunk_id={chunk_id!r}.")
        active = require_active_rt(ctx, holder, ResourceError)
        return str(yrt.dump_recall_json(await yrt.aread_chunk_payload(active, int(raw_cid))))


def _resolve_mount_path(http_path: str | None, src_cfg: YawConfig | None) -> str:
    if http_path is not None:
        mount_path = http_path
    elif src_cfg is not None:
        mount_path = src_cfg.http_path
    else:
        mount_path = "/mcp"
    if not isinstance(mount_path, str) or not mount_path.startswith("/"):
        raise YawRuntimeError("INVALID_INPUT", f"http_path must start with '/', got {mount_path!r}.")
    return mount_path


def _init_guard_state(
    src_cfg: YawConfig | None,
    http_host: str | None,
    auth_token: str | None,
    allowed_hosts: Sequence[str] | None,
) -> GuardState:
    guard_state = GuardState()
    if src_cfg is not None:
        nlb, tok, hosts = validate_server_bind(src_cfg)
        guard_state.non_loopback, guard_state.auth_token, guard_state.allowed_hosts = nlb, tok, hosts
    elif http_host is not None or auth_token is not None or allowed_hosts is not None:
        nlb, tok, hosts = validate_bind_parts(
            "127.0.0.1" if http_host is None else http_host,
            auth_token or "",
            allowed_hosts or (),
        )
        guard_state.non_loopback, guard_state.auth_token, guard_state.allowed_hosts = nlb, tok, hosts
    return guard_state


def _resolve_ready_event(ready_evt: asyncio.Event | None, rt: YawRuntime | None) -> asyncio.Event:
    if ready_evt is not None:
        return ready_evt
    if rt is not None and rt.ready_evt is not None:
        return rt.ready_evt
    return asyncio.Event()


def _build_mcp_lifespan(
    rt: YawRuntime | None,
    cfg: YawConfig | None,
    runtime_lifespan_factory: Callable[[asyncio.Event], AbstractAsyncContextManager[YawRuntime]] | None,
    holder: dict[str, YawRuntime | None],
    guard_state: GuardState,
    evt: asyncio.Event,
) -> Any:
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
                nlb, tok, hosts = validate_server_bind(active_rt.config)
                guard_state.non_loopback, guard_state.auth_token, guard_state.allowed_hosts = nlb, tok, hosts
                holder["rt"] = active_rt
                try:
                    yield {"rt": active_rt}
                finally:
                    holder["rt"] = None
        except BaseException:
            evt.set()
            raise

    return _lifespan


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
    mount_path = _resolve_mount_path(http_path, src_cfg)
    guard_state = _init_guard_state(src_cfg, http_host, auth_token, allowed_hosts)
    holder: dict[str, YawRuntime | None] = {"rt": rt}
    evt = _resolve_ready_event(ready_evt, rt)

    mcp = FastMCP(
        "yaw",
        instructions=_MCP_INSTRUCTIONS,
        strict_input_validation=True,
        lifespan=_build_mcp_lifespan(rt, cfg, runtime_lifespan_factory, holder, guard_state, evt),
        middleware=[YawErrorMiddleware(holder)],
    )
    register_http_routes(mcp, holder, evt, control_token, stop_cb)
    _register_mcp_tools(mcp, holder)
    _register_mcp_resources(mcp, holder)
    app = mcp.http_app(
        path=mount_path,
        middleware=[StarletteMiddleware(HttpSecurityMiddleware, guard_state=guard_state, mcp_path=mount_path)],
    )
    return mcp, app


def serve_http(cfg: YawConfig, *, notify_stdout: bool = False) -> None:
    """Bind Streamable HTTP transport and run unified YawRuntime until stopped."""
    validate_server_bind(cfg)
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
