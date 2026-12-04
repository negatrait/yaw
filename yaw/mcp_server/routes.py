"""Operational HTTP routes, internal control RPCs, status payloads, and FastMCP error middleware."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import math
import os
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any, override

from fastmcp import Context, FastMCP
from fastmcp.exceptions import ResourceError, ToolError
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from starlette.requests import Request
from starlette.responses import JSONResponse

import yaw.runtime as yrt
from yaw.core import (
    RAW_REL_PREFIX,
    WIKI_REL_PREFIX,
    DaemonStatus,
    YawRuntimeError,
    is_strict_int,
    redact_secrets,
)

if TYPE_CHECKING:
    from yaw.runtime import YawRuntime

MAX_RECALL_TOP_K = 20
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


def json_resp(data: Any, *, status_code: int = 200, headers: dict[str, str] | None = None) -> JSONResponse:
    """Build a Starlette `JSONResponse` with optional status code and headers."""
    return JSONResponse(data, status_code=status_code, headers=headers)


def resolve_active_rt(ctx: Context | None, holder: dict[str, YawRuntime | None]) -> YawRuntime | None:
    """Resolve the active `YawRuntime` from the FastMCP lifespan context or shared holder."""
    ctx_rt = ctx.lifespan_context.get("rt") if ctx is not None else None
    return ctx_rt if isinstance(ctx_rt, yrt.YawRuntime) else holder["rt"]


def require_active_rt[E: Exception](
    ctx: Context | None,
    holder: dict[str, YawRuntime | None],
    exc_cls: type[E],
) -> YawRuntime:
    """Return the active `YawRuntime` or raise `exc_cls('[NOT_READY] ...')`."""
    if (active := resolve_active_rt(ctx, holder)) is None:
        raise exc_cls("[NOT_READY] Daemon runtime is still starting.")
    return active


class YawErrorMiddleware(Middleware):
    """FastMCP middleware translating `YawRuntimeError` into secret-redacted `ToolError`/`ResourceError`."""

    def __init__(self, holder: dict[str, YawRuntime | None]) -> None:
        self._holder = holder

    def _redact(self, ctx: Context | None, msg: str) -> str:
        if (active := resolve_active_rt(ctx, self._holder)) is None:
            return msg
        return redact_secrets(msg, active.config.api_key, active.config.auth_token)

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[Any],
        call_next: CallNext[Any, Any],
    ) -> Any:
        try:
            return await call_next(context)
        except ToolError as exc:
            if isinstance(cause := exc.__cause__, YawRuntimeError):
                raise ToolError(self._redact(context.fastmcp_context, str(cause))) from cause
            raise
        except YawRuntimeError as exc:
            raise ToolError(self._redact(context.fastmcp_context, str(exc))) from exc

    @override
    async def on_read_resource(
        self,
        context: MiddlewareContext[Any],
        call_next: CallNext[Any, Any],
    ) -> Any:
        await self.check_resource_access(context)
        try:
            return await call_next(context)
        except ResourceError as exc:
            if isinstance(cause := exc.__cause__, YawRuntimeError):
                raise ResourceError(self._redact(context.fastmcp_context, str(cause))) from cause
            raise
        except YawRuntimeError as exc:
            raise ResourceError(self._redact(context.fastmcp_context, str(exc))) from exc


def read_optimization_status(active: YawRuntime) -> dict[str, Any] | None:
    """Read and redact `dspy_status.json` optimization status, returning None on I/O or JSON errors."""
    opt_path = active.config.optimization_status_path
    try:
        with opt_path.open("rb") as fh:
            raw = fh.read(_MAX_OPT_STATUS_BYTES + 1)
        if len(raw) > _MAX_OPT_STATUS_BYTES:
            return None
        data = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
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


def status_payload(active: YawRuntime | None) -> dict[str, Any]:
    """Assemble the redacted `/status` and `yaw://status` snapshot payload."""
    if active is None:
        return DaemonStatus(lifecycle="starting", provider_ready=False, sync_state="syncing", pid=os.getpid()).to_dict()
    payload = yrt.snapshot_status(active).to_dict()
    idx = yrt.get_retrieval_index(active)
    payload["wiki_cards"] = sum(1 for p in idx.distinct_paths if p.startswith(WIKI_REL_PREFIX))
    payload["raw_docs"] = sum(1 for p in idx.distinct_paths if p.startswith(RAW_REL_PREFIX))
    if (opt := read_optimization_status(active)) is not None:
        payload["optimization"] = opt
    return payload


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
        return json_resp({"error": "Forbidden"}, status_code=403)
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
        return json_resp(
            {"code": "INVALID_INPUT", "error": f"[INVALID_INPUT] Invalid JSON body: {exc}"}, status_code=400
        )
    if not isinstance(body, dict):
        return json_resp(
            {"code": "INVALID_INPUT", "error": "[INVALID_INPUT] Request body must be a JSON object."}, status_code=400
        )
    if (active := holder["rt"]) is None:
        return json_resp(
            {"code": "NOT_READY", "error": "[NOT_READY] Daemon runtime is still starting."}, status_code=503
        )
    try:
        return json_resp(await handler(active, body))
    except YawRuntimeError as exc:
        return json_resp(
            {"code": exc.code, "error": redact_secrets(str(exc), active.config.api_key, active.config.auth_token)},
            status_code=_RUNTIME_ERROR_STATUS.get(exc.code, 500),
        )


async def _handle_internal_recall(active: YawRuntime, body: dict[str, Any]) -> dict[str, Any]:
    raw_query, raw_top_k, raw_fast = body.get("query"), body.get("top_k"), body.get("fast", False)
    if not isinstance(raw_query, str):
        raise YawRuntimeError("INVALID_INPUT", "query must be a string.")
    if raw_top_k is not None and not is_strict_int(raw_top_k, min_value=1, max_value=MAX_RECALL_TOP_K):
        raise YawRuntimeError("INVALID_INPUT", f"top_k must be None or an integer in 1..{MAX_RECALL_TOP_K}.")
    if not isinstance(raw_fast, bool):
        raise YawRuntimeError("INVALID_INPUT", "fast must be a boolean.")
    return await yrt.arecall_payload(active, raw_query, top_k=raw_top_k, fast=raw_fast)


async def _handle_internal_heal(active: YawRuntime, body: dict[str, Any]) -> dict[str, Any]:
    raw_max_cards = body.get("max_cards", 10)
    if not is_strict_int(raw_max_cards, min_value=1):
        raise YawRuntimeError("INVALID_INPUT", "max_cards must be a positive integer.")
    return await yrt.aheal_stale_wiki(active, max_cards=raw_max_cards)


async def _handle_internal_consolidate(active: YawRuntime, body: dict[str, Any]) -> dict[str, Any]:
    raw_max_cards = body.get("max_cards", 5)
    raw_apply = body.get("apply", False)
    if not is_strict_int(raw_max_cards, min_value=1):
        raise YawRuntimeError("INVALID_INPUT", "max_cards must be a positive integer.")
    if not isinstance(raw_apply, bool):
        raise YawRuntimeError("INVALID_INPUT", "apply must be a boolean.")
    return await yrt.aconsolidate_graph_blindspots(active, max_cards=raw_max_cards, apply=raw_apply)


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


def register_http_routes(
    mcp: FastMCP,
    holder: dict[str, YawRuntime | None],
    ready_evt: asyncio.Event,
    control_token: str | None,
    stop_cb: Callable[[], None] | None,
) -> None:
    """Register `/healthz`, `/readyz`, `/status`, and `/_internal/*` custom HTTP routes on `mcp`."""

    @mcp.custom_route("/healthz", methods=["GET"])
    async def healthz(_request: Request) -> JSONResponse:
        return json_resp({"status": "ok"})

    @mcp.custom_route("/readyz", methods=["GET"])
    async def readyz(request: Request) -> JSONResponse:
        if (wait_val := _parse_wait_param(request)) is None:
            return json_resp({"error": "Invalid wait query parameter."}, status_code=400)
        active = holder["rt"]
        if wait_val > 0.0 and (active is None or yrt.snapshot_status(active).lifecycle == "starting"):
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(ready_evt.wait(), timeout=wait_val)
            active = holder["rt"]
        if active is None:
            return json_resp({"status": "starting"}, status_code=503)
        st = yrt.snapshot_status(active)
        status_str = "stopping" if st.lifecycle == "ready" and not st.provider_ready else st.lifecycle
        return json_resp({"status": status_str}, status_code=200 if status_str == "ready" else 503)

    @mcp.custom_route("/status", methods=["GET"])
    async def status_route(_request: Request) -> JSONResponse:
        return json_resp(status_payload(holder["rt"]))

    @mcp.custom_route("/_internal/stop", methods=["POST"])
    async def internal_stop(request: Request) -> JSONResponse:
        if (denied := _verify_control_token(request, control_token)) is not None:
            return denied
        if stop_cb is not None:
            stop_cb()
        ready_evt.set()
        return json_resp({"status": "stopping"}, headers={"Connection": "close"})

    @mcp.custom_route("/_internal/recall", methods=["POST"])
    async def internal_recall(request: Request) -> JSONResponse:
        return await _dispatch_internal_json(request, holder, control_token, _handle_internal_recall)

    @mcp.custom_route("/_internal/qa", methods=["POST"])
    async def internal_qa(request: Request) -> JSONResponse:
        return await _dispatch_internal_json(request, holder, control_token, _handle_internal_qa)

    @mcp.custom_route("/_internal/heal", methods=["POST"])
    async def internal_heal(request: Request) -> JSONResponse:
        return await _dispatch_internal_json(request, holder, control_token, _handle_internal_heal)

    @mcp.custom_route("/_internal/consolidate", methods=["POST"])
    async def internal_consolidate(request: Request) -> JSONResponse:
        return await _dispatch_internal_json(request, holder, control_token, _handle_internal_consolidate)
