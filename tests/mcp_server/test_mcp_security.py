"""Unmocked integration tests for MCP bind security, Host/Origin 403, Bearer 401, and internal routes."""

from __future__ import annotations

import asyncio
import json
import re
import socket
import threading
import time
from pathlib import Path
from typing import Any

import filelock
import httpx2 as httpx
import numpy as np
import pytest
import uvicorn
from fastmcp import Client

from tests.mcp_server.mcp_support import _cfg, _stop_via_control_token, _wait_http_ready
from tests.wire_replay import free_port, start_wire_replay_server, tool_reply, topic_embed
from yaw.core import YawRuntimeError
from yaw.mcp_server import create_mcp_app, serve_http
from yaw.runtime import (
    control_token_path,
    runtime_lifespan,
)
from yaw.wiki import create_lm


async def _send_route(hc: httpx.AsyncClient, path: str, headers: dict[str, str]) -> httpx.Response:
    if path in ("/mcp", "/_internal/stop", "/_internal/recall", "/_internal/qa"):
        return await hc.post(path, headers=headers)
    return await hc.get(path, headers=headers)


async def _assert_guard_rejections(hc: httpx.AsyncClient) -> None:
    routes = ("/healthz", "/readyz", "/status", "/_internal/stop", "/_internal/recall", "/_internal/qa", "/mcp")
    for bad_host in (
        "evil.example",
        "127.0.0.1.evil.example",
        "0.0.0.0:13306",
        "127.0.0.1:0",
        "127.0.0.1:70000",
        "::1:13306",
        "[::1",
        "[::1]extra",
        "[::1]:abc",
        "[::1]:0",
        "[not-ipv6]:13306",
        "[::]:13306",
        "",
    ):
        for path in routes:
            res = await _send_route(hc, path, {"Host": bad_host})
            assert res.status_code == 403, f"Expected 403 for Host={bad_host!r} on {path}"

    for bad_origin in (
        "null",
        "http://evil.example",
        "http://user:pass@127.0.0.1:13306",
        "http://127.0.0.1:13306/path",
        "http://127.0.0.1:13306?x=1",
        "http://127.0.0.1:13306#frag",
        "file:///tmp",
    ):
        for path in routes:
            res = await _send_route(hc, path, {"Host": "127.0.0.1:13306", "Origin": bad_origin})
            assert res.status_code == 403, f"Expected 403 for Origin={bad_origin!r} on {path}"

    for ok_host, ok_origin in (
        ("127.0.0.1:13306", None),
        ("localhost:13306", "http://localhost:3000"),
        ("[::1]:13306", "https://[::1]:13306"),
    ):
        headers = {"Host": ok_host}
        if ok_origin is not None:
            headers["Origin"] = ok_origin
        assert (await hc.get("/healthz", headers=headers)).status_code == 200


async def _assert_raw_asgi_guard(app: Any) -> None:
    async def _recv() -> dict[str, Any]:
        return {"type": "http.request", "body": b"", "more_body": False}

    for raw_hdrs in (
        [],
        [(b"host", b"127.0.0.1:13306"), (b"host", b"evil.example")],
        [(b"host", b"127.0.0.1:13306"), (b"origin", b"http://localhost"), (b"origin", b"http://evil.example")],
    ):
        captured_status: list[int] = []

        async def _send(msg: dict[str, Any], out: list[int] = captured_status) -> None:
            if msg["type"] == "http.response.start":
                out.append(int(msg["status"]))

        await app(
            {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "GET",
                "scheme": "http",
                "path": "/healthz",
                "raw_path": b"/healthz",
                "query_string": b"",
                "headers": raw_hdrs,
            },
            _recv,
            _send,
        )
        assert captured_status == [403]


def _assert_tcp_raw_guard(port: int) -> None:
    def _send_raw(req: bytes) -> str:
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as s:
            s.sendall(req)
            chunks = []
            while chunk := s.recv(4096):
                chunks.append(chunk)
            return b"".join(chunks).decode("latin1")

    r_ready = httpx.get(f"http://127.0.0.1:{port}/readyz", timeout=2.0)
    assert r_ready.status_code == 200 and r_ready.json() == {"status": "ready"}
    dup_origin_req = (
        b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n"
        b"Origin: http://127.0.0.1\r\nOrigin: http://evil.example\r\nConnection: close\r\n\r\n"
    )
    assert "403" in _send_raw(dup_origin_req).splitlines()[0]
    assert "403" in _send_raw(b"GET /healthz HTTP/1.0\r\nConnection: close\r\n\r\n").splitlines()[0]
    dup_host_status = _send_raw(
        b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nHost: evil.example\r\nConnection: close\r\n\r\n"
    ).splitlines()[0]
    assert ("400" in dup_host_status) or ("403" in dup_host_status)


def test_mcp_server_containment_and_bind_validation(tmp_path: Path) -> None:
    mcp_pkg_dir = Path(__file__).resolve().parents[2] / "yaw" / "mcp_server"
    src = "\n".join(p.read_text(encoding="utf-8") for p in sorted(mcp_pkg_dir.glob("*.py")))
    for retired in ("ThreadPoolExecutor", "yaw-http-stop-watcher", "filelock", "globals().update"):
        assert retired not in src

    for bad_host in ("0.0.0.0", "::", "192.168.1.10", "evil.example", ""):
        bad_cfg = _cfg(tmp_path / "badh", http_host=bad_host)
        with pytest.raises(YawRuntimeError) as exc_h:
            serve_http(bad_cfg)
        assert exc_h.value.code == "INVALID_INPUT"

    with pytest.raises(YawRuntimeError) as exc_cfg_p:
        _cfg(tmp_path / "badp", http_path="mcp")
    assert exc_cfg_p.value.code == "INVALID_INPUT"

    bad_path_cfg = _cfg(tmp_path / "badp")
    object.__setattr__(bad_path_cfg, "http_path", "mcp")
    with pytest.raises(YawRuntimeError) as exc_p:
        serve_http(bad_path_cfg)
    assert exc_p.value.code == "INVALID_INPUT"

    with pytest.raises(YawRuntimeError) as exc_none:
        create_mcp_app()
    assert exc_none.value.code == "INVALID_INPUT"

    bad_factory_cfg = _cfg(tmp_path / "bad_factory", http_host="0.0.0.0")
    assert bad_factory_cfg.corpus_root is not None and bad_factory_cfg.lock_path is not None
    bad_factory_cfg.corpus_root.mkdir(parents=True)
    _, bad_factory_app = create_mcp_app(
        runtime_lifespan_factory=lambda ready_e: runtime_lifespan(
            bad_factory_cfg,
            live=False,
            wait_for_ready=True,
            embed_fn=topic_embed,
            lm=create_lm(bad_factory_cfg),
            ready_evt=ready_e,
        )
    )

    async def _check_bad_factory() -> None:
        with pytest.raises(YawRuntimeError) as exc_factory:
            async with bad_factory_app.lifespan(bad_factory_app):
                pass
        assert exc_factory.value.code == "INVALID_INPUT"

    asyncio.run(_check_bad_factory())
    factory_lock = filelock.FileLock(str(bad_factory_cfg.lock_path), timeout=0)
    factory_lock.acquire(timeout=0)
    factory_lock.release()


def test_mcp_server_tool_and_resource_inventory(apollo_snapshot: Path) -> None:
    cfg = _cfg(apollo_snapshot, wiki_root=apollo_snapshot / "wiki", raw_root=apollo_snapshot / "raw")

    async def _inspect() -> None:
        async with runtime_lifespan(
            cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=create_lm(cfg)
        ) as rt:
            with pytest.raises(YawRuntimeError) as exc_both:
                create_mcp_app(rt=rt, cfg=cfg)
            assert exc_both.value.code == "INVALID_INPUT"

            mcp, _ = create_mcp_app(rt=rt)
            async with Client(mcp) as client:
                tools = await client.list_tools()
                by_name = {t.name: t for t in tools}
                assert set(by_name) == {"recall", "expand_neighbors", "read_chunk", "write"}
                for name, ro_hint in (
                    ("recall", True),
                    ("expand_neighbors", True),
                    ("read_chunk", True),
                    ("write", False),
                ):
                    ann = by_name[name].annotations
                    assert ann is not None
                    assert ann.read_only_hint is ro_hint
                    assert ann.destructive_hint is False
                    assert ann.idempotent_hint is True
                    assert ann.open_world_hint is False
                for name in ("recall", "expand_neighbors", "read_chunk", "write"):
                    props = by_name[name].input_schema.get("properties", {})
                    assert props and all(str(spec.get("description", "")).strip() for spec in props.values())
                assert "query" in by_name["recall"].input_schema.get("properties", {})
                assert "chunk_id" in by_name["expand_neighbors"].input_schema.get("properties", {})
                assert "chunk_id" in by_name["read_chunk"].input_schema.get("properties", {})
                assert {"slug", "title", "body", "target"} <= set(by_name["write"].input_schema.get("properties", {}))

                resources = {str(r.uri): r for r in await client.list_resources()}
                assert set(resources) == {"yaw://status", "yaw://wiki"}
                assert resources["yaw://status"].mime_type == "application/json"
                assert resources["yaw://wiki"].mime_type == "application/json"

                templates = {str(t.uri_template): t for t in await client.list_resource_templates()}
                assert set(templates) == {"yaw://wiki/{slug*}", "yaw://chunk/{chunk_id}"}
                assert templates["yaw://wiki/{slug*}"].mime_type == "text/markdown"
                assert templates["yaw://chunk/{chunk_id}"].mime_type == "application/json"

                instr = client.instructions or ""
                for token in (
                    "recall",
                    "expand_neighbors",
                    "read_chunk",
                    "write",
                    "yaw://status",
                    "yaw://wiki",
                    "yaw://wiki/{slug*}",
                    "yaw://chunk/{chunk_id}",
                    "card_queued",
                    "scout: queued",
                    "stale",
                    "yaw qa",
                ):
                    assert token in instr
            async with Client(mcp, mode="legacy") as legacy:
                assert legacy.initialize_result is not None
                assert legacy.initialize_result.instructions == instr

    asyncio.run(_inspect())


def _build_deferred_probe_app(
    cfg: Any,
    probe_started: threading.Event,
    release_probe: threading.Event,
    holder: dict[str, Any],
) -> Any:
    def deferred_embed(texts: list[str]) -> np.ndarray:
        if any("Apollo 11" in t for t in texts):
            probe_started.set()
            assert release_probe.wait(timeout=5.0)
        return topic_embed(texts)

    def _lifespan_factory(ready_e: asyncio.Event) -> Any:
        cm = runtime_lifespan(
            cfg, live=True, wait_for_ready=False, embed_fn=deferred_embed, lm=create_lm(cfg), ready_evt=ready_e
        )

        class _Capture:
            async def __aenter__(self) -> Any:
                holder["rt"] = await cm.__aenter__()
                return holder["rt"]

            async def __aexit__(self, *exc: Any) -> Any:
                return await cm.__aexit__(*exc)

        return _Capture()

    _, app = create_mcp_app(
        runtime_lifespan_factory=_lifespan_factory,
        http_path=cfg.http_path,
        control_token="secret-ctrl-tok",
    )
    return app


def test_predispatch_host_origin_guard_and_health_readiness_lifecycle(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    assert cfg.corpus_root is not None and cfg.lock_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "init.md").write_text("# Init Note\nApollo 11 landed smoothly.\n", encoding="utf-8")

    probe_started = threading.Event()
    release_probe = threading.Event()
    holder: dict[str, Any] = {}
    app = _build_deferred_probe_app(cfg, probe_started, release_probe, holder)

    async def _check_asgi() -> None:
        async with app.lifespan(app):
            assert await asyncio.to_thread(probe_started.wait, 5.0)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:13306") as hc:
                assert (await hc.get("/healthz")).json() == {"status": "ok"}
                rz0 = await hc.get("/readyz")
                assert rz0.status_code == 503 and rz0.json()["status"] == "starting"
                for bad_wait in ("nan", "inf", "-1", "abc"):
                    assert (await hc.get(f"/readyz?wait={bad_wait}")).status_code == 400
                st0 = await hc.get("/status")
                assert st0.status_code == 200 and st0.json()["lifecycle"] == "starting"

                await _assert_guard_rejections(hc)
                release_probe.set()
                rz1 = await hc.get("/readyz?wait=10")
                assert rz1.status_code == 200 and rz1.json() == {"status": "ready"}

                holder["rt"].stop_event.set()
                rz_stop_evt = await hc.get("/readyz")
                assert rz_stop_evt.status_code == 503 and rz_stop_evt.json() == {"status": "stopping"}
                holder["rt"].lifecycle = "stopping"
                rz_stop = await hc.get("/readyz")
                assert rz_stop.status_code == 503 and rz_stop.json() == {"status": "stopping"}
            await _assert_raw_asgi_guard(app)

    try:
        asyncio.run(_check_asgi())
    finally:
        release_probe.set()

    lock = filelock.FileLock(str(cfg.lock_path), timeout=0)
    lock.acquire(timeout=0)
    lock.release()


def test_predispatch_internal_routes_unready_and_shutdown_guards(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path / "internal_states")
    assert cfg.corpus_root is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "init.md").write_text("# Init Note\nApollo 11 landed smoothly.\n", encoding="utf-8")

    probe_started = threading.Event()
    release_probe = threading.Event()
    holder: dict[str, Any] = {}
    app = _build_deferred_probe_app(cfg, probe_started, release_probe, holder)

    async def _check_internal() -> None:
        async with app.lifespan(app):
            assert await asyncio.to_thread(probe_started.wait, 5.0)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:13306") as hc:
                for internal_path in ("/_internal/stop", "/_internal/recall", "/_internal/qa"):
                    assert (await hc.post(internal_path)).status_code == 403
                    assert (await hc.post(internal_path, headers={"X-Yaw-Control-Token": "wrong"})).status_code == 403
                auth_hdr = {"X-Yaw-Control-Token": "secret-ctrl-tok"}
                bad_json_rec = await hc.post("/_internal/recall", headers=auth_hdr, content=b"{bad")
                assert bad_json_rec.status_code == 400 and bad_json_rec.json()["code"] == "INVALID_INPUT"
                bad_list_qa = await hc.post("/_internal/qa", headers=auth_hdr, json=["not-an-object"])
                assert bad_list_qa.status_code == 400 and bad_list_qa.json()["code"] == "INVALID_INPUT"
                nr_rec = await hc.post("/_internal/recall", headers=auth_hdr, json={"query": "Apollo"})
                assert nr_rec.status_code == 503 and nr_rec.json()["code"] == "NOT_READY"
                nr_qa = await hc.post("/_internal/qa", headers=auth_hdr, json={"question": "Who?"})
                assert nr_qa.status_code == 503 and nr_qa.json()["code"] == "NOT_READY"

                release_probe.set()
                rz1 = await hc.get("/readyz?wait=10")
                assert rz1.status_code == 200
                holder["rt"].lifecycle = "starting"
                starting_rec = await hc.post("/_internal/recall", headers=auth_hdr, json={"query": "Apollo"})
                assert starting_rec.status_code == 503 and starting_rec.json()["code"] == "NOT_READY"
                holder["rt"].lifecycle = "stopping"
                holder["rt"].stop_event.set()
                sd_qa = await hc.post("/_internal/qa", headers=auth_hdr, json={"question": "Who?"})
                assert sd_qa.status_code == 503 and sd_qa.json()["code"] == "SHUTTING_DOWN"

    try:
        asyncio.run(_check_internal())
    finally:
        release_probe.set()


def test_predispatch_tcp_raw_guard(apollo_snapshot: Path) -> None:
    empty_cfg = _cfg(apollo_snapshot, wiki_root=apollo_snapshot / "wiki", raw_root=apollo_snapshot / "raw")

    async def _check_tcp_guard() -> None:
        async with runtime_lifespan(
            empty_cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=create_lm(empty_cfg)
        ) as rt_empty:
            _, tcp_app = create_mcp_app(rt=rt_empty)
            port = free_port()
            srv = uvicorn.Server(uvicorn.Config(tcp_app, host="127.0.0.1", port=port, log_level="error", lifespan="on"))
            t = threading.Thread(target=srv.run, daemon=True)
            t.start()
            try:
                while not srv.started:
                    await asyncio.sleep(0.02)
                await asyncio.to_thread(_assert_tcp_raw_guard, port)
            finally:
                srv.should_exit = True
                t.join(timeout=5.0)

    asyncio.run(_check_tcp_guard())


def test_container_non_loopback_auth_gating_host_origin_and_bearer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, apollo_snapshot: Path
) -> None:
    from fastmcp.client.transports import StreamableHttpTransport

    monkeypatch.delenv("YAW_AUTH_TOKEN", raising=False)

    # 1. Missing either auth_token or allowed_hosts rejects non-loopback bind
    for kwargs in (
        {"http_host": "0.0.0.0", "auth_token": "tok-only"},
        {"http_host": "0.0.0.0", "allowed_hosts": ("yaw:13306",)},
        {"http_host": "::", "auth_token": "   ", "allowed_hosts": ("yaw:13306",)},
        {"http_host": "0.0.0.0", "auth_token": "tok-ok", "allowed_hosts": ("*",)},
        {"http_host": "0.0.0.0", "auth_token": "tok-ok", "allowed_hosts": ("http://yaw:13306",)},
    ):
        bad_cfg = _cfg(tmp_path / "bad_nlb", **kwargs)
        with pytest.raises(YawRuntimeError) as exc_bad:
            serve_http(bad_cfg)
        assert exc_bad.value.code == "INVALID_INPUT"
        with pytest.raises(YawRuntimeError) as exc_app:
            create_mcp_app(cfg=bad_cfg)
        assert exc_app.value.code == "INVALID_INPUT"

    # 2. YAW_AUTH_TOKEN env fallback + allowed_hosts unlocks 0.0.0.0 and enforces Host/Origin/Bearer
    monkeypatch.setenv("YAW_AUTH_TOKEN", "container-secret-token-42")
    cfg = _cfg(
        apollo_snapshot,
        wiki_root=apollo_snapshot / "wiki",
        raw_root=apollo_snapshot / "raw",
        http_host="0.0.0.0",
        allowed_hosts=("yaw:13306", "localhost:13306"),
        qa_model="",
    )

    async def _check_asgi_and_mcp() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
            _, app = create_mcp_app(rt=rt, control_token="ctrl-nlb")
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://yaw:13306") as hc:
                # /healthz & /readyz allow configured allowed_hosts and loopback without bearer
                assert (await hc.get("/healthz", headers={"Host": "yaw:13306"})).status_code == 200
                assert (await hc.get("/healthz", headers={"Host": "127.0.0.1:13306"})).status_code == 200
                assert (
                    await hc.get("/healthz", headers={"Host": "yaw:13306", "Origin": "http://yaw:13306"})
                ).status_code == 200
                assert (await hc.get("/readyz", headers={"Host": "yaw:13306"})).status_code in (200, 503)

                # On non-loopback binds, /status requires Bearer auth (401 without, 200 with)
                r_status_unauth = await hc.get("/status", headers={"Host": "yaw:13306"})
                assert r_status_unauth.status_code == 401
                assert r_status_unauth.headers.get("www-authenticate") == "Bearer"
                assert (
                    await hc.get(
                        "/status",
                        headers={"Host": "yaw:13306", "Authorization": "Bearer wrong-token"},
                    )
                ).status_code == 401
                r_status_ok = await hc.get(
                    "/status",
                    headers={"Host": "yaw:13306", "Authorization": "Bearer container-secret-token-42"},
                )
                assert r_status_ok.status_code == 200
                assert r_status_ok.json()["lifecycle"] == "ready"

                # Unknown or mismatched Host/Origin -> 403 Forbidden
                for bad_host in ("evil.example", "yaw:9999", "0.0.0.0:13306", "other:13306"):
                    assert (await hc.get("/healthz", headers={"Host": bad_host})).status_code == 403
                    assert (await hc.post("/mcp", headers={"Host": bad_host})).status_code == 403
                assert (
                    await hc.get("/healthz", headers={"Host": "yaw:13306", "Origin": "http://evil.example"})
                ).status_code == 403

                # /mcp requires constant-time Bearer token (401 on missing, wrong, malformed, duplicate)
                init_body = {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {},
                        "clientInfo": {"name": "test", "version": "1.0"},
                    },
                }
                for bad_auth_hdrs in (
                    [("host", "yaw:13306")],
                    [("host", "yaw:13306"), ("authorization", "Basic dXNlcjpwYXNz")],
                    [("host", "yaw:13306"), ("authorization", "Bearer ")],
                    [("host", "yaw:13306"), ("authorization", "Bearer wrong-token")],
                    [
                        ("host", "yaw:13306"),
                        ("authorization", "Bearer container-secret-token-42"),
                        ("authorization", "Bearer wrong"),
                    ],
                ):
                    r_unauth = await hc.post("/mcp", headers=bad_auth_hdrs, json=init_body)
                    assert r_unauth.status_code == 401
                    assert r_unauth.headers.get("www-authenticate") == "Bearer"

            # Full FastMCP StreamableHttpTransport over real TCP uvicorn bound on 0.0.0.0
            srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=cfg.http_port, log_level="error"))
            t_srv = threading.Thread(target=srv.run, daemon=True)
            t_srv.start()
            try:
                deadline = time.monotonic() + 10.0
                while not srv.started and time.monotonic() < deadline:
                    await asyncio.sleep(0.02)
                assert srv.started
                transport = StreamableHttpTransport(
                    url=f"http://localhost:{cfg.http_port}/mcp",
                    headers={"Authorization": "Bearer container-secret-token-42"},
                )
                async with Client(transport) as client:
                    res = await client.call_tool("recall", {"query": "Apollo 11", "top_k": 1, "fast": True})
                    assert res.data["results"]
                    assert res.data["results"][0]["source"]["title"] == "Apollo 11"
            finally:
                srv.should_exit = True
                t_srv.join(timeout=5.0)

    asyncio.run(_check_asgi_and_mcp())

    # On loopback binds with auth_token set, /status stays unauthenticated while /mcp requires Bearer
    loop_cfg = _cfg(
        apollo_snapshot,
        wiki_root=apollo_snapshot / "wiki",
        raw_root=apollo_snapshot / "raw",
        http_host="127.0.0.1",
        auth_token="loopback-secret-tok",
        qa_model="",
    )

    async def _check_loopback_status() -> None:
        async with runtime_lifespan(loop_cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
            _, app = create_mcp_app(rt=rt)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:13306"
            ) as hc:
                assert (await hc.get("/status")).status_code == 200
                assert (
                    await hc.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize"})
                ).status_code == 401

    asyncio.run(_check_loopback_status())


def test_root_mount_auth_exempts_operational_and_internal_routes(apollo_snapshot: Path) -> None:
    cfg = _cfg(
        apollo_snapshot,
        wiki_root=apollo_snapshot / "wiki",
        raw_root=apollo_snapshot / "raw",
        http_path="/",
        auth_token="secret-mcp-tok",
        qa_model="",
    )

    async def _run() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
            _, app = create_mcp_app(rt=rt, http_path="/", control_token="ctrl-tok")
            transport = httpx.ASGITransport(app=app)
            async with (
                app.lifespan(app),
                httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:13306") as hc,
            ):
                assert (await hc.get("/healthz")).status_code == 200
                assert (await hc.get("/readyz")).status_code == 200
                assert (await hc.get("/status")).status_code == 200
                r_int = await hc.post(
                    "/_internal/recall",
                    headers={"X-Yaw-Control-Token": "ctrl-tok"},
                    json={"query": "Apollo 11"},
                )
                assert r_int.status_code == 200 and r_int.json()["results"]
                assert (await hc.post("/", json={"jsonrpc": "2.0", "id": 1, "method": "initialize"})).status_code == 401
                r_mcp = await hc.post(
                    "/",
                    headers={
                        "Authorization": "Bearer secret-mcp-tok",
                        "Accept": "application/json, text/event-stream",
                    },
                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                )
                assert r_mcp.status_code != 401

    asyncio.run(_run())


def _apollo_chat_responder(_turn: int, payload: dict[str, Any]) -> tuple[int, str | dict[str, Any]]:
    msgs = payload.get("messages", [])
    blob = json.dumps(msgs)
    has_tool_obs = any(m.get("role") == "tool" for m in msgs)
    cids = [int(m) for m in re.findall(r"\[chunk_id=(\d+)\]", blob)]
    if not has_tool_obs or not cids:
        return 200, tool_reply("Search", [{"name": "search_passages", "args": {"query": "Apollo 11"}}])
    return 200, tool_reply("Submit", [{"name": "submit", "args": {"answer": f"Neil Armstrong [chunk_id={cids[0]}]"}}])


def test_internal_recall_and_qa_auth_and_error_mappings(tmp_path: Path) -> None:
    secret_key = "super-secret-internal-route-key"
    stub_srv, state = start_wire_replay_server(chat_responder=_apollo_chat_responder)
    try:
        empty_cfg = _cfg(tmp_path / "empty_internal", base_url=state["base_url"], api_key=secret_key, qa_model="")
        assert empty_cfg.corpus_root is not None
        empty_cfg.corpus_root.mkdir(parents=True)

        async def _check_error_mappings() -> None:
            async with runtime_lifespan(
                empty_cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None
            ) as rt_empty:
                _, app_empty = create_mcp_app(rt=rt_empty, control_token="tok-empty")
                auth = {"X-Yaw-Control-Token": "tok-empty"}
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app_empty), base_url="http://127.0.0.1:13306"
                ) as hc:
                    assert (await hc.post("/_internal/recall", json={"query": "x"})).status_code == 403
                    assert (
                        await hc.post(
                            "/_internal/qa",
                            headers=[("X-Yaw-Control-Token", "tok-empty"), ("X-Yaw-Control-Token", "tok-empty")],
                            json={"question": "x"},
                        )
                    ).status_code == 403

                    r_empty_rec = await hc.post("/_internal/recall", headers=auth, json={"query": "Apollo"})
                    assert r_empty_rec.status_code == 200 and r_empty_rec.json() == {"results": []}

                    r_no_lm = await hc.post("/_internal/qa", headers=auth, json={"question": "Who?"})
                    assert r_no_lm.status_code == 409 and r_no_lm.json()["code"] == "MODEL_ERROR"
                    assert secret_key not in r_no_lm.text

                    for bad_body in (
                        {"query": 123},
                        {"query": "   "},
                        {"query": "ok", "top_k": 21},
                        {"query": "ok", "top_k": True},
                    ):
                        r_bad = await hc.post("/_internal/recall", headers=auth, json=bad_body)
                        assert r_bad.status_code == 400 and r_bad.json()["code"] == "INVALID_INPUT"
                    for bad_qa in ({"question": 123}, {"question": "   "}):
                        r_bad_q = await hc.post("/_internal/qa", headers=auth, json=bad_qa)
                        assert r_bad_q.status_code == 400 and r_bad_q.json()["code"] == "INVALID_INPUT"

                    lm_cfg = _cfg(tmp_path / "empty_internal", base_url=state["base_url"], api_key=secret_key)
                    rt_empty.lm = create_lm(lm_cfg)
                    r_empty_qa = await hc.post("/_internal/qa", headers=auth, json={"question": "Who?"})
                    assert r_empty_qa.status_code == 400 and r_empty_qa.json()["code"] == "EMPTY_INDEX"

        asyncio.run(_check_error_mappings())
    finally:
        stub_srv.shutdown()
        stub_srv.server_close()


def test_internal_recall_and_qa_live_serve_http_roundtrip(tmp_path: Path) -> None:
    secret_key = "super-secret-internal-route-key"
    stub_srv, state = start_wire_replay_server(chat_responder=_apollo_chat_responder)
    try:
        live_port = free_port()
        live_cfg = _cfg(
            tmp_path / "live_internal",
            http_port=live_port,
            base_url=state["base_url"],
            api_key=secret_key,
            queue_maxsize=1,
        )
        assert live_cfg.corpus_root is not None
        live_cfg.corpus_root.mkdir(parents=True)
        apollo_md = live_cfg.corpus_root / "apollo.md"
        apollo_md.write_text(
            "# Apollo 11\nNeil Armstrong commanded Apollo 11 on the lunar surface.\n",
            encoding="utf-8",
        )

        srv_errors: list[BaseException] = []
        t_srv = threading.Thread(target=lambda: serve_http(live_cfg), daemon=True)
        t_srv.start()
        try:
            _wait_http_ready(live_port, srv_errors)
            tok = control_token_path(live_cfg).read_text(encoding="ascii").strip()
            headers = {"X-Yaw-Control-Token": tok}

            async def _check_live() -> None:
                async with Client(f"http://127.0.0.1:{live_port}/mcp") as client:
                    tools = {t.name for t in await client.list_tools()}
                    assert tools == {"recall", "expand_neighbors", "read_chunk", "write"}
                    resources = {str(r.uri) for r in await client.list_resources()}
                    assert resources == {"yaw://status", "yaw://wiki"}

                async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{live_port}") as hc:
                    r_rec = await hc.post("/_internal/recall", headers=headers, json={"query": "Apollo 11", "top_k": 2})
                    assert r_rec.status_code == 200
                    rec_data = r_rec.json()
                    assert rec_data["results"] and rec_data["results"][0]["source"]["title"] == "Apollo 11"

                    r_qa = await hc.post(
                        "/_internal/qa", headers=headers, json={"question": "Who commanded Apollo 11?"}
                    )
                    assert r_qa.status_code == 200
                    qa_data = r_qa.json()
                    assert qa_data["question"] == "Who commanded Apollo 11?"
                    assert "Neil Armstrong" in qa_data["answer"]
                    assert qa_data["turns"] >= 1
                    assert len(qa_data["citations"]) == 1
                    assert qa_data["citations"][0]["source"]["rel_posix_path"] == "apollo.md"

            asyncio.run(_check_live())
            assert _stop_via_control_token(live_cfg).status_code == 200
            t_srv.join(timeout=10.0)
            assert not t_srv.is_alive() and srv_errors == []
        finally:
            if t_srv.is_alive() and control_token_path(live_cfg).is_file():
                _stop_via_control_token(live_cfg)
                t_srv.join(timeout=5.0)
    finally:
        stub_srv.shutdown()
        stub_srv.server_close()


def test_internal_routes_busy_and_consistency_error_mappings(tmp_path: Path) -> None:
    secret_key = "super-secret-internal-route-key"
    gate_embed = threading.Event()
    gate_embed.set()
    stub_srv, state = start_wire_replay_server(chat_responder=_apollo_chat_responder)
    try:
        busy_cfg = _cfg(tmp_path / "busy_internal", base_url=state["base_url"], api_key=secret_key, queue_maxsize=1)
        assert busy_cfg.corpus_root is not None
        busy_cfg.corpus_root.mkdir(parents=True)
        drift_md = busy_cfg.corpus_root / "apollo.md"
        drift_md.write_text("# Apollo 11\nNeil Armstrong commanded Apollo 11.\n", encoding="utf-8")

        def gated_embed(texts: list[str]) -> np.ndarray:
            if any("busy_probe" in t for t in texts):
                gate_embed.wait(timeout=5.0)
            return topic_embed(texts)

        async def _check_busy_and_consistency() -> None:
            async with runtime_lifespan(
                busy_cfg, live=False, wait_for_ready=True, embed_fn=gated_embed, lm=create_lm(busy_cfg)
            ) as rt_busy:
                _, app_busy = create_mcp_app(rt=rt_busy, control_token="tok-busy")
                auth = {"X-Yaw-Control-Token": "tok-busy"}
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app_busy), base_url="http://127.0.0.1:13306"
                ) as hc:
                    gate_embed.clear()
                    held_task = asyncio.create_task(
                        hc.post("/_internal/recall", headers=auth, json={"query": "busy_probe"})
                    )
                    await asyncio.sleep(0.1)
                    try:
                        r_busy = await hc.post("/_internal/recall", headers=auth, json={"query": "second"})
                        assert r_busy.status_code == 409 and r_busy.json()["code"] == "BUSY"
                    finally:
                        gate_embed.set()
                        assert (await held_task).status_code == 200

                    drift_md.write_text("# Apollo 11\nDrifted text on disk.\n", encoding="utf-8")
                    r_cons = await hc.post("/_internal/qa", headers=auth, json={"question": "Who commanded Apollo 11?"})
                    assert r_cons.status_code == 409 and r_cons.json()["code"] == "CONSISTENCY_ERROR"

        asyncio.run(_check_busy_and_consistency())
    finally:
        gate_embed.set()
        stub_srv.shutdown()
        stub_srv.server_close()
