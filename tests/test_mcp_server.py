"""Unmocked integration tests for FastMCP Streamable HTTP adapter, loopback guards, and U3 lifespan contracts."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import socket
import threading
import time
from pathlib import Path
from typing import Any, override

import filelock
import httpx2 as httpx
import numpy as np
import pytest
import uvicorn
from fastmcp import Client
from fastmcp.exceptions import ResourceError, ToolError
from mcp.shared.exceptions import MCPError

from tests.wire_replay import free_port, make_test_config, start_wire_replay_server, tool_reply, topic_embed
from yaw.core import ChunkPointer, HydratedPassage, YawConfig, YawRuntimeError
from yaw.mcp_server import create_mcp_app, serve_http
from yaw.pipeline import open_managed_db, reconcile_index_tables
from yaw.runtime import (
    build_recall_payload,
    control_token_path,
    format_recall_text,
    runtime_lifespan,
    sync_embed_concurrency_limit,
)
from yaw.wiki import create_lm


def _cfg(root: Path, **overrides: Any) -> YawConfig:
    defaults: dict[str, Any] = {"chunk_size": 140, "chunk_overlap": 20, "min_chunk_size": 20}
    defaults.update(overrides)
    return make_test_config(root, **defaults)


async def _read_text_resource(client: Client[Any], uri: str) -> str:
    items = await client.read_resource(uri)
    assert len(items) == 1
    return str(getattr(items[0], "text", ""))


async def _read_json_resource(client: Client[Any], uri: str) -> Any:
    return json.loads(await _read_text_resource(client, uri))


def _stop_via_control_token(cfg: YawConfig, *, base_host: str = "127.0.0.1") -> httpx.Response:
    tok_path = control_token_path(cfg)
    assert tok_path.is_file()
    token = tok_path.read_text(encoding="ascii").strip()
    return httpx.post(
        f"http://{base_host}:{cfg.http_port}/_internal/stop",
        headers={"X-Yaw-Control-Token": token},
        timeout=5.0,
    )


def _wait_http_ready(port: int, srv_errors: list[BaseException], *, host: str = "127.0.0.1") -> None:
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        try:
            r = httpx.get(f"http://{host}:{port}/readyz", timeout=1.0)
            if r.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.05)
    pytest.fail(f"serve_http did not become ready; errors={srv_errors}")


def test_mcp_server_containment_bind_validation_and_tool_inventory(tmp_path: Path) -> None:
    mcp_path = Path(__file__).resolve().parent.parent / "yaw" / "mcp_server.py"
    src = mcp_path.read_text(encoding="utf-8")
    for retired in ("ThreadPoolExecutor", "yaw-http-stop-watcher", "filelock"):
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

    cfg = _cfg(tmp_path / "ok")
    assert cfg.corpus_root is not None
    cfg.corpus_root.mkdir(parents=True)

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


def test_predispatch_host_origin_guard_and_health_readiness_lifecycle(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    assert cfg.corpus_root is not None and cfg.lock_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "init.md").write_text("# Init Note\nApollo 11 landed smoothly.\n", encoding="utf-8")

    probe_started = threading.Event()
    release_probe = threading.Event()
    holder: dict[str, Any] = {}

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
                assert rz1.status_code == 200 and rz1.json() == {"status": "ready"}
                holder["rt"].lifecycle = "starting"
                starting_rec = await hc.post("/_internal/recall", headers=auth_hdr, json={"query": "Apollo"})
                assert starting_rec.status_code == 503 and starting_rec.json()["code"] == "NOT_READY"
                holder["rt"].lifecycle = "ready"
                holder["rt"].stop_event.set()
                rz_stop_evt = await hc.get("/readyz")
                assert rz_stop_evt.status_code == 503 and rz_stop_evt.json() == {"status": "stopping"}
                holder["rt"].lifecycle = "stopping"
                rz_stop = await hc.get("/readyz")
                assert rz_stop.status_code == 503 and rz_stop.json() == {"status": "stopping"}
                sd_qa = await hc.post("/_internal/qa", headers=auth_hdr, json={"question": "Who?"})
                assert sd_qa.status_code == 503 and sd_qa.json()["code"] == "SHUTTING_DOWN"
            await _assert_raw_asgi_guard(app)

    try:
        asyncio.run(_check_asgi())
    finally:
        release_probe.set()

    lock = filelock.FileLock(str(cfg.lock_path), timeout=0)
    lock.acquire(timeout=0)
    lock.release()

    empty_cfg = _cfg(tmp_path / "empty_tcp")
    assert empty_cfg.corpus_root is not None
    empty_cfg.corpus_root.mkdir(parents=True)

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


def _assert_mcp_recall_tool_result(rec_res: Any, *, expected_text: str | None = None) -> dict[str, Any]:
    rec = rec_res.structured_content
    assert rec is not None and rec_res.data == rec
    assert len(rec_res.content) == 1
    rec_text = getattr(rec_res.content[0], "text", "")
    assert rec_text == format_recall_text(rec)
    if expected_text is not None:
        assert rec_text == expected_text
    assert "query" not in rec and "top_k" not in rec
    return rec


async def _assert_mcp_happy_tools_and_resources(client: Client[Any], secret_key: str) -> tuple[int, int]:
    rec_res = await client.call_tool("recall", {"query": "orbital booster", "top_k": 2})
    rec = _assert_mcp_recall_tool_result(rec_res)
    assert isinstance(rec["log_bf"], float) and isinstance(rec["coverage"], float)
    results = rec["results"]
    assert len(results) == 2
    assert any(r["source"]["rel_posix_path"] == "multi.json" for r in results)
    assert len({r["chunk_id"] for r in results}) == 2
    for rank_i, item in enumerate(results, start=1):
        assert item["rank"] == rank_i
        assert type(item["chunk_id"]) is int
        assert isinstance(item["score"], float)
        assert "stale" not in item and "stale_on_disk" not in item
        assert item["content_hash"] == f"sha256:{hashlib.sha256(item['text'].encode('utf-8')).hexdigest()}"
        expected_source_keys = {"rel_posix_path", "start_line", "end_line"}
        if item["source"]["rel_posix_path"].endswith(".md"):
            expected_source_keys.add("title")
        assert set(item["source"]) == expected_source_keys
        if item["source"]["rel_posix_path"].endswith(".md"):
            assert item["source"]["title"] in {"Apollo 11 Mission", "Booster Backup"}

    apollo_rec = _assert_mcp_recall_tool_result(await client.call_tool("recall", {"query": "Apollo 11 commander"}))
    alpha_cid = next(int(r["chunk_id"]) for r in apollo_rec["results"] if r["source"]["rel_posix_path"] == "alpha.md")
    first_cid = int(results[0]["chunk_id"])

    read_res = _assert_mcp_recall_tool_result(await client.call_tool("read_chunk", {"chunk_id": alpha_cid}))
    assert len(read_res["results"]) == 1 and read_res["results"][0]["chunk_id"] == alpha_cid
    exp_res = _assert_mcp_recall_tool_result(await client.call_tool("expand_neighbors", {"chunk_id": first_cid}))
    assert isinstance(exp_res["results"], list)

    st = await _read_json_resource(client, "yaw://status")
    assert st["lifecycle"] == "ready" and st["num_chunks"] >= 7
    assert st["wiki_cards"] == 0 and "optimization" not in st
    assert secret_key not in json.dumps(st)
    chunk_res = await _read_json_resource(client, f"yaw://chunk/{alpha_cid}")
    assert chunk_res["results"][0]["chunk_id"] == alpha_cid

    long_q = "orbital booster " * 80
    assert len(long_q.encode("utf-8")) > 1024
    long_rec = (await client.call_tool("recall", {"query": long_q, "top_k": 2})).data
    assert len(long_rec["results"]) == 2
    return first_cid, alpha_cid


async def _assert_mcp_bad_inputs(client: Client[Any]) -> None:
    bad_calls = (
        ("recall", {"query": "ok", "top_k": True}),
        ("recall", {"query": "ok", "top_k": False}),
        ("recall", {"query": "ok", "top_k": "5"}),
        ("recall", {"query": "ok", "top_k": 5.0}),
        ("recall", {"query": "ok", "top_k": 0}),
        ("recall", {"query": "ok", "top_k": 21}),
        ("recall", {"query": ""}),
        ("recall", {"query": 123}),
        ("recall", {"query": "ok", "extra": 1}),
        ("expand_neighbors", {"chunk_id": 0}),
        ("expand_neighbors", {"chunk_id": -1}),
        ("expand_neighbors", {"chunk_id": True}),
        ("expand_neighbors", {"chunk_id": 1, "top_k": 21}),
        ("read_chunk", {"chunk_id": 0}),
        ("read_chunk", {"chunk_id": -1}),
        ("read_chunk", {"chunk_id": "1"}),
        ("write", {"slug": "", "title": "T", "body": "B"}),
        ("write", {"slug": "ok", "title": "", "body": "B"}),
        ("write", {"slug": "ok", "title": "T", "body": ""}),
        ("write", {"slug": "ok", "title": "T", "body": "B", "kind": ""}),
        ("write", {"slug": "ok", "title": "T", "body": "B", "target": "other"}),
        ("write", {"slug": "ok", "title": "T", "body": "B", "source_chunk_ids": [0]}),
        ("write", {"slug": "ok", "title": "T", "body": "B", "source_chunk_ids": [-1]}),
        ("write", {"slug": "ok", "title": "T", "body": "B", "source_chunk_ids": [True]}),
    )
    for tool_name, bad_args in bad_calls:
        with pytest.raises(ToolError):
            await client.call_tool(tool_name, bad_args)

    ws_calls = (
        ("recall", {"query": "   "}),
        ("expand_neighbors", {"chunk_id": 999999}),
        ("read_chunk", {"chunk_id": 999999}),
        ("write", {"slug": "../escape", "title": "T", "body": "B"}),
        ("write", {"slug": "ok-slug", "title": "   ", "body": "B"}),
        ("write", {"slug": "raw-src", "title": "T", "body": "B", "target": "raw", "source_chunk_ids": [1]}),
    )
    for tool_name, ws_args in ws_calls:
        with pytest.raises(ToolError) as exc_ws:
            await client.call_tool(tool_name, ws_args)
        assert str(exc_ws.value).startswith("[INVALID_INPUT]")

    for bad_uri in (
        "yaw://chunk/abc",
        "yaw://chunk/0",
        "yaw://chunk/-1",
        "yaw://chunk/00",
        "yaw://chunk/01",
        "yaw://chunk/999999",
        "yaw://wiki/missing-card",
    ):
        with pytest.raises((ResourceError, MCPError)):
            await client.read_resource(bad_uri)


async def _assert_mcp_not_ready_and_busy(client: Client[Any], rt: Any, gate_embed: threading.Event) -> None:
    rt.lifecycle = "starting"
    try:
        with pytest.raises(ToolError) as exc_prec:
            await client.call_tool("recall", {"query": "   "})
        assert str(exc_prec.value).startswith("[INVALID_INPUT]")

        for tool_name, bad_args in (
            ("expand_neighbors", {"chunk_id": 0}),
            ("expand_neighbors", {"chunk_id": -1}),
            ("read_chunk", {"chunk_id": 0}),
            ("read_chunk", {"chunk_id": -1}),
            ("write", {"slug": "card", "title": "Card", "body": "Body", "source_chunk_ids": [0]}),
        ):
            with pytest.raises(ToolError) as exc_bad_id:
                await client.call_tool(tool_name, bad_args)
            assert not str(exc_bad_id.value).startswith("[NOT_READY]")

        for bad_uri in ("yaw://chunk/0", "yaw://chunk/-1", "yaw://chunk/00"):
            with pytest.raises((ResourceError, MCPError)) as exc_bad_res:
                await client.read_resource(bad_uri)
            assert "[INVALID_INPUT]" in str(exc_bad_res.value)

        st_starting = await _read_json_resource(client, "yaw://status")
        assert st_starting["lifecycle"] == "starting"

        for tool_name, args in (
            ("recall", {"query": "valid"}),
            ("expand_neighbors", {"chunk_id": 1}),
            ("read_chunk", {"chunk_id": 1}),
            ("write", {"slug": "not-ready", "title": "Title", "body": "Body."}),
        ):
            with pytest.raises(ToolError) as exc_nr:
                await client.call_tool(tool_name, args)
            assert str(exc_nr.value).startswith("[NOT_READY]")
    finally:
        rt.lifecycle = "ready"

    gate_embed.clear()
    busy_task = asyncio.create_task(client.call_tool("recall", {"query": "busy_probe"}))
    await asyncio.sleep(0.1)
    try:
        with pytest.raises(ToolError) as exc_busy:
            await client.call_tool("recall", {"query": "second caller"})
        assert str(exc_busy.value).startswith("[BUSY]")
    finally:
        gate_embed.set()
        await busy_task


async def _assert_mcp_staleness_and_shutdown(client: Client[Any], rt: Any, alpha_file: Path, alpha_cid: int) -> None:
    alpha_file.write_text("# Altered\nDisk text changed after indexing.\n", encoding="utf-8")
    stale_call = await client.call_tool("recall", {"query": "Apollo 11 commander", "top_k": 3})
    stale_rec = _assert_mcp_recall_tool_result(stale_call)
    alpha_hits = [r for r in stale_rec["results"] if r["source"]["rel_posix_path"] == "alpha.md"]
    assert alpha_hits and alpha_hits[0].get("stale") is True and alpha_hits[0]["text"] == ""
    assert "stale_on_disk" not in alpha_hits[0]
    assert alpha_hits[0]["content_hash"] == f"sha256:{hashlib.sha256(b'').hexdigest()}"
    assert "[STALE ON DISK] alpha.md" in getattr(stale_call.content[0], "text", "")

    stale_read = _assert_mcp_recall_tool_result(await client.call_tool("read_chunk", {"chunk_id": alpha_cid}))
    assert stale_read["results"][0].get("stale") is True

    with pytest.raises(ToolError) as exc_cons:
        await client.call_tool("expand_neighbors", {"chunk_id": alpha_cid})
    assert str(exc_cons.value).startswith("[CONSISTENCY_ERROR]")

    with pytest.raises(ToolError) as exc_wiki_cons:
        await client.call_tool(
            "write",
            {"slug": "stale-ref", "title": "Stale Ref", "body": "Body.", "source_chunk_ids": [alpha_cid]},
        )
    assert str(exc_wiki_cons.value).startswith("[CONSISTENCY_ERROR]")

    rt.stop_event.set()
    rt.lifecycle = "stopped"
    for tool_name, args in (
        ("recall", {"query": "after close"}),
        ("expand_neighbors", {"chunk_id": alpha_cid}),
        ("read_chunk", {"chunk_id": alpha_cid}),
        ("write", {"slug": "after-close", "title": "Closed", "body": "Body."}),
    ):
        with pytest.raises(ToolError) as exc_sd:
            await client.call_tool(tool_name, args)
        assert str(exc_sd.value).startswith("[SHUTTING_DOWN]")


def test_four_tools_four_resources_staleness_and_mcp_error_codes(tmp_path: Path) -> None:
    secret_key = "super-secret-mcp-token"
    cfg = _cfg(
        tmp_path / "tools",
        wiki_root=tmp_path / "tools" / "wiki",
        api_key=secret_key,
        queue_maxsize=1,
        qa_model="",
    )
    assert cfg.corpus_root is not None and cfg.wiki_root is not None
    cfg.corpus_root.mkdir(parents=True)
    cfg.wiki_root.mkdir(parents=True)

    alpha_file = cfg.corpus_root / "alpha.md"
    alpha_file.write_text(
        "# Apollo 11 Mission\nNeil Armstrong served as the Apollo 11 Lunar Module commander.\n",
        encoding="utf-8",
    )
    multi_text = "\n\n".join(
        f"Stage {k}: " + " ".join(f"Orbital booster valve item {k}_{j}." for j in range(1, 6)) for k in range(1, 8)
    )
    (cfg.corpus_root / "multi.json").write_text(
        json.dumps({"title": "Booster Manual", "text": multi_text}),
        encoding="utf-8",
    )
    (cfg.corpus_root / "booster_backup.md").write_text(
        "# Booster Backup\nOrbital booster backup valve specification for emergency shutoff.\n",
        encoding="utf-8",
    )

    gate_embed = threading.Event()
    gate_embed.set()

    def embed_fn(texts: list[str]) -> np.ndarray:
        if any("busy_probe" in t for t in texts):
            gate_embed.wait(timeout=5.0)
        return topic_embed(texts)

    async def _run() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=embed_fn, lm=None) as rt:
            mcp, _ = create_mcp_app(rt=rt)
            async with Client(mcp) as client:
                _first_cid, alpha_cid = await _assert_mcp_happy_tools_and_resources(client, secret_key)
                await _assert_mcp_bad_inputs(client)
                await _assert_mcp_not_ready_and_busy(client, rt, gate_embed)
                await _assert_mcp_staleness_and_shutdown(client, rt, alpha_file, alpha_cid)

    try:
        asyncio.run(_run())
    finally:
        gate_embed.set()

    e_cfg = _cfg(tmp_path / "empty_tool", wiki_root=tmp_path / "empty_tool" / "wiki", qa_model="")
    assert e_cfg.corpus_root is not None and e_cfg.wiki_root is not None
    e_cfg.corpus_root.mkdir(parents=True)
    e_cfg.wiki_root.mkdir(parents=True)

    async def _empty_checks() -> None:
        async with runtime_lifespan(e_cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt_e:
            mcp_e, _ = create_mcp_app(rt=rt_e)
            async with Client(mcp_e) as client:
                empty_call = await client.call_tool("recall", {"query": "Anything?"})
                empty_rec = _assert_mcp_recall_tool_result(empty_call, expected_text="No matching passages found.")
                assert empty_rec == {"results": []}
                assert await _read_json_resource(client, "yaw://wiki") == []
                with pytest.raises(ToolError) as exc_e:
                    await client.call_tool("read_chunk", {"chunk_id": 1})
                assert str(exc_e.value).startswith("[INVALID_INPUT]")

    asyncio.run(_empty_checks())


def test_mcp_write_resources_expand_read_and_collision_safety(tmp_path: Path) -> None:
    cfg = _cfg(
        tmp_path / "wiki_mcp",
        wiki_root=tmp_path / "wiki_mcp" / "wiki",
        raw_root=tmp_path / "wiki_mcp" / "raw",
        qa_model="",
    )
    assert cfg.corpus_root is not None and cfg.wiki_root is not None and cfg.raw_root is not None
    wiki_root = cfg.wiki_root
    raw_root = cfg.raw_root
    cfg.corpus_root.mkdir(parents=True)
    wiki_root.mkdir(parents=True)
    raw_root.mkdir(parents=True)
    (cfg.corpus_root / "notes.md").write_text(
        "# Corpus Notes\nCorpus notes track helium thruster baseline calibration.\n",
        encoding="utf-8",
    )
    (cfg.corpus_root / "alpha.md").write_text(
        "# Apollo 11\nNeil Armstrong commanded Apollo 11 lunar descent.\n",
        encoding="utf-8",
    )

    async def _verify_wiki_flow() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
            mcp, _ = create_mcp_app(rt=rt)
            async with Client(mcp) as client:
                apollo_rec = _assert_mcp_recall_tool_result(await client.call_tool("recall", {"query": "Apollo 11"}))
                apollo_cid = next(
                    int(r["chunk_id"]) for r in apollo_rec["results"] if r["source"]["rel_posix_path"] == "alpha.md"
                )
                write_res = (
                    await client.call_tool(
                        "write",
                        {
                            "slug": "notes",
                            "title": "Wiki Notes",
                            "body": "Synthesized tungsten bridge citing [[alpha.md]] and Apollo 11.",
                            "source_chunk_ids": [apollo_cid],
                            "wait_for_sync": True,
                        },
                    )
                ).data
                assert write_res["changed"] is True
                assert write_res["synced"] is True
                assert write_res["card_queued"] is False
                assert write_res["rel_path"] == "wiki:notes.md"

                entries = await _read_json_resource(client, "yaw://wiki")
                assert len(entries) == 1 and entries[0]["slug"] == "notes" and entries[0]["title"] == "Wiki Notes"
                card_md = await _read_text_resource(client, "yaw://wiki/notes")
                assert "# Wiki Notes" in card_md and "tungsten bridge" in card_md and "rel_path: alpha.md" in card_md

                wiki_rec = _assert_mcp_recall_tool_result(
                    await client.call_tool("recall", {"query": "tungsten bridge", "top_k": 5})
                )
                corpus_rec = _assert_mcp_recall_tool_result(
                    await client.call_tool("recall", {"query": "helium thruster", "top_k": 5})
                )
                assert any(r["source"]["rel_posix_path"] == "wiki:notes.md" for r in wiki_rec["results"])
                assert any(r["source"]["rel_posix_path"] == "notes.md" for r in corpus_rec["results"])

                wiki_cid = next(
                    int(r["chunk_id"]) for r in wiki_rec["results"] if r["source"]["rel_posix_path"] == "wiki:notes.md"
                )
                read_wiki = _assert_mcp_recall_tool_result(await client.call_tool("read_chunk", {"chunk_id": wiki_cid}))
                assert read_wiki["results"][0]["source"]["rel_posix_path"] == "wiki:notes.md"
                res_chunk = await _read_json_resource(client, f"yaw://chunk/{wiki_cid}")
                assert res_chunk["results"][0]["chunk_id"] == wiki_cid

                neighbors = _assert_mcp_recall_tool_result(
                    await client.call_tool("expand_neighbors", {"chunk_id": wiki_cid, "top_k": 4})
                )
                assert any(r["source"]["rel_posix_path"] == "alpha.md" for r in neighbors["results"])

                raw_res = (
                    await client.call_tool(
                        "write",
                        {
                            "slug": "sessions/conv-raw",
                            "title": "Raw Session Note",
                            "body": "Captured orbital cryo telemetry baseline.",
                            "target": "raw",
                            "kind": "session",
                            "wait_for_sync": True,
                        },
                    )
                ).data
                assert raw_res["changed"] is True
                assert raw_res["synced"] is True
                assert raw_res["card_queued"] is False
                assert raw_res["rel_path"] == "raw:sessions/conv-raw.md"
                assert (raw_root / "sessions" / "conv-raw.md").is_file()
                assert not (wiki_root / "sessions" / "conv-raw.md").exists()

                raw_rec = _assert_mcp_recall_tool_result(
                    await client.call_tool("recall", {"query": "orbital cryo telemetry baseline", "top_k": 5})
                )
                assert any(r["source"]["rel_posix_path"] == "raw:sessions/conv-raw.md" for r in raw_rec["results"])

                nested_res = (
                    await client.call_tool(
                        "write",
                        {
                            "slug": "topic/rover-notes",
                            "title": "Rover Notes",
                            "body": "Nested rover battery note citing Apollo 11.",
                            "source_chunk_ids": [apollo_cid],
                            "wait_for_sync": True,
                        },
                    )
                ).data
                assert nested_res["slug"] == "topic/rover-notes"
                assert nested_res["synced"] is True
                nested_md = await _read_text_resource(client, "yaw://wiki/topic/rover-notes")
                assert "# Rover Notes" in nested_md and "Nested rover battery note" in nested_md
                listed_slugs = {entry["slug"] for entry in await _read_json_resource(client, "yaw://wiki")}
                assert listed_slugs == {"notes", "topic/rover-notes"}

                # Lazy read-time staleness on wiki: cards when their cited source file drifts on disk (Tier-0)
                assert cfg.corpus_root is not None
                (cfg.corpus_root / "alpha.md").write_text(
                    "# Apollo 11\nSource drifted after wiki card synthesis.\n", encoding="utf-8"
                )
                drifted_recall = await client.call_tool("recall", {"query": "tungsten bridge", "top_k": 5})
                drifted_rec = _assert_mcp_recall_tool_result(drifted_recall)
                drifted_hits = [r for r in drifted_rec["results"] if r["source"]["rel_posix_path"] == "wiki:notes.md"]
                assert drifted_hits and drifted_hits[0].get("stale") is True and drifted_hits[0]["text"] == ""
                assert "[STALE ON DISK] wiki:notes.md" in getattr(drifted_recall.content[0], "text", "")
                drifted_read = _assert_mcp_recall_tool_result(
                    await client.call_tool("read_chunk", {"chunk_id": wiki_cid})
                )
                assert drifted_read["results"][0].get("stale") is True and drifted_read["results"][0]["text"] == ""

                for bad_uri in (
                    "yaw://wiki/../secret",
                    "yaw://wiki/%2e%2e%2fsecret",
                    "yaw://wiki/topic/%2e%2e/secret",
                ):
                    with pytest.raises((ResourceError, MCPError)):
                        await client.read_resource(bad_uri)

                assert cfg.wiki_root is not None
                (cfg.wiki_root / "malformed.md").write_text(
                    "---\nkind: [unterminated\n---\n\n# Bad\n", encoding="utf-8"
                )
                with pytest.raises((ResourceError, MCPError)) as exc_bad_yaml:
                    await client.read_resource("yaw://wiki")
                assert "[CONSISTENCY_ERROR]" in str(exc_bad_yaml.value)

    asyncio.run(_verify_wiki_flow())


async def _verify_status_nonblocking_under_embed_hold(
    c1: Client[Any],
    c2: Client[Any],
    hc: httpx.AsyncClient,
    port: int,
    hold_started: threading.Event,
    embed_gate: threading.Event,
) -> None:
    embed_gate.clear()
    hold_task = asyncio.create_task(c1.call_tool("recall", {"query": "hold_barrier nonblock"}))
    t0 = time.monotonic()
    while not hold_started.wait(timeout=0.05):
        if time.monotonic() - t0 > 10.0:
            pytest.fail("recall task did not enter embed hold in time")
        await asyncio.sleep(0.02)

    t_check = time.monotonic()
    st_blocked = await _read_json_resource(c2, "yaw://status")
    hz = await hc.get(f"http://127.0.0.1:{port}/healthz")
    rz = await hc.get(f"http://127.0.0.1:{port}/readyz")
    st_http = await hc.get(f"http://127.0.0.1:{port}/status")
    assert time.monotonic() - t_check < 2.0
    assert hz.status_code == 200 and rz.status_code == 200 and st_http.status_code == 200
    assert st_blocked["active_op"] == "recall" and st_http.json()["active_op"] == "recall"

    embed_gate.set()
    hold_done = _assert_mcp_recall_tool_result(await hold_task)
    assert len(hold_done["results"]) >= 1


async def _verify_32_slot_saturation_and_cancel(
    c1: Client[Any],
    c2: Client[Any],
    hc: httpx.AsyncClient,
    port: int,
    embed_gate: threading.Event,
) -> None:
    embed_gate.clear()
    held_tasks = [asyncio.create_task(c1.call_tool("recall", {"query": f"hold_barrier {i}"})) for i in range(32)]
    try:
        sat_deadline = time.monotonic() + 10.0
        while time.monotonic() < sat_deadline:
            if (await _read_json_resource(c2, "yaw://status"))["queue_depth"] == 32:
                break
            await asyncio.sleep(0.02)
        else:
            pytest.fail("Did not reach 32 active recall slots")

        t0 = time.monotonic()
        hz = await hc.get(f"http://127.0.0.1:{port}/healthz")
        rz = await hc.get(f"http://127.0.0.1:{port}/readyz")
        assert time.monotonic() - t0 < 2.0
        assert hz.status_code == 200 and rz.status_code == 200

        with pytest.raises(ToolError) as exc_33:
            await c2.call_tool("recall", {"query": "slot 33"})
        assert str(exc_33.value).startswith("[BUSY]")
    finally:
        embed_gate.set()
        await asyncio.gather(*held_tasks, return_exceptions=True)

    assert (await _read_json_resource(c2, "yaw://status"))["queue_depth"] == 0
    assert len((await c2.call_tool("recall", {"query": "Apollo commander"})).data["results"]) >= 1

    embed_gate.clear()
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(c1.call_tool("recall", {"query": "hold_barrier cancel"}), timeout=0.05)

    with socket.create_connection(("127.0.0.1", port), timeout=1.0) as raw_sock:
        body = b'{"jsonrpc":"2.0","id":9,"method":"tools/list","params":{}}'
        hdr = (
            f"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
        ).encode("ascii")
        raw_sock.sendall(hdr + body)
    embed_gate.set()

    rel_deadline = time.monotonic() + 10.0
    while time.monotonic() < rel_deadline:
        if (await _read_json_resource(c2, "yaw://status"))["queue_depth"] == 0:
            break
        await asyncio.sleep(0.05)
    else:
        pytest.fail("Query slots leaked after cancellation")


def test_live_tcp_multi_client_nonblocking_status_32_slot_saturation_live_sync_and_cancellation(
    tmp_path: Path,
) -> None:
    embed_gate = threading.Event()
    embed_gate.set()
    hold_started = threading.Event()

    class _TrackingGate(threading.Event):
        @override
        def wait(self, timeout: float | None = None) -> bool:
            hold_started.set()
            return embed_gate.wait(timeout=timeout)

        @override
        def is_set(self) -> bool:
            return embed_gate.is_set()

    stub_srv, state = start_wire_replay_server(
        chat_responder=lambda _t, _p: (200, tool_reply("done", [{"name": "submit", "args": {"answer": "ok"}}])),
        embed_gate=_TrackingGate(),
        hold_query_marker="hold_barrier",
    )
    port = free_port()
    cfg = _cfg(
        tmp_path / "live_tcp",
        http_host="127.0.0.1",
        http_port=port,
        base_url=state["base_url"],
        queue_maxsize=32,
        embed_max_in_flight=32,
        qa_model="",
    )
    assert cfg.corpus_root is not None and cfg.lock_path is not None
    corpus_root = cfg.corpus_root
    corpus_root.mkdir(parents=True)
    (corpus_root / "apollo.md").write_text(
        "# Apollo 11 Mission\nNeil Armstrong was the Apollo 11 Lunar Module commander.\n",
        encoding="utf-8",
    )

    srv_errors: list[BaseException] = []
    t_srv = threading.Thread(target=lambda: serve_http(cfg), daemon=True)
    t_srv.start()

    try:
        _wait_http_ready(port, srv_errors)

        # Second concurrent serve_http on same workspace must fail immediately with BUSY
        with pytest.raises(YawRuntimeError) as exc_dup:
            serve_http(cfg)
        assert exc_dup.value.code == "BUSY"

        async def _tcp_suite() -> None:
            mcp_url = f"http://127.0.0.1:{port}/mcp"
            async with Client(mcp_url) as c1, Client(mcp_url) as c2, httpx.AsyncClient() as hc:
                await _verify_status_nonblocking_under_embed_hold(c1, c2, hc, port, hold_started, embed_gate)
                hold_started.clear()
                await _verify_32_slot_saturation_and_cancel(c1, c2, hc, port, embed_gate)

                async with Client(mcp_url) as c_fresh:
                    assert len((await c_fresh.call_tool("recall", {"query": "Apollo 11"})).data["results"]) >= 1

                (corpus_root / "live_tcp.md").write_text(
                    "# XylophoneZither Bio\nNeil Armstrong played XylophoneZither in Ohio.\n",
                    encoding="utf-8",
                )
                live_deadline = time.monotonic() + 20.0
                while time.monotonic() < live_deadline:
                    hits = (await c2.call_tool("recall", {"query": "XylophoneZither", "top_k": 3})).data["results"]
                    if any(r["source"]["rel_posix_path"] == "live_tcp.md" for r in hits):
                        break
                    await asyncio.sleep(0.1)
                else:
                    pytest.fail("Live added file was not indexed/searchable over TCP")

                # Unauthenticated /_internal/stop rejected with 403
                assert (await hc.post(f"http://127.0.0.1:{port}/_internal/stop")).status_code == 403
                assert (
                    await hc.post(
                        f"http://127.0.0.1:{port}/_internal/stop",
                        headers={"X-Yaw-Control-Token": "wrong"},
                    )
                ).status_code == 403

        asyncio.run(_tcp_suite())
        assert _stop_via_control_token(cfg).status_code == 200
        t_srv.join(timeout=10.0)
        assert not t_srv.is_alive()
        assert srv_errors == []
        assert not control_token_path(cfg).exists()

        lock = filelock.FileLock(str(cfg.lock_path), timeout=0)
        lock.acquire(timeout=0)
        lock.release()
    finally:
        embed_gate.set()
        if t_srv.is_alive() and control_token_path(cfg).is_file():
            _stop_via_control_token(cfg)
            t_srv.join(timeout=5.0)
        stub_srv.shutdown()
        stub_srv.server_close()


def test_async_acall_32_slot_2600ms_hold_keeps_health_fast(tmp_path: Path) -> None:
    stub_srv, state = start_wire_replay_server(
        chat_responder=lambda _t, _p: (200, tool_reply("done", [{"name": "submit", "args": {"answer": "ok"}}])),
        hold_query_marker="slow_acall",
        embed_delay_s=2.6,
    )
    port_a = free_port()
    cfg_a = _cfg(
        tmp_path / "async_hold",
        http_port=port_a,
        base_url=state["base_url"],
        queue_maxsize=32,
        embed_max_in_flight=32,
    )
    assert cfg_a.corpus_root is not None
    cfg_a.corpus_root.mkdir(parents=True)
    (cfg_a.corpus_root / "apollo.md").write_text("# Apollo\nApollo lunar booster valve.\n", encoding="utf-8")

    srv_errors: list[BaseException] = []
    t_srv = threading.Thread(target=lambda: serve_http(cfg_a), daemon=True)
    t_srv.start()
    try:
        _wait_http_ready(port_a, srv_errors)

        async def _run_async_hold() -> None:
            mcp_url = f"http://127.0.0.1:{port_a}/mcp"
            async with Client(mcp_url) as c1, Client(mcp_url) as c2, httpx.AsyncClient() as hc:
                tasks = [asyncio.create_task(c1.call_tool("recall", {"query": f"slow_acall {i}"})) for i in range(32)]
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if (await hc.get(f"http://127.0.0.1:{port_a}/status")).json()["queue_depth"] == 32:
                        break
                    await asyncio.sleep(0.02)
                else:
                    pytest.fail("32 async acall slots did not enter")

                t_h = time.monotonic()
                hz = await hc.get(f"http://127.0.0.1:{port_a}/healthz")
                rz = await hc.get(f"http://127.0.0.1:{port_a}/readyz")
                assert time.monotonic() - t_h < 2.0
                assert hz.status_code == 200 and rz.status_code == 200

                with pytest.raises(ToolError) as exc_busy:
                    await c2.call_tool("recall", {"query": "slot 33"})
                assert str(exc_busy.value).startswith("[BUSY]")
                results = await asyncio.gather(*tasks)
                assert len(results) == 32

        asyncio.run(_run_async_hold())
        assert state["peak"] == 32
        assert _stop_via_control_token(cfg_a).status_code == 200
        t_srv.join(timeout=10.0)
        assert not t_srv.is_alive()
    finally:
        if t_srv.is_alive() and control_token_path(cfg_a).is_file():
            _stop_via_control_token(cfg_a)
            t_srv.join(timeout=5.0)
        stub_srv.shutdown()
        stub_srv.server_close()


def test_sync_embed_gate_32_slot_headroom_clamp_avoids_executor_deadlock(tmp_path: Path) -> None:
    cfg_b = _cfg(tmp_path / "sync_clamp", queue_maxsize=32, embed_max_in_flight=32)
    assert cfg_b.corpus_root is not None and cfg_b.db_path is not None
    corpus_root, db_path = cfg_b.corpus_root, cfg_b.db_path
    corpus_root.mkdir(parents=True)
    (corpus_root / "apollo.md").write_text("# Apollo\nApollo lunar booster valve.\n", encoding="utf-8")

    expected_clamp = sync_embed_concurrency_limit(32)
    assert expected_clamp <= 24
    gate = threading.Event()
    gate.set()
    state_lock = threading.Lock()
    counts = {"in_embed": 0, "peak": 0}

    def sync_embed_gate(texts: list[str]) -> np.ndarray:
        if any("sync_barrier" in t for t in texts):
            with state_lock:
                counts["in_embed"] += 1
                counts["peak"] = max(counts["peak"], counts["in_embed"])
            try:
                assert gate.wait(timeout=10.0)
            finally:
                with state_lock:
                    counts["in_embed"] -= 1
        return topic_embed(texts)

    async def _run_sync_clamp() -> None:
        _, app_b = create_mcp_app(
            runtime_lifespan_factory=lambda ready_e: runtime_lifespan(
                cfg_b,
                live=True,
                wait_for_ready=True,
                embed_fn=sync_embed_gate,
                lm=create_lm(cfg_b),
                ready_evt=ready_e,
            )
        )
        port_b = free_port()
        srv_b = uvicorn.Server(uvicorn.Config(app_b, host="127.0.0.1", port=port_b, log_level="error", lifespan="on"))
        srv_task = asyncio.create_task(srv_b.serve())
        conn_mgr = open_managed_db(db_path)
        try:
            async with httpx.AsyncClient() as hc:
                for _ in range(100):
                    if srv_b.started:
                        break
                    await asyncio.sleep(0.02)
                mcp_url = f"http://127.0.0.1:{port_b}/mcp"
                async with Client(mcp_url) as c1, Client(mcp_url) as c2:
                    gate.clear()
                    held = [
                        asyncio.create_task(c1.call_tool("recall", {"query": f"sync_barrier {i}"})) for i in range(32)
                    ]
                    try:
                        dl = time.monotonic() + 10.0
                        while time.monotonic() < dl:
                            st = (await hc.get(f"http://127.0.0.1:{port_b}/status")).json()
                            if st["queue_depth"] == 32 and counts["in_embed"] == expected_clamp:
                                break
                            await asyncio.sleep(0.02)
                        else:
                            pytest.fail(f"Did not clamp sync embed workers cleanly: {counts}")

                        t_chk = time.monotonic()
                        hz = await hc.get(f"http://127.0.0.1:{port_b}/healthz")
                        rz = await hc.get(f"http://127.0.0.1:{port_b}/readyz")
                        reconciled = await asyncio.to_thread(
                            reconcile_index_tables,
                            conn_mgr,
                            embedding_model=cfg_b.embedding_model,
                            task_mode=cfg_b.embedding_task_mode,
                            corpus_root=corpus_root,
                        )
                        assert time.monotonic() - t_chk < 2.0
                        assert hz.status_code == 200 and rz.status_code == 200 and reconciled is False

                        with pytest.raises(ToolError) as exc_33:
                            await c2.call_tool("recall", {"query": "slot 33"})
                        assert str(exc_33.value).startswith("[BUSY]")
                    finally:
                        gate.set()
                        await asyncio.gather(*held)
        finally:
            conn_mgr.close()
            srv_b.should_exit = True
            await srv_task

    asyncio.run(_run_sync_clamp())
    assert counts["peak"] == expected_clamp


def test_live_post_ready_pipeline_failure_flips_readyz_503_and_not_ready_mcp(tmp_path: Path) -> None:
    stub_srv, state = start_wire_replay_server(
        chat_responder=lambda _t, _p: (200, tool_reply("Abstain", [{"name": "submit", "args": {"answer": "ok"}}]))
    )
    port = free_port()
    cfg = _cfg(
        tmp_path / "post_ready_err",
        http_host="127.0.0.1",
        http_port=port,
        base_url=state["base_url"],
    )
    assert cfg.corpus_root is not None and cfg.lock_path is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "apollo.md").write_text(
        "# Apollo 11\nNeil Armstrong commanded Apollo 11.\n",
        encoding="utf-8",
    )

    srv_errors: list[BaseException] = []
    t_srv = threading.Thread(target=lambda: serve_http(cfg), daemon=True)
    t_srv.start()

    try:
        _wait_http_ready(port, srv_errors)
        (cfg.corpus_root / "oversize.md").write_text("X" * 300, encoding="utf-8")

        err_deadline = time.monotonic() + 20.0
        while time.monotonic() < err_deadline:
            r = httpx.get(f"http://127.0.0.1:{port}/readyz", timeout=1.0)
            if r.status_code == 503 and r.json() == {"status": "error"}:
                break
            time.sleep(0.1)
        else:
            pytest.fail("readyz did not transition to 503 {'status': 'error'} after post-ready failure")

        async def _verify_mcp_blocked() -> None:
            async with Client(f"http://127.0.0.1:{port}/mcp") as client:
                st = await _read_json_resource(client, "yaw://status")
                assert st["lifecycle"] == "error"
                assert st["provider_ready"] is False
                assert st["sync_state"] == "error"
                assert st["last_error"] is not None

                for tool_name, args in (
                    ("recall", {"query": "Apollo 11"}),
                    ("expand_neighbors", {"chunk_id": 1}),
                    ("read_chunk", {"chunk_id": 1}),
                    ("write", {"slug": "post-err", "title": "Err", "body": "Body."}),
                ):
                    with pytest.raises(ToolError) as exc_nr:
                        await client.call_tool(tool_name, args)
                    assert str(exc_nr.value).startswith("[NOT_READY]")

        asyncio.run(_verify_mcp_blocked())
        assert _stop_via_control_token(cfg).status_code == 200
        t_srv.join(timeout=10.0)
        assert not t_srv.is_alive()
        assert srv_errors == []
    finally:
        if t_srv.is_alive() and control_token_path(cfg).is_file():
            _stop_via_control_token(cfg)
            t_srv.join(timeout=5.0)
        stub_srv.shutdown()
        stub_srv.server_close()


def test_mcp_recall_tool_result_next_links_sparse_and_byte_budget(tmp_path: Path) -> None:
    cfg = make_test_config(
        tmp_path / "slip_mcp",
        chunk_size=600,
        chunk_overlap=20,
        min_chunk_size=10,
    )
    assert cfg.corpus_root is not None
    cfg.corpus_root.mkdir(parents=True)
    pad = 'Detailed engineering telemetry log with "quoted" fields and newline records.\n'
    (cfg.corpus_root / "source.md").write_text(
        f"# Source Hub\nSource Hub cites Target Node using quantumflux alpha and orbital booster.\n{pad * 2}",
        encoding="utf-8",
    )
    (cfg.corpus_root / "target.md").write_text(
        f"# Target Node\nTarget Node evaluates quantumflux alpha alongside orbital booster calibration.\n{pad * 2}",
        encoding="utf-8",
    )
    for k in range(4):
        (cfg.corpus_root / f"extra_{k}.md").write_text(
            f"# Extra {k}\nExtra {k} logs orbital booster valve baseline {k}.\n{pad}",
            encoding="utf-8",
        )

    titled_payload = build_recall_payload(
        (
            HydratedPassage(
                pointer=ChunkPointer(
                    chunk_id=11,
                    rel_path="titled.md",
                    source_hash="abc",
                    start_line=1,
                    end_line=2,
                    char_start=0,
                    char_end=10,
                    title="Titled Section",
                ),
                score=0.9,
                text="body",
                stale_on_disk=False,
            ),
        )
    )
    assert titled_payload["results"][0]["source"]["title"] == "Titled Section"
    assert "stale" not in titled_payload["results"][0]

    async def _verify() -> None:
        async with runtime_lifespan(
            cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=create_lm(cfg)
        ) as rt:
            mcp, _ = create_mcp_app(rt=rt)
            async with Client(mcp) as client:
                q = "orbital booster quantumflux alpha"
                call_res = await client.call_tool("recall", {"query": q, "top_k": 2})
                rec = _assert_mcp_recall_tool_result(call_res)
                rec_text = getattr(call_res.content[0], "text", "")
                assert len(rec["next"]) == 3 and "next: " in rec_text
                kinds = {lnk["kind"] for lnk in rec["links"]}
                assert {"cite", "pmi"} <= kinds and "links: " in rec_text
                for item in rec["results"]:
                    assert "stale" not in item and "stale_on_disk" not in item
                    assert item["source"]["title"] in {"Source Hub", "Target Node", *(f"Extra {k}" for k in range(4))}

                old_json_payload = {
                    "query": q,
                    "top_k": 2,
                    "results": [
                        {
                            "rank": item["rank"],
                            "chunk_id": item["chunk_id"],
                            "score": item["score"],
                            "text": item["text"],
                            "content_hash": item["content_hash"],
                            "stale_on_disk": False,
                            "source": {**item["source"], "title": ""},
                        }
                        for item in rec["results"]
                    ],
                }
                old_bytes = len(json.dumps(old_json_payload).encode("utf-8"))
                new_bytes = len(rec_text.encode("utf-8"))
                assert new_bytes <= 0.85 * old_bytes

    asyncio.run(_verify())


def test_mcp_uninitialized_routes_mount_path_and_localhost_cfg_lifespan(tmp_path: Path) -> None:
    srv, state = start_wire_replay_server()
    try:
        cfg_lh = _cfg(
            tmp_path / "localhost_cfg",
            http_host="localhost",
            base_url=state["base_url"],
            qa_model="",
        )
        assert cfg_lh.corpus_root is not None
        cfg_lh.corpus_root.mkdir(parents=True)

        with pytest.raises(YawRuntimeError) as exc_mp:
            create_mcp_app(cfg=cfg_lh, http_path="no-leading-slash")
        assert exc_mp.value.code == "INVALID_INPUT"

        mcp, app = create_mcp_app(cfg=cfg_lh)

        async def _run() -> None:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://localhost:13306") as hc:
                rz_tmo = await hc.get("/readyz?wait=0.05")
                assert rz_tmo.status_code == 503 and rz_tmo.json() == {"status": "starting"}
                st_uninit = await hc.get("/status")
                assert st_uninit.status_code == 200 and st_uninit.json()["lifecycle"] == "starting"

            st_res = await mcp.read_resource("yaw://status")
            assert json.loads(str(st_res.contents[0].content))["lifecycle"] == "starting"
            with pytest.raises(ToolError, match=r"\[NOT_READY\]"):
                await mcp.call_tool("recall", {"query": "anything"})
            with pytest.raises(ResourceError, match=r"\[NOT_READY\]"):
                await mcp.read_resource("yaw://wiki")

            async with (
                app.lifespan(app),
                httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost:13306") as hc_live,
            ):
                rz_ok = await hc_live.get("/readyz?wait=10")
                assert rz_ok.status_code == 200 and rz_ok.json() == {"status": "ready"}

        asyncio.run(_run())
    finally:
        srv.shutdown()
        srv.server_close()


def test_serve_http_ipv6_notify_stdout_and_port_busy_validation(tmp_path: Path) -> None:
    bad_port_cfg = _cfg(tmp_path / "bad_port", qa_model="")
    object.__setattr__(bad_port_cfg, "http_port", 0)
    with pytest.raises(YawRuntimeError) as exc_port:
        serve_http(bad_port_cfg)
    assert exc_port.value.code == "INVALID_INPUT"

    busy_port = free_port()
    busy_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        busy_sock.bind(("127.0.0.1", busy_port))
        busy_sock.listen(1)
        busy_cfg = _cfg(tmp_path / "busy_port", http_port=busy_port, qa_model="")
        with pytest.raises(YawRuntimeError) as exc_busy:
            serve_http(busy_cfg)
        assert exc_busy.value.code == "BUSY"
    finally:
        busy_sock.close()

    with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as s6:
        s6.bind(("::1", 0))
        ipv6_port = int(s6.getsockname()[1])

    cfg6 = _cfg(tmp_path / "ipv6_srv", http_host="[::1]", http_port=ipv6_port, qa_model="")
    assert cfg6.corpus_root is not None
    cfg6.corpus_root.mkdir(parents=True)

    saved_stdout_fd = os.dup(1)
    srv_errors: list[BaseException] = []
    t_srv = threading.Thread(target=lambda: serve_http(cfg6, notify_stdout=True), daemon=True)
    t_srv.start()
    try:
        _wait_http_ready(ipv6_port, srv_errors, host="[::1]")
        assert _stop_via_control_token(cfg6, base_host="[::1]").status_code == 200
        t_srv.join(timeout=10.0)
        assert not t_srv.is_alive()
    finally:
        if t_srv.is_alive() and control_token_path(cfg6).is_file():
            _stop_via_control_token(cfg6, base_host="[::1]")
            t_srv.join(timeout=5.0)
        os.dup2(saved_stdout_fd, 1)
        os.close(saved_stdout_fd)


def test_internal_recall_and_qa_routes_auth_error_mapping_and_live_roundtrip(tmp_path: Path) -> None:
    secret_key = "super-secret-internal-route-key"
    gate_embed = threading.Event()
    gate_embed.set()

    def chat_responder(_turn: int, payload: dict[str, Any]) -> tuple[int, str | dict[str, Any]]:
        msgs = payload.get("messages", [])
        blob = json.dumps(msgs)
        has_tool_obs = any(m.get("role") == "tool" for m in msgs)
        cids = [int(m) for m in re.findall(r"\[chunk_id=(\d+)\]", blob)]
        if not has_tool_obs or not cids:
            return 200, tool_reply("Search", [{"name": "search_passages", "args": {"query": "Apollo 11"}}])
        return 200, tool_reply(
            "Submit", [{"name": "submit", "args": {"answer": f"Neil Armstrong [chunk_id={cids[0]}]"}}]
        )

    stub_srv, state = start_wire_replay_server(chat_responder=chat_responder)
    try:
        # 1. Empty index + error mappings (403, 400 EMPTY_INDEX/INVALID_INPUT, 409 MODEL_ERROR/BUSY/CONSISTENCY_ERROR)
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

        # 2. Live serve_http roundtrip + BUSY (409) + CONSISTENCY_ERROR (409) + 4+4 MCP untouched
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

        # 3. BUSY (409) & CONSISTENCY_ERROR (409) via controlled runtime_lifespan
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


def test_status_reports_wiki_cards_and_compact_redacted_optimization(tmp_path: Path) -> None:
    secret_key = "super-secret-opt-status-token"
    cfg = _cfg(
        tmp_path / "status_telemetry",
        wiki_root=tmp_path / "status_telemetry" / "wiki",
        raw_root=tmp_path / "status_telemetry" / "raw",
        api_key=secret_key,
        qa_model="",
    )
    assert cfg.corpus_root is not None and cfg.wiki_root is not None and cfg.raw_root is not None
    wiki_root = cfg.wiki_root
    raw_root = cfg.raw_root
    cfg.corpus_root.mkdir(parents=True)
    wiki_root.mkdir(parents=True)
    raw_root.mkdir(parents=True)
    (cfg.corpus_root / "alpha.md").write_text("# Apollo 11\nNeil Armstrong commanded Apollo 11.\n", encoding="utf-8")
    opt_status_path = cfg.for_optimization().status_path
    assert opt_status_path is not None

    async def _verify() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
            mcp, app = create_mcp_app(rt=rt)
            async with (
                Client(mcp) as client,
                httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:13306") as hc,
            ):
                st_init = await _read_json_resource(client, "yaw://status")
                http_init = (await hc.get("/status")).json()
                assert st_init["wiki_cards"] == 0 and http_init["wiki_cards"] == 0
                assert st_init["raw_docs"] == 0 and http_init["raw_docs"] == 0
                assert "optimization" not in st_init and "optimization" not in http_init

                cid = int(
                    (await client.call_tool("recall", {"query": "Apollo 11", "top_k": 1})).data["results"][0][
                        "chunk_id"
                    ]
                )
                await client.call_tool(
                    "write",
                    {
                        "slug": "apollo-note",
                        "title": "Apollo Note",
                        "body": "Grounded summary citing Apollo 11.",
                        "source_chunk_ids": [cid],
                        "wait_for_sync": True,
                    },
                )
                await client.call_tool(
                    "write",
                    {
                        "slug": "apollo-raw",
                        "title": "Apollo Raw Note",
                        "body": "Unstructured raw session capture.",
                        "target": "raw",
                        "kind": "session",
                        "wait_for_sync": True,
                    },
                )
                st_wiki = await _read_json_resource(client, "yaw://status")
                http_wiki = (await hc.get("/status")).json()
                assert st_wiki["wiki_cards"] == 1 and http_wiki["wiki_cards"] == 1
                assert st_wiki["raw_docs"] == 1 and http_wiki["raw_docs"] == 1

                opt_status_path.parent.mkdir(parents=True, exist_ok=True)
                opt_status_path.write_text(
                    json.dumps(
                        {
                            "state": "failed",
                            "pid": 4321,
                            "stage": "scout",
                            "best_scout_val_score": 0.42,
                            "best_val_score": None,
                            "trainset_pass1_r5": 0.75,
                            "trainset_pass2_r5": None,
                            "error": f"Auth failed with key={secret_key} Bearer tok_xyz",
                            "extra_ignored": "drop-me",
                        }
                    ),
                    encoding="utf-8",
                )
                st_opt = await _read_json_resource(client, "yaw://status")
                http_opt = (await hc.get("/status")).json()
                for snap in (st_opt, http_opt):
                    assert snap["optimization"] == {
                        "state": "failed",
                        "pid": 4321,
                        "stage": "scout",
                        "best_scout_val_score": 0.42,
                        "trainset_pass1_r5": 0.75,
                        "error": "Auth failed with key=[REDACTED] Bearer [REDACTED]",
                    }
                    assert secret_key not in json.dumps(snap)

                # Oversized (>64 KiB) dspy_status.json is safely omitted; corrupt JSON fails fast
                opt_status_path.write_text("x" * 65537, encoding="utf-8")
                assert "optimization" not in await _read_json_resource(client, "yaw://status")
                assert "optimization" not in (await hc.get("/status")).json()
                opt_status_path.write_text("{corrupt", encoding="utf-8")
                with pytest.raises(json.JSONDecodeError):
                    await hc.get("/status")
                with pytest.raises((ResourceError, MCPError)):
                    await _read_json_resource(client, "yaw://status")

    asyncio.run(_verify())


def test_container_non_loopback_auth_gating_host_origin_and_bearer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
        tmp_path / "nlb_ok",
        http_host="0.0.0.0",
        allowed_hosts=("yaw:13306", "localhost:13306"),
        qa_model="",
    )
    assert cfg.corpus_root is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "apollo.md").write_text("# Apollo 11\nOrbital booster calibration valve.\n", encoding="utf-8")

    async def _check_asgi_and_mcp() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
            _, app = create_mcp_app(rt=rt, control_token="ctrl-nlb")
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://yaw:13306") as hc:
                # /healthz & /status allow configured allowed_hosts and loopback without bearer
                assert (await hc.get("/healthz", headers={"Host": "yaw:13306"})).status_code == 200
                assert (await hc.get("/healthz", headers={"Host": "127.0.0.1:13306"})).status_code == 200
                assert (
                    await hc.get("/healthz", headers={"Host": "yaw:13306", "Origin": "http://yaw:13306"})
                ).status_code == 200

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
                    res = await client.call_tool("recall", {"query": "Orbital booster", "top_k": 1, "fast": True})
                    assert res.data["results"]
                    assert res.data["results"][0]["source"]["title"] == "Apollo 11"
            finally:
                srv.should_exit = True
                t_srv.join(timeout=5.0)

    asyncio.run(_check_asgi_and_mcp())


def test_fast_recall_tool_and_internal_heal_route(tmp_path: Path) -> None:
    def chat_responder(_turn: int, _payload: dict[str, Any]) -> tuple[int, str | dict[str, Any]]:
        return 200, tool_reply(
            "Abstain",
            [
                {
                    "name": "submit",
                    "args": {
                        "slug": "abstain",
                        "pref_label": "Abstain",
                        "alt_labels": "none",
                        "related_titles": "none",
                        "kind": "concept",
                        "body": "ABSTAIN",
                    },
                }
            ],
        )

    stub_srv, state = start_wire_replay_server(chat_responder=chat_responder)
    try:
        cfg = _cfg(
            tmp_path / "heal_ws",
            wiki_root=tmp_path / "heal_ws" / "wiki",
            base_url=state["base_url"],
            chunk_size=400,
            chunk_overlap=0,
            min_chunk_size=10,
        )
        assert cfg.corpus_root is not None and cfg.wiki_root is not None
        cfg.corpus_root.mkdir(parents=True)
        cfg.wiki_root.mkdir(parents=True)
        alpha = cfg.corpus_root / "alpha.md"
        alpha.write_text(
            "# Alpha Spec\nFirst sentence orbital booster valve.\nSecond sentence calibration stage telemetry.\n",
            encoding="utf-8",
        )
        beta = cfg.corpus_root / "beta.md"
        beta.write_text(
            "# Beta Spec\nFirst sentence lunar descent stage.\nSecond sentence cryo valve pressure.\n",
            encoding="utf-8",
        )

        async def _verify() -> None:
            async with runtime_lifespan(
                cfg,
                live=True,
                wait_for_ready=True,
                embed_fn=topic_embed,
                lm=create_lm(cfg),
            ) as rt:
                # Wrap rt.embed_fn to count calls cleanly during queries
                call_counts = {"embed": 0}
                orig_embed = rt.embed_fn

                def counting_embed(texts: list[str]) -> np.ndarray:
                    call_counts["embed"] += 1
                    return orig_embed(texts)

                rt.embed_fn = counting_embed
                mcp, app = create_mcp_app(rt=rt, control_token="heal-tok")
                auth = {"X-Yaw-Control-Token": "heal-tok"}

                async with (
                    Client(mcp) as client,
                    httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:13306") as hc,
                ):
                    tools = {t.name: t for t in await client.list_tools()}
                    recall_props = tools["recall"].input_schema.get("properties", {})
                    assert "fast" in recall_props and str(recall_props["fast"].get("description", "")).strip()

                    # fast=True skips sentence Keff embedding roundtrip (1 embed call for query only)
                    call_counts["embed"] = 0
                    fast_res = await client.call_tool("recall", {"query": "orbital booster", "top_k": 2, "fast": True})
                    assert fast_res.data["results"]
                    assert call_counts["embed"] == 1

                    # /_internal/recall supports fast=True and validates fast is bool
                    r_fast = await hc.post(
                        "/_internal/recall", headers=auth, json={"query": "orbital booster", "fast": True}
                    )
                    assert r_fast.status_code == 200 and r_fast.json()["results"]
                    assert (
                        await hc.post("/_internal/recall", headers=auth, json={"query": "orbital", "fast": "yes"})
                    ).status_code == 400

                    # Write a wiki card citing alpha, then drift alpha on disk
                    cid = int(fast_res.data["results"][0]["chunk_id"])
                    await client.call_tool(
                        "write",
                        {
                            "slug": "alpha-bridge",
                            "title": "Alpha Bridge",
                            "body": f"Links alpha [chunk_id={cid}].",
                            "source_chunk_ids": [cid],
                            "wait_for_sync": True,
                        },
                    )
                    alpha.write_text(
                        "# Alpha Spec\nUpdated orbital booster calibration valve on disk.\n",
                        encoding="utf-8",
                    )

                    # /_internal/heal auth + input validation + bounded delegation to aheal_stale_wiki
                    assert (await hc.post("/_internal/heal", json={})).status_code == 403
                    for bad_heal in ({"max_cards": 0}, {"max_cards": True}, {"max_cards": None}):
                        assert (await hc.post("/_internal/heal", headers=auth, json=bad_heal)).status_code == 400
                    r_heal = await hc.post("/_internal/heal", headers=auth, json={"max_cards": 5})
                    assert r_heal.status_code == 200
                    heal_data = r_heal.json()
                    assert heal_data["ok"] is False
                    assert "alpha-bridge.md" in heal_data["stale_cards"]
                    assert "alpha-bridge.md" in heal_data["queued"]

        asyncio.run(_verify())
    finally:
        stub_srv.shutdown()
        stub_srv.server_close()


def test_mcp_write_relations_and_validation(tmp_path: Path) -> None:
    from yaw.runtime import get_retrieval_index

    cfg = _cfg(
        tmp_path / "mcp_rel",
        wiki_root=tmp_path / "mcp_rel" / "wiki",
        raw_root=tmp_path / "mcp_rel" / "raw",
        qa_model="",
        chunk_size=400,
        chunk_overlap=0,
        min_chunk_size=10,
    )
    assert cfg.corpus_root is not None and cfg.wiki_root is not None and cfg.raw_root is not None
    cfg.corpus_root.mkdir(parents=True)
    cfg.wiki_root.mkdir(parents=True)
    cfg.raw_root.mkdir(parents=True)
    (cfg.corpus_root / "spec.md").write_text(
        "# Telemetry Spec\nTelemetry Spec defines 42 bar valve limits.\n",
        encoding="utf-8",
    )

    async def _run() -> None:
        async with runtime_lifespan(cfg, live=False, wait_for_ready=True, embed_fn=topic_embed, lm=None) as rt:
            mcp, _ = create_mcp_app(rt=rt)
            async with Client(mcp) as client:
                rec = _assert_mcp_recall_tool_result(await client.call_tool("recall", {"query": "Telemetry Spec"}))
                spec_cid = int(rec["results"][0]["chunk_id"])

                # Valid primary-corpus relation on target='wiki' writes YAML relations and emits CitationGraph edge
                w_res = (
                    await client.call_tool(
                        "write",
                        {
                            "slug": "impl-card",
                            "title": "Implementation Card",
                            "body": f"Implements [chunk_id={spec_cid}].",
                            "source_chunk_ids": [spec_cid],
                            "relations": [{"relation": "implements", "chunk_id": spec_cid}],
                            "wait_for_sync": True,
                        },
                    )
                ).data
                assert w_res["synced"] is True
                card_md = await _read_text_resource(client, "yaw://wiki/impl-card")
                assert "relations:" in card_md and "relation: implements" in card_md and "rel_path: spec.md" in card_md

                idx = get_retrieval_index(rt)
                assert idx.citation_graph is not None
                wiki_pos = next(i for i in range(idx.size) if idx.rel_path_at(i) == "wiki:impl-card.md")
                spec_di = idx.distinct_paths.index("spec.md")
                assert (
                    spec_di
                    in idx.citation_graph.fx[
                        int(idx.citation_graph.fi[wiki_pos]) : int(idx.citation_graph.fi[wiki_pos + 1])
                    ].tolist()
                )

                # Reject non-empty relations on target='raw'
                with pytest.raises(ToolError) as exc_raw:
                    await client.call_tool(
                        "write",
                        {
                            "slug": "raw-rel",
                            "title": "Raw Rel",
                            "body": "Body.",
                            "target": "raw",
                            "relations": [{"relation": "implements", "chunk_id": spec_cid}],
                        },
                    )
                assert str(exc_raw.value).startswith("[INVALID_INPUT]")

                # Reject relations targeting a wiki: chunk_id
                wiki_cid = int(idx.chunk_ids[wiki_pos])
                with pytest.raises(ToolError) as exc_wiki_target:
                    await client.call_tool(
                        "write",
                        {
                            "slug": "bad-wiki-rel",
                            "title": "Bad Wiki Rel",
                            "body": "Body.",
                            "relations": [{"relation": "supersedes", "chunk_id": wiki_cid}],
                        },
                    )
                assert str(exc_wiki_target.value).startswith("[INVALID_INPUT]")

                # Reject invalid relation type
                with pytest.raises(ToolError) as exc_bad_type:
                    await client.call_tool(
                        "write",
                        {
                            "slug": "bad-type-rel",
                            "title": "Bad Type Rel",
                            "body": "Body.",
                            "relations": [{"relation": "related_to", "chunk_id": spec_cid}],
                        },
                    )
                assert str(exc_bad_type.value).startswith("[INVALID_INPUT]")

    asyncio.run(_run())


def test_root_mount_auth_exempts_operational_and_internal_routes(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path / "root_auth", http_path="/", auth_token="secret-mcp-tok", qa_model="")
    assert cfg.corpus_root is not None
    cfg.corpus_root.mkdir(parents=True)
    (cfg.corpus_root / "doc.md").write_text("# Root Mount\nOperational route exemption check.\n", encoding="utf-8")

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
                    json={"query": "Operational route"},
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
