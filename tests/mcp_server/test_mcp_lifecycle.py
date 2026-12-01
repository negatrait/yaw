"""Unmocked integration tests for MCP live TCP concurrency, slots, readiness, and serve_http."""

from __future__ import annotations

import asyncio
import json
import os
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

from tests.mcp_server.mcp_support import (
    _assert_mcp_recall_tool_result,
    _cfg,
    _read_json_resource,
    _stop_via_control_token,
    _wait_http_ready,
)
from tests.wire_replay import free_port, start_wire_replay_server, tool_reply, topic_embed
from yaw.core import YawRuntimeError
from yaw.mcp_server import create_mcp_app, serve_http
from yaw.pipeline import open_managed_db, reconcile_index_tables
from yaw.runtime import (
    control_token_path,
    runtime_lifespan,
    sync_embed_concurrency_limit,
)
from yaw.wiki import create_lm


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
